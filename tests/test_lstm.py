"""Testy przygotowania sekwencji i kauzalności modelu LSTM."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

torch = pytest.importorskip("torch")
from pmsm import lstm  # noqa: E402


@pytest.fixture
def df_mini():
    rng = np.random.default_rng(0)
    czesci = []
    for pid, n in [(1, 403), (2, 200)]:
        x = rng.normal(size=n)
        czesci.append(pd.DataFrame({"profile_id": pid, "a": x,
                                    "stator_winding": np.cumsum(x) / 10 + 40}))
    return pd.concat(czesci, ignore_index=True)


def test_bloki_to_srednie_i_niepelny_ostatni_blok(df_mini):
    seqs = lstm.sekwencje(df_mini, ["a"], np.ones(len(df_mini), bool), blok=4)
    s1 = seqs[0]
    assert len(s1["y"]) == 101                      # 403 próbki -> 100 pełnych bloków + 1
    assert s1["X"][0, 0] == pytest.approx(df_mini["a"].iloc[:4].mean(), rel=1e-5)
    assert s1["X"][-1, 0] == pytest.approx(df_mini["a"].iloc[400:403].mean(), rel=1e-5)
    assert len(s1["wiersze"]) == 403


def test_rozwiniecie_jest_kauzalne():
    p = np.array([10.0, 20.0, 30.0])
    r = lstm.rozwin_na_2hz(p, 12, blok=4)
    # blok 0 kończy się na próbce 3 -> próbki 3..6 dostają blok 0, od próbki 7 blok 1
    assert list(r[:8]) == [10, 10, 10, 10, 10, 10, 10, 20]
    assert r[11] == 30


def test_predykcja_nie_zalezy_od_przyszlosci(df_mini):
    """Zmiana danych w końcówce profilu nie może zmienić wcześniejszych predykcji."""
    maska = np.ones(len(df_mini), bool)
    seqs = lstm.sekwencje(df_mini, ["a"], maska)
    r = lstm.RegresorLSTM(["a"], seed=0, hidden=8, max_epok=2, cierpliwosc=2)
    r.fit(seqs, seqs)
    przed = r.przewiduj_bloki(seqs)[0]
    zmienione = df_mini.copy()
    zmienione.loc[300:402, "a"] += 100.0
    po = r.przewiduj_bloki(lstm.sekwencje(zmienione, ["a"], maska))[0]
    assert np.allclose(przed[:74], po[:74], atol=1e-5)   # bloki kończące się przed próbką 300
    assert not np.allclose(przed[80:], po[80:])
