"""Testy poprawności kluczowych założeń: kauzalność cech, kodowanie stanów,
podział po profilach. Uruchomienie: pytest (z głównego folderu repozytorium)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pmsm import cechy, dane, kodowanie, segmentacja  # noqa: E402


@pytest.fixture
def df_mini():
    """Dwa krótkie profile z prostym, schodkowym sygnałem."""
    rng = np.random.default_rng(0)
    czesci = []
    for pid, n in [(1, 600), (2, 400)]:
        stan = np.repeat([0, 1, 0, 2], n // 4)
        czesci.append(pd.DataFrame({
            "profile_id": pid,
            "i_d": rng.normal(0, 1, n), "i_q": stan * 10 + rng.normal(0, 1, n),
            "u_d": rng.normal(0, 1, n), "u_q": rng.normal(0, 1, n),
            "motor_speed": stan * 1000.0, "torque": stan * 50.0,
            "stator_winding": np.linspace(20, 60, n), "stan": stan,
        }))
    return pd.concat(czesci, ignore_index=True)


def test_ewma_jest_kauzalna(df_mini):
    """Cecha w chwili t nie może zależeć od próbek po t."""
    pelne = cechy.ewm_per_profil(df_mini, "i_q", 50)
    ucięte = df_mini[df_mini["profile_id"] == 1].iloc[:300].copy()
    czesc = cechy.ewm_per_profil(ucięte, "i_q", 50)
    assert np.allclose(czesc.values, pelne.values[:300])


def test_ewma_nie_przechodzi_miedzy_profilami(df_mini):
    """Pierwsza próbka profilu 2 nie zależy od końca profilu 1."""
    ew = cechy.ewm_per_profil(df_mini, "i_q", 50)
    start2 = df_mini.index[df_mini["profile_id"] == 2][0]
    assert ew.iloc[start2] == pytest.approx(df_mini["i_q"].iloc[start2])


def test_one_hot_i_czas_w_stanie(df_mini):
    kodowanie.zakoduj_stany(df_mini, "stan", "x", k=3, okna_udzialu_min=[1])
    onehot = df_mini[["x_s0", "x_s1", "x_s2"]].values
    assert np.all(onehot.sum(axis=1) == 1)
    # czas w stanie zeruje się na początku każdego profilu i po zmianie stanu
    assert df_mini.loc[df_mini["profile_id"] == 2, "x_czas_w_stanie_s"].iloc[0] == 0
    zmiana = df_mini["stan"].diff().fillna(0) != 0
    assert np.all(df_mini.loc[zmiana, "x_czas_w_stanie_s"] == 0)


def test_podzial_rozlaczny(df_mini):
    ids = dane.podziel_profile(df_mini, test_profiles=[2], val_profiles=None, n_val=0)
    assert set(ids["test"]) == {2}
    assert set(df_mini.loc[df_mini["profile_id"] == 2, "split"]) == {"test"}


def test_eta2_skrajne_przypadki():
    lab = np.repeat([0, 1], 6)
    # stany idealnie rozdzielają wartości -> eta^2 = 1
    assert kodowanie.eta2(np.repeat([1.0, 5.0], 6), lab) == pytest.approx(1.0)
    # identyczny rozkład w obu stanach -> eta^2 = 0
    assert kodowanie.eta2(np.tile([1.0, 5.0], 6), lab) == pytest.approx(0.0)


def test_uporzadkowanie_stanow():
    etyk = np.array([2, 2, 0, 0, 1, 1])
    wart = np.array([5.0, 5.0, 9.0, 9.0, 1.0, 1.0])
    nowe = segmentacja.uporzadkuj_stany(etyk, wart, np.ones(6, bool), 3)
    assert list(nowe) == [1, 1, 2, 2, 0, 0]
