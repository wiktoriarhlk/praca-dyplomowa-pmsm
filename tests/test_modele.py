"""Testy modeli bazowych i ewaluacji."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pmsm import ewaluacja, modele  # noqa: E402


@pytest.fixture
def dane():
    rng = np.random.default_rng(1)
    n = 6000
    X = pd.DataFrame({"i_s2": rng.uniform(0, 4, n), "coolant": rng.uniform(20, 60, n),
                      "km_s0": 0.0, "km_s1": 0.0})
    stan = (X["i_s2"] > 2).astype(int).values
    X.loc[stan == 0, "km_s0"] = 1.0
    X.loc[stan == 1, "km_s1"] = 1.0
    y = 10 * np.sin(X["i_s2"]) + 0.5 * X["coolant"] + rng.normal(0, 0.1, n)
    return X, y.values, stan


def test_sklejana_lepsza_od_liniowej_dla_nieliniowosci(dane):
    X, y, _ = dane
    cechy = list(X.columns)
    lin = modele.zbuduj_model("liniowa", cechy).fit(X, y)
    spl = modele.zbuduj_model("sklejana", cechy, X).fit(X, y)
    assert np.mean(np.abs(spl.predict(X) - y)) < 0.5 * np.mean(np.abs(lin.predict(X) - y))


def test_wezly_przy_powtarzajacych_sie_wartosciach():
    X = np.c_[np.r_[np.zeros(900), np.linspace(0, 1, 100)], np.linspace(0, 1, 1000)]
    w = modele.wezly_kwantylowe(X, 5)
    assert np.all(np.diff(w, axis=0) > 0)


def test_model_per_stan_i_rezerwa_globalna(dane):
    X, y, stan = dane
    wariant = {"rodzaj": "liniowa", "cechy": list(X.columns), "kol_stanu": "x"}
    m = modele.ucz(wariant, X, y, stan)
    assert set(m.modele) == {0, 1}
    # stan niewidziany w uczeniu -> model globalny, bez błędu
    pred = modele.przewiduj(m, X.iloc[:10], np.full(10, 7))
    assert np.allclose(pred, m.globalny.predict(X.iloc[:10]))


def test_metryki_i_holm():
    m = ewaluacja.metryki([1.0, 2.0, 3.0], [1.0, 2.0, 4.0])
    assert m["MAE"] == pytest.approx(1 / 3)
    assert m["max_błąd"] == pytest.approx(1.0)
    p = ewaluacja.korekta_holma([0.01, 0.04, 0.03])
    assert list(np.round(p, 3)) == [0.03, 0.06, 0.06]


def test_model_per_stan_sklejany_jest_ograniczony(dane):
    """Wartości spoza zakresu danego stanu nie mogą dawać eksplodujących predykcji."""
    X, y, stan = dane
    wariant = {"rodzaj": "sklejana", "cechy": list(X.columns), "kol_stanu": "x"}
    m = modele.ucz(wariant, X, y, stan, alpha=1.0)
    X_daleko = X.iloc[:50].copy()
    X_daleko["i_s2"] = 4.0          # zakres stanu 1, ale przypisany stan 0
    pred = modele.przewiduj(m, X_daleko, np.zeros(50, int))
    assert np.all(np.abs(pred) < 10 * np.abs(y).max())
