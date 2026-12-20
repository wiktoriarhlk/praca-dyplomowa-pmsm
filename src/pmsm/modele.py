"""Modele bazowe: regresja liniowa (Ridge) i regresja sklejana (B-splajny + Ridge),
w wariancie jednego modelu globalnego albo osobnego modelu dla każdego stanu."""

import re

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from . import config

RODZAJE = ("liniowa", "sklejana")
_WZORZEC_BINARNY = re.compile(r"^(km|hmm)_s\d+$")


def kolumny_binarne(cechy):
    """Zmienne one-hot stanów (0/1)."""
    return [c for c in cechy if _WZORZEC_BINARNY.match(c)]


def kolumny_do_splajnow(cechy):
    """Cechy fizyczne ciągłe (surowe, fizyczne, EWMA), które dostają splajny.

    Cechy wzorców (one-hot, udziały, czas w stanie, prawdopodobieństwa)
    wchodzą do modelu liniowo: są ograniczone do [0, 1] albo mają
    skupiony rozkład, na którym węzły kwantylowe się pokrywają.
    """
    fizyczne = set(config.RAW_FEATURES) | set(config.PHYS_FEATURES)
    return [c for c in cechy if c in fizyczne or c.startswith("ewm")]


def wezly_kwantylowe(X, n_wezlow):
    """Węzły w kwantylach każdej kolumny; gdy kwantyle się pokrywają
    (dużo identycznych wartości), węzły rozłożone równomiernie."""
    X = np.asarray(X, dtype=float)
    poziomy = np.linspace(0, 1, n_wezlow)
    wezly = np.empty((n_wezlow, X.shape[1]))
    for j in range(X.shape[1]):
        q = np.quantile(X[:, j], poziomy)
        if np.any(np.diff(q) <= 1e-9 * max(np.ptp(q), 1.0)):
            q = np.linspace(X[:, j].min(), X[:, j].max() + 1e-9, n_wezlow)
        wezly[:, j] = q
    return wezly


def zbuduj_model(rodzaj, cechy, X_uczacy=None, alpha=1.0, ekstrapolacja="linear"):
    """Pipeline sklearn dla danego rodzaju modelu.

    liniowa  - standaryzacja + Ridge,
    sklejana - B-splajny 3. stopnia na cechach fizycznych (węzły kwantylowe
               wyznaczone na X_uczacy), pozostałe cechy liniowo, + Ridge.
               ekstrapolacja: zachowanie splajnu poza zakresem węzłów
               ("linear" w modelu globalnym, "constant" w modelach per stan).
    """
    if rodzaj == "liniowa":
        return Pipeline([("skala", StandardScaler()), ("ridge", Ridge(alpha=alpha))])
    if rodzaj != "sklejana":
        raise ValueError(f"Nieznany rodzaj modelu: {rodzaj}")
    spl = kolumny_do_splajnow(cechy)
    reszta = [c for c in cechy if c not in spl]
    wezly = wezly_kwantylowe(X_uczacy[spl], config.SPLINE_N_KNOTS)
    transformacja = ColumnTransformer([
        ("splajny", SplineTransformer(degree=config.SPLINE_DEGREE, knots=wezly,
                                      extrapolation=ekstrapolacja), spl),
        ("liniowo", "passthrough", reszta),
    ])
    return Pipeline([("cechy", transformacja), ("skala", StandardScaler()),
                     ("ridge", Ridge(alpha=alpha, solver="cholesky"))])


class ModelPerStan:
    """Osobny model dla każdego stanu; stan wybiera, który model przewiduje.

    Stany z liczbą próbek poniżej MIN_SAMPLES_PER_STATE (lub niewidziane
    w uczeniu) obsługuje model globalny uczony na wszystkich danych.
    """

    def __init__(self, rodzaj, cechy, alpha=1.0):
        self.rodzaj, self.cechy, self.alpha = rodzaj, cechy, alpha
        self.modele, self.globalny = {}, None

    def fit(self, X, y, stany):
        stany = np.asarray(stany)
        self.globalny = zbuduj_model(self.rodzaj, self.cechy, X, self.alpha).fit(X, y)
        for s in np.unique(stany):
            m = stany == s
            if m.sum() >= config.MIN_SAMPLES_PER_STATE:
                # Model stanu widzi tylko wąski zakres cech. Węzły liczone na
                # jego danych (każda funkcja bazowa ma dane, brak kolumn o
                # zerowej wariancji przed standaryzacją) i stała ekstrapolacja
                # (poza zakresem stanu splajn nie rośnie bez ograniczeń).
                self.modele[s] = zbuduj_model(self.rodzaj, self.cechy, X[m], self.alpha,
                                              ekstrapolacja="constant").fit(X[m], y[m])
        return self

    def predict(self, X, stany):
        stany = np.asarray(stany)
        wynik = self.globalny.predict(X)
        for s, model in self.modele.items():
            m = stany == s
            if m.any():
                wynik[m] = model.predict(X[m])
        return wynik


def ucz(wariant, X, y, stany=None, alpha=1.0):
    """Uczy model opisany słownikiem wariantu (klucze: rodzaj, cechy, kol_stanu)."""
    if wariant.get("kol_stanu"):
        return ModelPerStan(wariant["rodzaj"], wariant["cechy"], alpha).fit(X, y, stany)
    return zbuduj_model(wariant["rodzaj"], wariant["cechy"], X, alpha).fit(X, y)


def przewiduj(model, X, stany=None):
    if isinstance(model, ModelPerStan):
        return model.predict(X, stany)
    return model.predict(X)
