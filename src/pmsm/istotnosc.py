"""Etap 4: istotność cech (permutacyjna, grupami) i analiza błędów
w funkcji stanu, czasu od zmiany stanu i czasu od początku profilu."""

import re
from collections import OrderedDict

import numpy as np
import pandas as pd

from . import config, ewaluacja

NAZWY_METOD = {"km": "K-Means", "hmm": "HMM"}


# ------------------------------------------------------------------
# Grupy cech
# ------------------------------------------------------------------
def grupy_cech(cechy):
    """Łączy powiązane kolumny w grupy, które permutuje się razem.

    Zwraca OrderedDict: nazwa grupy -> (typ, lista kolumn), gdzie typ to
    "fizyczna" (pomiary, cechy fizyczne, EWMA) albo "wzorzec" (cechy stanów).
    Kolumny jednej grupy są ze sobą ściśle powiązane (np. 4 zmienne one-hot
    jednej etykiety), więc permutowanie ich osobno zaniżałoby ich znaczenie.
    """
    grupy = OrderedDict()

    def dodaj(nazwa, typ, kol):
        grupy.setdefault(nazwa, (typ, []))[1].append(kol)

    for c in cechy:
        if m := re.match(r"^ewm\d+_(.+)$", c):
            dodaj(f"EWMA {m.group(1)}", "fizyczna", c)
        elif m := re.match(r"^(km|hmm)_s\d+$", c):
            dodaj(f"etykieta stanu ({NAZWY_METOD[m.group(1)]})", "wzorzec", c)
        elif m := re.match(r"^(km|hmm)_czas_w_stanie_s$", c):
            dodaj(f"czas w stanie ({NAZWY_METOD[m.group(1)]})", "wzorzec", c)
        elif m := re.match(r"^(km|hmm)_udz(\d+)_s\d+$", c):
            dodaj(f"udział stanów {m.group(2)} min ({NAZWY_METOD[m.group(1)]})", "wzorzec", c)
        elif re.match(r"^hmm_p\d+$", c):
            dodaj("prawdopodobieństwa stanów (HMM)", "wzorzec", c)
        else:
            dodaj(c, "fizyczna", c)
    return grupy


# ------------------------------------------------------------------
# Istotność permutacyjna
# ------------------------------------------------------------------
def istotnosc_permutacyjna(przewiduj, X, y, grupy, n_powtorzen=5, seed=0):
    """Wzrost MAE po losowym przestawieniu wartości grupy cech.

    przewiduj: funkcja DataFrame -> predykcje (w kolejności wierszy X).
    Wszystkie kolumny grupy przestawiane są tą samą permutacją, więc ich
    wzajemne powiązanie zostaje zachowane, a zrywa się tylko związek z celem.
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y, float)
    mae0 = np.mean(np.abs(przewiduj(X) - y))
    wiersze = []
    for nazwa, (typ, kolumny) in grupy.items():
        wzrosty = []
        for _ in range(n_powtorzen):
            Xp = X.copy()
            perm = rng.permutation(len(X))
            Xp[kolumny] = X[kolumny].values[perm]
            wzrosty.append(np.mean(np.abs(przewiduj(Xp) - y)) - mae0)
        wiersze.append({"grupa": nazwa, "typ": typ, "liczba_kolumn": len(kolumny),
                        "wzrost_MAE": np.mean(wzrosty), "odch": np.std(wzrosty),
                        "wzrost_MAE_%": 100 * np.mean(wzrosty) / mae0})
    tab = pd.DataFrame(wiersze).sort_values("wzrost_MAE", ascending=False)
    tab.insert(0, "pozycja", np.arange(1, len(tab) + 1))
    tab.attrs["MAE_bazowe"] = mae0
    return tab.reset_index(drop=True)


def wspolczynniki_grup(model, cechy, grupy):
    """Suma |współczynników| Ridge (na cechach standaryzowanych) w każdej grupie.

    Tylko dla regresji liniowej: współczynniki są porównywalne, bo każda cecha
    ma po standaryzacji wariancję 1.
    """
    coef = pd.Series(np.abs(model.named_steps["ridge"].coef_), index=cechy)
    return pd.DataFrame([{"grupa": n, "typ": t, "suma_|β|": coef[k].sum()}
                         for n, (t, k) in grupy.items()]).sort_values("suma_|β|", ascending=False)


# ------------------------------------------------------------------
# Analiza błędów
# ------------------------------------------------------------------
PRZEDZIALY_ZMIANY = ([0, 10, 30, 60, 120, 300, 600, 1200, np.inf],
                     ["0–10 s", "10–30 s", "30–60 s", "1–2 min", "2–5 min",
                      "5–10 min", "10–20 min", "> 20 min"])
PRZEDZIALY_STARTU = ([0, 60, 180, 300, 600, 1200, 1800, np.inf],
                     ["0–1 min", "1–3 min", "3–5 min", "5–10 min", "10–20 min",
                      "20–30 min", "> 30 min"])


def mae_w_przedzialach(pred, modele, x, przedzialy):
    """MAE każdego modelu w przedziałach zmiennej x (np. czasu od zmiany stanu)."""
    granice, etykiety = przedzialy
    koszyk = pd.cut(x, granice, labels=etykiety, right=False)
    y = pred[config.TARGET].values
    tab = pd.DataFrame({m: np.abs(pred[m].values - y) for m in modele})
    wynik = tab.groupby(koszyk, observed=False).mean()
    wynik.insert(0, "liczba_próbek", tab.groupby(koszyk, observed=False).size())
    wynik.index.name = "przedział"
    return wynik


def mae_per_stan(pred, modele, kol_stanu):
    y = pred[config.TARGET].values
    return pd.DataFrame({m: ewaluacja.metryki_w_grupach(y, pred[m].values,
                                                        pred[kol_stanu].values)["MAE"]
                         for m in modele})
