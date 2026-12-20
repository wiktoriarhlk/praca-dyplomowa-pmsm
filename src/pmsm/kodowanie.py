"""Reprezentacja symboliczna stanów: kodowanie nominalne (one-hot), cechy
pochodne wzorców, sekwencje segmentów, przejścia i siła związku (eta^2),
oraz definicje zestawów cech dla porównania klasyczne vs wzbogacone."""

import numpy as np
import pandas as pd

from . import config
from .cechy import ewm_per_profil
from .dane import dlugosci_profili


# ------------------------------------------------------------------
# Kodowanie stanów jako cech
# ------------------------------------------------------------------
def zakoduj_stany(df, kol_stanu, prefiks, k, okna_udzialu_min=None):
    """Dodaje cechy wzorców dla jednej segmentacji:

    {prefiks}_s{k}            - one-hot (zmienna nominalna, bez sztucznego porządku),
    {prefiks}_czas_w_stanie_s - czas przebywania w bieżącym stanie (kauzalny),
    {prefiks}_udz{W}_s{k}     - udział stanu k w ostatnich W minutach (EWMA one-hot).
    """
    okna = config.SHARE_WINDOWS_MIN if okna_udzialu_min is None else okna_udzialu_min
    lab = df[kol_stanu].values
    for s in range(k):
        df[f"{prefiks}_s{s}"] = (lab == s).astype(np.float32)
    poprzedni = df.groupby("profile_id", sort=False)[kol_stanu].shift()
    run_id = (df[kol_stanu] != poprzedni).cumsum()
    df[f"{prefiks}_czas_w_stanie_s"] = df.groupby(run_id).cumcount() / config.FS
    for w in okna:
        for s in range(k):
            df[f"{prefiks}_udz{w}_s{s}"] = ewm_per_profil(
                df, f"{prefiks}_s{s}", w * config.SAMPLES_PER_MIN)
    return df


def slownik_stanow(df, maska, k):
    """Tabela kodowania: metoda, kod, nazwa, kolumna one-hot, udział w treningu."""
    wiersze = []
    for prefiks, kol, metoda in [("km", "kmeans_state", "K-Means"),
                                 ("hmm", "hmm_state", "HMM (kauzalny)")]:
        udzial = df.loc[maska, kol].value_counts(normalize=True)
        for s in range(k):
            wiersze.append({"metoda": metoda, "kod": s,
                            "nazwa": config.STATE_NAMES[prefiks].get(s, f"stan {s}"),
                            "kolumna one-hot": f"{prefiks}_s{s}",
                            "udział_w_treningu_%": round(100 * udzial.get(s, 0), 2)})
    return pd.DataFrame(wiersze)


# ------------------------------------------------------------------
# Sekwencje symboli: segmenty i przejścia
# ------------------------------------------------------------------
def zbuduj_segmenty(df, kol_stanu, min_segment_s=None, dT_po_min=None):
    """Run-length encoding etykiet w każdym profilu.

    Segmenty krótsze niż min_segment_s są dołączane do poprzedniego
    (odszumienie). Dla każdego segmentu: stan, poprzedni stan, czas trwania,
    zmiana temperatury w segmencie i w ciągu dT_po_min minut od wejścia.
    """
    min_len = int((config.MIN_SEGMENT_S if min_segment_s is None else min_segment_s)
                  * config.FS)
    dT_po_min = config.DELTA_T_AFTER_MIN if dT_po_min is None else dT_po_min
    k_po = int(dT_po_min * config.SAMPLES_PER_MIN)
    kol_dT = f"dT_{dT_po_min}min_po_wejściu"

    lab_all = df[kol_stanu].values
    T_all = df[config.TARGET].values
    prof_all = df["profile_id"].values
    split_all = df["split"].values
    lengths = dlugosci_profili(df)
    starty = np.r_[0, np.cumsum(lengths)[:-1]]

    wiersze = []
    for p0, n in zip(starty, lengths):
        lab, T = lab_all[p0:p0 + n], T_all[p0:p0 + n]
        ciecia = np.flatnonzero(np.diff(lab)) + 1
        scalone = []
        for s, e in zip(np.r_[0, ciecia], np.r_[ciecia, n]):
            st = lab[s]
            if scalone and ((e - s) < min_len or st == scalone[-1][2]):
                scalone[-1][1] = e
            else:
                scalone.append([s, e, st])
        poprzedni = None
        for i, (s, e, st) in enumerate(scalone):
            wiersze.append({
                "profile_id": prof_all[p0], "split": split_all[p0], "nr": i,
                "stan": int(st), "stan_poprzedni": poprzedni,
                "start_s": s / config.FS, "czas_trwania_s": (e - s) / config.FS,
                "T_start": T[s], "T_koniec": T[e - 1],
                "dT_segment": T[e - 1] - T[s],
                "tempo_K_na_min": (T[e - 1] - T[s]) / max((e - s) / config.FS / 60, 1e-9),
                kol_dT: (T[s + k_po] - T[s]) if s + k_po < n else np.nan,
            })
            poprzedni = int(st)
    return pd.DataFrame(wiersze)


def slowo_symboliczne(segmenty, profile_id):
    """Profil zapisany jako sekwencja symboli, np. '3(11m) 1(19m) 0(6m)'."""
    s = segmenty[segmenty["profile_id"] == profile_id]
    return " ".join(f"{r.stan}({r.czas_trwania_s / 60:.0f}m)" for r in s.itertuples())


def podsumuj_segmenty(segmenty):
    return segmenty.groupby("stan").agg(
        liczba_segmentów=("stan", "size"),
        średni_czas_min=("czas_trwania_s", lambda s: s.mean() / 60),
        mediana_czasu_min=("czas_trwania_s", lambda s: s.median() / 60),
        średnie_tempo_K_na_min=("tempo_K_na_min", "mean"),
    ).round(2)


def macierz_przejsc(segmenty):
    """Empiryczne prawdopodobieństwa przejść między kolejnymi segmentami."""
    tr = segmenty.dropna(subset=["stan_poprzedni"])
    licz = pd.crosstab(tr["stan_poprzedni"].astype(int), tr["stan"])
    p = licz.div(licz.sum(axis=1), axis=0).round(3)
    p.index.name, p.columns.name = "z \\ do", None
    return p


def zmiana_T_po_przejsciach(segmenty, dT_po_min=None):
    """Zmiana temperatury po każdym typie przejścia (od największego przyrostu)."""
    dT_po_min = config.DELTA_T_AFTER_MIN if dT_po_min is None else dT_po_min
    kol = f"dT_{dT_po_min}min_po_wejściu"
    tr = segmenty.dropna(subset=["stan_poprzedni"])
    tab = tr.groupby(["stan_poprzedni", "stan"]).agg(
        liczba=("stan", "size"), średnia_dT=(kol, "mean"), mediana_dT=(kol, "median"),
    ).round(2).sort_values("średnia_dT", ascending=False)
    tab.index = [f"{int(a)} -> {b}" for a, b in tab.index]
    tab.index.name = "przejście"
    return tab


# ------------------------------------------------------------------
# Siła związku etykiet z temperaturą
# ------------------------------------------------------------------
def eta2(y, lab):
    """eta^2 = wariancja międzygrupowa / całkowita (część zmienności y
    wyjaśniona samą przynależnością do stanu)."""
    ok = ~np.isnan(y)
    y, lab = y[ok], lab[ok]
    if len(y) < 10 or np.var(y) == 0:
        return np.nan
    srednia = y.mean()
    ss_b = sum((lab == k).sum() * (y[lab == k].mean() - srednia) ** 2
               for k in np.unique(lab))
    return ss_b / ((y - srednia) ** 2).sum()


def eta2_etykiet(df, maska, kolumny, cele=(config.TARGET, "dTdt")):
    """eta^2 na całym treningu i mediana w profilach dla kilku etykietowań."""
    d = df.loc[maska]
    wiersze = []
    for kol, nazwa in kolumny:
        for cel in cele:
            wiersze.append({
                "etykiety": nazwa, "zmienna": cel,
                "eta2_cały_trening": eta2(d[cel].values, d[kol].values),
                "eta2_mediana_w_profilach": d.groupby("profile_id")[[cel, kol]].apply(
                    lambda x: eta2(x[cel].values, x[kol].values)).median(),
            })
    return pd.DataFrame(wiersze).pivot(index="etykiety", columns="zmienna").round(3)


# ------------------------------------------------------------------
# Zestawy cech: klasyczne vs wzbogacone
# ------------------------------------------------------------------
def cechy_wzorcow(k):
    """Listy cech wzorców dla K-Means i HMM: sama etykieta lub komplet."""
    wynik = {}
    for prefiks in ["km", "hmm"]:
        onehot = [f"{prefiks}_s{s}" for s in range(k)]
        pelne = onehot + [f"{prefiks}_czas_w_stanie_s"] + [
            f"{prefiks}_udz{w}_s{s}" for w in config.SHARE_WINDOWS_MIN for s in range(k)]
        if prefiks == "hmm":
            pelne += [f"hmm_p{s}" for s in range(k)]
        wynik[prefiks] = {"onehot": onehot, "pelne": pelne}
    return wynik


def zestawy_cech(cechy_ewma, k):
    """Definicje zestawów cech do porównania klasyczne vs wzbogacone."""
    wz = cechy_wzorcow(k)
    A = list(config.RAW_FEATURES)
    B = list(config.RAW_FEATURES) + list(config.PHYS_FEATURES) + list(cechy_ewma)
    zestawy = {
        # podejście klasyczne
        "A0_surowe": A,
        "B0_surowe_fizyczne_EWMA": B,
        # wzbogacone: same etykiety (one-hot)
        "A1_surowe+KM_onehot": A + wz["km"]["onehot"],
        "A2_surowe+HMM_onehot": A + wz["hmm"]["onehot"],
        "B1_pełne+KM_onehot": B + wz["km"]["onehot"],
        "B2_pełne+HMM_onehot": B + wz["hmm"]["onehot"],
        # wzbogacone: pełne cechy wzorców
        "A3_surowe+KM_pełne": A + wz["km"]["pelne"],
        "A4_surowe+HMM_pełne": A + wz["hmm"]["pelne"],
        "B3_pełne+KM_pełne": B + wz["km"]["pelne"],
        "B4_pełne+HMM_pełne": B + wz["hmm"]["pelne"],
    }
    lstm = {
        "klasyczny": A + list(config.PHYS_FEATURES),
        "wzbogacony_KM": A + list(config.PHYS_FEATURES) + wz["km"]["onehot"],
        "wzbogacony_HMM": A + list(config.PHYS_FEATURES) + wz["hmm"]["onehot"],
    }
    return zestawy, lstm


ZESTAWY_KLASYCZNE = ("A0_surowe", "B0_surowe_fizyczne_EWMA")
PODZIALY_PER_STAN = {"S_KM": "kmeans_state", "S_HMM": "hmm_state"}
