"""Związek stanów i zmiennych z temperaturą: opis stanów, skoki temperatury,
korelacje per profil, pamięć cieplna i korelacja z opóźnieniem."""

import numpy as np
import pandas as pd

from . import config

KOLUMNY_OPISU = ["motor_speed", "torque", "i_s", "stator_winding", "dTdt", "coolant"]


def opis_stanow(df, kol_stanu, maska):
    """Średnie parametry fizyczne i udział czasu w każdym stanie."""
    d = df.loc[maska]
    tab = d.groupby(kol_stanu)[KOLUMNY_OPISU].mean()
    tab.insert(0, "udział_czasu_%", 100 * d[kol_stanu].value_counts(normalize=True))
    return tab.rename(columns={"dTdt": "dTdt_K_na_min"}).round(2)


def prog_skoku(df, maska, kwantyl=None):
    kwantyl = config.JUMP_QUANTILE if kwantyl is None else kwantyl
    return df.loc[maska, "dTdt"].quantile(kwantyl)


def skoki_wg_stanow(df, kol_stanu, maska, prog):
    """Udział stanów w skokach temperatury i wskaźnik lift = P(stan|skok)/P(stan)."""
    d = df.loc[maska].dropna(subset=["dTdt"])
    skok = d["dTdt"] > prog
    p_stan = d[kol_stanu].value_counts(normalize=True)
    p_stan_skok = d.loc[skok, kol_stanu].value_counts(normalize=True)
    return pd.DataFrame({
        "P(stan)_%": 100 * p_stan,
        "P(stan | skok)_%": 100 * p_stan_skok,
        "lift": p_stan_skok / p_stan,
        "średnie_dTdt": d.groupby(kol_stanu)["dTdt"].mean(),
        "p95_dTdt": d.groupby(kol_stanu)["dTdt"].quantile(0.95),
    }).fillna(0).sort_index().round(3)


def korelacje_per_profil(df, maska, zmienne=None, cele=("stator_winding", "dTdt"),
                         decymacja=5):
    """Korelacje Pearsona i Spearmana liczone w każdym profilu osobno.

    Zwraca (mediana i kwartyle po profilach, Pearson na całym zbiorze naraz).
    """
    zmienne = config.CORR_VARS if zmienne is None else list(zmienne)
    cele = list(cele)
    wiersze = []
    for pid, d in df.loc[maska].groupby("profile_id"):
        d = d.dropna(subset=["dTdt"]).iloc[::decymacja]
        for metoda in ["pearson", "spearman"]:
            c = d[zmienne + cele].corr(method=metoda)
            for cel in cele:
                for var in zmienne:
                    wiersze.append({"profile_id": pid, "metoda": metoda, "cel": cel,
                                    "zmienna": var, "r": c.loc[var, cel]})
    dlugie = pd.DataFrame(wiersze)
    podsum = (dlugie.groupby(["cel", "metoda", "zmienna"])["r"]
              .agg(mediana="median", q25=lambda s: s.quantile(0.25),
                   q75=lambda s: s.quantile(0.75)).round(3))
    calosc = (df.loc[maska, zmienne + cele].dropna().corr()[cele]
              .loc[zmienne].round(3))
    return podsum, calosc


def pamiec_cieplna(df, maska, okna_min=None, zmienne=("i_s2", "motor_speed")):
    """Mediana (po profilach) korelacji temperatury z EWMA zmiennej
    dla różnych długości okna - skala czasowa pamięci termicznej."""
    okna_min = config.MEMORY_SPANS_MIN if okna_min is None else okna_min
    d = df.loc[maska].copy()
    g = d.groupby("profile_id", sort=False)
    wiersze = []
    for okno in okna_min:
        for var in zmienne:
            d["_ew"] = g[var].transform(
                lambda s: s.ewm(span=okno * config.SAMPLES_PER_MIN, adjust=False).mean())
            r = d.groupby("profile_id")[["_ew", config.TARGET]].apply(
                lambda x: x["_ew"].corr(x[config.TARGET])).median()
            wiersze.append({"okno_EWMA_min": okno, "zmienna": var, "mediana_r": r})
    return pd.DataFrame(wiersze).pivot(index="okno_EWMA_min", columns="zmienna",
                                       values="mediana_r")


def korelacja_z_opoznieniem(df, maska, zmienna="i_s2", cel="dTdt"):
    """Mediana korelacji zmienna(t - opóźnienie) z cel(t) dla opóźnień 0-10 min."""
    d = df.loc[maska]
    lagi = np.arange(0, config.LAGS_MIN_MAX + config.LAGS_MIN_STEP, config.LAGS_MIN_STEP)
    wiersze = []
    for lag in lagi:
        k = int(lag * config.SAMPLES_PER_MIN)
        r = d.groupby("profile_id")[[zmienna, cel]].apply(
            lambda x: x[zmienna].shift(k).corr(x[cel])).median()
        wiersze.append({"opóźnienie_min": lag, "mediana_r": r})
    return pd.DataFrame(wiersze).set_index("opóźnienie_min")
