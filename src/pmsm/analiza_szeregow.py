"""Właściwości statystyczne szeregów: stacjonarność (ADF + KPSS) i cykliczność."""

import warnings

import numpy as np
import pandas as pd
from scipy.signal import periodogram
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.stattools import adfuller, kpss

from . import config

warnings.filterwarnings("ignore", category=InterpolationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


def pvalues_stacjonarnosci(x, decymacja=None):
    """p-value testów ADF i KPSS dla jednego szeregu (po decymacji)."""
    decymacja = config.STAT_DOWNSAMPLE if decymacja is None else decymacja
    x = np.asarray(x, dtype=float)[::decymacja]
    x = x[~np.isnan(x)]
    if len(x) < 50 or np.std(x) < 1e-8:
        return np.nan, np.nan
    p_adf = adfuller(x, autolag="AIC")[1]
    p_kpss = kpss(x, regression="c", nlags="auto")[1]
    return p_adf, p_kpss


def werdykt(p_adf, p_kpss, alpha=0.05):
    """Łączy wyniki ADF (H0: niestacjonarny) i KPSS (H0: stacjonarny)."""
    if np.isnan(p_adf):
        return "brak (stały sygnał)"
    adf_stat = p_adf < alpha
    kpss_stat = p_kpss >= alpha
    if adf_stat and kpss_stat:
        return "stacjonarny"
    if not adf_stat and not kpss_stat:
        return "niestacjonarny"
    return "niejednoznaczny"


def stacjonarnosc_per_profil(df, zmienne=("motor_speed", "torque", "stator_winding")):
    """Testy ADF i KPSS dla każdego profilu, na poziomach i 1. różnicach.

    Zwraca (tabela szczegółowa, tabela % profili z danym wnioskiem).
    """
    wiersze = []
    for pid, d in df.groupby("profile_id"):
        for var in zmienne:
            for postac, szereg in [("poziom", d[var]), ("1. różnica", d[var].diff())]:
                p_adf, p_kpss = pvalues_stacjonarnosci(szereg)
                wiersze.append({"profile_id": pid, "zmienna": var, "postać": postac,
                                "p_ADF": p_adf, "p_KPSS": p_kpss,
                                "wniosek": werdykt(p_adf, p_kpss)})
    szczegoly = pd.DataFrame(wiersze)
    podsumowanie = (pd.crosstab([szczegoly["zmienna"], szczegoly["postać"]],
                                szczegoly["wniosek"], normalize="index")
                    .mul(100).round(1))
    return szczegoly, podsumowanie


def okresy_dominujace(df, zmienna="motor_speed", decymacja=None):
    """Dominujący okres i udział mocy w piku periodogramu dla każdego profilu.

    Pomijane są okresy dłuższe niż połowa profilu (to trend, nie cykl).
    """
    ds = config.STAT_DOWNSAMPLE if decymacja is None else decymacja
    fs = config.FS / ds
    wiersze = []
    for pid, d in df.groupby("profile_id"):
        x = d[zmienna].values[::ds]
        if np.std(x) < 1e-8 or len(x) < 100:
            continue
        f, pxx = periodogram(x, fs=fs, detrend="constant")
        okres_s = 1 / np.where(f > 0, f, np.inf)
        ok = (f > 0) & (okres_s < len(x) / fs / 2)
        if not ok.any():
            continue
        i = np.argmax(pxx[ok])
        wiersze.append({"profile_id": pid,
                        "okres_dominujący_min": 1 / f[ok][i] / 60,
                        "udział_mocy_w_piku_%": 100 * pxx[ok][i] / pxx[ok].sum()})
    return pd.DataFrame(wiersze)
