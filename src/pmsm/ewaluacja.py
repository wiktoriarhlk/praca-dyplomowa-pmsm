"""Metryki regresji (globalnie, per stan, per profil) i testy istotności różnic."""

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def metryki(y, yhat):
    """MAE, RMSE, R² i maksymalny błąd bezwzględny [K]."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    e = yhat - y
    ss_tot = np.sum((y - y.mean()) ** 2)
    return {"MAE": np.mean(np.abs(e)),
            "RMSE": np.sqrt(np.mean(e ** 2)),
            "R2": 1 - np.sum(e ** 2) / ss_tot if ss_tot > 0 else np.nan,
            "max_błąd": np.max(np.abs(e)),
            "n": len(y)}


def metryki_w_grupach(y, yhat, grupy):
    """Metryki osobno dla każdej wartości grupy (np. stanu albo profilu)."""
    grupy = np.asarray(grupy)
    wiersze = []
    for g in np.unique(grupy):
        m = grupy == g
        wiersze.append({"grupa": g, **metryki(np.asarray(y)[m], np.asarray(yhat)[m])})
    return pd.DataFrame(wiersze).set_index("grupa")


def mae_per_profil(y, yhat, profile):
    e = np.abs(np.asarray(yhat, float) - np.asarray(y, float))
    return pd.Series(e).groupby(np.asarray(profile)).mean()


def korekta_holma(pvals):
    """Poprawka Holma-Bonferroniego dla wielu porównań."""
    p = np.asarray(pvals, float)
    kolejnosc = np.argsort(p)
    m = len(p)
    skorygowane = np.empty(m)
    biezace = 0.0
    for rank, i in enumerate(kolejnosc):
        biezace = max(biezace, min(1.0, (m - rank) * p[i]))
        skorygowane[i] = biezace
    return skorygowane


def porownaj_warianty(mae_profili, pary):
    """Test Wilcoxona (pary po profilach) dla par (bazowy, wzbogacony).

    mae_profili: DataFrame [profil x wariant] z MAE każdego profilu.
    Zwraca medianę różnicy MAE (ujemna = wzbogacony lepszy), liczbę profili
    z poprawą, p-value i p-value po poprawce Holma.
    """
    wiersze = []
    for bazowy, wzbogacony in pary:
        a, b = mae_profili[bazowy], mae_profili[wzbogacony]
        roznica = b - a
        try:
            p = wilcoxon(b, a).pvalue
        except ValueError:
            p = np.nan
        wiersze.append({"bazowy": bazowy, "wzbogacony": wzbogacony,
                        "MAE_bazowy_średnio": a.mean(),
                        "MAE_wzbogacony_średnio": b.mean(),
                        "mediana_różnicy_MAE": roznica.median(),
                        "profile_z_poprawą": f"{int((roznica < 0).sum())}/{len(roznica)}",
                        "p_wilcoxon": p})
    tab = pd.DataFrame(wiersze)
    tab["p_Holm"] = korekta_holma(tab["p_wilcoxon"].fillna(1.0))
    tab["istotna_poprawa"] = (tab["p_Holm"] < 0.05) & (tab["mediana_różnicy_MAE"] < 0)
    return tab
