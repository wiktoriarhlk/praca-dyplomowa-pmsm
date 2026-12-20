"""ETAP 2b: modele bazowe - regresja liniowa (Ridge) i sklejana (B-splajny + Ridge)
uczone na zestawach cech z etapu 2a. Porównanie podejścia klasycznego (A0, B0)
z wzbogaconym o wzorce (A1-A4, B1-B4, modele per stan S_KM i S_HMM).

Ocena:
  * zbiór testowy (profile 60, 62, 74): MAE, RMSE, R², maks. błąd,
    globalnie i w rozbiciu na stany K-Means i HMM,
  * walidacja krzyżowa po profilach uczących (GroupKFold): MAE każdego
    profilu -> test Wilcoxona z poprawką Holma (czy wzorce pomagają istotnie).

Wymaga wyników etapu 2a (wyniki/etap2/cechy_etap2.pkl, zestawy_cech.json).
Uruchomienie (z głównego folderu repozytorium):
    python skrypty/etap2b_modele_bazowe.py
Wyniki: wyniki/etap2b/
"""

import json
import sys
import time
import warnings
from pathlib import Path

from scipy.linalg import LinAlgWarning

# zmienne one-hot sumują się do 1 (współliniowość z wyrazem wolnym);
# regularyzacja Ridge rozwiązuje to poprawnie, ostrzeżenie jest zbędne
warnings.filterwarnings("ignore", category=LinAlgWarning)

try:
    import pmsm  # noqa: F401
except ImportError:  # pakiet niezainstalowany: użyj kodu z src/
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import pandas as pd
from sklearn.model_selection import GroupKFold

from pmsm import config, ewaluacja, modele
from pmsm.narzedzia import naglowek, zakoncz_wykres, zapisz_tabele

pd.set_option("display.width", 180)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_rows", 200)
OUT = config.ETAP2B_DIR
Y = config.TARGET


def krotka_nazwa(zestaw):
    """'B3_pełne+KM_pełne' -> 'B3', 'S_KM' -> 'S_KM'."""
    return zestaw if zestaw.startswith("S_") else zestaw.split("_")[0]


def zdefiniuj_warianty(spec):
    warianty = []
    for rodzaj in modele.RODZAJE:
        for zestaw, cechy in spec["feature_sets"].items():
            warianty.append({"id": f"{rodzaj}|{krotka_nazwa(zestaw)}", "rodzaj": rodzaj,
                             "zestaw": krotka_nazwa(zestaw), "cechy": cechy,
                             "kol_stanu": None})
        for nazwa, kol in spec["per_state_splits"].items():
            warianty.append({"id": f"{rodzaj}|{nazwa}", "rodzaj": rodzaj, "zestaw": nazwa,
                             "cechy": spec["feature_sets"][spec["per_state_base"]],
                             "kol_stanu": kol})
    return warianty


def stany(df, maska, wariant):
    return df.loc[maska, wariant["kol_stanu"]].values if wariant["kol_stanu"] else None


def main():
    t0 = time.time()
    # 1. Dane -------------------------------------------------------
    naglowek("1. WCZYTANIE CECH Z ETAPU 2a")
    df = pd.read_pickle(config.ETAP2_DIR / "cechy_etap2.pkl")
    with open(config.ETAP2_DIR / "zestawy_cech.json", encoding="utf-8") as f:
        spec = json.load(f)
    within = df.groupby("profile_id").cumcount().values
    split = df["split"].values
    m_tr = (split == "train") & (within % config.TRAIN_DECIMATION == 0)
    m_val, m_test = split == "val", split == "test"
    print(f"Próbki: uczące {m_tr.sum():,} (co {config.TRAIN_DECIMATION}. próbka), "
          f"walidacyjne {m_val.sum():,}, testowe {m_test.sum():,}")
    warianty = zdefiniuj_warianty(spec)
    print(f"Warianty do porównania: {len(warianty)}")

    # 2. Uczenie, wybór alpha na walidacji, ocena na teście --------------
    naglowek("2. UCZENIE MODELI I OCENA NA ZBIORZE TESTOWYM")
    y_tr, y_val, y_test = df.loc[m_tr, Y].values, df.loc[m_val, Y].values, df.loc[m_test, Y].values
    wyniki, per_stan, alfy = [], [], {}
    pred_test = df.loc[m_test, ["profile_id", "t_s", Y, "kmeans_state", "hmm_state"]].copy()
    for w in warianty:
        X_tr = df.loc[m_tr, w["cechy"]]
        X_val, X_test = df.loc[m_val, w["cechy"]], df.loc[m_test, w["cechy"]]
        najlepszy, mae_best = None, np.inf
        for alpha in config.RIDGE_ALPHAS:
            model = modele.ucz(w, X_tr, y_tr, stany(df, m_tr, w), alpha)
            mae = np.mean(np.abs(modele.przewiduj(model, X_val, stany(df, m_val, w)) - y_val))
            if mae < mae_best:
                najlepszy, mae_best, alfy[w["id"]] = model, mae, alpha
        yhat = modele.przewiduj(najlepszy, X_test, stany(df, m_test, w))
        pred_test[w["id"]] = yhat.astype(np.float32)
        wyniki.append({"wariant": w["id"], "model": w["rodzaj"], "zestaw": w["zestaw"],
                       "liczba_cech": len(w["cechy"]), "alpha": alfy[w["id"]],
                       "MAE_walidacja": mae_best, **ewaluacja.metryki(y_test, yhat)})
        for kol, etyk in [("kmeans_state", "K-Means"), ("hmm_state", "HMM")]:
            t = ewaluacja.metryki_w_grupach(y_test, yhat, df.loc[m_test, kol].values)
            t = t.reset_index().rename(columns={"grupa": "stan"})
            t.insert(0, "etykiety", etyk)
            t.insert(0, "wariant", w["id"])
            per_stan.append(t)
        print(f"  {w['id']:<18} alpha={alfy[w['id']]:<7g} MAE test = "
              f"{wyniki[-1]['MAE']:.2f} K   ({time.time() - t0:.0f} s)")

    wyniki = pd.DataFrame(wyniki).set_index("wariant")
    per_stan = pd.concat(per_stan, ignore_index=True)
    zapisz_tabele(wyniki.round(4), OUT, "wyniki_test")
    zapisz_tabele(per_stan.round(4), OUT, "wyniki_test_per_stan", index=False)
    pred_test.to_csv(OUT / "predykcje_test.csv.gz", index=False)

    naglowek("3. WYNIKI NA ZBIORZE TESTOWYM")
    for rodzaj in modele.RODZAJE:
        t = wyniki[wyniki["model"] == rodzaj]
        print(f"\n--- regresja {rodzaj} ---")
        print(t[["zestaw", "liczba_cech", "alpha", "MAE_walidacja", "MAE", "RMSE",
                 "R2", "max_błąd"]].round(3).to_string())

    for etyk in ["K-Means", "HMM"]:
        piv = (per_stan[per_stan["etykiety"] == etyk]
               .pivot(index="wariant", columns="stan", values="MAE")
               .reindex(wyniki.index).round(2))
        piv.columns = [f"MAE stan {c}" for c in piv.columns]
        print(f"\nMAE [K] na teście w rozbiciu na stany ({etyk}):")
        print(piv.to_string())
        zapisz_tabele(piv, OUT, f"mae_per_stan_{'kmeans' if etyk == 'K-Means' else 'hmm'}")

    # 4. Walidacja krzyżowa po profilach + test Wilcoxona ---------------
    naglowek(f"4. WALIDACJA KRZYŻOWA PO PROFILACH ({config.CV_FOLDS} podzbiorów)")
    print("Segmentacja nie korzysta z temperatury, więc jej uczenie na wszystkich\n"
          "profilach uczących nie przenosi informacji o zmiennej celu do podzbiorów CV.")
    m_trall = split == "train"
    prof_all = df.loc[m_trall, "profile_id"].values
    gkf = GroupKFold(n_splits=config.CV_FOLDS)
    idx_all = np.flatnonzero(m_trall)
    mae_profili = {}
    for w in warianty:
        bledy = []
        for tr_i, te_i in gkf.split(idx_all, groups=prof_all):
            i_tr = idx_all[tr_i]
            i_tr = i_tr[within[i_tr] % config.TRAIN_DECIMATION == 0]
            i_te = idx_all[te_i]
            st_tr = df[w["kol_stanu"]].values[i_tr] if w["kol_stanu"] else None
            st_te = df[w["kol_stanu"]].values[i_te] if w["kol_stanu"] else None
            model = modele.ucz(w, df.iloc[i_tr][w["cechy"]], df[Y].values[i_tr],
                               st_tr, alfy[w["id"]])
            yhat = modele.przewiduj(model, df.iloc[i_te][w["cechy"]], st_te)
            bledy.append(ewaluacja.mae_per_profil(df[Y].values[i_te], yhat,
                                                  df["profile_id"].values[i_te]))
        mae_profili[w["id"]] = pd.concat(bledy)
        print(f"  {w['id']:<18} MAE CV (średnia po profilach) = "
              f"{mae_profili[w['id']].mean():.2f} K   ({time.time() - t0:.0f} s)")
    mae_profili = pd.DataFrame(mae_profili).sort_index()
    zapisz_tabele(mae_profili.round(4), OUT, "mae_cv_per_profil")

    pary = []
    for r in modele.RODZAJE:
        pary.append((f"{r}|A0", f"{r}|B0"))
        pary += [(f"{r}|A0", f"{r}|A{i}") for i in range(1, 5)]
        pary += [(f"{r}|B0", f"{r}|B{i}") for i in range(1, 5)]
        pary += [(f"{r}|B0", f"{r}|S_KM"), (f"{r}|B0", f"{r}|S_HMM")]
    testy = ewaluacja.porownaj_warianty(mae_profili, pary)
    print("\nTest Wilcoxona (pary po profilach, poprawka Holma); ujemna mediana różnicy "
          "= wariant wzbogacony lepszy:")
    print(testy.round(4).to_string(index=False))
    zapisz_tabele(testy.round(5), OUT, "test_wilcoxona", index=False)

    # 5. Wykresy -----------------------------------------------------
    naglowek("5. WYKRESY")
    wykres_mae(wyniki, mae_profili)
    wykres_przebiegow(df, m_test, pred_test, wyniki)
    print(f"Gotowe. Czas: {(time.time() - t0) / 60:.1f} min")


RODZINY = {"A (bez cech pamięci)": ["A0", "A1", "A2", "A3", "A4"],
           "B (z cechami EWMA)": ["B0", "B1", "B2", "B3", "B4", "S_KM", "S_HMM"]}


def wykres_mae(wyniki, mae_profili):
    """MAE na teście (słupki) i w CV (kreski) dla każdego wariantu.

    Wiersze: rodzina A i rodzina B (każda z własną skalą, bo błędy różnią się
    o rząd wielkości); kolumny: regresja liniowa i sklejana. Wariant
    klasyczny szary, z przerywaną linią odniesienia; wzbogacone niebieskie.
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 8),
                             gridspec_kw={"height_ratios": [5, 7]})
    for i, (rodzina, zestawy) in enumerate(RODZINY.items()):
        for j, rodzaj in enumerate(modele.RODZAJE):
            ax = axes[i, j]
            ids = [f"{rodzaj}|{z}" for z in zestawy]
            mae = wyniki.loc[ids, "MAE"].values
            cv = mae_profili[ids].mean().values
            y = np.arange(len(ids))
            kolory = ["0.6" if k == 0 else "tab:blue" for k in range(len(ids))]
            ax.barh(y, mae, color=kolory, height=0.6)
            ax.scatter(cv, y, color="black", marker="|", s=250, zorder=3)
            ax.axvline(mae[0], color="0.4", ls="--", lw=1)
            xmax = max(mae.max(), cv.max()) * 1.18
            for yi, v in zip(y, mae):
                ax.text(v + xmax * 0.01, yi - 0.32, f"{v:.2f}", fontsize=8, va="bottom")
            ax.set_yticks(y)
            ax.set_yticklabels(zestawy)
            ax.invert_yaxis()
            ax.set_xlim(0, xmax)
            ax.set_title(f"Regresja {rodzaj}, rodzina {rodzina}", fontsize=10)
            ax.grid(True, axis="x", alpha=0.4)
            if i == 1:
                ax.set_xlabel("MAE [K]")
    fig.legend(handles=[Patch(color="0.6", label="klasyczny (test)"),
                        Patch(color="tab:blue", label="wzbogacony o wzorce (test)"),
                        Line2D([], [], color="black", marker="|", ls="", markersize=12,
                               label="walidacja krzyżowa (średnia po profilach)"),
                        Line2D([], [], color="0.4", ls="--", label="poziom wariantu klasycznego")],
               loc="lower center", ncol=4, fontsize=9, frameon=False)
    zakoncz_wykres(OUT, "mae_warianty", rect=(0, 0.05, 1, 1))


def wykres_przebiegow(df, m_test, pred_test, wyniki):
    """Profile testowe: temperatura, model B0 i najlepszy wariant wzbogacony
    (tła = stany HMM), oraz błąd obu modeli."""
    rodzaj = wyniki.groupby("model")["MAE"].min().idxmin()
    t = wyniki[wyniki["model"] == rodzaj]
    baza = f"{rodzaj}|B0"
    wzb = t[~t["zestaw"].isin(["A0", "B0"])]["MAE"].idxmin()
    profile = pred_test["profile_id"].unique()
    fig, axes = plt.subplots(2, len(profile), figsize=(6 * len(profile), 7), sharex="col",
                             gridspec_kw={"height_ratios": [2, 1]}, squeeze=False)
    for j, pid in enumerate(profile):
        d = pred_test[pred_test["profile_id"] == pid]
        tm = d["t_s"].values / 60
        ax = axes[0, j]
        st = d["hmm_state"].values
        granice = np.r_[0, np.flatnonzero(np.diff(st)) + 1, len(st)]
        for a, b in zip(granice[:-1], granice[1:]):
            ax.axvspan(tm[a], tm[min(b, len(tm) - 1)], color=plt.cm.tab10(st[a]),
                       alpha=0.12, lw=0)
        ax.plot(tm, d[Y], color="black", lw=1.5, label="pomiar")
        ax.plot(tm, d[baza], color="0.5", lw=1, label=f"{baza} (MAE {wyniki.loc[baza, 'MAE']:.2f} K)")
        ax.plot(tm, d[wzb], color="tab:blue", lw=1, label=f"{wzb} (MAE {wyniki.loc[wzb, 'MAE']:.2f} K)")
        ax.set(title=f"Profil testowy {pid}", ylabel="T uzwojenia [°C]")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        ax = axes[1, j]
        ax.plot(tm, d[baza] - d[Y], color="0.5", lw=1, label=baza)
        ax.plot(tm, d[wzb] - d[Y], color="tab:blue", lw=1, label=wzb)
        ax.axhline(0, color="black", lw=0.8)
        ax.set(xlabel="Czas [min]", ylabel="Błąd [K]")
        ax.grid(True, alpha=0.3)
    fig.suptitle("Tło: stany HMM (0 przejściowy, 1 bieg jałowy, 2 wysokie obroty, 3 duży moment)",
                 fontsize=9)
    zakoncz_wykres(OUT, "przebiegi_test")


if __name__ == "__main__":
    main()
