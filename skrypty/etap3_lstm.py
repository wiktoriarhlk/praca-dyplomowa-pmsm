"""ETAP 3: sieć LSTM - wejścia klasyczne vs wzbogacone o etykiety stanów.

Warianty (z etapu 2a, zestawy_cech.json -> lstm_inputs):
  klasyczny       - zmienne surowe + cechy fizyczne (bez cech EWMA: LSTM ma
                    własną pamięć i sam uczy się historii obciążenia),
  wzbogacony_KM   - jak wyżej + one-hot stanów K-Means,
  wzbogacony_HMM  - jak wyżej + one-hot kauzalnych stanów HMM.

Ocena taka jak w etapie 2b: zbiór testowy (MAE, RMSE, R², maks. błąd, per stan),
walidacja krzyżowa po profilach z tym samym podziałem na podzbiory co w 2b
i test Wilcoxona, także względem najlepszych modeli regresji z etapu 2b.

Wymaga: wyniki/etap2 (cechy, zestawy). Wyniki etapu 2b są opcjonalne
(potrzebne do porównania z regresją).
Uruchomienie (z głównego folderu repozytorium):
    python skrypty/etap3_lstm.py
Wyniki: wyniki/etap3/
"""

import json
import sys
import time
from pathlib import Path

try:
    import pmsm  # noqa: F401
except ImportError:  # pakiet niezainstalowany: użyj kodu z src/
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from pmsm import config, ewaluacja, lstm
from pmsm.narzedzia import naglowek, zakoncz_wykres, zapisz_tabele

pd.set_option("display.width", 180)
pd.set_option("display.max_columns", 30)
OUT = config.ETAP3_DIR
Y = config.TARGET
NAZWY = {"klasyczny": "lstm|klasyczny", "wzbogacony_KM": "lstm|wzbogacony_KM",
         "wzbogacony_HMM": "lstm|wzbogacony_HMM"}


def ucz_zespol(cechy, seq_ucz, seq_wal, seedy, wariant, historie):
    """Uczy po jednej sieci dla każdego ziarna; zwraca listę regresorów."""
    regresory = []
    for s in seedy:
        t0 = time.time()
        r = lstm.RegresorLSTM(cechy, seed=s).fit(seq_ucz, seq_wal)
        historie.append(lstm.historia_df(r, wariant))
        regresory.append(r)
        print(f"    ziarno {s}: najlepsza epoka {r.najlepsza_epoka}/{len(r.historia)}, "
              f"MAE walidacja {r.mae_walidacja:.3f} K ({time.time() - t0:.0f} s)")
    return regresory


def main():
    t_start = time.time()
    # 1. Dane --------------------------------------------------------
    naglowek("1. WCZYTANIE CECH Z ETAPU 2a")
    df = pd.read_pickle(config.ETAP2_DIR / "cechy_etap2.pkl")
    with open(config.ETAP2_DIR / "zestawy_cech.json", encoding="utf-8") as f:
        spec = json.load(f)
    warianty = spec["lstm_inputs"]
    split = df["split"].values
    y_all = df[Y].values
    print(f"Wariantów: {len(warianty)}; ziarna: {config.LSTM_SEEDS}; blok "
          f"{config.LSTM_BLOCK} próbek ({config.FS / config.LSTM_BLOCK:.1f} Hz); "
          f"stan ukryty {config.LSTM_HIDDEN}; fragment TBPTT {config.LSTM_CHUNK} kroków")
    (OUT / "modele").mkdir(parents=True, exist_ok=True)

    # 2. Uczenie i test ----------------------------------------------
    naglowek("2. UCZENIE (zbiór uczący) I OCENA NA ZBIORZE TESTOWYM")
    m_test = split == "test"
    pred_test = df.loc[m_test, ["profile_id", "t_s", Y, "kmeans_state", "hmm_state"]].copy()
    poz = pd.Series(np.arange(m_test.sum()), index=np.flatnonzero(m_test))
    wyniki, wyniki_seed, per_stan, historie = [], [], [], []
    for w, cechy in warianty.items():
        print(f"\n  {NAZWY[w]} ({len(cechy)} wejść)")
        s_ucz = lstm.sekwencje(df, cechy, split == "train")
        s_wal = lstm.sekwencje(df, cechy, split == "val")
        s_test = lstm.sekwencje(df, cechy, m_test)
        regresory = ucz_zespol(cechy, s_ucz, s_wal, config.LSTM_SEEDS, NAZWY[w], historie)
        preds = []
        for r in regresory:
            wiersze, p = r.przewiduj_2hz(s_test)
            pelne = np.empty(m_test.sum())
            pelne[poz[wiersze].values] = p
            preds.append(pelne)
            wyniki_seed.append({"wariant": NAZWY[w], "seed": r.seed,
                                "najlepsza_epoka": r.najlepsza_epoka,
                                "MAE_walidacja": r.mae_walidacja,
                                **ewaluacja.metryki(y_all[m_test], pelne)})
            r.zapisz(OUT / "modele" / f"{w}_seed{r.seed}.pt")
        zespol = np.mean(preds, axis=0)          # uśrednienie predykcji z ziaren
        pred_test[NAZWY[w]] = zespol.astype(np.float32)
        ws = pd.DataFrame(wyniki_seed)
        ws = ws[ws["wariant"] == NAZWY[w]]
        wyniki.append({"wariant": NAZWY[w], "liczba_wejść": len(cechy),
                       "MAE_seed_średnia": ws["MAE"].mean(),
                       "MAE_seed_odch": ws["MAE"].std(ddof=1) if len(ws) > 1 else 0.0,
                       **ewaluacja.metryki(y_all[m_test], zespol)})
        for kol, etyk in [("kmeans_state", "K-Means"), ("hmm_state", "HMM")]:
            t = ewaluacja.metryki_w_grupach(y_all[m_test], zespol, df.loc[m_test, kol].values)
            t = t.reset_index().rename(columns={"grupa": "stan"})
            t.insert(0, "etykiety", etyk)
            t.insert(0, "wariant", NAZWY[w])
            per_stan.append(t)

    wyniki = pd.DataFrame(wyniki).set_index("wariant")
    per_stan = pd.concat(per_stan, ignore_index=True)
    historie = pd.concat(historie, ignore_index=True)
    zapisz_tabele(wyniki.round(4), OUT, "wyniki_test")
    zapisz_tabele(pd.DataFrame(wyniki_seed).round(4), OUT, "wyniki_test_ziarna", index=False)
    zapisz_tabele(per_stan.round(4), OUT, "wyniki_test_per_stan", index=False)
    zapisz_tabele(historie.round(5), OUT, "historia_uczenia", index=False)
    pred_test.to_csv(OUT / "predykcje_test.csv.gz", index=False)

    naglowek("3. WYNIKI NA ZBIORZE TESTOWYM (zespół = średnia predykcji z ziaren)")
    print(wyniki[["liczba_wejść", "MAE_seed_średnia", "MAE_seed_odch", "MAE", "RMSE",
                  "R2", "max_błąd"]].round(3).to_string())
    piv = (per_stan[per_stan["etykiety"] == "HMM"]
           .pivot(index="wariant", columns="stan", values="MAE").round(2))
    piv.columns = [f"MAE stan {c}" for c in piv.columns]
    print("\nMAE [K] w rozbiciu na stany HMM:")
    print(piv.to_string())
    zapisz_tabele(piv, OUT, "mae_per_stan_hmm")

    # porównanie z regresją z etapu 2b (jeśli dostępna)
    w2b = config.ETAP2B_DIR / "wyniki_test.csv"
    porownanie = None
    if w2b.exists():
        r2b = pd.read_csv(w2b, index_col=0)
        wybrane = [v for v in ["liniowa|B0", "sklejana|B0", "sklejana|B4", "sklejana|S_HMM"]
                   if v in r2b.index]
        porownanie = pd.concat([r2b.loc[wybrane, ["MAE", "RMSE", "R2", "max_błąd"]],
                                wyniki[["MAE", "RMSE", "R2", "max_błąd"]]])
        print("\nPorównanie z regresją (etap 2b), zbiór testowy:")
        print(porownanie.round(3).to_string())
        zapisz_tabele(porownanie.round(4), OUT, "porownanie_z_regresja")

    # 4. Walidacja krzyżowa -----------------------------------------
    naglowek(f"4. WALIDACJA KRZYŻOWA PO PROFILACH ({config.CV_FOLDS} podzbiorów, "
             f"ziarna {config.LSTM_CV_SEEDS})")
    print("Podział na podzbiory identyczny jak w etapie 2b; wczesne zatrzymanie\n"
          "na stałych profilach walidacyjnych.")
    m_trall = split == "train"
    idx_all = np.flatnonzero(m_trall)
    prof_all = df["profile_id"].values[idx_all]
    podzbiory = list(GroupKFold(n_splits=config.CV_FOLDS).split(idx_all, groups=prof_all))
    mae_profili = {}
    for w, cechy in warianty.items():
        s_wal = lstm.sekwencje(df, cechy, split == "val")
        bledy = []
        for k, (tr_i, te_i) in enumerate(podzbiory):
            m_tr = np.zeros(len(df), bool)
            m_tr[idx_all[tr_i]] = True
            m_te = np.zeros(len(df), bool)
            m_te[idx_all[te_i]] = True
            s_tr, s_te = lstm.sekwencje(df, cechy, m_tr), lstm.sekwencje(df, cechy, m_te)
            preds = []
            for s in config.LSTM_CV_SEEDS:
                r = lstm.RegresorLSTM(cechy, seed=s).fit(s_tr, s_wal)
                wiersze, p = r.przewiduj_2hz(s_te)
                preds.append(pd.Series(p, index=wiersze))
            p = pd.concat(preds, axis=1).mean(axis=1)
            bledy.append(ewaluacja.mae_per_profil(y_all[p.index], p.values,
                                                  df["profile_id"].values[p.index]))
        mae_profili[NAZWY[w]] = pd.concat(bledy)
        print(f"  {NAZWY[w]:<22} MAE CV (średnia po profilach) = "
              f"{mae_profili[NAZWY[w]].mean():.2f} K   ({time.time() - t_start:.0f} s)")
    mae_profili = pd.DataFrame(mae_profili).sort_index()
    zapisz_tabele(mae_profili.round(4), OUT, "mae_cv_per_profil")

    cv2b = config.ETAP2B_DIR / "mae_cv_per_profil.csv"
    pary = [(NAZWY["klasyczny"], NAZWY["wzbogacony_KM"]),
            (NAZWY["klasyczny"], NAZWY["wzbogacony_HMM"])]
    if cv2b.exists():
        mae_2b = pd.read_csv(cv2b, index_col=0)
        mae_profili = mae_profili.join(mae_2b, how="left")
        pary += [("liniowa|B0", NAZWY["klasyczny"]), ("sklejana|B0", NAZWY["klasyczny"]),
                 ("sklejana|B4", NAZWY["wzbogacony_KM"]),
                 ("sklejana|B4", NAZWY["wzbogacony_HMM"])]
    testy = ewaluacja.porownaj_warianty(mae_profili, pary)
    print("\nTest Wilcoxona (poprawka Holma); ujemna mediana różnicy = drugi model lepszy:")
    print(testy.round(4).to_string(index=False))
    zapisz_tabele(testy.round(5), OUT, "test_wilcoxona", index=False)

    # 5. Wykresy -----------------------------------------------------
    naglowek("5. WYKRESY")
    wykres_uczenia(historie)
    wykres_przebiegow(pred_test, wyniki)
    print(f"Gotowe. Czas: {(time.time() - t_start) / 60:.1f} min")


def wykres_uczenia(historie):
    """MAE na profilach walidacyjnych w kolejnych epokach (każde ziarno osobno)."""
    fig, axes = plt.subplots(1, len(NAZWY), figsize=(15, 4), sharey=True)
    for ax, nazwa in zip(axes, NAZWY.values()):
        h = historie[historie["wariant"] == nazwa]
        for s, hs in h.groupby("seed"):
            ax.plot(hs["epoka"], hs["MAE_walidacja"], lw=1, label=f"ziarno {s}")
            best = hs.loc[hs["MAE_walidacja"].idxmin()]
            ax.scatter(best["epoka"], best["MAE_walidacja"], s=25, zorder=3)
        ax.set(title=nazwa, xlabel="epoka", yscale="log")
        ax.grid(True, which="both", alpha=0.3)
    axes[0].set_ylabel("MAE walidacja [K] (skala log.)")
    axes[0].legend(fontsize=8)
    zakoncz_wykres(OUT, "krzywe_uczenia")


def wykres_przebiegow(pred_test, wyniki):
    """Profile testowe: pomiar, LSTM klasyczny i najlepszy LSTM wzbogacony."""
    baza = NAZWY["klasyczny"]
    wzb = wyniki.drop(index=baza)["MAE"].idxmin()
    profile = pred_test["profile_id"].unique()
    fig, axes = plt.subplots(2, len(profile), figsize=(6 * len(profile), 7), sharex="col",
                             gridspec_kw={"height_ratios": [2, 1]}, squeeze=False)
    for j, pid in enumerate(profile):
        d = pred_test[pred_test["profile_id"] == pid]
        tm = d["t_s"].values / 60
        st = d["hmm_state"].values
        ax = axes[0, j]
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
        ax.plot(tm, d[baza] - d[Y], color="0.5", lw=1)
        ax.plot(tm, d[wzb] - d[Y], color="tab:blue", lw=1)
        ax.axhline(0, color="black", lw=0.8)
        ax.set(xlabel="Czas [min]", ylabel="Błąd [K]")
        ax.grid(True, alpha=0.3)
    fig.suptitle("Tło: stany HMM (0 przejściowy, 1 bieg jałowy, 2 wysokie obroty, 3 duży moment)",
                 fontsize=9)
    zakoncz_wykres(OUT, "przebiegi_test")


if __name__ == "__main__":
    main()
