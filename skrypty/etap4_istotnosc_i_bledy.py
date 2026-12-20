"""ETAP 4: istotność cech i wizualizacja błędów.

Część A - istotność cech (zbiór testowy):
  * istotność permutacyjna grup cech dla regresji z pełnymi cechami wzorców
    (B3: K-Means, B4: HMM; liniowa i sklejana) oraz dla LSTM wzbogaconego,
  * suma |współczynników| standaryzowanej regresji liniowej w grupach.
  Pytanie: czy cechy wygenerowane przez rozpoznawanie wzorców są w czołówce?

Część B - analiza błędów (zbiór testowy, wybrane modele z etapów 2b i 3):
  * MAE w funkcji czasu od ostatniej zmiany stanu HMM,
  * MAE w funkcji czasu od początku profilu (zimny start),
  * rozkład błędów i MAE w stanach.

Wymaga wyników etapów 2a, 2b i 3 (modele LSTM w wyniki/etap3/modele).
Uruchomienie (z głównego folderu repozytorium):
    python skrypty/etap4_istotnosc_i_bledy.py
Wyniki: wyniki/etap4/
"""

import json
import sys
import time
import warnings
from pathlib import Path

try:
    import pmsm  # noqa: F401
except ImportError:  # pakiet niezainstalowany: użyj kodu z src/
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from scipy.linalg import LinAlgWarning

from pmsm import config, istotnosc, lstm, modele
from pmsm.narzedzia import naglowek, zakoncz_wykres, zapisz_tabele

warnings.filterwarnings("ignore", category=LinAlgWarning)
pd.set_option("display.width", 180)
pd.set_option("display.max_columns", 30)
OUT = config.ETAP4_DIR
Y = config.TARGET

MODELE_REGRESJI = ["liniowa|B3", "liniowa|B4", "sklejana|B3", "sklejana|B4"]
MODELE_LSTM = {"lstm|wzbogacony_KM": "wzbogacony_KM", "lstm|wzbogacony_HMM": "wzbogacony_HMM"}
MODELE_BLEDOW = ["liniowa|B0", "sklejana|B0", "sklejana|B4", "sklejana|S_HMM",
                 "lstm|klasyczny", "lstm|wzbogacony_HMM"]
N_POWTORZEN = 5
STANY_HMM = {0: "0 przejściowy", 1: "1 bieg jałowy", 2: "2 wysokie obroty", 3: "3 duży moment"}


def main():
    t0 = time.time()
    naglowek("1. WCZYTANIE DANYCH I WYNIKÓW ETAPÓW 2a, 2b, 3")
    df = pd.read_pickle(config.ETAP2_DIR / "cechy_etap2.pkl")
    with open(config.ETAP2_DIR / "zestawy_cech.json", encoding="utf-8") as f:
        spec = json.load(f)
    zestawy = {k.split("_")[0]: v for k, v in spec["feature_sets"].items()}
    wyniki_2b = pd.read_csv(config.ETAP2B_DIR / "wyniki_test.csv", index_col=0)
    split = df["split"].values
    within = df.groupby("profile_id").cumcount().values
    m_tr = (split == "train") & (within % config.TRAIN_DECIMATION == 0)
    m_test = split == "test"
    test = df.loc[m_test].reset_index(drop=True)
    y_test = test[Y].values
    print(f"Próbki testowe: {len(test):,}")

    # ---------------- A. ISTOTNOŚĆ CECH ------------------------------
    naglowek("2. ISTOTNOŚĆ PERMUTACYJNA: REGRESJA")
    print(f"Wzrost MAE [K] po przestawieniu grupy cech ({N_POWTORZEN} powtórzeń).")
    tabele, wspolczynniki = {}, []
    for nazwa in MODELE_REGRESJI:
        rodzaj, zestaw = nazwa.split("|")
        cechy = zestawy[zestaw]
        alpha = float(wyniki_2b.loc[nazwa, "alpha"])
        w = {"rodzaj": rodzaj, "cechy": cechy, "kol_stanu": None}
        model = modele.ucz(w, df.loc[m_tr, cechy], df.loc[m_tr, Y].values, alpha=alpha)
        grupy = istotnosc.grupy_cech(cechy)
        tab = istotnosc.istotnosc_permutacyjna(lambda X, m=model, c=cechy: m.predict(X[c]),
                                               test[cechy], y_test, grupy, N_POWTORZEN)
        tabele[nazwa] = tab
        print(f"\n--- {nazwa} (alpha={alpha:g}, MAE bez permutacji "
              f"{tab.attrs['MAE_bazowe']:.3f} K) ---")
        print(tab.round(3).to_string(index=False))
        if rodzaj == "liniowa":
            wsp = istotnosc.wspolczynniki_grup(model, cechy, grupy)
            wsp.insert(0, "model", nazwa)
            wspolczynniki.append(wsp)
        print(f"  ({time.time() - t0:.0f} s)")

    naglowek("3. ISTOTNOŚĆ PERMUTACYJNA: LSTM (zespół 3 sieci)")
    katalog = config.ETAP3_DIR / "modele"
    for nazwa, plik in MODELE_LSTM.items():
        sciezki = sorted(katalog.glob(f"{plik}_seed*.pt"))
        if not sciezki:
            print(f"Brak modeli {plik}_seed*.pt w {katalog} - pomijam {nazwa}.")
            continue
        regresory = [lstm.RegresorLSTM.wczytaj(p) for p in sciezki]
        cechy = regresory[0].cechy

        def przewiduj(X, regresory=regresory, cechy=cechy):
            seqs = lstm.sekwencje(X, cechy, np.ones(len(X), bool))
            preds = []
            for r in regresory:
                wiersze, p = r.przewiduj_2hz(seqs)
                out = np.empty(len(X))
                out[wiersze] = p
                preds.append(out)
            return np.mean(preds, axis=0)

        kolumny = ["profile_id", Y] + cechy
        grupy = istotnosc.grupy_cech(cechy)
        tab = istotnosc.istotnosc_permutacyjna(przewiduj, test[kolumny], y_test, grupy,
                                               N_POWTORZEN)
        tabele[nazwa] = tab
        print(f"\n--- {nazwa} ({len(sciezki)} sieci, MAE bez permutacji "
              f"{tab.attrs['MAE_bazowe']:.3f} K) ---")
        print(tab.round(3).to_string(index=False))
        print(f"  ({time.time() - t0:.0f} s)")

    wszystkie = pd.concat([t.assign(model=n) for n, t in tabele.items()], ignore_index=True)
    zapisz_tabele(wszystkie.round(5), OUT, "istotnosc_permutacyjna", index=False)
    if wspolczynniki:
        wsp = pd.concat(wspolczynniki, ignore_index=True)
        zapisz_tabele(wsp.round(4), OUT, "wspolczynniki_liniowe_grupy", index=False)

    naglowek("4. PODSUMOWANIE: POZYCJA CECH WZORCÓW W RANKINGU")
    podsum = []
    for nazwa, tab in tabele.items():
        wz = tab[tab["typ"] == "wzorzec"]
        najl = wz.iloc[0] if len(wz) else None
        podsum.append({
            "model": nazwa, "liczba_grup": len(tab),
            "najlepsza_grupa_wzorców": najl["grupa"] if najl is not None else "-",
            "jej_pozycja": int(najl["pozycja"]) if najl is not None else None,
            "jej_wzrost_MAE_%": round(najl["wzrost_MAE_%"], 1) if najl is not None else None,
            "wzorce_w_top5": int((wz["pozycja"] <= 5).sum()),
            "suma_wzrostu_wzorce_K": round(wz["wzrost_MAE"].clip(lower=0).sum(), 3),
            "suma_wzrostu_fizyczne_K": round(tab.loc[tab["typ"] == "fizyczna", "wzrost_MAE"]
                                             .clip(lower=0).sum(), 3),
        })
    podsum = pd.DataFrame(podsum).set_index("model")
    print(podsum.to_string())
    zapisz_tabele(podsum, OUT, "istotnosc_podsumowanie")
    wykres_istotnosci(tabele)

    # ---------------- B. ANALIZA BŁĘDÓW -----------------------------
    naglowek("5. ANALIZA BŁĘDÓW (zbiór testowy)")
    pred = scal_predykcje(test)
    dostepne = [m for m in MODELE_BLEDOW if m in pred.columns]
    print(f"Modele: {dostepne}")

    od_zmiany = istotnosc.mae_w_przedzialach(pred, dostepne, pred["hmm_czas_w_stanie_s"].values,
                                             istotnosc.PRZEDZIALY_ZMIANY)
    print("\nMAE [K] w funkcji czasu od ostatniej zmiany stanu HMM:")
    print(od_zmiany.round(2).to_string())
    zapisz_tabele(od_zmiany.round(4), OUT, "mae_od_zmiany_stanu")

    od_startu = istotnosc.mae_w_przedzialach(pred, dostepne, pred["t_s"].values,
                                             istotnosc.PRZEDZIALY_STARTU)
    print("\nMAE [K] w funkcji czasu od początku profilu:")
    print(od_startu.round(2).to_string())
    zapisz_tabele(od_startu.round(4), OUT, "mae_od_startu")

    per_stan = istotnosc.mae_per_stan(pred, dostepne, "hmm_state")
    per_stan.index = [STANY_HMM.get(i, i) for i in per_stan.index]
    print("\nMAE [K] w stanach HMM:")
    print(per_stan.round(2).to_string())
    zapisz_tabele(per_stan.round(4), OUT, "mae_per_stan_hmm")

    wykres_przedzialow(od_zmiany, od_startu, dostepne)
    wykres_bledow_w_stanach(pred, dostepne)
    print(f"\nGotowe. Czas: {(time.time() - t0) / 60:.1f} min")


def scal_predykcje(test):
    """Predykcje testowe z etapów 2b i 3 + czas w stanie z cech etapu 2a."""
    p2 = pd.read_csv(config.ETAP2B_DIR / "predykcje_test.csv.gz")
    pred = test[["profile_id", "t_s", Y, "hmm_state", "hmm_czas_w_stanie_s"]].copy()
    if not np.allclose(p2["t_s"].values, pred["t_s"].values):
        raise ValueError("Predykcje etapu 2b nie zgadzają się z danymi testowymi.")
    for c in p2.columns[5:]:
        pred[c] = p2[c].values
    plik3 = config.ETAP3_DIR / "predykcje_test.csv.gz"
    if plik3.exists():
        p3 = pd.read_csv(plik3)
        for c in p3.columns[5:]:
            pred[c] = p3[c].values
    return pred


# ------------------------------------------------------------------
# Wykresy
# ------------------------------------------------------------------
KOLOR_WZORZEC, KOLOR_FIZ = "tab:blue", "0.6"


def wykres_istotnosci(tabele):
    """Słupki wzrostu MAE dla każdej grupy cech; cechy wzorców na niebiesko."""
    n = len(tabele)
    kol = 2
    wiersze = int(np.ceil(n / kol))
    fig, axes = plt.subplots(wiersze, kol, figsize=(14, 4.2 * wiersze), squeeze=False)
    for ax, (nazwa, tab) in zip(axes.flat, tabele.items()):
        t = tab.head(12).iloc[::-1]
        kolory = [KOLOR_WZORZEC if typ == "wzorzec" else KOLOR_FIZ for typ in t["typ"]]
        ax.barh(t["grupa"], t["wzrost_MAE"], xerr=t["odch"], color=kolory,
                error_kw={"lw": 0.8})
        ax.set_title(f"{nazwa} (MAE {tab.attrs['MAE_bazowe']:.2f} K)", fontsize=10)
        ax.set_xscale("symlog", linthresh=0.05)
        ax.tick_params(axis="y", labelsize=8)
        ax.grid(True, axis="x", alpha=0.3)
        ax.set_xlabel("wzrost MAE po permutacji [K] (skala symlog)")
    for ax in axes.flat[n:]:
        ax.axis("off")
    fig.legend(handles=[Patch(color=KOLOR_WZORZEC, label="cechy wzorców (stany)"),
                        Patch(color=KOLOR_FIZ, label="cechy fizyczne i EWMA")],
               loc="lower center", ncol=2, frameon=False)
    zakoncz_wykres(OUT, "istotnosc_cech", rect=(0, 0.03, 1, 1))


def wykres_przedzialow(od_zmiany, od_startu, modele_lista):
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
    for ax, tab, tytul in [(axes[0], od_zmiany, "MAE a czas od ostatniej zmiany stanu (HMM)"),
                           (axes[1], od_startu, "MAE a czas od początku profilu")]:
        x = np.arange(len(tab))
        for m in modele_lista:
            styl = "--" if m.startswith("lstm") else "-"
            ax.plot(x, tab[m].values, styl, marker="o", ms=4, label=m)
        ax.set_xticks(x)
        ax.set_xticklabels(tab.index, rotation=30, fontsize=8)
        ax.set(title=tytul, ylabel="MAE [K]")
        ax.grid(True, alpha=0.3)
        for xi, n in zip(x, tab["liczba_próbek"].values):
            ax.annotate(f"n={n}", (xi, 0), xytext=(0, 3), textcoords="offset points",
                        fontsize=6, ha="center", color="0.4", xycoords=("data", "axes fraction"))
    axes[1].legend(fontsize=8)
    zakoncz_wykres(OUT, "mae_od_zmiany_i_startu")


def wykres_bledow_w_stanach(pred, modele_lista):
    """Rozkład błędów (predykcja - pomiar) w stanach HMM dla wybranych modeli."""
    stany = sorted(pred["hmm_state"].unique())
    fig, ax = plt.subplots(figsize=(15, 5))
    szer = 0.8 / len(modele_lista)
    for i, m in enumerate(modele_lista):
        dane = [(pred.loc[pred["hmm_state"] == s, m] - pred.loc[pred["hmm_state"] == s, Y]).values
                for s in stany]
        poz = np.arange(len(stany)) + (i - (len(modele_lista) - 1) / 2) * szer
        bp = ax.boxplot(dane, positions=poz, widths=szer * 0.85, showfliers=False,
                        patch_artist=True, whis=(5, 95),
                        medianprops={"color": "black", "lw": 1.2})
        for b in bp["boxes"]:
            b.set_facecolor(plt.cm.tab10(i))
            b.set_alpha(0.6)
        ax.plot([], [], color=plt.cm.tab10(i), lw=6, alpha=0.6, label=m)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(np.arange(len(stany)))
    ax.set_xticklabels([STANY_HMM.get(s, s) for s in stany])
    ax.set(ylabel="Błąd predykcji [K] (wąsy: 5.–95. percentyl)",
           title="Rozkład błędów w stanach HMM, zbiór testowy")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8, ncol=3)
    zakoncz_wykres(OUT, "bledy_w_stanach")


if __name__ == "__main__":
    main()
