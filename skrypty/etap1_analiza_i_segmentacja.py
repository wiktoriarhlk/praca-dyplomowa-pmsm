"""ETAP 1: charakterystyka szeregów, filtracja, segmentacja stanów pracy
(K-Means vs HMM) i analiza związku stanów z temperaturą.

Uruchomienie (z głównego folderu repozytorium):
    python skrypty/etap1_analiza_i_segmentacja.py
Wyniki: wyniki/etap1/
"""

import sys
from pathlib import Path

try:
    import pmsm  # noqa: F401
except ImportError:  # pakiet niezainstalowany: użyj kodu z src/
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib
import pandas as pd

from pmsm import analiza, analiza_szeregow, cechy, config, dane, segmentacja, wykresy
from pmsm.narzedzia import naglowek, zapisz_tabele

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 30)
OUT = config.ETAP1_DIR


def main():
    # 1. Dane --------------------------------------------------------
    naglowek("1. WCZYTANIE DANYCH")
    df = dane.wczytaj_dane()
    print(f"Wymiary: {df.shape}, liczba profili: {df['profile_id'].nunique()}")
    print(f"Braki danych łącznie: {int(df.isnull().sum().sum())}")
    dl_h = df.groupby("profile_id").size() / config.FS / 3600
    print(f"Długość profili [h]: min {dl_h.min():.2f}, mediana {dl_h.median():.2f}, "
          f"max {dl_h.max():.2f}, łącznie {dl_h.sum():.1f} h")

    # 2. Podział -----------------------------------------------------
    naglowek("2. PODZIAŁ PO PROFILACH")
    ids = dane.podziel_profile(df)
    print(f"Test: {sorted(int(p) for p in ids['test'])}")
    print(f"Walidacja: {sorted(int(p) for p in ids['val'])}")
    print(f"Trening: {len(ids['train'])} profili")
    print(df["split"].value_counts().rename("liczba próbek"))
    trening = (df["split"] == "train").values

    # 3. Cechy -------------------------------------------------------
    naglowek("3. CECHY FIZYCZNE I WYGŁADZANIE")
    cechy.przygotuj_cechy_podstawowe(df)
    print(f"Odchylenie std dT/dt [K/min]: różnica sąsiednich próbek "
          f"{df['dTdt_raw'].std():.3f}, okno 60 s {df['dTdt'].std():.3f}")

    # 4. Stacjonarność ----------------------------------------------
    naglowek("4. STACJONARNOŚĆ (ADF + KPSS, per profil)")
    stat_df, stat_sum = analiza_szeregow.stacjonarnosc_per_profil(df)
    zapisz_tabele(stat_df, OUT, "stacjonarnosc_per_profil")
    print("Udział profili [%] z danym wnioskiem:")
    print(stat_sum)
    zapisz_tabele(stat_sum, OUT, "stacjonarnosc_podsumowanie")

    # 5. ACF i cykliczność ------------------------------------------
    naglowek("5. AUTOKORELACJA I CYKLICZNOŚĆ")
    ex_id = config.EXAMPLE_PROFILE if config.EXAMPLE_PROFILE in set(df["profile_id"]) \
        else int(ids["train"][0])
    ex = df[df["profile_id"] == ex_id].reset_index(drop=True)
    wykresy.acf_i_periodogram(ex, OUT)
    okresy = analiza_szeregow.okresy_dominujace(df)
    zapisz_tabele(okresy, OUT, "okresy_dominujace")
    print("Dominujący okres prędkości w profilach [min]:")
    print(okresy["okres_dominujący_min"].describe().round(1))
    print(f"Mediana udziału mocy w pojedynczym piku: "
          f"{okresy['udział_mocy_w_piku_%'].median():.1f}%")

    # 6. Filtracja ---------------------------------------------------
    naglowek("6. FILTRACJA SZUMU")
    szum = wykresy.filtracja(ex, OUT)
    print(pd.Series(szum, name="std pierwszej różnicy i_q [A]").round(3))
    print(f"Średnie opóźnienie EWMA: {(config.EWMA_SPAN - 1) / 2:.0f} próbek "
          f"= {(config.EWMA_SPAN - 1) / 2 / config.FS:.1f} s")

    # 7. Standaryzacja i dobór k ------------------------------------
    naglowek("7. STANDARYZACJA I DOBÓR LICZBY STANÓW")
    feats = config.seg_features()
    print(f"Cechy segmentacji: {feats}")
    scaler, X_all, X_train, len_all, len_train = segmentacja.przygotuj_macierz(
        df, feats, trening)
    print("Średnie po skalowaniu (trening):", X_train.mean(axis=0).round(3))
    print("Średnie po skalowaniu (test):   ",
          X_all[(df["split"] == "test").values].mean(axis=0).round(3))
    k_df = segmentacja.dobierz_liczbe_stanow(df, X_all, X_train, trening)
    print(k_df.round(3))
    zapisz_tabele(k_df, OUT, "dobor_liczby_stanow")
    wykresy.dobor_k(k_df, OUT)

    # 8. Segmentacja -------------------------------------------------
    naglowek(f"8. SEGMENTACJA, k = {config.N_STATES}")
    K = config.N_STATES
    kmeans = segmentacja.ucz_kmeans(X_train)
    hmm = segmentacja.ucz_hmm(X_train, len_train)
    moment = df["torque"].values
    df["kmeans_state"] = segmentacja.uporzadkuj_stany(
        kmeans.predict(X_all), moment, trening, K)
    hmm_upor = segmentacja.uporzadkuj_stany(hmm.predict(X_all, len_all), moment, trening, K)
    hmm_to_km = segmentacja.dopasuj_numeracje(df["kmeans_state"].values, hmm_upor, trening, K)
    df["hmm_state"] = pd.Series(hmm_upor).map(hmm_to_km).values
    print("Numeracja stanów: rosnąco wg średniego momentu (0 = najmniejszy).")
    print("Numeracja HMM dopasowana do K-Means:", hmm_to_km)
    print("Macierz przejść HMM (przed przenumerowaniem):")
    print(pd.DataFrame(hmm.transmat_).round(5))

    # 9. Porównanie --------------------------------------------------
    naglowek("9. PORÓWNANIE SEGMENTACJI")
    por = segmentacja.porownaj_segmentacje(df)
    print(por.round(2))
    zapisz_tabele(por, OUT, "porownanie_kmeans_hmm")
    cm = pd.crosstab(df.loc[trening, "kmeans_state"], df.loc[trening, "hmm_state"],
                     normalize="index").mul(100).round(1)
    cm.index.name, cm.columns.name = "K-Means", "HMM"
    print("Macierz zgodności [% wiersza], trening:")
    print(cm)
    zapisz_tabele(cm, OUT, "macierz_zgodnosci")

    # 10. Interpretacja ---------------------------------------------
    naglowek("10. INTERPRETACJA STANÓW (trening)")
    for kol, nazwa in [("kmeans_state", "kmeans"), ("hmm_state", "hmm")]:
        tab = analiza.opis_stanow(df, kol, trening)
        print(f"\n--- {nazwa} ---")
        print(tab)
        zapisz_tabele(tab, OUT, f"stany_srednie_{nazwa}")
    prog = analiza.prog_skoku(df, trening)
    wykresy.segmentacja_profilu(df[df["profile_id"] == ex_id], prog, OUT)

    # 11. Skoki temperatury -----------------------------------------
    naglowek("11. SKOKI TEMPERATURY A STANY")
    print(f"Próg skoku ({config.JUMP_QUANTILE:.0%} percentyl dT/dt): {prog:.3f} K/min")
    for kol, nazwa in [("kmeans_state", "kmeans"), ("hmm_state", "hmm")]:
        tab = analiza.skoki_wg_stanow(df, kol, trening, prog)
        print(f"\n--- {nazwa} --- (lift > 1: stan częstszy podczas skoków)")
        print(tab)
        zapisz_tabele(tab, OUT, f"skoki_wg_stanow_{nazwa}")

    # 12. Korelacje --------------------------------------------------
    naglowek("12. KORELACJE (per profil)")
    kor, kor_calosc = analiza.korelacje_per_profil(df, trening)
    for cel in ["stator_winding", "dTdt"]:
        print(f"\n--- cel: {cel} ---")
        print(kor.loc[cel].unstack("metoda").sort_values(("mediana", "pearson"),
                                                         ascending=False))
        print("Pearson na całym zbiorze naraz:")
        print(kor_calosc[cel].sort_values(ascending=False).to_string())
    zapisz_tabele(kor, OUT, "korelacje_per_profil")

    # 13. Pamięć cieplna --------------------------------------------
    naglowek("13. PAMIĘĆ CIEPLNA I OPÓŹNIENIA")
    pam = analiza.pamiec_cieplna(df, trening)
    print(pam.round(3))
    zapisz_tabele(pam, OUT, "pamiec_cieplna_ewma")
    lag = analiza.korelacja_z_opoznieniem(df, trening)
    print(f"Najwyższa korelacja i_s²(t - opóźnienie) z dT/dt(t): opóźnienie "
          f"{lag['mediana_r'].idxmax():.2f} min, r = {lag['mediana_r'].max():.3f}")
    zapisz_tabele(lag, OUT, "korelacja_z_opoznieniem")
    wykresy.pamiec_i_opoznienie(pam, lag, OUT)

    # 14. Zapis ------------------------------------------------------
    naglowek("14. ZAPIS")
    df[["profile_id", "t_s", "split", "kmeans_state", "hmm_state"]].to_csv(
        OUT / "stany_wszystkie_profile.csv.gz", index=False)
    joblib.dump({"scaler": scaler, "kmeans": kmeans, "hmm": hmm, "seg_features": feats,
                 "hmm_to_km": hmm_to_km, "train_ids": ids["train"],
                 "val_ids": ids["val"], "test_ids": ids["test"]},
                OUT / "modele_etap1.joblib")
    print(f"Zapisano etykiety stanów i modele w {OUT}")


if __name__ == "__main__":
    main()
