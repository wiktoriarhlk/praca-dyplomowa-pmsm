"""ETAP 2a: reprezentacja symboliczna stanów i przygotowanie porównania
podejścia klasycznego z podejściem "wzbogaconym" (bez uczenia modeli).

Wymaga wyników etapu 1 (wyniki/etap1/).
Uruchomienie (z głównego folderu repozytorium):
    python skrypty/etap2_kodowanie_i_cechy.py
Wyniki: wyniki/etap2/ (tabele, wykres, cechy_etap2.pkl, zestawy_cech.json)
"""

import json
import sys
from pathlib import Path

try:
    import pmsm  # noqa: F401
except ImportError:  # pakiet niezainstalowany: użyj kodu z src/
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from pmsm import cechy, config, dane, kodowanie, segmentacja, wykresy
from pmsm.narzedzia import naglowek, zapisz_tabele

pd.set_option("display.width", 170)
pd.set_option("display.max_columns", 30)
OUT = config.ETAP2_DIR


def main():
    # 1. Dane i wyniki etapu 1 --------------------------------------
    naglowek("1. WCZYTANIE DANYCH I WYNIKÓW ETAPU 1")
    df = dane.wczytaj_dane()
    modele = dane.wczytaj_wyniki_etapu1(df)
    hmm, scaler, feats = modele["hmm"], modele["scaler"], modele["seg_features"]
    K = hmm.n_components
    trening = (df["split"] == "train").values
    print(f"Wczytano {len(df):,} próbek, {df['profile_id'].nunique()} profili, "
          f"{K} stany. Cechy segmentacji: {feats}")

    # 2. Cechy podstawowe -------------------------------------------
    naglowek("2. CECHY FIZYCZNE, WYGŁADZONE I dT/dt")
    cechy.przygotuj_cechy_podstawowe(df)
    print("Gotowe.")

    # 3. Kauzalne filtrowanie HMM -----------------------------------
    naglowek("3. KAUZALNE FILTROWANIE HMM (forward)")
    print("Viterbi z etapu 1 korzysta z całej sekwencji (także przyszłości).\n"
          "Do wejść modeli liczymy P(stan_t | obserwacje do chwili t).")
    alpha = segmentacja.filtr_forward(hmm, scaler.transform(df[feats]),
                                      dane.dlugosci_profili(df))
    # numeracja surowa -> numeracja z etapu 1 (dopasowana do etykiet Viterbiego)
    surowe = alpha.argmax(axis=1)
    mapa = segmentacja.dopasuj_numeracje(df["hmm_state_viterbi"].values, surowe,
                                         trening, K)
    kolejnosc = [r for r, _ in sorted(mapa.items(), key=lambda kv: kv[1])]
    prawd = alpha[:, kolejnosc]
    df["hmm_state"] = prawd.argmax(axis=1)
    for s in range(K):
        df[f"hmm_p{s}"] = prawd[:, s]
    zgod = pd.DataFrame(
        [{"zbiór": sp, "zgodność_kauzalny_vs_Viterbi_%":
            100 * np.mean(df.loc[df["split"] == sp, "hmm_state"]
                          == df.loc[df["split"] == sp, "hmm_state_viterbi"])}
         for sp in ["train", "val", "test"]]).set_index("zbiór").round(2)
    print(zgod)
    zapisz_tabele(zgod, OUT, "zgodnosc_hmm_kauzalny_viterbi")

    # 4. Kodowanie stanów -------------------------------------------
    naglowek("4. KODOWANIE STANÓW")
    kodowanie.zakoduj_stany(df, "kmeans_state", "km", K)
    kodowanie.zakoduj_stany(df, "hmm_state", "hmm", K)
    slownik = kodowanie.slownik_stanow(df, trening, K)
    print(slownik.to_string(index=False))
    zapisz_tabele(slownik, OUT, "slownik_stanow", index=False)

    # 5. Segmenty i przejścia ---------------------------------------
    naglowek("5. SEGMENTY I PRZEJŚCIA (reprezentacja symboliczna sekwencji)")
    for pref, kol, nazwa in [("km", "kmeans_state", "K-Means"),
                             ("hmm", "hmm_state_viterbi", "HMM (Viterbi)")]:
        seg = kodowanie.zbuduj_segmenty(df, kol)
        zapisz_tabele(seg, OUT, f"segmenty_{pref}", index=False)
        tr = seg[seg["split"] == "train"]
        print(f"\n--- {nazwa} ---")
        print(f"Profil {config.EXAMPLE_PROFILE} jako sekwencja symboli: "
              f"{kodowanie.slowo_symboliczne(seg, config.EXAMPLE_PROFILE)}")
        pods = kodowanie.podsumuj_segmenty(tr)
        print("Segmenty (trening, po odszumieniu):")
        print(pods)
        zapisz_tabele(pods, OUT, f"segmenty_podsumowanie_{pref}")
        mp = kodowanie.macierz_przejsc(tr)
        print("Empiryczna macierz przejść między segmentami:")
        print(mp)
        zapisz_tabele(mp, OUT, f"macierz_przejsc_{pref}")
        dT = kodowanie.zmiana_T_po_przejsciach(tr)
        print(f"Zmiana temperatury [K] w ciągu {config.DELTA_T_AFTER_MIN} min po przejściu:")
        print(dT)
        zapisz_tabele(dT, OUT, f"przejscia_dT_{pref}")

    # 6. eta^2 -------------------------------------------------------
    naglowek("6. SIŁA ZWIĄZKU ETYKIET Z TEMPERATURĄ (eta^2)")
    eta = kodowanie.eta2_etykiet(df, trening, [
        ("kmeans_state", "K-Means"), ("hmm_state", "HMM kauzalny"),
        ("hmm_state_viterbi", "HMM Viterbi")])
    print(eta)
    zapisz_tabele(eta, OUT, "eta2_etykiety")

    # 7. Cechy EWMA --------------------------------------------------
    naglowek("7. CECHY EWMA (pamięć cieplna)")
    cechy_ewma = cechy.dodaj_cechy_ewma(df)
    print(f"Utworzono {len(cechy_ewma)} cech EWMA: okna {config.EWMA_WINDOWS_MIN} min "
          f"dla {config.EWMA_VARS}")

    # 8. Zestawy cech ------------------------------------------------
    naglowek("8. ZESTAWY CECH DO PORÓWNANIA")
    zestawy, lstm = kodowanie.zestawy_cech(cechy_ewma, K)
    print(pd.DataFrame([{"zestaw": n, "liczba_cech": len(c),
                         "podejście": "klasyczne" if n in kodowanie.ZESTAWY_KLASYCZNE
                         else "wzbogacone"} for n, c in zestawy.items()])
          .set_index("zestaw"))
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "zestawy_cech.json", "w", encoding="utf-8") as f:
        json.dump({"target": config.TARGET, "feature_sets": zestawy,
                   "per_state_splits": kodowanie.PODZIALY_PER_STAN,
                   "per_state_base": "B0_surowe_fizyczne_EWMA",
                   "state_names": config.STATE_NAMES, "lstm_inputs": lstm},
                  f, ensure_ascii=False, indent=2)
    print(f"   -> zapisano {OUT / 'zestawy_cech.json'}")

    # 9. Kontrola ----------------------------------------------------
    naglowek("9. KONTROLA JAKOŚCI CECH")
    wszystkie = sorted(set(sum(zestawy.values(), [])))
    print(f"Cech łącznie: {len(wszystkie)}; kolumn z brakami: "
          f"{int((df[wszystkie].isna().sum() > 0).sum())}")

    ex = df[df["profile_id"] == config.EXAMPLE_PROFILE]
    if not ex.empty:
        wykresy.kodowanie_stanow(ex, OUT, K)

    # 10. Zapis ------------------------------------------------------
    naglowek("10. ZAPIS")
    kolumny = (["profile_id", "t_s", "split", config.TARGET, "dTdt", "kmeans_state",
                "hmm_state", "hmm_state_viterbi"] + wszystkie)
    out = df[kolumny].copy()
    f64 = out.select_dtypes("float64").columns
    out[f64] = out[f64].astype(np.float32)
    out.to_pickle(OUT / "cechy_etap2.pkl")
    print(f"Zapisano {OUT / 'cechy_etap2.pkl'}: {out.shape[0]:,} wierszy, "
          f"{out.shape[1]} kolumn")


if __name__ == "__main__":
    main()
