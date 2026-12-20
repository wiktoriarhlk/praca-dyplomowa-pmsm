"""Wczytywanie danych, podział na profile oraz wczytywanie wyników etapu 1."""

import joblib
import numpy as np
import pandas as pd

from . import config


def wczytaj_dane(sciezka=None):
    """Wczytuje zbiór PMSM i porządkuje go: profile rosnąco, wewnątrz
    profilu kolejność czasowa (sortowanie stabilne). Dodaje kolumnę t_s."""
    df = pd.read_csv(sciezka or config.DATA_PATH)
    df = df.sort_values("profile_id", kind="stable").reset_index(drop=True)
    df["t_s"] = df.groupby("profile_id").cumcount() / config.FS
    return df


def dlugosci_profili(df, maska=None):
    """Liczby próbek kolejnych profili (w kolejności wierszy df)."""
    d = df if maska is None else df.loc[maska]
    return d.groupby("profile_id").size().values


def podziel_profile(df, test_profiles=None, val_profiles=None,
                    n_val=None, seed=None):
    """Dodaje kolumnę 'split' (train/val/test) z podziałem po profile_id.

    Zwraca słownik z listami id profili w każdym zbiorze.
    """
    test_profiles = config.TEST_PROFILES if test_profiles is None else test_profiles
    val_profiles = config.VAL_PROFILES if val_profiles is None else val_profiles
    n_val = config.N_VAL_RANDOM if n_val is None else n_val
    rng = np.random.default_rng(config.RANDOM_STATE if seed is None else seed)

    all_ids = np.sort(df["profile_id"].unique())
    test_ids = [p for p in test_profiles if p in all_ids]
    missing = len(test_profiles) - len(test_ids)
    if missing:
        print(f"UWAGA: {missing} z profili testowych nie ma w danych - losuję zastępcze.")
        pool = [p for p in all_ids if p not in test_ids]
        test_ids += list(rng.choice(pool, missing, replace=False))

    pool = [p for p in all_ids if p not in test_ids]
    if val_profiles:
        val_ids = [p for p in val_profiles if p in pool]
    else:
        val_ids = list(rng.choice(pool, n_val, replace=False))
    train_ids = [p for p in all_ids if p not in test_ids and p not in val_ids]

    df["split"] = "train"
    df.loc[df["profile_id"].isin(val_ids), "split"] = "val"
    df.loc[df["profile_id"].isin(test_ids), "split"] = "test"
    return {"train": train_ids, "val": val_ids, "test": test_ids}


def wczytaj_wyniki_etapu1(df, etap1_dir=None):
    """Dołącza do df podział i etykiety stanów z etapu 1, zwraca zapisane modele.

    Dodaje kolumny: split, kmeans_state, hmm_state_viterbi.
    """
    etap1_dir = etap1_dir or config.ETAP1_DIR
    plik = etap1_dir / "stany_wszystkie_profile.csv.gz"
    if not plik.exists():
        raise FileNotFoundError(
            f"Brak wyników etapu 1 ({plik}).\n"
            "Najpierw uruchom do końca: python skrypty/etap1_analiza_i_segmentacja.py\n"
            "albo skopiuj do tego folderu zawartość starego folderu wyniki_etap1/.")
    labels = pd.read_csv(plik)
    if len(labels) != len(df) or not (labels["profile_id"].values
                                      == df["profile_id"].values).all():
        raise ValueError("Dane nie zgadzają się z wynikami etapu 1 - "
                         "uruchom ponownie etap 1 na tym samym pliku.")
    df["split"] = labels["split"].values
    df["kmeans_state"] = labels["kmeans_state"].values.astype(int)
    df["hmm_state_viterbi"] = labels["hmm_state"].values.astype(int)
    return joblib.load(etap1_dir / "modele_etap1.joblib")
