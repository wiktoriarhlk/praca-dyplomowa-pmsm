"""Segmentacja stanów pracy: K-Means i HMM, dobór liczby stanów,
porównanie podziałów oraz kauzalne filtrowanie HMM (algorytm forward)."""

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import (adjusted_rand_score, confusion_matrix,
                             davies_bouldin_score, normalized_mutual_info_score,
                             silhouette_score)
from sklearn.preprocessing import StandardScaler

from . import config
from .dane import dlugosci_profili


# ------------------------------------------------------------------
# Przygotowanie danych
# ------------------------------------------------------------------
def przygotuj_macierz(df, cechy, maska_treningu):
    """Standaryzacja dopasowana WYŁĄCZNIE na treningu, zastosowana do całości.

    Zwraca (scaler, X_all, X_train, lengths_all, lengths_train).
    """
    scaler = StandardScaler().fit(df.loc[maska_treningu, cechy])
    X_all = scaler.transform(df[cechy])
    return (scaler, X_all, X_all[maska_treningu],
            dlugosci_profili(df), dlugosci_profili(df, maska_treningu))


def decymuj_po_profilach(df, X_all, maska, krok):
    """Co krok-ta próbka w obrębie każdego profilu (z długościami profili)."""
    within = df.groupby("profile_id").cumcount().values
    keep = maska & (within % krok == 0)
    return X_all[keep], df.loc[keep].groupby("profile_id").size().values


def hmm_liczba_parametrow(k, d):
    """Liczba parametrów GaussianHMM z kowariancją diagonalną."""
    return (k - 1) + k * (k - 1) + k * d + k * d


# ------------------------------------------------------------------
# Dobór liczby stanów
# ------------------------------------------------------------------
def dobierz_liczbe_stanow(df, X_all, X_train, maska_treningu, k_range=None):
    """Kryteria jakości dla k z k_range: inercja, silhouette, Davies-Bouldin
    (K-Means) oraz BIC i log-wiarygodność walidacyjna (HMM)."""
    k_range = config.K_RANGE if k_range is None else k_range
    rng = np.random.default_rng(config.RANDOM_STATE)
    krok = config.HMM_SELECTION_DOWNSAMPLE
    Xd_tr, ld_tr = decymuj_po_profilach(df, X_all, maska_treningu, krok)
    Xd_val, ld_val = decymuj_po_profilach(df, X_all, (df["split"] == "val").values, krok)

    sub = rng.choice(len(X_train), min(200_000, len(X_train)), replace=False)
    X_sub = X_train[sub]
    X_sil = X_sub[:20_000]

    wiersze = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=5, random_state=config.RANDOM_STATE).fit(X_sub)
        hmm_k = GaussianHMM(n_components=k, covariance_type="diag", n_iter=100,
                            tol=1e-3, random_state=config.RANDOM_STATE).fit(Xd_tr, ld_tr)
        ll_tr = hmm_k.score(Xd_tr, ld_tr)
        bic = -2 * ll_tr + hmm_liczba_parametrow(k, X_all.shape[1]) * np.log(len(Xd_tr))
        wiersze.append({
            "k": k,
            "KMeans_inercja": km.inertia_,
            "KMeans_silhouette": silhouette_score(X_sil, km.predict(X_sil)),
            "KMeans_DaviesBouldin": davies_bouldin_score(X_sub, km.labels_),
            "HMM_BIC": bic,
            "HMM_logL_val_na_próbkę": hmm_k.score(Xd_val, ld_val) / len(Xd_val),
        })
        print(f"  k={k}: gotowe")
    return pd.DataFrame(wiersze).set_index("k")


# ------------------------------------------------------------------
# Uczenie modeli
# ------------------------------------------------------------------
def ucz_kmeans(X_train, k=None):
    k = config.N_STATES if k is None else k
    return KMeans(n_clusters=k, n_init=10, random_state=config.RANDOM_STATE).fit(X_train)


def ucz_hmm(X_train, lengths_train, k=None, restarty=None):
    """GaussianHMM uczony z kilku punktów startowych; zwraca najlepszy model."""
    k = config.N_STATES if k is None else k
    restarty = config.HMM_RESTARTS if restarty is None else restarty
    najlepszy, best_ll = None, -np.inf
    for r in range(restarty):
        m = GaussianHMM(n_components=k, covariance_type="diag", n_iter=200, tol=1e-3,
                        random_state=config.RANDOM_STATE + r).fit(X_train, lengths_train)
        ll = m.score(X_train, lengths_train)
        print(f"  HMM start {r}: logL = {ll:,.0f}")
        if ll > best_ll:
            najlepszy, best_ll = m, ll
    return najlepszy


# ------------------------------------------------------------------
# Numeracja stanów
# ------------------------------------------------------------------
def uporzadkuj_stany(etykiety, wartosci, maska, k):
    """Przenumerowuje stany rosnąco wg średniej wartości (np. momentu) na treningu."""
    srednie = (pd.Series(wartosci[maska]).groupby(etykiety[maska]).mean()
               .reindex(range(k)).fillna(np.inf).sort_values())
    mapa = {stary: nowy for nowy, stary in enumerate(srednie.index)}
    return pd.Series(etykiety).map(mapa).values


def dopasuj_numeracje(wzorzec, inne, maska, k):
    """Mapa {etykieta 'inne' -> etykieta 'wzorzec'} maksymalizująca zgodność
    (algorytm węgierski na macierzy zgodności)."""
    cm = confusion_matrix(wzorzec[maska], inne[maska], labels=range(k))
    r, c = linear_sum_assignment(-cm)
    return {int(ci): int(ri) for ri, ci in zip(r, c)}


# ------------------------------------------------------------------
# Porównanie podziałów
# ------------------------------------------------------------------
def statystyki_segmentow(etykiety, lengths):
    """Spójność czasowa: przełączenia na godzinę i długości segmentów."""
    czasy, n_switch, start = [], 0, 0
    for n in lengths:
        a = etykiety[start:start + n]
        start += n
        b = np.flatnonzero(np.diff(a)) + 1
        n_switch += len(b)
        czasy.extend(np.diff(np.r_[0, b, len(a)]) / config.FS)
    czasy = np.asarray(czasy)
    godziny = sum(lengths) / config.FS / 3600
    return {"przełączenia_na_godzinę": n_switch / godziny,
            "średni_segment_s": czasy.mean(),
            "mediana_segmentu_s": np.median(czasy),
            "segmenty_krótsze_niż_5s_%": 100 * np.mean(czasy < 5)}


def porownaj_segmentacje(df, kol_a="kmeans_state", kol_b="hmm_state",
                         nazwy=("K-Means", "HMM"), zbiory=("train", "test")):
    """ARI, NMI, zgodność etykiet i statystyki segmentów dla obu metod."""
    wiersze = []
    for split in zbiory:
        m = (df["split"] == split).values
        lens = dlugosci_profili(df, m)
        a, b = df.loc[m, kol_a].values, df.loc[m, kol_b].values
        wspolne = {"ARI": adjusted_rand_score(a, b),
                   "NMI": normalized_mutual_info_score(a, b),
                   "zgodność_etykiet_%": 100 * np.mean(a == b)}
        for nazwa, lab in zip(nazwy, (a, b)):
            wiersze.append({"zbiór": split, "metoda": nazwa, **wspolne,
                            **statystyki_segmentow(lab, lens)})
    return pd.DataFrame(wiersze).set_index(["zbiór", "metoda"])


# ------------------------------------------------------------------
# Kauzalne filtrowanie HMM
# ------------------------------------------------------------------
def filtr_forward(hmm, X, lengths):
    """P(stan_t | obserwacje do chwili t) - algorytm forward z normalizacją.

    W odróżnieniu od Viterbiego i predict_proba nie korzysta z przyszłych
    próbek, więc może służyć jako wejście modelu działającego na bieżąco.
    Kolumny są w "surowej" numeracji modelu hmm.
    """
    var = np.diagonal(hmm.covars_, axis1=1, axis2=2)
    log_b = -0.5 * (np.log(2 * np.pi * var).sum(axis=1)[None, :]
                    + (((X[:, None, :] - hmm.means_[None]) ** 2) / var[None]).sum(axis=2))
    b = np.exp(log_b - log_b.max(axis=1, keepdims=True))
    A, pi = hmm.transmat_, hmm.startprob_
    alpha = np.empty_like(b)
    start = 0
    for n in lengths:
        a = pi * b[start]
        a /= a.sum()
        alpha[start] = a
        for t in range(start + 1, start + n):
            a = (a @ A) * b[t]
            s = a.sum()
            a = a / s if s > 0 else b[t] / b[t].sum()
            alpha[t] = a
        start += n
    return alpha
