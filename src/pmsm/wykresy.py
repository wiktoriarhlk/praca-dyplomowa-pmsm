"""Funkcje rysujące wykresy etapów 1 i 2 (zapisywane do folderu wyników)."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import periodogram, savgol_filter
from statsmodels.tsa.stattools import acf

from . import config
from .narzedzia import zakoncz_wykres


def acf_i_periodogram(ex, out_dir, nazwa="05_acf_periodogram"):
    """ACF poziomów (do 60 min), ACF 1. różnicy prędkości, periodogram prędkości."""
    ds = config.STAT_DOWNSAMPLE
    krok_min = ds / config.FS / 60
    n_dl = min(int(60 / krok_min), len(ex) // ds - 1)
    n_kr = min(int(10 / krok_min), len(ex) // ds - 1)
    acf_T = acf(ex["stator_winding"].values[::ds], nlags=n_dl, fft=True)
    acf_v = acf(ex["motor_speed"].values[::ds], nlags=n_dl, fft=True)
    acf_dv = acf(np.diff(ex["motor_speed"].values[::ds]), nlags=n_kr, fft=True)
    x = ex["motor_speed"].values[::ds]
    f, pxx = periodogram(x, fs=config.FS / ds, detrend="constant")
    m = f > 0

    fig, axes = plt.subplots(1, 3, figsize=(17, 4))
    lagi = np.arange(len(acf_T)) * krok_min
    axes[0].plot(lagi, acf_T, label="stator_winding")
    axes[0].plot(lagi, acf_v, label="motor_speed", alpha=0.8)
    axes[0].axhline(0, color="k", lw=0.8)
    axes[0].set(xlabel="Opóźnienie [min]", title="ACF poziomów (do 60 min)")
    axes[0].legend()
    lagi_kr = np.arange(len(acf_dv)) * krok_min
    conf = 1.96 / np.sqrt(len(x))
    axes[1].stem(lagi_kr, acf_dv, basefmt=" ")
    axes[1].axhspan(-conf, conf, alpha=0.2)
    axes[1].set(xlabel="Opóźnienie [min]", title="ACF 1. różnicy motor_speed")
    axes[2].loglog(1 / f[m] / 60, pxx[m])
    axes[2].set(xlabel="Okres [min]", ylabel="Gęstość mocy", title="Periodogram motor_speed")
    axes[2].invert_xaxis()
    for ax in axes:
        ax.grid(True, which="both", alpha=0.4)
    zakoncz_wykres(out_dir, nazwa)


def filtracja(ex, out_dir, n=600, nazwa="06_filtracja"):
    """Porównanie i_q: surowy, Savitzky-Golay (niekauzalny), EWMA (kauzalny).

    Zwraca słownik z odchyleniem std pierwszej różnicy każdej wersji.
    """
    n = min(n, len(ex))
    raw = ex["i_q"].values
    sg = savgol_filter(raw, window_length=15, polyorder=2)
    ew = ex["i_q_f"].values
    plt.figure(figsize=(13, 4))
    plt.plot(raw[:n], color="lightgray", label="surowy")
    plt.plot(sg[:n], label="Savitzky-Golay (okno 15, niekauzalny)")
    plt.plot(ew[:n], label=f"EWMA span={config.EWMA_SPAN} (kauzalny)")
    plt.xlabel("Numer próbki (2 Hz)")
    plt.ylabel("i_q [A]")
    plt.legend()
    plt.grid(True)
    zakoncz_wykres(out_dir, nazwa)
    return {"surowy": np.std(np.diff(raw)), "Savitzky-Golay": np.std(np.diff(sg)),
            "EWMA": np.std(np.diff(ew))}


def dobor_k(k_df, out_dir, nazwa="07_dobor_k"):
    fig, axes = plt.subplots(1, 4, figsize=(18, 3.8))
    for ax, kol, tytul in zip(
            axes,
            ["KMeans_inercja", "KMeans_silhouette", "KMeans_DaviesBouldin", "HMM_BIC"],
            ["Inercja (łokieć)", "Silhouette (więcej = lepiej)",
             "Davies-Bouldin (mniej = lepiej)", "HMM: BIC (mniej = lepiej)"]):
        ax.plot(k_df.index, k_df[kol], marker="o")
        ax.axvline(config.N_STATES, color="r", ls="--", lw=1)
        ax.set(title=tytul, xlabel="liczba stanów k")
        ax.grid(True)
    zakoncz_wykres(out_dir, nazwa)


def segmentacja_profilu(ex, prog, out_dir, k=None, nazwa="10_segmentacja_profil"):
    """Prędkość pokolorowana stanami (K-Means, HMM) i temperatura ze skokami."""
    k = config.N_STATES if k is None else k
    t = ex["t_s"].values / 60
    fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
    for ax, kol, tytul in [(axes[0], "kmeans_state", "K-Means"),
                           (axes[1], "hmm_state", "HMM")]:
        for s in range(k):
            sel = (ex[kol] == s).values
            ax.scatter(t[sel], ex.loc[sel, "motor_speed"], s=1,
                       color=plt.cm.tab10(s), label=f"stan {s}")
        ax.set(ylabel="Prędkość [RPM]",
               title=f"Segmentacja: {tytul} (profil {int(ex['profile_id'].iloc[0])})")
        ax.grid(True)
        ax.legend(markerscale=6, loc="upper right", fontsize=8)
    axes[2].plot(t, ex["stator_winding"], color="red", label="stator_winding")
    ev = (ex["dTdt"] > prog).values
    axes[2].scatter(t[ev], ex.loc[ev, "stator_winding"], s=3, color="black",
                    label=f"skok: dT/dt > {prog:.2f} K/min")
    axes[2].set(ylabel="Temperatura [°C]", xlabel="Czas [min]")
    axes[2].legend()
    axes[2].grid(True)
    zakoncz_wykres(out_dir, nazwa)


def pamiec_i_opoznienie(pamiec_df, lag_df, out_dir, nazwa="13_pamiec_i_opoznienie"):
    najlepszy = lag_df["mediana_r"].idxmax()
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    for var in pamiec_df.columns:
        axes[0].semilogx(pamiec_df.index, pamiec_df[var], marker="o", label=var)
    axes[0].set(xlabel="Okno EWMA [min]", ylabel="mediana r z stator_winding",
                title="Temperatura a uśredniona historia obciążenia")
    axes[0].legend()
    axes[0].grid(True, which="both", alpha=0.4)
    axes[1].plot(lag_df.index, lag_df["mediana_r"], marker=".")
    axes[1].axvline(najlepszy, color="r", ls="--", lw=1)
    axes[1].set(xlabel="Opóźnienie i_s² względem dT/dt [min]", ylabel="mediana r",
                title="Korelacja z opóźnieniem: i_s² → dT/dt")
    axes[1].grid(True)
    zakoncz_wykres(out_dir, nazwa)


def kodowanie_stanow(ex, out_dir, k=None, nazwa="kodowanie_stanow_profil"):
    """Kauzalne prawdopodobieństwa HMM, etykiety kauzalne vs Viterbi, czas w stanie."""
    k = config.N_STATES if k is None else k
    t = ex["t_s"].values / 60
    fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=True,
                             gridspec_kw={"height_ratios": [2, 1, 2]})
    axes[0].stackplot(t, *[ex[f"hmm_p{s}"].values for s in range(k)],
                      labels=[f"stan {s}: {config.STATE_NAMES['hmm'].get(s, '')}"
                              for s in range(k)],
                      colors=[plt.cm.tab10(s) for s in range(k)], alpha=0.85)
    axes[0].set(ylabel="P(stan | dane do t)",
                title=f"Kauzalne prawdopodobieństwa stanów HMM "
                      f"(profil {int(ex['profile_id'].iloc[0])})")
    axes[0].legend(loc="upper right", fontsize=8)
    axes[1].plot(t, ex["hmm_state_viterbi"], drawstyle="steps-post",
                 label="Viterbi (cała sekwencja)", lw=2)
    axes[1].plot(t, ex["hmm_state"], drawstyle="steps-post",
                 label="kauzalny (forward)", lw=1, ls="--")
    axes[1].set(yticks=range(k), ylabel="stan")
    axes[1].legend(loc="upper right", fontsize=8)
    axes[2].plot(t, ex[config.TARGET], color="red", label=config.TARGET)
    ax2 = axes[2].twinx()
    ax2.plot(t, ex["hmm_czas_w_stanie_s"] / 60, color="gray", lw=1,
             label="czas w stanie [min]")
    axes[2].set(ylabel="Temperatura [°C]", xlabel="Czas [min]")
    ax2.set_ylabel("Czas w stanie [min]")
    axes[2].legend(loc="upper left")
    ax2.legend(loc="upper right")
    for ax in axes:
        ax.grid(True, alpha=0.4)
    zakoncz_wykres(out_dir, nazwa)
