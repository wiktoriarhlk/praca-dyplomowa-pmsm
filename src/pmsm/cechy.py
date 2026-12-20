"""Inżynieria cech: cechy fizyczne, wygładzanie kauzalne, dT/dt, cechy EWMA.

Wszystkie operacje są liczone osobno w każdym profilu, więc wartości
z jednego eksperymentu nie "przeciekają" do następnego.
"""

import numpy as np

from . import config


def ewm_per_profil(df, kolumna, span):
    """Średnia wykładnicza (EWMA) liczona w każdym profilu osobno.

    Jest kauzalna: wartość w chwili t zależy tylko od próbek do t włącznie.
    """
    return df.groupby("profile_id", sort=False)[kolumna].transform(
        lambda s: s.ewm(span=span, adjust=False).mean())


def dodaj_cechy_fizyczne(df):
    """Moduł prądu stojana, jego kwadrat (straty Joule'a) i moc w układzie dq."""
    df["i_s"] = np.sqrt(df["i_d"] ** 2 + df["i_q"] ** 2)
    df["i_s2"] = df["i_s"] ** 2
    # moc elektryczna z dokładnością do stałego współczynnika 3/2
    df["p_el"] = df["u_d"] * df["i_d"] + df["u_q"] * df["i_q"]
    return df


def dodaj_cechy_wygladzone(df, span=None):
    """Wygładzone (EWMA) cechy segmentacji oraz |d(prędkość)/dt| [RPM/s]."""
    span = config.EWMA_SPAN if span is None else span
    for kol, nowa in [("motor_speed", "speed_f"), ("torque", "torque_f"),
                      ("i_s", "i_s_f"), ("i_q", "i_q_f")]:
        df[nowa] = ewm_per_profil(df, kol, span)
    g = df.groupby("profile_id", sort=False)
    df["dspeed_f"] = (g["speed_f"].diff(10) / (10 / config.FS)).abs().fillna(0.0)
    return df


def dodaj_dTdt(df, half_window_s=None, kolumna=None):
    """Tempo zmian temperatury [K/min].

    dTdt     - różnica centralna w oknie 2 x half_window_s (tylko do ANALIZY,
               korzysta z przyszłych próbek, nie może być wejściem modelu),
    dTdt_raw - różnica sąsiednich próbek (wersja "naiwna", do porównania).
    """
    half_window_s = config.DT_HALF_WINDOW_S if half_window_s is None else half_window_s
    kolumna = kolumna or config.TARGET
    g = df.groupby("profile_id", sort=False)
    h = int(half_window_s * config.FS)
    df["dTdt"] = (g[kolumna].shift(-h) - g[kolumna].shift(h)) / (2 * half_window_s / 60)
    df["dTdt_raw"] = g[kolumna].diff() * config.FS * 60
    return df


def dodaj_cechy_ewma(df, zmienne=None, okna_min=None):
    """Cechy historii obciążenia: EWMA zmiennych dla kilku długości okna.

    Nazwy kolumn: ewm{okno}_{zmienna}, np. ewm10_i_s2. Zwraca listę nazw.
    """
    zmienne = config.EWMA_VARS if zmienne is None else zmienne
    okna_min = config.EWMA_WINDOWS_MIN if okna_min is None else okna_min
    nazwy = []
    for zm in zmienne:
        for w in okna_min:
            kol = f"ewm{w}_{zm}"
            df[kol] = ewm_per_profil(df, zm, w * config.SAMPLES_PER_MIN)
            nazwy.append(kol)
    return nazwy


def przygotuj_cechy_podstawowe(df):
    """Zestaw cech wspólny dla etapów 1 i 2: fizyczne, wygładzone i dT/dt."""
    dodaj_cechy_fizyczne(df)
    dodaj_cechy_wygladzone(df)
    dodaj_dTdt(df)
    return df
