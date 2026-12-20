"""Wspólna konfiguracja projektu: ścieżki, stałe i parametry wszystkich etapów.

Wszystkie skrypty importują ustawienia stąd, więc zmiana parametru
(np. liczby stanów) w jednym miejscu obowiązuje w całym projekcie.
Ścieżkę do danych i wyświetlanie wykresów można też nadpisać zmiennymi
środowiskowymi PMSM_DATA_PATH i PMSM_SHOW_PLOTS (0/1).
"""

import os
from pathlib import Path

# ------------------------------------------------------------------
# Ścieżki
# ------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = Path(os.environ.get("PMSM_DATA_PATH",
                                ROOT / "data" / "pmsm_temperature_data.csv"))
RESULTS_DIR = ROOT / "wyniki"
ETAP1_DIR = RESULTS_DIR / "etap1"
ETAP2_DIR = RESULTS_DIR / "etap2"
ETAP2B_DIR = RESULTS_DIR / "etap2b"
ETAP3_DIR = RESULTS_DIR / "etap3"
ETAP4_DIR = RESULTS_DIR / "etap4"

SHOW_PLOTS = os.environ.get("PMSM_SHOW_PLOTS", "1") == "1"

# ------------------------------------------------------------------
# Dane
# ------------------------------------------------------------------
FS = 2.0                       # częstotliwość próbkowania [Hz]
SAMPLES_PER_MIN = int(60 * FS)
RANDOM_STATE = 42
TARGET = "stator_winding"

# Podział po profilach (jeśli któregoś id nie ma w danych, zostanie wylosowany)
TEST_PROFILES = [60, 62, 74]
VAL_PROFILES = None            # None = wylosuj N_VAL_RANDOM profili
N_VAL_RANDOM = 2

EXAMPLE_PROFILE = 4            # profil do wykresów poglądowych

# ------------------------------------------------------------------
# Etap 1: analiza szeregów i segmentacja
# ------------------------------------------------------------------
EWMA_SPAN = 15                 # wygładzanie kauzalne cech segmentacji
DT_HALF_WINDOW_S = 30          # dT/dt jako różnica centralna w oknie 2 x 30 s
STAT_DOWNSAMPLE = 10           # ADF/KPSS i periodogram na co 10. próbce

SEG_FEATURES = ["speed_f", "torque_f", "i_s_f"]
USE_DYNAMIC_FEATURE = False    # True = dodaj |d(prędkość)/dt| (rozruch, hamowanie)

K_RANGE = range(2, 9)
N_STATES = 4
HMM_SELECTION_DOWNSAMPLE = 4
HMM_RESTARTS = 3

CORR_VARS = ["motor_speed", "torque", "i_q", "i_s", "i_s2", "p_el",
             "coolant", "ambient"]
MEMORY_SPANS_MIN = [0.5, 1, 2, 5, 10, 20, 40, 60]
LAGS_MIN_MAX = 10.0
LAGS_MIN_STEP = 0.25
JUMP_QUANTILE = 0.95           # próg "skoku temperatury" (percentyl dT/dt)

# ------------------------------------------------------------------
# Etap 2: kodowanie stanów i zestawy cech
# ------------------------------------------------------------------
RAW_FEATURES = ["u_d", "u_q", "i_d", "i_q", "motor_speed", "torque",
                "coolant", "ambient"]
PHYS_FEATURES = ["i_s", "i_s2", "p_el"]
EWMA_VARS = ["i_s2", "p_el", "motor_speed", "coolant"]
EWMA_WINDOWS_MIN = [2, 5, 10, 20, 40]
SHARE_WINDOWS_MIN = [5, 20]
MIN_SEGMENT_S = 10             # krótsze segmenty łączone z poprzednim (analiza przejść)
DELTA_T_AFTER_MIN = 5          # zmiana temperatury po przejściu

# Nazwy stanów z interpretacji etapu 1 (numeracja rosnąco wg momentu).
# Sprawdź z tabelami stany_srednie_*.csv po zmianie danych lub N_STATES.
STATE_NAMES = {
    "km": {0: "praca generatorowa", 1: "bieg jałowy / niskie obciążenie",
           2: "praca wysokoobrotowa", 3: "duży moment"},
    "hmm": {0: "stan pośredni / przejściowy", 1: "postój / bieg jałowy",
            2: "praca wysokoobrotowa", 3: "duży moment"},
}


# ------------------------------------------------------------------
# Etap 2b: modele bazowe (regresja liniowa i sklejana)
# ------------------------------------------------------------------
TRAIN_DECIMATION = 5           # uczenie na co 5. próbce (0,4 Hz); ocena na pełnych danych
RIDGE_ALPHAS = [1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5]
SPLINE_N_KNOTS = 5             # węzły w kwantylach rozkładu cechy (zbiór uczący)
SPLINE_DEGREE = 3
MIN_SAMPLES_PER_STATE = 2000   # model per stan: mniej próbek -> model globalny
CV_FOLDS = 5                   # walidacja krzyżowa po profilach (do testu Wilcoxona)


# ------------------------------------------------------------------
# Etap 3: LSTM
# ------------------------------------------------------------------
LSTM_BLOCK = 4                 # uśrednianie bloków 4 próbek: 2 Hz -> 0,5 Hz
# Hiperparametry wybrane po MAE na profilach walidacyjnych (wariant klasyczny,
# ziarno 0): hidden 32 -> 1,24 K; hidden 64 -> 1,02 K; hidden 64 + fragment 256
# + lr 1e-3 -> 0,99 K przy dwukrotnie dłuższym uczeniu.
LSTM_HIDDEN = 64               # rozmiar stanu ukrytego
LSTM_LAYERS = 1
LSTM_CHUNK = 128               # długość fragmentu do TBPTT (128 kroków = 8,5 min)
LSTM_LR = 2e-3                 # początkowy krok uczenia (maleje kosinusowo)
LSTM_MAX_EPOCHS = 150
LSTM_PATIENCE = 30             # wczesne zatrzymanie: epoki bez poprawy MAE walidacji
LSTM_SEEDS = [0, 1, 2]         # powtórzenia z różnymi ziarnami (średnia ± odchylenie)
LSTM_CV_SEEDS = [0]            # ziarna w walidacji krzyżowej (koszt obliczeń)
LSTM_THREADS = None            # None = domyślna liczba wątków PyTorch


def seg_features():
    """Lista cech segmentacji z uwzględnieniem opcjonalnej cechy dynamicznej."""
    feats = list(SEG_FEATURES)
    if USE_DYNAMIC_FEATURE:
        feats.append("dspeed_f")
    return feats
