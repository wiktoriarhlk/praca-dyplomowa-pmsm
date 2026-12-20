"""Model LSTM do estymacji temperatury uzwojenia (etap 3).

Założenia:
  * sieć działa na całych profilach jako sekwencjach, z pamięcią od początku
    profilu (bez okien przesuwnych), więc sama uczy się historii obciążenia;
  * sygnały 2 Hz są uśredniane w blokach po LSTM_BLOCK próbek (0,5 Hz):
    temperatura zmienia się w skali minut, a sekwencje stają się 4 razy krótsze;
  * uczenie metodą obciętej propagacji wstecznej w czasie (TBPTT): wszystkie
    profile uczące naraz, stan ukryty przenoszony między fragmentami
    o długości LSTM_CHUNK, gradient obcinany na granicy fragmentu;
  * wczesne zatrzymanie według MAE na profilach walidacyjnych;
  * predykcja dla próbki 2 Hz = predykcja ostatniego ZAKOŃCZONEGO bloku
    (opóźnienie do 1,5 s, model pozostaje kauzalny).
"""

import copy

import numpy as np
import pandas as pd
import torch
from torch import nn

from . import config


# ------------------------------------------------------------------
# Dane: bloki 0,5 Hz i powrót do 2 Hz
# ------------------------------------------------------------------
def sekwencje(df, cechy, maska, blok=None):
    """Lista profili jako sekwencji bloków.

    Każdy element: {"pid", "X" (n_blok x d), "y" (n_blok), "wiersze" (indeksy
    wierszy df w kolejności czasowej, do powrotu na 2 Hz)}.
    """
    blok = config.LSTM_BLOCK if blok is None else blok
    wynik = []
    idx_all = np.flatnonzero(np.asarray(maska))
    prof = df["profile_id"].values[idx_all]
    X_all = df[cechy].values[idx_all].astype(np.float64)
    y_all = df[config.TARGET].values[idx_all].astype(np.float64)
    granice = np.r_[0, np.flatnonzero(np.diff(prof)) + 1, len(prof)]
    for a, b in zip(granice[:-1], granice[1:]):
        n = b - a
        starty = np.arange(0, n, blok)
        liczby = np.diff(np.r_[starty, n])[:, None]
        X = np.add.reduceat(X_all[a:b], starty, axis=0) / liczby
        y = np.add.reduceat(y_all[a:b], starty) / liczby[:, 0]
        wynik.append({"pid": prof[a], "X": X.astype(np.float32),
                      "y": y.astype(np.float32), "wiersze": idx_all[a:b]})
    return wynik


def rozwin_na_2hz(pred_bloki, n, blok=None):
    """Predykcje bloków -> predykcje dla n próbek 2 Hz (kauzalnie).

    Próbka j dostaje predykcję ostatniego bloku zakończonego w chwili j.
    """
    blok = config.LSTM_BLOCK if blok is None else blok
    j = np.arange(n)
    k = np.maximum((j + 1) // blok - 1, 0)
    return np.asarray(pred_bloki)[np.minimum(k, len(pred_bloki) - 1)]


def _wypelnij(seqs, x_mean, x_std):
    """Dopełnienie sekwencji do wspólnej długości + maska ważnych kroków."""
    T = max(len(s["y"]) for s in seqs)
    d = seqs[0]["X"].shape[1]
    X = np.zeros((len(seqs), T, d), np.float32)
    y = np.zeros((len(seqs), T), np.float32)
    m = np.zeros((len(seqs), T), np.float32)
    for i, s in enumerate(seqs):
        n = len(s["y"])
        X[i, :n] = (s["X"] - x_mean) / x_std
        y[i, :n] = s["y"]
        m[i, :n] = 1.0
    return torch.from_numpy(X), torch.from_numpy(y), torch.from_numpy(m)


# ------------------------------------------------------------------
# Model
# ------------------------------------------------------------------
class SiecLSTM(nn.Module):
    def __init__(self, n_wejsc, hidden, warstwy):
        super().__init__()
        self.lstm = nn.LSTM(n_wejsc, hidden, num_layers=warstwy, batch_first=True)
        self.glowa = nn.Linear(hidden, 1)

    def forward(self, x, stan=None):
        out, stan = self.lstm(x, stan)
        return self.glowa(out).squeeze(-1), stan


class RegresorLSTM:
    """LSTM z normalizacją wejść i wyjścia, wczesnym zatrzymaniem i TBPTT."""

    def __init__(self, cechy, seed=0, hidden=None, warstwy=None, chunk=None,
                 lr=None, max_epok=None, cierpliwosc=None):
        self.cechy, self.seed = list(cechy), seed
        self.hidden = hidden or config.LSTM_HIDDEN
        self.warstwy = warstwy or config.LSTM_LAYERS
        self.chunk = chunk or config.LSTM_CHUNK
        self.lr = lr or config.LSTM_LR
        self.max_epok = max_epok or config.LSTM_MAX_EPOCHS
        self.cierpliwosc = cierpliwosc or config.LSTM_PATIENCE
        self.historia = []

    # -- normalizacja ------------------------------------------------
    def _dopasuj_skale(self, seqs):
        X = np.concatenate([s["X"] for s in seqs])
        y = np.concatenate([s["y"] for s in seqs])
        self.x_mean, self.x_std = X.mean(0), X.std(0)
        self.x_std[self.x_std < 1e-8] = 1.0          # stałe kolumny (np. rzadki stan)
        self.y_mean, self.y_std = float(y.mean()), float(y.std())

    # -- uczenie -----------------------------------------------------
    def fit(self, seqs_ucz, seqs_wal, verbose=False):
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        if config.LSTM_THREADS:
            torch.set_num_threads(config.LSTM_THREADS)
        self._dopasuj_skale(seqs_ucz)
        self.model = SiecLSTM(len(self.cechy), self.hidden, self.warstwy)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        # krok uczenia maleje kosinusowo do 5% wartości początkowej
        harm = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.max_epok,
                                                          eta_min=self.lr * 0.05)
        X, y, m = _wypelnij(seqs_ucz, self.x_mean, self.x_std)
        y = (y - self.y_mean) / self.y_std
        T = X.shape[1]
        najlepszy, best_mae, bez_poprawy = None, np.inf, 0
        for epoka in range(1, self.max_epok + 1):
            self.model.train()
            przesuniecie = int(rng.integers(1, self.chunk))   # losowe granice fragmentów
            granice = np.r_[0, np.arange(przesuniecie, T, self.chunk), T]
            stan, straty = None, []
            for a, b in zip(granice[:-1], granice[1:]):
                mb = m[:, a:b]
                if mb.sum() == 0:
                    break
                pred, stan = self.model(X[:, a:b], stan)
                loss = (((pred - y[:, a:b]) ** 2) * mb).sum() / mb.sum()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
                stan = tuple(s.detach() for s in stan)
                straty.append(loss.item())
            harm.step()
            mae_wal = self._mae(seqs_wal)
            self.historia.append({"epoka": epoka, "strata_ucz": float(np.mean(straty)),
                                  "MAE_walidacja": mae_wal})
            if verbose:
                print(f"    epoka {epoka:3d}: strata {np.mean(straty):.4f}, MAE wal {mae_wal:.3f} K")
            if mae_wal < best_mae - 1e-4:
                najlepszy, best_mae, bez_poprawy = copy.deepcopy(self.model.state_dict()), mae_wal, 0
            else:
                bez_poprawy += 1
                if bez_poprawy >= self.cierpliwosc:
                    break
        self.model.load_state_dict(najlepszy)
        self.najlepsza_epoka = int(np.argmin([h["MAE_walidacja"] for h in self.historia]) + 1)
        self.mae_walidacja = best_mae
        return self

    # -- predykcja ---------------------------------------------------
    @torch.no_grad()
    def przewiduj_bloki(self, seqs):
        """Predykcje (w K) dla każdej sekwencji, na poziomie bloków."""
        self.model.eval()
        X, _, m = _wypelnij(seqs, self.x_mean, self.x_std)
        pred, _ = self.model(X)
        pred = pred.numpy() * self.y_std + self.y_mean
        return [pred[i, : len(s["y"])] for i, s in enumerate(seqs)]

    def przewiduj_2hz(self, seqs):
        """Predykcje dla każdej próbki 2 Hz: (indeksy wierszy df, wartości)."""
        bloki = self.przewiduj_bloki(seqs)
        wiersze = np.concatenate([s["wiersze"] for s in seqs])
        wart = np.concatenate([rozwin_na_2hz(p, len(s["wiersze"])) for p, s in zip(bloki, seqs)])
        return wiersze, wart

    def _mae(self, seqs):
        bloki = self.przewiduj_bloki(seqs)
        return float(np.mean(np.abs(np.concatenate(bloki) - np.concatenate([s["y"] for s in seqs]))))

    # -- zapis -------------------------------------------------------
    def zapisz(self, sciezka):
        torch.save({"stan": self.model.state_dict(), "cechy": self.cechy,
                    "hidden": self.hidden, "warstwy": self.warstwy,
                    "x_mean": self.x_mean, "x_std": self.x_std,
                    "y_mean": self.y_mean, "y_std": self.y_std, "seed": self.seed}, sciezka)

    @classmethod
    def wczytaj(cls, sciezka):
        d = torch.load(sciezka, weights_only=False)
        r = cls(d["cechy"], d["seed"], d["hidden"], d["warstwy"])
        r.model = SiecLSTM(len(d["cechy"]), d["hidden"], d["warstwy"])
        r.model.load_state_dict(d["stan"])
        for k in ["x_mean", "x_std", "y_mean", "y_std"]:
            setattr(r, k, d[k])
        return r


def historia_df(regresor, wariant):
    h = pd.DataFrame(regresor.historia)
    h.insert(0, "seed", regresor.seed)
    h.insert(0, "wariant", wariant)
    return h
