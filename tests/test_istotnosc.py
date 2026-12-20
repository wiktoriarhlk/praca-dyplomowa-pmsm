"""Testy grupowania cech i istotności permutacyjnej."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pmsm import istotnosc  # noqa: E402


def test_grupy_cech():
    cechy = ["u_d", "i_s2", "ewm5_i_s2", "ewm10_i_s2", "hmm_s0", "hmm_s1",
             "hmm_czas_w_stanie_s", "hmm_udz5_s0", "hmm_udz5_s1", "hmm_p0", "km_s0"]
    g = istotnosc.grupy_cech(cechy)
    assert g["EWMA i_s2"] == ("fizyczna", ["ewm5_i_s2", "ewm10_i_s2"])
    assert g["etykieta stanu (HMM)"] == ("wzorzec", ["hmm_s0", "hmm_s1"])
    assert g["udział stanów 5 min (HMM)"][1] == ["hmm_udz5_s0", "hmm_udz5_s1"]
    assert g["prawdopodobieństwa stanów (HMM)"][0] == "wzorzec"
    assert g["etykieta stanu (K-Means)"][1] == ["km_s0"]
    assert sum(len(k) for _, k in g.values()) == len(cechy)


def test_istotnosc_wskazuje_wazna_ceche():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=2000), "b": rng.normal(size=2000)})
    y = 3 * X["a"].values
    tab = istotnosc.istotnosc_permutacyjna(lambda d: 3 * d["a"].values, X, y,
                                           istotnosc.grupy_cech(["a", "b"]), n_powtorzen=3)
    assert tab.iloc[0]["grupa"] == "a"
    assert tab.set_index("grupa").loc["b", "wzrost_MAE"] == 0
