r"""Model probabilities used for every discrimination measure (raw softmax).
Temperature-scaled probabilities are used only for ECE and the Brier score.
Run from the repository root: python analysis/probas.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd


def raw_probs(pred_csv, results_json=None):
    pred_csv = Path(pred_csv)
    p = pd.read_csv(pred_csv)
    rj = Path(results_json) if results_json else pred_csv.with_name("results_test.txt")
    T = json.load(open(rj))["calibration"]["T"]
    L = T * np.log(np.clip(p[["p_0", "p_1", "p_2"]].values.astype(np.float64), 1e-300, None))
    L -= L.max(1, keepdims=True)
    E = np.exp(L)
    P = E / E.sum(1, keepdims=True)
    out = p.copy()
    out[["p_0", "p_1", "p_2"]] = P
    return out
