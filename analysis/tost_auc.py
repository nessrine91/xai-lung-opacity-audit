r"""Equivalence tests (TOST, margin 0.01) on the opacity-vs-rest AUC, model minus CAFM, paired bootstrap.
Output: outputs/analyses/tost_auc.json and .txt
Run from the repository root: python analysis/tost_auc.py
"""
import json
from pathlib import Path

import numpy as np
from probas import raw_probs
import pandas as pd
from scipy import stats

_ROOT = Path(__file__).resolve().parents[1]  # repository root
ROOT = _ROOT
R = ROOT / "results"
OUT = ROOT / "outputs" / "analyses"
MARGE = 0.01

PRED42 = {
    "CAFM": R / "hybrid_cafm/eval/predictions_test.txt",
    "Concat": R / "ablations/concat/predictions_test.txt",
    "CNN-only": R / "ablations/cnn/predictions_test.txt",
    "Swin-only": R / "ablations/swin/predictions_test.txt",
    "No-coherence": R / "ablations/nocoh/predictions_test.txt",
    "No-detection": R / "ablations/nodet/predictions_test.txt",
}
SEEDCFG = {"CAFM": "cafm", "CNN-only": "cnn", "Swin-only": "swin", "No-detection": "nodet"}


def pred_file(model, seed):
    if seed == 42:
        return PRED42[model]
    return R / "seeds" / f"{SEEDCFG[model]}_s{seed}" / "predictions_test.txt"


def _midrank(x):
    j = np.argsort(x); z = x[j]; n = len(x); t = np.zeros(n); i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1; i = k
    out = np.empty(n); out[j] = t; return out


def delong(y, p1, p2):
    """Même implémentation que analyses_et_figures.py : AUC1, AUC2, différence, p, erreur type."""
    m, n = (y == 1).sum(), (y == 0).sum()
    preds = np.vstack([p1, p2]); order = np.r_[np.where(y == 1)[0], np.where(y == 0)[0]]
    preds = preds[:, order]
    tx = np.array([_midrank(r[:m]) for r in preds]); ty = np.array([_midrank(r[m:]) for r in preds])
    tz = np.array([_midrank(r) for r in preds])
    aucs = tz[:, :m].sum(1) / m / n - (m + 1) / 2 / n
    v01 = (tz[:, :m] - tx) / n; v10 = 1 - (tz[:, m:] - ty) / m
    cov = np.cov(v01) / m + np.cov(v10) / n
    d = aucs[0] - aucs[1]; var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    se = np.sqrt(var)
    return float(aucs[0]), float(aucs[1]), float(d), float(2 * stats.norm.sf(abs(d / se))), float(se)


def holm(ps):
    ps = np.asarray(ps); o = np.argsort(ps); adj = np.empty_like(ps); run = 0
    for r, i in enumerate(o):
        run = max(run, (len(ps) - r) * ps[i]); adj[i] = min(1, run)
    return adj


def load(model, seed):
    return raw_probs(pred_file(model, seed)).sort_values("patientId").reset_index(drop=True)


rows = []
for seed in (42, 1, 2):
    models = list(PRED42) if seed == 42 else list(SEEDCFG)
    ref = load("CAFM", seed)
    y = (ref.y.values == 2).astype(int)
    for m in models:
        if m == "CAFM":
            continue
        p = load(m, seed)
        assert (p.patientId.values == ref.patientId.values).all(), (m, seed)
        a_m, a_c, d, p_delong, se = delong(y, p.p_2.values, ref.p_2.values)
        p_bas = stats.norm.sf((d + MARGE) / se)     # H0 : d <= -marge
        p_haut = stats.norm.cdf((d - MARGE) / se)   # H0 : d >= +marge
        rows.append(dict(seed=seed, modele=m, auc_modele=a_m, auc_cafm=a_c, diff=d, se=se,
                         ic90=[d - 1.645 * se, d + 1.645 * se], p_delong=p_delong,
                         p_tost=float(max(p_bas, p_haut))))

adj = holm([r["p_tost"] for r in rows])
for r, a in zip(rows, adj):
    r["p_tost_holm"] = float(a)
    r["equivalent"] = bool(a < 0.05)

OUT.mkdir(parents=True, exist_ok=True)
json.dump(dict(marge=MARGE, critere="AUC opacité contre le reste, différence modèle − CAFM", n_tests=len(rows),
               resultats=rows), open(OUT / "tost_auc.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)

lignes = [f"TOST (marge ±{MARGE}) sur l'AUC opacité, différence modèle − CAFM, DeLong apparié, n = 4 003 ; Holm sur {len(rows)} tests", "",
          f"{'graine':>6} {'modèle':<13} {'AUC':>6} {'CAFM':>6} {'diff':>7} {'IC 90 %':>17} {'p TOST':>8} {'p Holm':>8}  équivalent"]
for r in rows:
    lignes.append(f"{r['seed']:>6} {r['modele']:<13} {r['auc_modele']:6.3f} {r['auc_cafm']:6.3f} {r['diff']:+7.4f} "
                  f"[{r['ic90'][0]:+.4f};{r['ic90'][1]:+.4f}] {r['p_tost']:8.4f} {r['p_tost_holm']:8.4f}  {'oui' if r['equivalent'] else 'non'}")
txt = "\n".join(lignes)
(OUT / "tost_auc.txt").write_text(txt, encoding="utf-8")
print(txt)
