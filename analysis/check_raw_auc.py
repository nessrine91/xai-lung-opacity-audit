r"""Check: AUCs recomputed from the per-patient probabilities against results_test (14 runs).
Run from the repository root: python analysis/check_raw_auc.py
"""
import json, glob, os
from sklearn.metrics import roc_auc_score
from probas import raw_probs
from pathlib import Path
_ROOT = Path(__file__).resolve().parents[1]  # repository root
R = str(_ROOT / "results")
runs = {"CAFM s42": "hybrid_cafm/eval", "Concat s42": "ablations/concat", "CNN s42": "ablations/cnn", "Swin s42": "ablations/swin",
        "nocoh s42": "ablations/nocoh", "nodet s42": "ablations/nodet"}
for d in sorted(glob.glob(R + "/seeds/*")):
    if os.path.exists(d + "/predictions_test.txt"):
        runs[os.path.basename(d)] = d.replace(R + "\\", "").replace(R + "/", "")
worst = 0
for k, d in runs.items():
    p = raw_probs(f"{R}/{d}/predictions_test.txt"); r = json.load(open(f"{R}/{d}/results_test.txt"))["classification"]
    P, y = p[["p_0", "p_1", "p_2"]].values, p.y.values
    mac = sum(roc_auc_score(y == c, P[:, c]) for c in range(3)) / 3; op = roc_auc_score(y == 2, P[:, 2])
    e = max(abs(mac - r["auc_macro"]), abs(op - r["auc_opacity_vs_rest"])); worst = max(worst, e)
    print(f"{k:12s} macro {mac:.5f} (json {r['auc_macro']:.5f}) | opacité {op:.5f} (json {r['auc_opacity_vs_rest']:.5f}) | écart max {e:.1e}")
print("écart maximal sur tous les runs :", f"{worst:.1e}")
