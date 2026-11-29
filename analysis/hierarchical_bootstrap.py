r"""A  hierarchical CIs with patient identifiers shared across the drawn seeds, with patient-only and seed-only intervals.
B  relative reduction of extra-pulmonary IG energy of Swin-only against each comparator.
C  view-only AUC by cohort and class-by-view counts.
D  AP - PA gap in normal patients: Holm correction over the 14 runs.
Output: outputs/analyses/hierarchical_bootstrap.json and .txt (needs controls.json)
Run from the repository root: python analysis/hierarchical_bootstrap.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from statsmodels.stats.multitest import multipletests

from probas import raw_probs

_ROOT = Path(__file__).resolve().parents[1]  # repository root
ROOT = _ROOT
R = ROOT / "results"
OUT = ROOT / "outputs" / "analyses"
rng = np.random.default_rng(0)
S, TXT = {}, []
RD = lambda p: raw_probs(p) if "predictions_test" in str(p) else pd.read_csv(p)


def say(*a):
    s = " ".join(str(x) for x in a); TXT.append(s); print(s)


SEED42 = {"CAFM": ("hybrid_cafm/eval/predictions_test.txt", "cafm_s42/xai_metrics_per_case.txt", "cafm_s42_extra/occlusion/occlusion_test.txt"),
          "CNN-only": ("ablations/cnn/predictions_test.txt", "ablations/cnn/xai_metrics_per_case.txt", "occlusion_ablations/cnn_cafm/occlusion_test.txt"),
          "Swin-only": ("ablations/swin/predictions_test.txt", "ablations/swin/xai_metrics_per_case.txt", "occlusion_ablations/swin_cafm/occlusion_test.txt"),
          "No-detection": ("ablations/nodet/predictions_test.txt", "ablations/nodet/xai_metrics_per_case.txt", "occlusion_ablations/hybrid_cafm_nodet/occlusion_test.txt")}
SEEDCFG = {"CAFM": "cafm", "CNN-only": "cnn", "Swin-only": "swin", "No-detection": "nodet"}


def files(m, s):
    if s == 42:
        return [R / f for f in SEED42[m]]
    d = R / "seeds" / f"{SEEDCFG[m]}_s{s}"
    return [d / "predictions_test.txt", d / "xai_metrics_per_case.txt", d / "occlusion_test.txt"]


macro = lambda y, P: np.mean([roc_auc_score(y == k, P[:, k]) for k in range(3)])
pct = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

# ===================================================================== A
say("== A. IC hiérarchiques, patients partagés entre graines (B = 500)")
S["A"] = {}
for m in SEEDCFG:
    P = [RD(files(m, s)[0]).sort_values("patientId").reset_index(drop=True) for s in (42, 1, 2)]
    X = [RD(files(m, s)[1]).set_index("patientId") for s in (42, 1, 2)]
    ids = P[0].patientId.values
    assert all((p.patientId.values == ids).all() for p in P)
    xid = sorted(set.intersection(*[set(x.index) for x in X]))
    X = [x.loc[xid] for x in X]
    y3 = P[0].y.values; y = (y3 == 2).astype(int)
    pp = [p[["p_0", "p_1", "p_2"]].values for p in P]
    ig = [x.M_ig_energy_out_lung.values for x in X]
    O = [RD(files(m, s)[2]).sort_values("patientId").reset_index(drop=True) for s in (42, 1, 2)]
    assert all((o.patientId.values == ids).all() for o in O)
    olh = [o.p_poumons_caches.values for o in O]
    stat = {"auc_opacity": lambda s, i: roc_auc_score(y[i], pp[s][i, 2]), "auc_macro": lambda s, i: macro(y3[i], pp[s][i]),
            "ig_out_lung": lambda s, j: ig[s][j].mean(), "auc_lungs_hidden": lambda s, i: roc_auc_score(y[i], olh[s][i])}
    n, nx = len(y), len(xid)
    res = {"n_xai_common": nx}
    for k, f in stat.items():
        N = nx if k == "ig_out_lung" else n
        point = float(np.mean([f(s, np.arange(N)) for s in range(3)]))
        comb, pat, sed = [], [], []
        for _ in range(500):
            ss = rng.integers(0, 3, 3); i = rng.integers(0, N, N)          # mêmes patients pour toutes les graines tirées
            comb.append(np.mean([f(s, i) for s in ss]))
            pat.append(np.mean([f(s, i) for s in range(3)]))               # patients seuls (3 graines fixes)
            sed.append(np.mean([f(s, np.arange(N)) for s in ss]))         # graines seules (tous les patients)
        res[k] = dict(mean=point, ci_combined=pct(comb), ci_patients=pct(pat), ci_seeds=pct(sed))
        say(f"  {m:<13} {k:<12} {point:.3f} combiné [{pct(comb)[0]:.3f};{pct(comb)[1]:.3f}] patients [{pct(pat)[0]:.3f};{pct(pat)[1]:.3f}]"
            f" graines [{pct(sed)[0]:.3f};{pct(sed)[1]:.3f}] (n XAI commun {nx})")
    S["A"][m] = res

# ===================================================================== B
say("\n== B. Réduction relative de l'énergie IG hors poumon de Swin seul (moyenne sur 3 graines)")
mean_ig = {m: S["A"][m]["ig_out_lung"]["mean"] for m in SEEDCFG}
S["B"] = {m: float(1 - mean_ig["Swin-only"] / mean_ig[m]) for m in SEEDCFG if m != "Swin-only"}
for m, v in S["B"].items():
    say(f"  contre {m:<13} {mean_ig['Swin-only']:.3f} vs {mean_ig[m]:.3f} -> {v:.1%}")

# ===================================================================== C
say("\n== C. AUC de la vue seule et effectifs classe × vue")
sp = pd.read_csv(R / "splits.txt")
S["C"] = {}
for name, d in [("all", sp)] + list(sp.groupby("split")):
    v = float(roc_auc_score(d.cls == 2, d.view == "AP")); S["C"][name] = v
    say(f"  {name:<6} n={len(d):>6}  AUC vue seule {v:.4f}")
ct = pd.crosstab(sp.view, sp.cls); S["C"]["counts_all"] = ct.to_dict()
say("  Effectifs (toute la base) :\n" + ct.to_string())

# ===================================================================== D
say("\n== D. Normaux : écart AP − PA ajusté (âge, sexe), Holm sur 14 runs")
r1 = json.load(open(OUT / "controls.json", encoding="utf-8"))["R1_gap_by_class"]
ks = list(r1); p = [r1[k]["Normal_regression"]["p"] for k in ks]
rej, ph, _, _ = multipletests(p, method="holm")
S["D"] = {k: dict(coef=r1[k]["Normal_regression"]["coef_AP"], ci=r1[k]["Normal_regression"]["ci"], p=pv, p_holm=float(h))
          for k, pv, h in zip(ks, p, ph)}
for k, d in S["D"].items():
    say(f"  {k:<18} {d['coef']:+.3f} [{d['ci'][0]:+.3f};{d['ci'][1]:+.3f}] p={d['p']:.1e} Holm={d['p_holm']:.1e}")
say(f"  significatifs : {sum(x < 0.05 for x in p)} non corrigé, {int(rej.sum())} après Holm (14 tests)")

json.dump(S, open(OUT / "hierarchical_bootstrap.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
open(OUT / "hierarchical_bootstrap.txt", "w", encoding="utf-8").write("\n".join(TXT))
