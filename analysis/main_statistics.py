r"""Main statistics of the article (DeLong tests, paired bootstrap, McNemar, subgroups, seeds, occlusion).
Input: results/. Output: outputs/analyses/main_statistics.json
Run from the repository root: python analysis/main_statistics.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mp
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve

_ROOT = Path(__file__).resolve().parents[1]  # repository root
ROOT = _ROOT
R = ROOT / "results"
OUT = ROOT / "outputs"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
(OUT / "analyses").mkdir(exist_ok=True)
S = {}  # toutes les statistiques calculées

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 10, "axes.titleweight": "bold",
                     "savefig.dpi": 300, "savefig.bbox": "tight"})
COL = {"CAFM": "#2a6f97", "Concat": "#8e6bb0", "CNN-only": "#d1495b", "Swin-only": "#3f9c6b",
       "No-coherence": "#e0a030", "No-detection": "#6b6b6b"}
J = lambda p: json.load(open(p, encoding="utf-8"))
from probas import raw_probs
C = lambda p: raw_probs(p) if "predictions_test" in str(p) else pd.read_csv(p)

# ---------------------------------------------------------------- sources
SEED42 = {  # nom: (results, predictions, xai per case, occlusion per case)
    "CAFM": (R / "cafm_s42/results_test.txt", R / "hybrid_cafm/eval/predictions_test.txt",
             R / "cafm_s42/xai_metrics_per_case.txt", R / "cafm_s42_extra/occlusion/occlusion_test.txt"),
    "Concat": (R / "ablations/concat/results_test.txt", R / "ablations/concat/predictions_test.txt",
               R / "ablations/concat/xai_metrics_per_case.txt", R / "occlusion_ablations/hybrid_concat/occlusion_test.txt"),
    "CNN-only": (R / "ablations/cnn/results_test.txt", R / "ablations/cnn/predictions_test.txt",
                 R / "ablations/cnn/xai_metrics_per_case.txt", R / "occlusion_ablations/cnn_cafm/occlusion_test.txt"),
    "Swin-only": (R / "ablations/swin/results_test.txt", R / "ablations/swin/predictions_test.txt",
                  R / "ablations/swin/xai_metrics_per_case.txt", R / "occlusion_ablations/swin_cafm/occlusion_test.txt"),
    "No-coherence": (R / "ablations/nocoh/results_test.txt", R / "ablations/nocoh/predictions_test.txt",
                     R / "ablations/nocoh/xai_metrics_per_case.txt", R / "occlusion_ablations/hybrid_nocoh/occlusion_test.txt"),
    "No-detection": (R / "ablations/nodet/results_test.txt", R / "ablations/nodet/predictions_test.txt",
                     R / "ablations/nodet/xai_metrics_per_case.txt", R / "occlusion_ablations/hybrid_cafm_nodet/occlusion_test.txt"),
}
SEEDCFG = {"CAFM": "cafm", "CNN-only": "cnn", "Swin-only": "swin", "No-detection": "nodet"}


def seed_files(model, seed):
    if seed == 42:
        r, p, x, o = SEED42[model]
        return r, p, x, o
    d = R / "seeds" / f"{SEEDCFG[model]}_s{seed}"
    return d / "results_test.txt", d / "predictions_test.txt", d / "xai_metrics_per_case.txt", d / "occlusion_test.txt"


# ---------------------------------------------------------------- DeLong apparié
def _midrank(x):
    j = np.argsort(x); z = x[j]; n = len(x); t = np.zeros(n); i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1; i = k
    out = np.empty(n); out[j] = t; return out


def delong(y, p1, p2):
    pos, neg = p1[y == 1], p1[y == 0]
    m, n = (y == 1).sum(), (y == 0).sum()
    preds = np.vstack([p1, p2]); order = np.r_[np.where(y == 1)[0], np.where(y == 0)[0]]
    preds = preds[:, order]
    tx = np.array([_midrank(r[:m]) for r in preds]); ty = np.array([_midrank(r[m:]) for r in preds])
    tz = np.array([_midrank(r) for r in preds])
    aucs = tz[:, :m].sum(1) / m / n - (m + 1) / 2 / n
    v01 = (tz[:, :m] - tx) / n; v10 = 1 - (tz[:, m:] - ty) / m
    cov = np.cov(v01) / m + np.cov(v10) / n
    d = aucs[0] - aucs[1]; var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    z = d / np.sqrt(var); return float(aucs[0]), float(aucs[1]), float(d), float(2 * stats.norm.sf(abs(z))), float(np.sqrt(var))


def holm(ps):
    ps = np.asarray(ps); o = np.argsort(ps); adj = np.empty_like(ps); run = 0
    for r, i in enumerate(o):
        run = max(run, (len(ps) - r) * ps[i]); adj[i] = min(1, run)
    return adj


def boot_auc_diff(y, a, b, B=2000, seed=0):
    rng = np.random.default_rng(seed); d = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        d.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]))
    d = np.array(d); return float(np.mean(d)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), float(2 * min((d <= 0).mean(), (d >= 0).mean()))


# =============================================================== 1. Classification seed 42
res42 = {k: J(v[0]) for k, v in SEED42.items()}
pred42 = {k: C(v[1]).sort_values("patientId").reset_index(drop=True) for k, v in SEED42.items()}
ids = pred42["CAFM"].patientId.values
assert all((p.patientId.values == ids).all() for p in pred42.values())
yop = (pred42["CAFM"].y.values == 2).astype(int)
S["auc_check_cafm_predfile"] = roc_auc_score(yop, pred42["CAFM"].p_2)
dl = {}
for k in SEED42:
    if k == "CAFM":
        continue
    a1, a2, d, p, se = delong(yop, pred42[k].p_2.values, pred42["CAFM"].p_2.values)
    dl[k] = dict(auc_model=a1, auc_cafm=a2, diff=d, p=p, ci=[d - 1.96 * se, d + 1.96 * se])
adj = holm([v["p"] for v in dl.values()])
for (k, v), a in zip(dl.items(), adj):
    v["p_holm"] = float(a)
S["delong_opacity_vs_cafm_seed42"] = dl
S["table_seed42"] = {k: dict(auc_macro=r["classification"]["auc_macro"], ci=r["ci95_auc_macro"],
                            auc_op=r["classification"]["auc_opacity_vs_rest"], f1=r["classification"]["f1_macro"],
                            bal_acc=r["classification"]["balanced_acc"], sens=r["classification"]["sensitivity"],
                            spec=r["classification"]["specificity"], ece_b=r["calibration"]["ece_before"],
                            ece_a=r["calibration"]["ece_after"], T=r["calibration"]["T"], brier=r["calibration"]["brier_opacity"],
                            rsna=r.get("detection", {}).get("rsna_test"), map50=r.get("detection", {}).get("mAP_50"),
                            map5095=r.get("detection", {}).get("mAP_50_95"),
                            ap_cls=r["classification"]["ap_per_class"], auc_cls=r["classification"]["auc_per_class"],
                            auc_AP=r["subgroups"]["view=AP"]["auc"], auc_PA=r["subgroups"]["view=PA"]["auc"])
                       for k, r in res42.items()}

# =============================================================== 2. Graines
seeds = [42, 1, 2]
SD = {}
for m in SEEDCFG:
    rows = []
    for s in seeds:
        rf, pf, xf, of = seed_files(m, s)
        r, x, o = J(rf), C(xf), C(of)
        yb = o.y.values
        rows.append(dict(seed=s, run=r["run"], auc_macro=r["classification"]["auc_macro"],
                         auc_op=r["classification"]["auc_opacity_vs_rest"], f1=r["classification"]["f1_macro"],
                         rsna=r.get("detection", {}).get("rsna_test"),
                         pg_fused=x.Fused_CAM_pointing_game.mean(), pg_ig=x.M_ig_pointing_game.mean(),
                         ig_out=x.M_ig_energy_out_lung.mean(), ig_in=x.M_ig_energy_in_box.mean(),
                         auc_orig=roc_auc_score(yb, o.p_original), auc_lungs_hidden=roc_auc_score(yb, o.p_poumons_caches),
                         auc_context_hidden=roc_auc_score(yb, o.p_contexte_cache),
                         ap_pa_gap=o[o.view == "AP"].p_original.mean() - o[o.view == "PA"].p_original.mean(),
                         ap_pa_gap_neg=o[(o.view == "AP") & (o.y == 0)].p_original.mean() - o[(o.view == "PA") & (o.y == 0)].p_original.mean()))
    SD[m] = pd.DataFrame(rows)
S["seeds"] = {m: d.to_dict("records") for m, d in SD.items()}
S["seeds_mean_sd"] = {m: {c: [float(d[c].mean()), float(d[c].std(ddof=1))] for c in d.columns if c not in ("seed", "run") and d[c].notna().all()}
                      for m, d in SD.items()}

# tests appariés par graine (mêmes patients)
paired = {"lungs_hidden_nodet_minus_cafm": [], "ig_out_swin_minus_cafm": [], "ig_out_cnn_minus_cafm": []}
for s in seeds:
    oc, on = C(seed_files("CAFM", s)[3]).sort_values("patientId"), C(seed_files("No-detection", s)[3]).sort_values("patientId")
    assert (oc.patientId.values == on.patientId.values).all()
    paired["lungs_hidden_nodet_minus_cafm"].append(dict(seed=s, **dict(zip(["diff", "lo", "hi", "p"],
        boot_auc_diff(oc.y.values, on.p_poumons_caches.values, oc.p_poumons_caches.values, B=1000)))))
    xc = C(seed_files("CAFM", s)[2]).set_index("patientId")
    for m, key in (("Swin-only", "ig_out_swin_minus_cafm"), ("CNN-only", "ig_out_cnn_minus_cafm")):
        xm = C(seed_files(m, s)[2]).set_index("patientId")
        common = xc.index.intersection(xm.index)
        a, b = xm.loc[common, "M_ig_energy_out_lung"], xc.loc[common, "M_ig_energy_out_lung"]
        paired[key].append(dict(seed=s, n=len(common), diff=float((a - b).mean()), p=float(stats.wilcoxon(a, b).pvalue)))
S["paired_by_seed"] = paired

# =============================================================== 3. Occlusion CAFM détaillée
oc = C(SEED42["CAFM"][3])
S["occlusion_cafm"] = {v: {c: float(roc_auc_score(g.y, g[f"p_{c}"])) for c in ("original", "poumons_caches", "contexte_cache", "cadre_cache")}
                       for v, g in [("all", oc), ("AP", oc[oc.view == "AP"]), ("PA", oc[oc.view == "PA"])]}
S["view_only_auc"] = float(roc_auc_score(oc.y, (oc.view == "AP").astype(int)))
S["occlusion_all_models_seed42"] = {}
for m, v in SEED42.items():
    o = C(v[3])
    S["occlusion_all_models_seed42"][m] = {c: float(roc_auc_score(o.y, o[f"p_{c}"])) for c in ("original", "poumons_caches", "contexte_cache", "cadre_cache")}
    o_neg = o[o.y == 0]
    S["occlusion_all_models_seed42"][m]["gap_neg_orig"] = float(o_neg[o_neg.view == "AP"].p_original.mean() - o_neg[o_neg.view == "PA"].p_original.mean())
    S["occlusion_all_models_seed42"][m]["gap_neg_ctx"] = float(o_neg[o_neg.view == "AP"].p_contexte_cache.mean() - o_neg[o_neg.view == "PA"].p_contexte_cache.mean())

# =============================================================== 4. XAI seed 42 (toutes les méthodes du CAFM)
xc = C(SEED42["CAFM"][2])
meth = [("M_trf_gc", "Grad-CAM (Swin)"), ("M_cnn", "Grad-CAM++ (CNN)"), ("M_trf", "HiResCAM (Swin)"),
        ("M_ig", "Integrated Gradients"), ("Fused_raw", "Fused-CAM (no mask)"), ("Fused_CAM", "Fused-CAM")]
S["xai_methods_cafm"] = {lab: {k: float(xc[f"{m}_{k}"].mean()) for k in ("pointing_game", "iou", "dice", "energy_in_box", "energy_out_lung", "energy_border", "deletion", "insertion") if f"{m}_{k}" in xc}
                        for m, lab in meth}
S["xai_n_by_view"] = xc.view.value_counts().to_dict()
alpha = C(R / "hybrid_cafm/xai/alpha_test.txt")
S["alpha_by_class"] = alpha.groupby("cls").alpha.agg(["mean", "std"]).to_dict("index")
S["alpha_overall"] = [float(alpha.alpha.mean()), float(alpha.alpha.std()), float(alpha.alpha.min()), float(alpha.alpha.max())]
# McNemar masque : Fused raw vs Fused_CAM pointing game
a, b = xc.Fused_raw_pointing_game.values.astype(int), xc.Fused_CAM_pointing_game.values.astype(int)
n01, n10 = int(((a == 0) & (b == 1)).sum()), int(((a == 1) & (b == 0)).sum())
S["mcnemar_mask"] = dict(n01=n01, n10=n10, p=float(stats.binomtest(min(n01, n10), n01 + n10, 0.5).pvalue))
a = xc.Fused_raw_pointing_game.values.astype(int); b = xc.M_trf_pointing_game.values.astype(int)
n01, n10 = int(((a == 0) & (b == 1)).sum()), int(((a == 1) & (b == 0)).sum())
S["mcnemar_rawfused_vs_hirescam"] = dict(n01=n01, n10=n10, p=float(stats.binomtest(min(n01, n10), n01 + n10, 0.5).pvalue))

# sous-groupes
S["subgroups_cafm"] = res42["CAFM"]["subgroups"]
json.dump(S, open(OUT / "analyses/main_statistics.json", "w"), indent=2, default=float)

print("written", OUT / "analyses/main_statistics.json")
