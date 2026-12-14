r"""Complementary analyses used in the revised manuscript: lung-mask quality flags, view-stratified confusion between the
two abnormal classes, training dynamics of the 14 runs, VinDr-CXR subgroups, ranking stability across seeds and the
sensitivity of the TOST equivalence results to the margin.
Output: outputs/analyses/reviewer_analyses.txt and .json
Run from the repository root: python analysis/reviewer_analyses.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, mannwhitneyu
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from probas import raw_probs  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
OUT = ROOT / "outputs" / "analyses"
LOG, RES = [], {}


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LOG.append(s)


split = pd.read_csv(R / "splits.txt")
qa = pd.read_csv(R / "xai_controls/mask_qa/mask_qa_test.csv")

# ---------------------------------------------------------------- A. lung-mask quality
say("=== A. Lung-mask quality and attribution / occlusion ===")
p5 = qa.groupby("view").lung_frac_raw.quantile(0.05)
qa["small"] = qa.lung_frac_raw < qa.view.map(p5)
qa["flag"] = qa.missing_side | (qa.n_components > 2) | qa.small
say("flagged test images:", int(qa.flag.sum()), "/", len(qa), "| by view", qa.groupby("view").flag.mean().round(3).to_dict(),
    "| by class", qa.groupby("cls").flag.mean().round(3).to_dict())
RES["mask_flag"] = {"n": int(qa.flag.sum()), "N": len(qa), "by_view": qa.groupby("view").flag.mean().to_dict(),
                    "by_cls": qa.groupby("cls").flag.mean().to_dict()}
X = {m: pd.read_csv(R / f"meanfill_xai902/{d}/xai_metrics_per_case.txt") for m, d in
     [("CAFM", "hybrid_cafm"), ("CNN-only", "cnn_cafm"), ("Swin-only", "swin_cafm")]}
fl = set(qa.patientId[qa.flag])
RES["mask_ig"] = {}
for sub, keep in [("all", lambda d: d), ("excl. flagged", lambda d: d[~d.patientId.isin(fl)])]:
    row = {m: float(keep(d).M_ig_energy_out_lung.mean()) for m, d in X.items()}
    a = keep(X["Swin-only"]).set_index("patientId").M_ig_energy_out_lung
    b = keep(X["CAFM"]).set_index("patientId").M_ig_energy_out_lung
    i = a.index.intersection(b.index)
    dlt, p = float((a[i] - b[i]).mean()), float(wilcoxon(a[i], b[i]).pvalue)
    say(f"  IG out-lung {sub:14s} n={len(i)}", {k: round(v, 3) for k, v in row.items()}, f"Swin−CAFM {dlt:+.3f} p={p:.1e}")
    RES["mask_ig"][sub] = dict(row, n=len(i), swin_minus_cafm=dlt, p=p)
# lungs occluded: opacity AUC, all images / without flagged masks
RES["mask_occ"] = {}
for lab, f in [("blur", R / "cafm_s42_extra/occlusion/occlusion_test.txt"), ("mean fill", R / "meanfill_xai902/hybrid_cafm/occlusion_test.txt")]:
    o = pd.read_csv(f)
    for sub, d in [("all", o), ("excl. flagged", o[~o.patientId.isin(fl)])]:
        auc_o, auc_l = roc_auc_score(d.y, d.p_original), roc_auc_score(d.y, d.p_poumons_caches)
        view = roc_auc_score(d.y, (d.view == "AP").astype(int))
        say(f"  CAFM occlusion {lab:9s} {sub:14s} n={len(d)} AUC orig {auc_o:.3f} lungs occluded {auc_l:.3f} view-only {view:.3f}")
        RES["mask_occ"][f"{lab}|{sub}"] = dict(n=len(d), auc_orig=auc_o, auc_lungs=auc_l, view_only=view)

# ---------------------------------------------------------------- B. confusion between the abnormal classes
say("\n=== B. Not normal <-> Lung opacity confusion, CAFM seed 42, raw probabilities ===")
pr = raw_probs(R / "hybrid_cafm/eval/predictions_test.txt")
pr["pred"] = pr[["p_0", "p_1", "p_2"]].values.argmax(1)
pr = pr.merge(split[["patientId", "view", "sex", "age", "age_bin"]], on="patientId")
RES["confusion"] = {}
for c, other, name in [(1, 2, "Not normal -> opacity"), (2, 1, "Opacity -> not normal")]:
    d = pr[pr.y == c]
    tot = float((d.pred == other).mean())
    byv = d.groupby("view").apply(lambda g: (g.pred == other).mean()).round(3).to_dict()
    bya = d.groupby("age_bin").apply(lambda g: (g.pred == other).mean()).round(3).to_dict()
    bys = d.groupby("sex").apply(lambda g: (g.pred == other).mean()).round(3).to_dict()
    nv = d.view.value_counts().to_dict()
    say(f"  {name}: {tot:.3f} (n={len(d)}) | view {byv} n {nv} | age {bya} | sex {bys}")
    RES["confusion"][name] = dict(rate=tot, n=len(d), view=byv, view_n=nv, age=bya, sex=bys)
# opacity probability among abnormal patients without opacity: AP vs PA
d = pr[pr.y == 1]
say("  P(opacity) among Not-normal: AP median %.3f, PA median %.3f, MWU p=%.1e" % (
    d[d.view == "AP"].p_2.median(), d[d.view == "PA"].p_2.median(), mannwhitneyu(d[d.view == "AP"].p_2, d[d.view == "PA"].p_2).pvalue))
# AP fraction of each class
comp = pr.groupby("y").view.apply(lambda v: (v == "AP").mean()).round(3).to_dict()
say("  fraction AP by true class (0 normal, 1 not normal, 2 opacity):", comp)
RES["ap_frac_by_class"] = comp

# ---------------------------------------------------------------- C. training dynamics
say("\n=== C. Training dynamics, all 14 runs ===")
H = {"CAFM s42": R / "history_hybrid_cafm.csv", "Concat s42": R / "ablations/concat/history.txt",
     "CNN-only s42": R / "ablations/cnn/history.txt", "Swin-only s42": R / "ablations/swin/history.txt",
     "No coherence s42": R / "ablations/nocoh/history.txt", "No detection s42": R / "ablations/nodet/history.txt"}
for cfg, nm in [("cafm", "CAFM"), ("cnn", "CNN-only"), ("swin", "Swin-only"), ("nodet", "No detection")]:
    for s in (1, 2):
        H[f"{nm} s{s}"] = R / f"seeds/{cfg}_s{s}/history.txt"
RES["training"] = {}
for k, f in H.items():
    h = pd.read_csv(f)
    b = int(h.auc_macro.idxmax())
    r = dict(epochs=len(h), best_auc_epoch=int(h.epoch[b]), best_auc=float(h.auc_macro[b]), last_auc=float(h.auc_macro.iloc[-1]),
             loss_at_best=float(h.loss[b]), loss_last=float(h.loss.iloc[-1]), auc_ep0=float(h.auc_macro.iloc[0]),
             min_per_epoch=float(h.minutes.mean()))
    r["loss_drop_after_best_pct"] = 100 * (r["loss_at_best"] - r["loss_last"]) / r["loss_at_best"]
    RES["training"][k] = r
    say(f"  {k:17s} epochs {r['epochs']:2d} | AUC ep0 {r['auc_ep0']:.3f} peak {r['best_auc']:.3f} @ep{r['best_auc_epoch']} "
        f"last {r['last_auc']:.3f} | train loss {r['loss_at_best']:.3f} -> {r['loss_last']:.3f} ({r['loss_drop_after_best_pct']:.0f}% lower)")

# ---------------------------------------------------------------- D. VinDr-CXR subgroups
say("\n=== D. VinDr-CXR subgroups ===")
RES["vindr"] = {}
for nm, d in [("CAFM", "hybrid_cafm"), ("CNN-only", "cnn_cafm"), ("Swin-only", "swin_cafm"), ("No detection", "hybrid_cafm_nodet")]:
    f = R / f"external_vindr/runs/{d}/external_vindr/predictions_vindr.csv"
    if not f.exists():
        say("  missing", nm)
        continue
    v = pd.read_csv(f)
    v = v[v.ok]
    pos = v.n_rads_opacity > 0
    neg_nf, neg_ab = v[(~pos) & (v.cls == 0)], v[(~pos) & (v.cls != 0)]
    P = v[pos]
    r = {"auc_all": roc_auc_score(pos, v.p_2),
         "auc_pos1_vs_neg": roc_auc_score(np.r_[np.ones((P.n_rads_opacity == 1).sum()), np.zeros((~pos).sum())],
                                          np.r_[P[P.n_rads_opacity == 1].p_2, v[~pos].p_2]),
         "auc_pos_vs_nofinding": roc_auc_score(np.r_[np.ones(len(P)), np.zeros(len(neg_nf))], np.r_[P.p_2, neg_nf.p_2]),
         "auc_pos_vs_otherabn": roc_auc_score(np.r_[np.ones(len(P)), np.zeros(len(neg_ab))], np.r_[P.p_2, neg_ab.p_2]),
         "mean_p_pos": float(P.p_2.mean()), "mean_p_nofinding": float(neg_nf.p_2.mean()), "mean_p_otherabn": float(neg_ab.p_2.mean()),
         "sens_at_spec90": None}
    thr = np.quantile(v[~pos].p_2, 0.90)
    r["sens_at_spec90"] = float((P.p_2 > thr).mean())
    # native image size
    if {"H", "W"} <= set(v.columns):  # image size is not included in the released prediction files
        big = v.H * v.W > np.median(v.H * v.W)
        r["auc_large_img"] = roc_auc_score(pos[big], v.p_2[big])
        r["auc_small_img"] = roc_auc_score(pos[~big], v.p_2[~big])
    else:
        r["auc_large_img"] = r["auc_small_img"] = float("nan")
    RES["vindr"][nm] = r
    say(f"  {nm:12s} AUC all {r['auc_all']:.3f} | 1-reader pos {r['auc_pos1_vs_neg']:.3f} | vs No finding {r['auc_pos_vs_nofinding']:.3f} "
        f"| vs other abn {r['auc_pos_vs_otherabn']:.3f} | sens@spec0.90 {r['sens_at_spec90']:.3f} | mean p pos {r['mean_p_pos']:.3f} "
        f"nf {r['mean_p_nofinding']:.3f} abn {r['mean_p_otherabn']:.3f} | large/small img {r['auc_large_img']:.3f}/{r['auc_small_img']:.3f}")
say("  n positives by number of readers:", v[pos].n_rads_opacity.value_counts().sort_index().to_dict(),
    "| negatives no finding / other abn:", len(neg_nf), len(neg_ab))

# ---------------------------------------------------------------- E. ranking across seeds
say("\n=== E. Ranking stability across seeds ===")
seed_auc = {}
for nm, s42, cfg in [("CAFM", R / "hybrid_cafm/eval/results_test.txt", "cafm"), ("CNN-only", R / "ablations/cnn/results_test.txt", "cnn"),
                     ("Swin-only", R / "ablations/swin/results_test.txt", "swin"), ("No detection", R / "ablations/nodet/results_test.txt", "nodet")]:
    fs = [s42] + [R / f"seeds/{cfg}_s{s}/results_test.txt" for s in (1, 2)]
    seed_auc[nm] = [json.load(open(f))["classification"]["auc_macro"] for f in fs if f.exists()]
for i, s in enumerate((42, 1, 2)):
    order = sorted(seed_auc, key=lambda m: -seed_auc[m][i])
    say(f"  seed {s}: ranking", " > ".join(f"{m} {seed_auc[m][i]:.4f}" for m in order))
rng = {m: (min(a), max(a)) for m, a in seed_auc.items()}
say("  per-model range over seeds:", {m: f"{a:.4f}-{b:.4f}" for m, (a, b) in rng.items()})
RES["seed_auc"] = seed_auc

# ---------------------------------------------------------------- F. TOST: sensitivity to the margin
say("\n=== F. TOST equivalence: sensitivity to the margin ===")
from scipy.stats import norm  # noqa: E402

tost = json.load(open(OUT / "tost_auc.json"))["resultats"]
RES["tost_margins"] = {}
for m in (0.005, 0.0075, 0.01, 0.015, 0.02):
    p = np.array([max(norm.sf((r["diff"] + m) / r["se"]), norm.sf((m - r["diff"]) / r["se"])) for r in tost])
    o = np.argsort(p)
    holm = np.empty_like(p)
    holm[o] = np.minimum(1, np.maximum.accumulate(p[o] * (len(p) - np.arange(len(p)))))
    eq = [f"{r['modele']} s{r['seed']}" for r, h in zip(tost, holm) if h < 0.05]
    RES["tost_margins"][m] = len(eq)
    say(f"  margin ±{m}: equivalent (Holm p<0.05) in {len(eq)}/{len(tost)}:", ", ".join(eq))

OUT.joinpath("reviewer_analyses.txt").write_text("\n".join(LOG), encoding="utf-8")
json.dump(RES, open(OUT / "reviewer_analyses.json", "w"), indent=1, default=float)
