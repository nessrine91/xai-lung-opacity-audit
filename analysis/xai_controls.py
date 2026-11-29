r"""CAFM gate analysis, lung-mask quality control, explanations of negatives, reference maps and IG controls,
and zero-shot external test on VinDr-CXR.
Input: results/xai_controls, results/external_vindr. Output: outputs/analyses/xai_controls.json and .txt
Run from the repository root: python analysis/xai_controls.py
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

_ROOT = Path(__file__).resolve().parents[1]  # repository root
Q = Path(str(_ROOT / "results"))
X, O = Q / "xai_controls", Q / "external_vindr"
OUT = Path(str(_ROOT / "outputs/analyses"))
NAMES = {"hybrid_cafm": "CAFM", "cnn_cafm": "CNN-only", "swin_cafm": "Swin-only", "hybrid_cafm_nodet": "No-detection"}
lines, res = [], {}


def say(*a):
    s = " ".join(str(x) for x in a); print(s); lines.append(s)


def _midrank(x):
    j = np.argsort(x); z = x[j]; n = len(x); t = np.zeros(n); i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1; i = k
    out = np.empty(n); out[j] = t; return out


def delong(y, p1, p2):
    m, n = (y == 1).sum(), (y == 0).sum()
    preds = np.vstack([p1, p2]); order = np.r_[np.where(y == 1)[0], np.where(y == 0)[0]]
    preds = preds[:, order]
    tx = np.array([_midrank(r[:m]) for r in preds]); ty = np.array([_midrank(r[m:]) for r in preds])
    tz = np.array([_midrank(r) for r in preds])
    aucs = tz[:, :m].sum(1) / m / n - (m + 1) / 2 / n
    v01 = (tz[:, :m] - tx) / n; v10 = 1 - (tz[:, m:] - ty) / m
    cov = np.cov(v01) / m + np.cov(v10) / n
    d = aucs[0] - aucs[1]; se = np.sqrt(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1])
    return float(aucs[0]), float(aucs[1]), float(d), float(2 * stats.norm.sf(abs(d / se))), float(se)


def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); adj = np.empty_like(ps); run = 0
    for r, i in enumerate(o):
        run = max(run, (len(ps) - r) * ps[i]); adj[i] = min(1, run)
    return adj


# ---------------------------------------------------------------- 1. porte
g = json.load(open(X / "runs/hybrid_cafm/gate_summary.json"))
say("== 1. Porte CAFM (4 003 images test)")
for k, v in g["inference_control"].items():
    say(f"  {k:16s} AUC opacité {v['auc_opacity']:.4f}  macro {v['auc_macro']:.4f}  acc {v['accuracy']:.4f}")
for s, v in g["gate"].items():
    say(f"  {s}: moyenne {v['mean']:.3f} ; moyennes par canal {v['channel_mean_min']:.3f}–{v['channel_mean_max']:.3f} (ET {v['channel_mean_sd']:.3f}) ;"
        f" ET intra-image entre canaux {v['mean_within_image_sd_across_channels']:.3f} ; ET inter-images par canal {v['mean_across_image_sd_per_channel']:.3f}"
        f" (max {v['max_across_image_sd_per_channel']:.3f}) ; P1–P99 {v['percentiles_1_5_25_50_75_95_99'][0]:.3f}–{v['percentiles_1_5_25_50_75_95_99'][-1]:.3f} ;"
        f" écart max opacité−normal par canal {v['max_abs_channel_diff_opacity_vs_normal']:.3f}")
res["gate"] = g

# ---------------------------------------------------------------- 2. masques
mq = json.load(open(X / "mask_qa/mask_qa_summary.json"))
say("\n== 2. Contrôle des masques pulmonaires (test)")
for v, d in mq.items():
    say(f"  {v}: n={d['n']} fraction poumon médiane {d['lung_frac_raw_median']:.3f} (P5 {d['lung_frac_raw_p5']:.3f}) ;"
        f" un côté manquant {100*d['frac_missing_side']:.1f}% ; > 2 composantes {100*d['frac_more_than_2_components']:.1f}%")
res["mask_qa"] = mq

# ---------------------------------------------------------------- 3. faux positifs / vrais négatifs
say("\n== 3. Négatifs : faux positifs (FP) contre vrais négatifs (TN), 200 + 200 par modèle ; Mann–Whitney ; aussi AP seuls")
res["neg"] = {}
for r in ["hybrid_cafm", "cnn_cafm", "swin_cafm"]:
    d = pd.read_csv(X / f"runs/{r}/xai_neg/xai_neg_per_case.csv")
    s = json.load(open(X / f"runs/{r}/xai_neg/xai_neg_summary.json"))
    say(f"  {NAMES[r]}: négatifs {s['n_negatives']}, FP {s['n_fp']}, TN {s['n_tn']} ; échantillon FP {int((d.group=='FP').sum())} "
        f"(AP {int(((d.group=='FP')&(d.view=='AP')).sum())}), TN {int((d.group=='TN').sum())} (AP {int(((d.group=='TN')&(d.view=='AP')).sum())})")
    res["neg"][r] = {"n_negatives": s["n_negatives"], "n_fp": s["n_fp"], "n_tn": s["n_tn"]}
    for m in ["M_ig", "Fused_raw", "M_cnn", "M_trf"]:
        for e in ["energy_out_lung", "energy_border"]:
            c = f"{m}_{e}"
            if c not in d:
                continue
            a, b = d[d.group == "FP"][c], d[d.group == "TN"][c]
            aa, bb = d[(d.group == "FP") & (d.view == "AP")][c], d[(d.group == "TN") & (d.view == "AP")][c]
            p = stats.mannwhitneyu(a, b).pvalue; pa = stats.mannwhitneyu(aa, bb).pvalue
            say(f"    {c:28s} FP {a.mean():.3f}  TN {b.mean():.3f}  p={p:.1e} | AP seuls FP {aa.mean():.3f} TN {bb.mean():.3f} p={pa:.1e}")
            res["neg"][r][c] = dict(fp=a.mean(), tn=b.mean(), p=p, fp_ap=aa.mean(), tn_ap=bb.mean(), p_ap=pa)

# ---------------------------------------------------------------- 4. contrôles IG et dilatation
say("\n== 4. Contrôles d'IG (100 premiers positifs) et dilatation du masque")
C = {r: pd.read_csv(X / f"runs/{r}/xai_controls/xai_controls_per_case.csv").set_index("patientId") for r in ["hybrid_cafm", "cnn_cafm", "swin_cafm"]}
res["controls"] = {}
for r, d in C.items():
    m = d.mean(numeric_only=True)
    say(f"  {NAMES[r]}: écart de complétude relatif flou 32 pas {m.gap_blur32:.3f} -> 128 pas {m.gap_blur_hi:.3f} ; noir 32 pas {m.gap_black32:.3f} ;"
        f" part positive {m.ig_positive_share:.3f}")
    for v in ["ref", "blur_hi", "nosmooth", "signed_pos", "black"]:
        sp = f" ρ={m[f'ig_{v}_spearman_ref']:.3f}" if f"ig_{v}_spearman_ref" in m else ""
        say(f"    IG {v:10s} PG {m[f'ig_{v}_pointing_game']:.2f}  hors poumon {m[f'ig_{v}_energy_out_lung']:.3f}  boîte {m[f'ig_{v}_energy_in_box']:.3f}{sp}")
    res["controls"][r] = m.to_dict()
ref = C["hybrid_cafm"]
for r in ["cnn_cafm", "swin_cafm"]:
    d = C[r].loc[ref.index]
    for c in ["ig_ref_energy_out_lung", "ig_blur_hi_energy_out_lung", "ig_nosmooth_energy_out_lung", "ig_signed_pos_energy_out_lung",
              "ig_black_energy_out_lung", "M_ig_out_lung_d1", "M_ig_out_lung_d15", "M_ig_out_lung_d31",
              "Fused_raw_out_lung_d1", "Fused_raw_out_lung_d15", "Fused_raw_out_lung_d31"]:
        diff = d[c] - ref[c]; p = stats.wilcoxon(d[c], ref[c]).pvalue
        say(f"    {NAMES[r]} − CAFM {c:30s} {diff.mean():+.3f}  Wilcoxon p={p:.1e}")
        res["controls"][f"{r}_minus_cafm_{c}"] = dict(diff=diff.mean(), p=p)

# ---------------------------------------------------------------- 5. cartes de référence
B = pd.read_csv(X / "xai_controls_baselines.csv")
say(f"\n== 5. Cartes de référence simples (n = {len(B)} positifs) ; fraction de l'image dans les boîtes {B.box_frac.mean():.3f} "
    f"(AP {B[B.view=='AP'].box_frac.mean():.3f}, PA {B[B.view=='PA'].box_frac.mean():.3f}) ; part des boîtes dans le masque {B.box_in_lung.mean():.3f}")
res["baselines"] = {}
for k in ["uniform", "lung_uniform", "centre_gaussian", "random"]:
    mm = {c[len(k) + 1:]: B[c].mean() for c in B.columns if c.startswith(k + "_") and not (k == "uniform" and c.startswith("uniform_") is False)}
    if k == "uniform":
        mm = {c[8:]: B[c].mean() for c in B.columns if c.startswith("uniform_")}
    say(f"  {k:16s} " + "  ".join(f"{a} {b:.3f}" for a, b in mm.items()))
    res["baselines"][k] = mm

# ---------------------------------------------------------------- 6. VinDr-CXR
say("\n== 6. Test externe adulte VinDr-CXR (3 000 images, zéro-shot)")
P = {r: pd.read_csv(O / f"runs/{r}/external_vindr/predictions_vindr.csv").set_index("image_id") for r in NAMES}
S = {r: json.load(open(O / f"runs/{r}/external_vindr/external_vindr_summary.json")) for r in NAMES}
ids = P["hybrid_cafm"].index
y = (P["hybrid_cafm"].cls == 2).astype(int).values
res["vindr"] = {}
s0 = S["hybrid_cafm"]
say(f"  {s0['n']} images : {s0['n_opacity']} opacité (≥ 1 lecteur), {s0['n_normal']} normales, {s0['n_other']} autres anomalies ; "
    f"opacité confirmée par ≥ 2 lecteurs : {s0['n_opacity_2rads']}")
pv = []
for r in NAMES:
    s = S[r]
    say(f"  {NAMES[r]:13s} AUC opacité {s['auc_opacity']:.3f} [{s['ci95_auc_opacity'][0]:.3f};{s['ci95_auc_opacity'][1]:.3f}] ;"
        f" ≥ 2 lecteurs {s['auc_opacity_2rads']:.3f} ; anormal (1 − P(normal)) {s['auc_abnormal_1_minus_p_normal']:.3f}")
    res["vindr"][r] = {k: s[k] for k in ["auc_opacity", "ci95_auc_opacity", "auc_opacity_2rads", "auc_abnormal_1_minus_p_normal"]}
    res["vindr"][r]["xai_mean"] = s["xai_mean"]
for r in ["cnn_cafm", "swin_cafm", "hybrid_cafm_nodet"]:
    a1, a0, d, p, se = delong(y, P[r].loc[ids].p_2.values, P["hybrid_cafm"].p_2.values)
    pv.append(p); res["vindr"][r]["delong_vs_cafm"] = dict(diff=d, lo=d - 1.96 * se, hi=d + 1.96 * se, p=p)
for r, ph in zip(["cnn_cafm", "swin_cafm", "hybrid_cafm_nodet"], holm(pv)):
    dd = res["vindr"][r]["delong_vs_cafm"]; dd["p_holm"] = float(ph)
    say(f"  DeLong {NAMES[r]} − CAFM {dd['diff']:+.4f} [{dd['lo']:+.4f};{dd['hi']:+.4f}] p={dd['p']:.1e} Holm {ph:.1e}")
Xv = {r: pd.read_csv(O / f"runs/{r}/external_vindr/xai_vindr_per_case.csv").set_index("image_id") for r in NAMES}
say("  Explications sur 200 positifs (mêmes images pour les 4 modèles) :")
for r in NAMES:
    m = Xv[r].mean(numeric_only=True)
    say(f"    {NAMES[r]:13s} IG : PG {m.M_ig_pointing_game:.3f} boîte {m.M_ig_energy_in_box:.3f} hors poumon {m.M_ig_energy_out_lung:.3f} cadre {m.M_ig_energy_border:.3f}"
        f" | fusion non masquée : PG {m.Fused_raw_pointing_game:.3f} hors poumon {m.Fused_raw_energy_out_lung:.3f}")
r0 = Xv["hybrid_cafm"]
for r in ["cnn_cafm", "swin_cafm", "hybrid_cafm_nodet"]:
    d = Xv[r].loc[r0.index]
    for c in ["M_ig_energy_out_lung", "Fused_raw_energy_out_lung", "M_ig_energy_in_box"]:
        p = stats.wilcoxon(d[c], r0[c]).pvalue
        say(f"    {NAMES[r]} − CAFM {c:26s} {(d[c]-r0[c]).mean():+.3f} Wilcoxon p={p:.1e}")
        res["vindr"][r][f"wilcoxon_{c}"] = dict(diff=float((d[c] - r0[c]).mean()), p=float(p))

OUT.joinpath("xai_controls.txt").write_text("\n".join(lines), encoding="utf-8")
json.dump(res, open(OUT / "xai_controls.json", "w", encoding="utf-8"), indent=1, default=float)
print("\nécrit", OUT / "xai_controls.txt")
