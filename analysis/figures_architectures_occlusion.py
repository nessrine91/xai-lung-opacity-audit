r"""Figures F_model, F_architectures and F_occlusion.
Inputs: results/, outputs/analyses/controls.json and hierarchical_bootstrap.json
Run from the repository root: python analysis/figures_architectures_occlusion.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from probas import raw_probs

_ROOT = Path(__file__).resolve().parents[1]  # repository root
R = Path(str(_ROOT / "results"))
FIG = Path(str(_ROOT / "outputs/figures"))
REV = json.load(open(str(_ROOT / "outputs/analyses/controls.json"), encoding="utf-8"))
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left"})
COL = {"CAFM": "#2a6f97", "Concat": "#8d99ae", "CNN-only": "#d1495b", "Swin-only": "#3f9c6b", "No-coherence": "#b5838d", "No-detection": "#e9a23b"}
LAB = {"CAFM": "CAFM", "Concat": "Concat.", "CNN-only": "CNN-only", "Swin-only": "Swin-only", "No-coherence": "No coh.", "No-detection": "No det."}
SEED42 = {"CAFM": ("hybrid_cafm/eval", "cafm_s42", "cafm_s42_extra/occlusion"),
          "Concat": ("ablations/concat", "ablations/concat", "occlusion_ablations/hybrid_concat"),
          "CNN-only": ("ablations/cnn", "ablations/cnn", "occlusion_ablations/cnn_cafm"),
          "Swin-only": ("ablations/swin", "ablations/swin", "occlusion_ablations/swin_cafm"),
          "No-coherence": ("ablations/nocoh", "ablations/nocoh", "occlusion_ablations/hybrid_nocoh"),
          "No-detection": ("ablations/nodet", "ablations/nodet", "occlusion_ablations/hybrid_cafm_nodet")}
SEEDCFG = {"CAFM": "cafm", "CNN-only": "cnn", "Swin-only": "swin", "No-detection": "nodet"}
MEANFILL = {"CAFM": "hybrid_cafm", "Concat": "hybrid_concat", "CNN-only": "cnn_cafm", "Swin-only": "swin_cafm",
            "No-coherence": "hybrid_nocoh", "No-detection": "hybrid_cafm_nodet"}
splits = pd.read_csv(R / "splits.txt")[["patientId", "cls"]]


def paths(m, s):
    if s == 42:
        p, x, o = SEED42[m]
        return R / p / "predictions_test.txt", R / x / "xai_metrics_per_case.txt", R / o / "occlusion_test.txt"
    d = R / "seeds" / f"{SEEDCFG[m]}_s{s}"
    return d / "predictions_test.txt", d / "xai_metrics_per_case.txt", d / "occlusion_test.txt"


def macro(pf):
    p = raw_probs(pf)
    return np.mean([roc_auc_score(p.y == k, p[f"p_{k}"]) for k in range(3)])


# =============================================================== F_architectures
rows = []
for m in SEED42:
    for s in ((42, 1, 2) if m in SEEDCFG else (42,)):
        pf, xf, of = paths(m, s)
        o = pd.read_csv(of)
        rows.append(dict(model=m, seed=s, macro=macro(pf), ig=pd.read_csv(xf).M_ig_energy_out_lung.mean(),
                         lungs=roc_auc_score(o.y, o.p_poumons_caches)))
df = pd.DataFrame(rows)
df.to_csv(Path(str(_ROOT / "outputs/analyses")) / "figure_architectures_points.csv", index=False)
# IC hiérarchiques avec patients partagés entre graines (hierarchical_bootstrap.py)
H = {m: {k: dict(mean=v["mean"], ci=v["ci_combined"]) for k, v in d.items() if isinstance(v, dict)}
     for m, d in json.load(open(str(_ROOT / "outputs/analyses/hierarchical_bootstrap.json"), encoding="utf-8"))["A"].items()}
panels = [("macro", "auc_macro", "(a) Macro-AUC", (0.880, 0.905)), ("ig", "ig_out_lung", "(b) IG energy outside the lungs ↓", (0.15, 0.45)),
          ("lungs", "auc_lungs_hidden", "(c) Opacity AUC, lungs blurred ↓", (0.5, 0.78))]
order = ["CAFM", "Concat", "CNN-only", "Swin-only", "No-coherence", "No-detection"]
fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
rng = np.random.default_rng(1)
for ax, (col, hk, title, lim) in zip(axs, panels):
    for i, m in enumerate(order):
        d = df[df.model == m]
        ax.scatter(i + rng.uniform(-0.08, 0.08, len(d)), d[col], s=22, color=COL[m], alpha=0.85, zorder=3,
                   facecolors=COL[m] if m in SEEDCFG else "white", edgecolors=COL[m])
        if m in H:
            h = H[m][hk]
            ax.errorbar(i + 0.25, h["mean"], yerr=[[h["mean"] - h["ci"][0]], [h["ci"][1] - h["mean"]]], fmt="D", ms=5,
                        color=COL[m], capsize=3, lw=1.2, zorder=4)
    if col == "lungs":
        ax.axhline(0.703, ls="--", color="#555", lw=1); ax.text(4.0, 0.708, "view only", ha="center", va="bottom", fontsize=8, color="#555")
    ax.set_xticks(range(len(order)), [LAB[m] for m in order], rotation=30, ha="right"); ax.set_ylim(*lim); ax.set_title(title)
axs[0].text(0.02, 0.03, "filled dots: seeds 42, 1, 2 · hollow: seed 42 only\ndiamond: mean with hierarchical 95% CI",
            transform=axs[0].transAxes, fontsize=7.5, color="#444")
fig.tight_layout(); fig.savefig(FIG / "F_architectures.png", dpi=300, bbox_inches="tight", facecolor="white"); plt.close(fig)
print("écrit F_architectures.png")

# =============================================================== F_occlusion
# flou, remplissage par la moyenne de l'image, intensité fixe (notebook_q1_occ2) ; dilatation 31 px en losanges (c)
Q2 = R / "occlusion_fixed_dil31" / "runs"
occ_b = {m: pd.read_csv(paths(m, 42)[2]).merge(splits, on="patientId") for m in SEED42}
occ_m = {m: pd.read_csv(R / "meanfill_xai902" / r / "occlusion_test.txt").merge(splits, on="patientId") for m, r in MEANFILL.items()}
occ_f = {m: pd.read_csv(Q2 / r / "occlusion_fixed" / "occlusion_test.csv").merge(splits, on="patientId") for m, r in MEANFILL.items()}
occ_31 = {m: pd.read_csv(Q2 / MEANFILL[m] / "occlusion_mean_dil31" / "occlusion_test.csv").merge(splits, on="patientId")
          for m in ("CAFM", "CNN-only", "Swin-only", "No-detection")}
FILLS = [("blurred", "blur", "#c6d7e6"), ("filled with its mean", "mean", "#5b8db8"), ("fixed intensity", "fixed", "#173f5f")]
COND = [("original", "Original"), ("poumons_caches", "Lungs\noccluded"), ("contexte_cache", "Context\noccluded"), ("cadre_cache", "Frame\noccluded")]
boot = np.random.default_rng(0)


def auc_ci(o, c, B=400):
    y, p = o.y.values, o[f"p_{c}"].values
    v = []
    for _ in range(B):
        i = boot.integers(0, len(y), len(y))
        v.append(roc_auc_score(y[i], p[i]))
    return roc_auc_score(y, p), np.percentile(v, [2.5, 97.5])


def gap(o, c, sel):
    g = o[sel(o)]
    return g[g.view == "AP"][f"p_{c}"].mean() - g[g.view == "PA"][f"p_{c}"].mean()


SETS = [occ_b, occ_m, occ_f]
fig, axs = plt.subplots(2, 2, figsize=(12.5, 7.6))
w = 0.27
a = axs[0, 0]
for j, ((lab, _, colr), D) in enumerate(zip(FILLS, SETS)):
    vals = [auc_ci(D["CAFM"], c) for c, _ in COND]
    a.bar(np.arange(4) + (j - 1) * w, [v[0] for v in vals], w, color=colr, label=f"region {lab}",
          yerr=[[v[0] - v[1][0] for v in vals], [v[1][1] - v[0] for v in vals]], capsize=2, error_kw=dict(lw=0.8))
a.axhline(0.703, ls="--", color="#555", lw=1); a.text(1.0, 0.712, "view only (0.703)", ha="center", fontsize=8, color="#555")
a.axhline(0.5, ls=":", color="#999", lw=1)
a.set_xticks(range(4), [l for _, l in COND]); a.set_ylim(0.4, 1.03); a.set_ylabel("Opacity AUC"); a.set_title("(a) CAFM: opacity AUC by occluded region")
a.legend(frameon=False, fontsize=8, loc="upper center", ncol=3)
a = axs[0, 1]
grp = [("without opacity", lambda o: o.cls != 2), ("normal only", lambda o: o.cls == 0)]
xs = np.arange(4)
for j, ((_, lab, colr), D) in enumerate(zip(FILLS, SETS)):
    for k, (gl, sel) in enumerate(grp):
        v = [gap(D["CAFM"], c, sel) for c, _ in COND]
        a.bar(xs + (3 * k + j - 2.5) * 0.13, v, 0.13, color=colr, hatch="" if k == 0 else "///", edgecolor="white" if k == 0 else "#333",
              lw=0.3, label=f"{gl}, {lab}")
a.axhline(0, color="#333", lw=0.8)
a.set_xticks(range(4), [l for _, l in COND]); a.set_ylabel("AP − PA mean opacity probability")
a.set_title("(b) CAFM: AP − PA difference without opacity and in normals"); a.set_ylim(-0.05, 0.2)
a.legend(frameon=False, fontsize=7, ncol=2, loc="upper right")
a = axs[1, 0]
x = np.arange(6)
for j, ((lab, _, colr), D) in enumerate(zip(FILLS, SETS)):
    if j == 0:
        a.bar(x + (j - 1) * w, [roc_auc_score(D[m].y, D[m].p_poumons_caches) for m in order], w, color=colr, label=f"lungs {lab}")
    else:
        cis = [auc_ci(D[m], "poumons_caches") for m in order]
        a.bar(x + (j - 1) * w, [c[0] for c in cis], w, color=colr, label=f"lungs {lab}",
              yerr=[[c[0] - c[1][0] for c in cis], [c[1][1] - c[0] for c in cis]], capsize=2, error_kw=dict(lw=0.8))
xi = [order.index(m) for m in occ_31]
a.scatter(xi, [roc_auc_score(occ_31[m].y, occ_31[m].p_poumons_caches) for m in occ_31], marker="D", s=26, color="#e9a23b",
          edgecolor="#333", lw=0.6, zorder=5, label="mean fill, dilation radius 15 px")
a.axhline(0.703, ls="--", color="#555", lw=1); a.axhline(0.5, ls=":", color="#999", lw=1)
a.text(-0.45, 0.708, "view only (0.703)", fontsize=8, color="#555", va="bottom")
a.set_xticks(x, [LAB[m] for m in order]); a.set_ylim(0.35, 0.82); a.set_ylabel("Opacity AUC, lungs occluded ↓")
a.set_title("(c) Lungs occluded, six configurations (seed 42)"); a.legend(frameon=False, fontsize=7.5, loc="upper left", ncol=2)
a = axs[1, 1]
loss = lambda o: roc_auc_score(o.y, o.p_original) - roc_auc_score(o.y, o.p_contexte_cache)
for j, ((lab, _, colr), D) in enumerate(zip(FILLS, SETS)):
    a.bar(x + (j - 1) * w, [loss(D[m]) for m in order], w, color=colr, label=f"context {lab}")
a.axhline(0, color="#333", lw=0.8); a.set_ylim(-0.002, 0.022)
a.set_xticks(x, [LAB[m] for m in order]); a.set_ylabel("AUC loss"); a.set_title("(d) Context occluded: AUC loss (seed 42)")
a.legend(frameon=False, fontsize=8, loc="upper right")
fig.tight_layout(); fig.savefig(FIG / "F_occlusion.png", dpi=300, bbox_inches="tight", facecolor="white"); plt.close(fig)
print("écrit F_occlusion.png")

# =============================================================== F_model (architecture simplifiée)
fig, ax = plt.subplots(figsize=(11, 4.2)); ax.set_xlim(0, 11.1); ax.set_ylim(-0.3, 4.2); ax.axis("off")


def box(x, y, w_, h, t, fc, ec, fs=9, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w_, h, boxstyle="round,pad=0.03,rounding_size=0.08", fc=fc, ec=ec, lw=1.3))
    ax.text(x + w_ / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal")


def arrow(x1, y1, x2, y2):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color="#444", lw=1.2))


box(0.1, 1.55, 1.5, 1.1, "Chest radiograph\n512 × 512\n(CLAHE)", "#f2f2f2", "#777")
box(2.1, 2.55, 2.2, 1.1, "CNN branch\nEfficientNetV2-S\nC3 · C4 · C5", "#fbe3e6", "#d1495b", bold=False)
box(2.1, 0.55, 2.2, 1.1, "Transformer branch\nSwinV2-T\nS2 · S3 · S4", "#e3f3ea", "#3f9c6b")
box(4.9, 1.2, 1.9, 1.8, "Fusion ×3 scales\n(strides 8, 16, 32)\nCAFM: cross-attention\n+ channel gate α\n(or concatenation)", "#e6eff7", "#2a6f97")
box(7.3, 1.55, 1.3, 1.1, "BiFPN\nP3 · P4 · P5", "#efe9f5", "#7b6bb0")
box(9.0, 2.55, 2.0, 1.1, "Classification head\n3 classes\n(attention pooling)", "#fff4dc", "#e9a23b", fs=8.5)
box(9.0, 0.55, 2.0, 1.1, "FCOS detection head\nopacity boxes\n(P3–P5)", "#fff4dc", "#e9a23b", fs=8.5)
arrow(1.6, 2.3, 2.1, 3.0); arrow(1.6, 1.9, 2.1, 1.1)
arrow(4.3, 3.1, 4.9, 2.6); arrow(4.3, 1.1, 4.9, 1.6)
arrow(6.8, 2.1, 7.3, 2.1); arrow(8.6, 2.3, 9.0, 3.0); arrow(8.6, 1.9, 9.0, 1.1)
ax.text(5.85, 0.05, "Ablations: CNN-only · Swin-only · concatenation ·\nno coherence loss · no detection head", ha="center", fontsize=8, color="#444")
ax.text(10.0, 2.1, "coherence loss", ha="center", fontsize=7.5, color="#444", style="italic")
fig.savefig(FIG / "F_model.png", dpi=300, bbox_inches="tight", facecolor="white"); plt.close(fig)
print("écrit F_model.png")
