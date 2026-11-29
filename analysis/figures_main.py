r"""Figures 1-6 and 9-10 of the article. Values come from results/ and outputs/analyses/main_statistics.json.
Panels that show radiographs need the image outputs of the Kaggle runs (not redistributed) and are skipped otherwise.
Run from the repository root: python analysis/figures_main.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.patches as mp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

_ROOT = Path(__file__).resolve().parents[1]  # repository root
ROOT = _ROOT; R = ROOT / "results"; FIG = ROOT / "outputs/figures"
S = json.load(open(ROOT / "outputs/analyses/main_statistics.json"))
from probas import raw_probs
C = lambda p, **k: raw_probs(p) if "predictions_test" in str(p) else pd.read_csv(p, **k); J = lambda p: json.load(open(p, encoding="utf-8"))
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 11.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.labelsize": 10.5,
                     "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "legend.fontsize": 9, "savefig.dpi": 300, "savefig.bbox": "tight"})
COL = {"CAFM": "#1f5f8b", "Concat": "#8e6bb0", "CNN-only": "#c8414b", "Swin-only": "#2f8f5b", "No-coherence": "#d99a1e", "No-detection": "#5f5f5f"}
AP_C, PA_C = "#e0601a", "#2c7fb8"
MODELS = list(COL)


def note(ax, txt, xy=(0.02, 0.97), fc="#fff7e0", ec="#d9a400", size=9, ha="left", va="top"):
    ax.text(*xy, txt, transform=ax.transAxes, ha=ha, va=va, fontsize=size,
            bbox=dict(boxstyle="round,pad=0.45", fc=fc, ec=ec, lw=0.9), zorder=10)


def save(fig, name):
    fig.savefig(FIG / name); plt.close(fig); print("ok", name)


# ======================================================== Fig A : base de données
st = J(R / "dataset_stats.txt"); sp = C(R / "splits.txt")
fig, axs = plt.subplots(1, 3, figsize=(13, 3.9), gridspec_kw={"width_ratios": [1.2, 1, 1.2]})
cl = ["Normal", "No Lung Opacity / Not Normal", "Lung Opacity"]
v = [st["classes"][c] for c in cl]
axs[0].barh(["Normal", "Not normal,\nno opacity", "Lung opacity"], v, color=["#9ecae1", "#bdbdbd", "#d7301f"])
for i, x in enumerate(v):
    axs[0].text(x + 200, i, f"{x:,} ({x / sum(v) * 100:.1f}%)", va="center", fontsize=9.5)
axs[0].set_xlim(0, 16500); axs[0].invert_yaxis(); axs[0].set_xlabel("Patients")
axs[0].set_title("(a) Three-class labels, 26,684 patients")
note(axs[0], "Lung-opacity patients carry\n9,555 radiologist boxes\n(54% have two boxes)", xy=(0.97, 0.05), ha="right", va="bottom", fc="#eef5fb", ec="#7aa7cf")
pv = st["positives_by_view"]
b = axs[1].bar(["AP view\n(often supine, portable)\nn = 12,173", "PA view\n(standing)\nn = 14,511"], [pv["AP"] * 100, pv["PA"] * 100], color=[AP_C, PA_C], width=0.6)
for i, x in enumerate([pv["AP"], pv["PA"]]):
    axs[1].text(i, x * 100 + 1.2, f"{x * 100:.1f}%", ha="center", fontsize=12, fontweight="bold")
axs[1].set_ylabel("Patients with lung opacity (%)"); axs[1].set_ylim(0, 50)
axs[1].set_title("(b) Opacity prevalence depends on view")
note(axs[1], "4.1× more opacities in AP:\nview-only AUC 0.706 (all)\n0.703 (test set)", xy=(0.97, 0.97), ha="right")
ag = sp[sp.age.between(0, 120)]
axs[2].hist([ag[ag.view == "PA"].age, ag[ag.view == "AP"].age], bins=30, stacked=True, color=[PA_C, AP_C], label=["PA", "AP"])
axs[2].set_xlabel("Age (years)"); axs[2].set_ylabel("Patients"); axs[2].legend(frameon=False, loc="upper left")
axs[2].set_title("(c) Age: 47.0 ± 16.8 years")
sp2 = st["splits"]
note(axs[2], "Stratified split (seed 42)\ntrain 18,678 · val 4,003\ntest 4,003 (frozen)", xy=(0.98, 0.97), ha="right", fc="#f2f2f2", ec="#999999")
fig.tight_layout(); save(fig, "F_dataset.png")

# ======================================================== Fig B : protocole d'audit + schéma d'occlusion
fig = plt.figure(figsize=(13, 7.4))
sf_top, sf_bot = fig.subfigures(2, 1, height_ratios=[1, 1.15])
axq = sf_top.add_subplot(111); axq.axis("off"); axq.set_xlim(0, 100); axq.set_ylim(0, 40)
qs = [("Q1 · Accuracy\ncomparison of\nthe architectures", "6 models · same split and test set\nDeLong · TOST · bootstrap 95% CI · 3 seeds", "#e8f1fa", "#1f5f8b"),
      ("Q2 · Image evidence\nused by each model\n(plausibility)", "902 positive test patients · radiologist boxes\nPointing Game · energy in boxes / outside lungs\nsame model-agnostic method (IG) for all", "#eaf6ee", "#2f8f5b"),
      ("Q3 · Sensitivity to\nimage regions and\nview confounding", "occlusion of lungs / context / frame (n = 4,003)\nview-only baseline · AP–PA gap\npaired tests, Holm correction", "#fdeeee", "#c8414b")]
for i, (t, d, fc, ec) in enumerate(qs):
    x = 1 + i * 33.3
    axq.add_patch(mp.FancyBboxPatch((x, 2), 31, 33, boxstyle="round,pad=0.4,rounding_size=2", fc=fc, ec=ec, lw=1.6))
    axq.text(x + 15.5, 27, t, ha="center", va="center", fontsize=10.5, fontweight="bold", color=ec)
    axq.text(x + 15.5, 10, d, ha="center", va="center", fontsize=9, linespacing=1.5)
    if i < 2:
        axq.annotate("", (x + 33.6, 18), (x + 31.6, 18), arrowprops=dict(arrowstyle="-|>", lw=1.5, color="#555"))
axq.set_title("(a) Three audit axes applied to every model", loc="left")


def chest(ax, mode, title):
    ax.set_xlim(0, 10); ax.set_ylim(0, 12); ax.set_aspect("equal"); ax.axis("off")
    blur_fc = "#d9d9d9"; hatch = "...."
    ax.add_patch(mp.Rectangle((0, 0), 10, 12, fc="#3a3a3a" if mode != "context" else blur_fc, ec="k", hatch=hatch if mode == "context" else None))
    if mode == "frame":
        for r in [(0, 0, 10, 0.75), (0, 11.25, 10, 0.75), (0, 0, 0.75, 12), (9.25, 0, 0.75, 12)]:
            ax.add_patch(mp.Rectangle(r[:2], r[2], r[3], fc=blur_fc, ec="none", hatch=hatch))
    ax.add_patch(mp.Ellipse((5, 6.3), 7.6, 9.6, fc="#6b6b6b" if mode != "context" else blur_fc, ec="none", hatch=hatch if mode == "context" else None))
    for cx in (3.1, 6.9):
        lc = blur_fc if mode == "lungs" else "#1c1c1c"
        ax.add_patch(mp.Ellipse((cx, 6.6), 2.9, 6.8, fc=lc, ec="#2f8f5b", lw=1.6, hatch=hatch if mode == "lungs" else None))
    if mode != "lungs":
        ax.add_patch(mp.Ellipse((2.7, 5.3), 1.3, 1.6, fc="#bdbdbd", ec="none", alpha=0.9))
    ax.text(8.6, 10.7, "L", color="w" if mode not in ("context", "frame") else "#333", fontsize=9, fontweight="bold", ha="center")
    ax.text(1.6, 10.7, "SUPINE", color="w" if mode not in ("context", "frame") else "#333", fontsize=5.5, ha="center")
    ax.set_title(title, fontsize=9.8, loc="center")


titles = [("orig", "Original"), ("lungs", "Lungs blurred\n→ prediction without\nlung content"),
          ("context", "Context blurred\n→ contribution of the\nextra-pulmonary context"), ("frame", "Frame blurred\n→ contribution of borders\nand markers")]
axs_b = sf_bot.subplots(1, 4); sf_bot.subplots_adjust(top=0.70, bottom=0.02, left=0.02, right=0.98)
for a, (m, t) in zip(axs_b, titles):
    chest(a, m, t)
sf_bot.suptitle("(b) Regional occlusion-based sensitivity analysis on all 4,003 test images — hatched area = blurred (kernel 101, σ = 50) or filled; lung mask from PSPNet",
                x=0.01, y=0.99, ha="left", fontsize=11, fontweight="bold")
save(fig, "F_protocol.png")

# ======================================================== Fig C : entraînement
h = C(R / "history_hybrid_cafm.csv")
fig, axs = plt.subplots(1, 2, figsize=(12, 3.8))
axs[0].plot(h.epoch, h.loss, "o-", color="#333", label="training loss")
axs[0].set_xlabel("Epoch"); axs[0].set_ylabel("Multi-task loss"); axs[0].set_title("(a) Training loss keeps decreasing")
ax2 = axs[1]
ax2.plot(h.epoch, h.auc_macro, "o-", color=COL["CAFM"], label="validation macro-AUC"); ax2.set_ylabel("Validation macro-AUC", color=COL["CAFM"])
ax3 = ax2.twinx(); ax3.plot(h.epoch, h.rsna, "s--", color="#d7301f", label="validation RSNA score"); ax3.set_ylabel("Validation RSNA score", color="#d7301f")
ax3.spines["top"].set_visible(False)
for a in (axs[0], ax2):
    a.axvspan(3.5, 11.5, color="#f2f2f2", zorder=0); a.axvline(3, ls=":", color="#555")
ax2.set_xlabel("Epoch"); ax2.set_title("(b) …but validation peaks at epoch 3")
note(ax2, "Selected model: epoch 3\nmacro-AUC 0.895, RSNA 0.232\nShaded: over-fitting, early stop\nafter 8 epochs without gain", xy=(0.97, 0.97), ha="right")
fig.tight_layout(); save(fig, "F_training.png")

# ======================================================== Fig D : performances CAFM
pc = C(R / "hybrid_cafm/eval/predictions_test.txt"); res = J(R / "cafm_s42/results_test.txt")
meta = sp.set_index("patientId").loc[pc.patientId]
cm = np.array(res["classification"]["confusion"])
fig, axs = plt.subplots(1, 3, figsize=(14, 4.4))
names = ["Normal", "Not normal, no opacity", "Lung opacity"]; cc = ["#6baed6", "#969696", "#d7301f"]
for k in range(3):
    f, t, _ = roc_curve(pc.y == k, pc[f"p_{k}"]); axs[0].plot(f, t, lw=2, color=cc[k], label=f"{names[k]}  AUC {res['classification']['auc_per_class'][k]:.3f}")
axs[0].plot([0, 1], [0, 1], ":", color="#bbb"); axs[0].legend(frameon=False, loc="lower right")
axs[0].set_xlabel("False-positive rate"); axs[0].set_ylabel("Sensitivity"); axs[0].set_title("(a) ROC per class (macro-AUC 0.893)")
for v_, c in (("AP", AP_C), ("PA", PA_C)):
    m = (meta.view == v_).values; f, t, _ = roc_curve(pc.y[m] == 2, pc.p_2[m])
    axs[1].plot(f, t, color=c, lw=2, label=f"within {v_}  AUC {roc_auc_score(pc.y[m] == 2, pc.p_2[m]):.3f}")
f, t, _ = roc_curve(pc.y == 2, pc.p_2); axs[1].plot(f, t, color="#222", lw=1.5, ls="--", label=f"all images  AUC {roc_auc_score(pc.y == 2, pc.p_2):.3f}")
f, t, _ = roc_curve(pc.y == 2, (meta.view == "AP").astype(int)); axs[1].plot(f, t, color="#999", lw=1.5, marker="o", label=f"view only (AP=1)  AUC {S['view_only_auc']:.3f}")
axs[1].plot([0, 1], [0, 1], ":", color="#ddd"); axs[1].legend(frameon=False, loc="lower right", fontsize=8.5)
axs[1].set_xlabel("False-positive rate"); axs[1].set_title("(b) Opacity: pooled AUC > within-view AUC")
note(axs[1], "Part of the pooled AUC\ncomes from telling AP\nfrom PA images", xy=(0.03, 0.97))
im = axs[2].imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
for i in range(3):
    for j in range(3):
        r = cm[i, j] / cm[i].sum()
        axs[2].text(j, i, f"{cm[i, j]}\n{r * 100:.1f}%", ha="center", va="center", fontsize=10, color="white" if r > 0.5 else "black")
short = ["Normal", "Not normal", "Opacity"]
axs[2].set_xticks(range(3), short); axs[2].set_yticks(range(3), short); axs[2].set_xlabel("Predicted"); axs[2].set_ylabel("Radiologist label")
axs[2].set_title("(c) Errors are mostly between\nthe two abnormal classes")
for s_ in axs[2].spines.values():
    s_.set_visible(False)
fig.tight_layout(); save(fig, "F_performance.png")

# ======================================================== Fig E : sous-groupes + externe
sg = res["subgroups"]
fig, axs = plt.subplots(1, 2, figsize=(13, 3.8), gridspec_kw={"width_ratios": [2.3, 1]})
keys = ["sex=M", "sex=F", "view=PA", "view=AP", "age_bin=<20", "age_bin=20-39", "age_bin=40-59", "age_bin=60-79", "age_bin=>=80"]
lab = ["Male", "Female", "PA", "AP", "<20 y", "20–39", "40–59", "60–79", "≥80"]
cols = ["#9ecae1"] * 2 + [PA_C, AP_C] + ["#bcbddc"] * 5
x = [0, 1, 2.6, 3.6, 5.2, 6.2, 7.2, 8.2, 9.2]
axs[0].bar(x, [sg[k]["auc"] for k in keys], color=cols, width=0.8)
for xi, k, l in zip(x, keys, lab):
    axs[0].text(xi, sg[k]["auc"] + 0.002, f"{sg[k]['auc']:.3f}", ha="center", fontsize=9)
    axs[0].text(xi, 0.802, f"n={sg[k]['n']}", ha="center", fontsize=7.5, color="#444")
axs[0].set_xticks(x, lab); axs[0].set_ylim(0.8, 0.935); axs[0].set_ylabel("Opacity AUC")
axs[0].axhline(res["classification"]["auc_opacity_vs_rest"], ls="--", color="#333", lw=0.9)
axs[0].text(9.6, res["classification"]["auc_opacity_vs_rest"] + 0.002, "all: 0.895", fontsize=8.5, ha="right")
for xx, t in ((0.5, "Sex"), (3.1, "View"), (7.2, "Age band")):
    axs[0].text(xx, 0.93, t, ha="center", fontsize=10, fontweight="bold", color="#555")
axs[0].set_title("(a) Subgroup performance of the CAFM model (test, n = 4,003)")
ext = J(R / "cafm_s42_extra/externe/external_test.txt")
axs[1].bar(["Sensitivity", "Specificity", "AUC"], [ext["sensitivity_05"], ext["specificity_05"], ext["auc_1_minus_p_normal"]], color=["#74c476", "#fd8d3c", "#1f5f8b"], width=0.6)
for i, vv in enumerate([ext["sensitivity_05"], ext["specificity_05"], ext["auc_1_minus_p_normal"]]):
    axs[1].text(i, vv + 0.01, f"{vv:.3f}", ha="center", fontsize=10, fontweight="bold")
axs[1].set_ylim(0.6, 1.05); axs[1].set_title("(b) External paediatric test\n(Kermany, 624 images, no retraining)")
axs[1].text(2, 0.64, "95% CI\n0.957–0.979", ha="center", fontsize=8, color="white")
fig.tight_layout(); save(fig, "F_subgroups_external.png")

# ======================================================== Fig F : message principal « même précision, raisonnement différent »
t42 = S["table_seed42"]; sd = S["seeds_mean_sd"]
x6 = {m: C(p) for m, p in [("CAFM", R / "cafm_s42/xai_metrics_per_case.txt"), ("Concat", R / "ablations/concat/xai_metrics_per_case.txt"),
                            ("CNN-only", R / "ablations/cnn/xai_metrics_per_case.txt"), ("Swin-only", R / "ablations/swin/xai_metrics_per_case.txt"),
                            ("No-coherence", R / "ablations/nocoh/xai_metrics_per_case.txt"), ("No-detection", R / "ablations/nodet/xai_metrics_per_case.txt")]}
fig, axs = plt.subplots(1, 3, figsize=(14.5, 4.6), gridspec_kw={"width_ratios": [1, 1, 1.15]})
y = np.arange(6)
for i, m in enumerate(MODELS):
    t = t42[m]; axs[0].errorbar(t["auc_macro"], i, xerr=[[t["auc_macro"] - t["ci"][0]], [t["ci"][1] - t["auc_macro"]]], fmt="o", ms=8, color=COL[m], capsize=4, lw=2)
    axs[0].text(t["ci"][1] + 0.0008, i, f"{t['auc_macro']:.3f}", va="center", fontsize=9)
axs[0].axvspan(0.885, 0.901, color="#e8f1fa", zorder=0)
axs[0].set_yticks(y, MODELS); axs[0].set_ylim(5.5, -2.2); axs[0].set_xlim(0.876, 0.912); axs[0].set_xlabel("Macro-AUC (95% CI), seed 42")
axs[0].set_title("(a) Same accuracy")
note(axs[0], "All CIs overlap; no DeLong difference\nafter Holm. 3 seeds: 0.893–0.895 (SD ≤ 0.002)", xy=(0.02, 0.98))
data = [x6[m].M_ig_energy_out_lung.values for m in MODELS]
bp = axs[1].boxplot(data, vert=False, patch_artist=True, widths=0.6, showfliers=False, medianprops=dict(color="k"))
for p, m in zip(bp["boxes"], MODELS):
    p.set_facecolor(COL[m]); p.set_alpha(0.75)
for i, d in enumerate(data):
    axs[1].text(0.86, i + 1, f"mean {d.mean():.3f}", va="center", fontsize=9)
axs[1].set_yticks(range(1, 7), []); axs[1].set_ylim(6.5, -1.2); axs[1].set_xlim(0, 1.0)
axs[1].set_xlabel("Integrated-Gradients energy outside the lungs\n(per patient, n = 200; lower = more lung-focused)")
axs[1].set_title("(b) Different evidence")
note(axs[1], "Swin-only: −38% vs CAFM (Holm p < 0.001)", xy=(0.02, 0.98), fc="#eaf6ee", ec="#2f8f5b")
ms4 = ["CAFM", "CNN-only", "Swin-only", "No-detection"]; lab4 = ["CAFM", "CNN-only", "Swin-only", "No-det."]
mu = [sd[m]["ig_out"][0] for m in ms4]; er = [sd[m]["ig_out"][1] for m in ms4]
axs[2].bar(range(4), mu, yerr=er, capsize=5, color=[COL[m] for m in ms4], alpha=0.85)
for i, m in enumerate(ms4):
    seeds = [r["ig_out"] for r in S["seeds"][m]]
    axs[2].scatter(np.full(3, i) + np.array([-0.15, 0, 0.15]), seeds, color="k", s=16, zorder=3)
    axs[2].text(i, mu[i] + er[i] + 0.012, f"{mu[i]:.3f}", ha="center", fontsize=9.5, fontweight="bold")
axs[2].set_xticks(range(4), lab4); axs[2].set_ylim(0, 0.56); axs[2].set_ylabel("IG energy outside lungs")
axs[2].set_title("(c) The difference is stable over 3 seeds")
note(axs[2], "dots = seeds 42, 1, 2\nSwin < CAFM in every seed\n(Wilcoxon p < 0.001)", xy=(0.03, 0.97))
fig.tight_layout(); save(fig, "F_same_accuracy_different_reasoning.png")

# ======================================================== Fig G : méthodes XAI
xm = S["xai_methods_cafm"]; labs = ["Grad-CAM (Swin)", "Grad-CAM++ (CNN)", "HiResCAM (Swin)", "Integrated Gradients", "Fused-CAM (no mask)", "Fused-CAM"]
fig, axs = plt.subplots(1, 3, figsize=(14, 4.0))
mets = [("pointing_game", "(a) Pointing Game ↑\nmap maximum inside a box"), ("energy_in_box", "(b) Energy inside boxes ↑\nshare of the map on lesions"),
        ("energy_out_lung", "(c) Energy outside lungs ↓\nshare of the map off the lungs")]
cols = ["#bdbdbd", COL["CNN-only"], COL["Swin-only"], "#7b6bb0", "#7f9fbf", COL["CAFM"]]
for a, (k, t) in zip(axs, mets):
    vals = [xm[l][k] for l in labs]
    a.barh(range(6), vals, color=cols); a.invert_yaxis(); a.set_xlim(0, 1.08); a.set_title(t)
    for i, vv in enumerate(vals):
        a.text(vv + 0.015, i, "0 (masked)" if (k == "energy_out_lung" and labs[i] == "Fused-CAM") else f"{vv:.3f}", va="center", fontsize=9)
    a.set_yticks(range(6), labs if a is axs[0] else [])
note(axs[0], "Grad-CAM on Swin = border\nartefact (32.9% of energy on\nthe 23.4% image frame)", xy=(0.97, 0.03), ha="right", va="bottom", fc="#f2f2f2", ec="#888")
note(axs[2], "The lung mask removes\nextra-pulmonary energy and\nwould hide a shortcut:\nalways audit unmasked maps", xy=(0.97, 0.03), ha="right", va="bottom")
fig.suptitle("Explanation methods on the CAFM model, scored against radiologist boxes (200 positive test patients)", fontsize=11.5, fontweight="bold", x=0.01, ha="left", y=1.03)
fig.tight_layout(); save(fig, "F_xai_methods.png")

# ======================================================== Fig H : exemples qualitatifs (images Kaggle, titres en anglais)
xsum = C(R / "cafm_s42/xai_metrics_per_case.txt").set_index("patientId")
ex = sorted((R / "cafm_s42").glob("*-*-*.png"))[:3]
if ex:
    heads = ["Radiograph\ngreen: radiologist · red: model", "Grad-CAM++\n(CNN branch)", "HiResCAM\n(Swin branch)", "Integrated\nGradients", "Fused-CAM\nwithout lung mask", "Fused-CAM\n(lung-masked)"]
    fig, axs = plt.subplots(len(ex), 1, figsize=(13, 2.35 * len(ex) + 0.6))
    for r, (a, f) in enumerate(zip(axs, ex)):
        im = mpimg.imread(f); a.imshow(im[int(im.shape[0] * 0.115):]); a.axis("off")
        v_ = xsum.loc[f.stem]
        a.text(-0.006, 0.5, f"Case {r + 1}\n{v_.view} view\nP(opacity)\n= {v_.p_opacity:.2f}", transform=a.transAxes, ha="right", va="center", fontsize=9.5)
    for j, t in enumerate(heads):
        axs[0].text((j + 0.5) / 6, 1.03, t, transform=axs[0].transAxes, ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    fig.text(0.5, -0.01, "Reading guide: red = high attribution. The CNN map often lights up borders, tubes and the mediastinum; "
             "the Swin map and IG stay on the opacities; the lung mask hides the extra-pulmonary part of the fused map.", ha="center", fontsize=9.5, style="italic", wrap=True)
    fig.tight_layout(); save(fig, "F_qualitative.png")
else:
    print("skipped (radiograph images not available):", "Fig H")

# ======================================================== Fig I : artefact et marqueurs
f = R / "hybrid_cafm/xai/Figures/09c48ba8-4f0b-483c-85ec-9246d7cc6177.png"
if f.exists():
    im = mpimg.imread(f); im = im[int(im.shape[0] * 0.07):]
    fig, ax = plt.subplots(figsize=(13, 3.3)); ax.imshow(im); ax.axis("off")
    hd = ["AP radiograph\n(PORTABLE, SUPINE,\nL markers)", "Grad-CAM++ (CNN)\nlungs +\nSUPINE marker", "Grad-CAM (Swin)\ncorners + markers\n(artefact)", "Integrated Gradients\nlungs +\nSUPINE marker", "Fused-CAM (masked)\nmarkers no longer\nvisible"]
    for j, t in enumerate(hd):
        ax.text((j + 0.5) / 5, 1.03, t, transform=ax.transAxes, ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    save(fig, "F_artefact_markers.png")
else:
    print("skipped (radiograph images not available):", "Fig I")

# ======================================================== Fig J : graines
SD = {m: pd.DataFrame(S["seeds"][m]) for m in ms4}
fig, axs = plt.subplots(1, 3, figsize=(14, 4.2))
specs = [("auc_macro", "(a) Accuracy: identical and stable", "Macro-AUC", "SD ≤ 0.002 for every model"),
         ("pg_fused", "(b) Pointing Game: unstable for\nsingle-branch models", "Fused-CAM Pointing Game", "CNN-only 0.53–0.69\nSwin-only 0.64–0.81\n→ never rank models\non a single seed"),
         ("auc_lungs_hidden", "(c) Detection head anchors the\ndecision in the lungs", "Opacity AUC with lungs blurred", "No-det. > CAFM in all 3 seeds\n(+0.183, +0.156, +0.044;\nbootstrap p < 0.001)")]
for a, (k, t, yl, nt) in zip(axs, specs):
    for i, m in enumerate(ms4):
        d = SD[m][k]; a.scatter(np.full(3, i) + np.array([-0.13, 0, 0.13]), d, color=COL[m], s=45, zorder=3, edgecolor="k", lw=0.4)
        a.hlines(d.mean(), i - 0.3, i + 0.3, color="#222", lw=2)
    a.set_xticks(range(4), lab4); a.set_title(t); a.set_ylabel(yl)
    if k == "auc_lungs_hidden":
        a.axhline(S["view_only_auc"], ls="--", color="#999"); a.text(-0.4, S["view_only_auc"] + 0.004, "view-only AUC 0.703", fontsize=8.5, color="#555")
        a.set_ylim(0.53, 0.78)
    note(a, nt, xy={"auc_macro": (0.03, 0.03), "pg_fused": (0.97, 0.03), "auc_lungs_hidden": (0.03, 0.97)}[k], ha="right" if k == "pg_fused" else "left", va="top" if k == "auc_lungs_hidden" else "bottom")
fig.text(0.5, -0.02, "Each dot is one training seed (42, 1, 2); the bar is the mean.", ha="center", fontsize=9.5, style="italic")
fig.tight_layout(); save(fig, "F_seeds.png")

# ======================================================== Fig K : occlusion et biais de vue
oc = C(R / "cafm_s42_extra/occlusion/occlusion_test.txt"); om = S["occlusion_all_models_seed42"]
fig, axs = plt.subplots(1, 3, figsize=(15, 4.4), gridspec_kw={"width_ratios": [1.25, 1, 1.15]})
conds = [("original", "Original"), ("contexte_cache", "Context\nblurred"), ("cadre_cache", "Frame\nblurred"), ("poumons_caches", "Lungs\nblurred")]
w = 0.26
for j, (v_, c, lb) in enumerate([("all", "#333", "all (n = 4,003)"), ("AP", AP_C, "AP (n = 1,879)"), ("PA", PA_C, "PA (n = 2,124)")]):
    vals = [S["occlusion_cafm"][v_][k] for k, _ in conds]
    axs[0].bar(np.arange(4) + (j - 1) * w, vals, w, color=c, label=lb)
axs[0].axhline(S["view_only_auc"], ls="--", color="#888"); axs[0].text(3.42, S["view_only_auc"] + 0.012, "view-only AUC 0.703", fontsize=8.5, color="#555", ha="right")
axs[0].axhline(0.5, ls=":", color="#bbb"); axs[0].set_ylim(0.4, 0.98)
axs[0].set_xticks(range(4), [c for _, c in conds]); axs[0].set_ylabel("Opacity AUC"); axs[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=8.5)
axs[0].set_title("(a) CAFM: the decision depends on the lungs")
[axs[0].text(3 + (j - 1) * w, S["occlusion_cafm"][v_]["poumons_caches"] + 0.008, f"{S['occlusion_cafm'][v_]['poumons_caches']:.3f}", ha="center", fontsize=8.5, fontweight="bold") for j, v_ in enumerate(["all", "AP", "PA"])]
axs[0].text(1, 0.905, "−0.014", ha="center", fontsize=9, fontweight="bold"); axs[0].text(2, 0.915, "−0.001 (ns)", ha="center", fontsize=9)
neg = oc[oc.y == 0]
gap = {k: neg[neg.view == "AP"][f"p_{k}"].mean() - neg[neg.view == "PA"][f"p_{k}"].mean() for k in ("original", "contexte_cache", "poumons_caches")}
bars = axs[1].bar(["Original", "Context\nblurred", "Lungs\nblurred"], [gap["original"], gap["contexte_cache"], gap["poumons_caches"]], color=["#555", "#d99a1e", "#2f8f5b"], width=0.6)
for i, k in enumerate(("original", "contexte_cache", "poumons_caches")):
    axs[1].text(i, gap[k] + 0.004 if gap[k] >= 0 else gap[k] - 0.012, f"{gap[k]:+.3f}", ha="center", fontsize=10, fontweight="bold")
axs[1].axhline(0, color="k", lw=0.8); axs[1].set_ylim(-0.03, 0.19)
axs[1].set_ylabel("Mean P(opacity): AP − PA\n(patients WITHOUT opacity)")
axs[1].set_title("(b) The view bias is carried by the lungs")
note(axs[1], "≈ 37% of the bias is carried by\nthe context, ≈ 2/3 by the lungs\n(AP projection, supine habitus)", xy=(0.97, 0.97), ha="right")
y_ = np.arange(6)
axs[2].barh(y_, [om[m]["poumons_caches"] for m in MODELS], color=[COL[m] for m in MODELS])
for i, m in enumerate(MODELS):
    axs[2].text(om[m]["poumons_caches"] + 0.004, i, f"{om[m]['poumons_caches']:.3f}", va="center", fontsize=9)
axs[2].axvline(S["view_only_auc"], ls="--", color="#888"); axs[2].text(S["view_only_auc"] - 0.003, -0.62, "view-only AUC", fontsize=8.5, color="#555", ha="right")
axs[2].set_yticks(y_, MODELS); axs[2].set_ylim(5.6, -0.9); axs[2].set_xlim(0.5, 0.79); axs[2].set_xlabel("Opacity AUC with lungs blurred (seed 42)")
axs[2].set_title("(c) Without detection, the model\npredicts from outside the lungs")
fig.tight_layout(); save(fig, "F_occlusion_bias.png")
