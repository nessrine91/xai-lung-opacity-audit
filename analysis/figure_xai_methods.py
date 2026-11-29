r"""Figure of the explanation methods on the 902 test positives (CAFM, explain --n 902).
Run from the repository root: python analysis/figure_xai_methods.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

_ROOT = Path(__file__).resolve().parents[1]  # repository root
FIG = Path(str(_ROOT / "outputs/figures"))
x = pd.read_csv(str(_ROOT / "results/meanfill_xai902/hybrid_cafm/xai_metrics_per_case.txt"))
assert len(x) == 902
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 10, "axes.titleweight": "bold"})
COL = {"CAFM": "#2a6f97", "CNN-only": "#d1495b", "Swin-only": "#3f9c6b"}
meth = [("M_trf_gc", "Grad-CAM (Swin)"), ("M_cnn", "Grad-CAM++ (CNN)"), ("M_trf", "HiResCAM (Swin)"), ("M_ig", "Integrated Gradients"),
        ("Fused_raw", "Fused-CAM (no mask)"), ("Fused_CAM", "Fused-CAM (lung mask)")]
cols = ["#bdbdbd", COL["CNN-only"], COL["Swin-only"], "#7b6bb0", COL["CAFM"], "#9db7cf"]
mets = [("pointing_game", "(a) Pointing Game ↑"), ("energy_in_box", "(b) Energy inside boxes ↑"), ("energy_out_lung", "(c) Energy outside lungs ↓")]


def note(ax, t, xy, ha="left", va="top", fc="#eef4fa", ec="#2a6f97"):
    ax.text(*xy, t, transform=ax.transAxes, ha=ha, va=va, fontsize=8.5, bbox=dict(boxstyle="round,pad=0.4", fc=fc, ec=ec, lw=0.8))


fig, axs = plt.subplots(1, 3, figsize=(14, 3.8))
for a, (k, t) in zip(axs, mets):
    vals = [x[f"{m}_{k}"].mean() for m, _ in meth]
    a.barh(range(6), vals, color=cols); a.invert_yaxis(); a.set_xlim(0, 1.08); a.set_title(t)
    for i, v in enumerate(vals):
        a.text(v + 0.015, i, "0 (masked)" if (k == "energy_out_lung" and meth[i][0] == "Fused_CAM") else f"{v:.3f}", va="center", fontsize=9)
    a.set_yticks(range(6), [l for _, l in meth] if a is axs[0] else [])
gb = x.M_trf_gc_energy_border.mean()
note(axs[0], f"Grad-CAM on Swin = border\nartefact ({gb:.1%} of energy on\nthe 23.4% image frame)", xy=(0.97, 0.97), ha="right", va="top", fc="#f2f2f2", ec="#888")
note(axs[2], "The lung mask removes\nextra-pulmonary energy:\naudit unmasked maps", xy=(0.97, 0.03), ha="right", va="bottom")
fig.tight_layout()
fig.savefig(FIG / "F_xai_methods.png", dpi=300, bbox_inches="tight", facecolor="white")
print("écrit", FIG / "F_xai_methods.png")
