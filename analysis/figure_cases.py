r"""Qualitative figure (AP / PA, true positives and a false negative) cropped from the `explain --n 902` figures.
Needs the image outputs of the Kaggle run (not redistributed). Output: outputs/figures/F_cases.png
Run from the repository root: python analysis/figure_cases.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

_ROOT = Path(__file__).resolve().parents[1]  # repository root
SRC = Path(str(_ROOT / "results/meanfill_xai902/hybrid_cafm"))
OUT = Path(str(_ROOT / "outputs/figures/F_cases.png"))
if not any(SRC.glob("*.png")):
    raise SystemExit(f"radiograph figures of `explain --n 902` not found in {SRC}")
CASES = [  # (identifiant, libellé de ligne) ; vue et décision vérifiées dans xai_metrics_per_case et predictions_test
    ("061664a4-6a23-4cb2-a0da-0c5712b6e0a6", "(a) AP, true positive"),
    ("a4a95682-8ee5-42a1-a957-a4e8a924da2f", "(b) AP, true positive,\nattribution off target"),
    ("e1c9d1ec-05eb-4bf8-9d64-2aea82f43d98", "(c) PA, true positive"),
    ("bd56f37d-5561-40f9-bd09-1363786eab67", "(d) PA, false negative"),
]
COLS = ["Radiograph\n(green: radiologist, red: model)", "Grad-CAM++ (CNN)", "HiResCAM (Swin)", "Integrated Gradients",
        "Fused-CAM, no lung mask", "Fused-CAM, lung mask\n(visualisation only)"]


# Mise en page identique pour toutes les figures de `explain` (3840 × 680 px), mesurée sur 061664a4 :
TOP, BOT = 47, 650
SEGS = [(31, 634), (666, 1269), (1301, 1904), (1936, 2539), (2571, 3174), (3206, 3809)]


def panels(path):
    a = np.asarray(Image.open(path).convert("RGB"))
    assert a.shape[:2] == (680, 3840), (path.name, a.shape)
    return [a[TOP:BOT, s:e] for s, e in SEGS]


fig, axs = plt.subplots(len(CASES), 6, figsize=(13, 2.35 * len(CASES)), gridspec_kw=dict(wspace=0.03, hspace=0.06))
for i, (pid, lab) in enumerate(CASES):
    for j, im in enumerate(panels(SRC / f"{pid}.png")):
        ax = axs[i, j]; ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        if i == 0:
            ax.set_title(COLS[j], fontsize=8.5)
        if j == 0:
            ax.set_ylabel(lab, fontsize=9, rotation=90, labelpad=6)
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=220, bbox_inches="tight", facecolor="white")
print("écrit", OUT)
