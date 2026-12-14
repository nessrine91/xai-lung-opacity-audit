r"""Agreement between the automatic lung mask (TorchXRayVision PSPNet, setting of the article) and the manual lung masks
of the Montgomery County dataset (NLM, 138 radiographs, 80 normal / 58 tuberculosis).
Same preprocessing as in the article: 8-bit image -> 512 x 512 (INTER_AREA) -> CLAHE (2.0; 8 x 8) -> PSPNet,
union of left and right lung (probability > 0.5); dilation by 15 x 15 max pooling (radius 7 px).
Download: https://openi.nlm.nih.gov/imgs/collections/NLM-MontgomeryCXRSet.zip
Run from the repository root: python analysis/lung_mask_montgomery.py <path to MontgomerySet>
Output: outputs/analyses/lung_mask_montgomery.txt/.json/.csv
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchxrayvision as xrv

root = Path(sys.argv[1])
OUT = Path(__file__).resolve().parents[1] / "outputs" / "analyses"
seg = xrv.baseline_models.chestx_det.PSPNet().eval()
idx = [seg.targets.index("Left Lung"), seg.targets.index("Right Lung")]
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def dice(a, b):
    return 2 * (a & b).sum() / (a.sum() + b.sum() + 1e-9)


def iou(a, b):
    return (a & b).sum() / ((a | b).sum() + 1e-9)


recs = []
for f in sorted((root / "CXR_png").glob("*.png")):
    img = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
    g = clahe.apply(cv2.resize(img, (512, 512), interpolation=cv2.INTER_AREA))
    x = torch.from_numpy(g.astype(np.float32) / 255 * 2048 - 1024)[None, None]
    with torch.no_grad():
        o = torch.sigmoid(seg(x))[:, idx] > 0.5
    auto = o.amax(1, keepdim=True).float()
    auto_d = F.max_pool2d(auto, 15, 1, 7)
    auto, auto_d = auto[0, 0].numpy().astype(bool), auto_d[0, 0].numpy().astype(bool)
    man = np.zeros((512, 512), bool)
    for side in ("leftMask", "rightMask"):
        m = cv2.imread(str(root / "ManualMask" / side / f.name), cv2.IMREAD_GRAYSCALE)
        man |= cv2.resize(m, (512, 512), interpolation=cv2.INTER_NEAREST) > 127
    recs.append(dict(image=f.name, tb=int(f.stem.endswith("_1")), dice=dice(auto, man), iou=iou(auto, man),
                     dice_dil=dice(auto_d, man), manual_covered_by_dil=(auto_d & man).sum() / man.sum(),
                     outside_manual_frac_of_auto=(auto & ~man).sum() / max(auto.sum(), 1),
                     auto_frac=auto.mean(), manual_frac=man.mean(),
                     n_comp=cv2.connectedComponents(auto.astype(np.uint8))[0] - 1))
    print(f.name, round(recs[-1]["dice"], 3), flush=True)

d = pd.DataFrame(recs)
d.to_csv(OUT / "lung_mask_montgomery.csv", index=False)
res, lines = {}, []
for nm, s in [("all", d), ("normal", d[d.tb == 0]), ("tuberculosis", d[d.tb == 1])]:
    r = {"n": len(s)}
    for c in ("dice", "iou", "dice_dil", "manual_covered_by_dil", "outside_manual_frac_of_auto"):
        r[c] = dict(mean=float(s[c].mean()), sd=float(s[c].std()), median=float(s[c].median()), p5=float(s[c].quantile(0.05)),
                    min=float(s[c].min()))
    r["dice_below_0.8"] = int((s.dice < 0.8).sum())
    res[nm] = r
    lines.append(f"{nm:13s} n={len(s):3d} Dice {r['dice']['mean']:.3f}±{r['dice']['sd']:.3f} (median {r['dice']['median']:.3f}, "
                 f"p5 {r['dice']['p5']:.3f}, min {r['dice']['min']:.3f}) | IoU {r['iou']['mean']:.3f}±{r['iou']['sd']:.3f} | "
                 f"manual lung covered by dilated mask {r['manual_covered_by_dil']['mean']:.3f} | "
                 f"auto mask outside manual {r['outside_manual_frac_of_auto']['mean']:.3f} | Dice<0.8: {r['dice_below_0.8']}")
print("\n".join(lines))
(OUT / "lung_mask_montgomery.txt").write_text("\n".join(lines), encoding="utf-8")
json.dump(res, open(OUT / "lung_mask_montgomery.json", "w"), indent=1)
