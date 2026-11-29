"""
XAI-HybridNet — Détection et classification explicables de la pneumonie
sur la base RSNA Pneumonia Detection Challenge (26 684 radiographies).

Architecture : EfficientNetV2-S (CNN) + Swin Transformer V2-T, fusionnés à 3 échelles
par un module d'attention croisée (CAFM), BiFPN, tête de classification 3 classes
et tête de détection anchor-free (FCOS). Explicabilité : Grad-CAM++, carte Transformer
guidée par l'attention, Integrated Gradients, Fused-CAM, TCAV + métriques XAI.

Commandes (sur Kaggle, la base RSNA est ajoutée au notebook via « Add Input ») :
  python xai_hybridnet.py prepare  --out /kaggle/working
  python xai_hybridnet.py train    --out /kaggle/working --epochs 40
  python xai_hybridnet.py evaluate --out /kaggle/working --run hybrid_cafm
  python xai_hybridnet.py explain  --out /kaggle/working --run hybrid_cafm --n 200
  python xai_hybridnet.py tcav     --out /kaggle/working --run hybrid_cafm --concepts /chemin/concepts
  python xai_hybridnet.py external --out /kaggle/working --run hybrid_cafm --ext-dir /chemin/chest_xray/test

Ablations : --mode cnn | swin | hybrid, --fusion cafm | concat, --no-det
Validation croisée : --fold 0..4 (sinon split train/val fixe)
"""
import argparse
import copy
import json
import math
import random
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

CLASSES = ["Normal", "No Lung Opacity / Not Normal", "Lung Opacity"]
CLASS_IDX = {c: i for i, c in enumerate(CLASSES)}
OPACITY = 2
ORIG_SIZE = 1024
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
_trapz = getattr(np, "trapezoid", None) or np.trapz


# ============================================================================
# Utilitaires
# ============================================================================
def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def find_rsna_dir(data):
    """Trouve le dossier RSNA (chemin donné ou recherche automatique sous /kaggle/input)."""
    import glob
    if data and (Path(data) / "stage_2_train_labels.csv").exists():
        return Path(data)
    for d in ("/kaggle/input/rsna-pneumonia-detection-challenge",
              "/kaggle/input/competitions/rsna-pneumonia-detection-challenge"):
        if (Path(d) / "stage_2_train_labels.csv").exists():
            return Path(d)
    # glob suit les liens symboliques (contrairement à Path.rglob) : montages Kaggle
    hits = glob.glob("/kaggle/input/**/stage_2_train_labels.csv", recursive=True)
    if hits:
        return Path(hits[0]).parent
    raise FileNotFoundError("Base RSNA introuvable : ajouter la compétition « rsna-pneumonia-detection-challenge » "
                            "via Add Input, ou préciser --data")


def preprocess_gray(img, size, clahe=None):
    """Image 8 bits -> redimensionnement + CLAHE (identique pour RSNA et bases externes)."""
    if img.dtype != np.uint8:
        img = img.astype(np.float32)
        img = ((img - img.min()) / (img.max() - img.min() + 1e-6) * 255).astype(np.uint8)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    clahe = clahe or cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(img)


def to_tensor(gray):
    """Gris uint8 (H,W) -> tenseur (3,H,W) normalisé ImageNet."""
    x = np.repeat(gray[None].astype(np.float32) / 255.0, 3, 0)
    x = (x - MEAN[:, None, None]) / STD[:, None, None]
    return torch.from_numpy(x.astype(np.float32))


def norm01(m):
    """Normalisation min-max par échantillon d'une carte (B,1,H,W)."""
    mn = m.flatten(1).min(1)[0].view(-1, 1, 1, 1)
    mx = m.flatten(1).max(1)[0].view(-1, 1, 1, 1)
    return (m - mn) / (mx - mn + 1e-8)


# ============================================================================
# 1. Préparation des données
# ============================================================================
def cmd_prepare(args):
    import pydicom
    from sklearn.model_selection import StratifiedKFold, train_test_split

    data, out = find_rsna_dir(args.data), Path(args.out)
    cache = out / "cache_png"
    cache.mkdir(parents=True, exist_ok=True)
    labels = pd.read_csv(data / "stage_2_train_labels.csv")
    info = pd.read_csv(data / "stage_2_detailed_class_info.csv").drop_duplicates("patientId")
    img_dir = data / "stage_2_train_images"
    log(f"{len(info)} patients, {len(labels)} lignes d'annotation")

    def work(pid):
        png = cache / f"{pid}.png"
        ds = pydicom.dcmread(img_dir / f"{pid}.dcm", stop_before_pixels=png.exists())
        if not png.exists():
            img = ds.pixel_array
            if str(ds.get("PhotometricInterpretation", "")) == "MONOCHROME1":
                img = img.max() - img
            cv2.imwrite(str(png), preprocess_gray(img, args.size))
        try:
            age = int(str(ds.get("PatientAge", "-1")).strip() or -1)
        except ValueError:
            age = -1
        return dict(patientId=pid, sex=str(ds.get("PatientSex", "")),
                    age=age, view=str(ds.get("ViewPosition", "")))

    with ThreadPoolExecutor(args.workers) as ex:
        meta = pd.DataFrame(list(ex.map(work, info.patientId)))
    df = info.merge(meta, on="patientId")
    df["cls"] = df["class"].map(CLASS_IDX)
    df["age_bin"] = pd.cut(df.age, [-2, 19, 39, 59, 79, 200], labels=["<20", "20-39", "40-59", "60-79", ">=80"])

    # Partition stratifiée au niveau patient : 70 / 15 / 15
    tr, rest = train_test_split(df, test_size=0.30, stratify=df.cls, random_state=42)
    va, te = train_test_split(rest, test_size=0.50, stratify=rest.cls, random_state=42)
    df["split"] = "train"
    df.loc[df.patientId.isin(va.patientId), "split"] = "val"
    df.loc[df.patientId.isin(te.patientId), "split"] = "test"
    # 5 plis sur train + val pour la validation croisée
    df["fold"] = -1
    dev = df[df.split != "test"]
    for k, (_, idx) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(dev, dev.cls)):
        df.loc[dev.index[idx], "fold"] = k
    df.to_csv(out / "splits.csv", index=False)

    # Boîtes ré-échelonnées à la taille du cache, format (x1, y1, x2, y2)
    b = labels[labels.Target == 1].copy()
    s = args.size / ORIG_SIZE
    b["x1"], b["y1"] = b.x * s, b.y * s
    b["x2"], b["y2"] = (b.x + b.width) * s, (b.y + b.height) * s
    b[["patientId", "x1", "y1", "x2", "y2"]].to_csv(out / "boxes.csv", index=False)

    stats = dict(
        size=args.size, n_patients=len(df), n_boxes=int(len(b)),
        classes=df["class"].value_counts().to_dict(),
        boxes_per_positive=b.groupby("patientId").size().value_counts().sort_index().to_dict(),
        view=df.view.value_counts().to_dict(), sex=df.sex.value_counts().to_dict(),
        age=df.age[df.age.between(0, 120)].describe().round(1).to_dict(),
        age_bins=df.age_bin.value_counts().sort_index().astype(int).to_dict(),
        splits=df.groupby(["split", "class"]).size().unstack().to_dict(),
        positives_by_view=(df.cls == OPACITY).groupby(df.view).mean().round(4).to_dict(),
    )
    stats["boxes_per_positive"] = {str(k): int(v) for k, v in stats["boxes_per_positive"].items()}
    json.dump(stats, open(out / "dataset_stats.json", "w"), indent=2, default=str)
    log("Statistiques de la base (à reporter dans la Figure 2) :")
    print(json.dumps(stats, indent=2, default=str))


# ============================================================================
# 2. Jeu de données PyTorch
# ============================================================================
def build_aug(train):
    if not train:
        return None
    import albumentations as A
    return A.Compose([
        A.Affine(rotate=(-10, 10), scale=(0.85, 1.15), translate_percent=(-0.05, 0.05), p=0.7),
        A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.5),
    ], bbox_params=A.BboxParams(format="pascal_voc", label_fields=["labels"], min_visibility=0.3))


class RSNADataset(Dataset):
    def __init__(self, df, boxes, cache, size, train):
        self.df, self.cache, self.size, self.train = df.reset_index(drop=True), Path(cache), size, train
        self.boxes = {p: g[["x1", "y1", "x2", "y2"]].values.astype(np.float32) for p, g in boxes.groupby("patientId")}
        self.aug = build_aug(train)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = cv2.imread(str(self.cache / f"{r.patientId}.png"), cv2.IMREAD_GRAYSCALE)
        b = np.clip(self.boxes.get(r.patientId, np.zeros((0, 4), np.float32)), 0, self.size - 1)
        b = b[(b[:, 2] - b[:, 0] > 2) & (b[:, 3] - b[:, 1] > 2)]
        if self.aug is not None:
            o = self.aug(image=img, bboxes=b.tolist(), labels=[1] * len(b))
            img, b = o["image"], np.array(o["bboxes"], np.float32).reshape(-1, 4)
            if random.random() < 0.2:  # bruit gaussien léger
                img = np.clip(img + np.random.normal(0, random.uniform(2, 8), img.shape), 0, 255).astype(np.uint8)
        t = {"boxes": torch.from_numpy(b).float(), "labels": torch.ones(len(b), dtype=torch.int64)}
        return to_tensor(img), t, int(r.cls), r.patientId


def collate(batch):
    x, t, c, p = zip(*batch)
    return torch.stack(x), list(t), torch.tensor(c), list(p)


# ============================================================================
# 3. Modèle : encodeur hybride CNN + Transformer, CAFM, BiFPN, têtes
# ============================================================================
class CAFM(nn.Module):
    """Cross-Attention Fusion Module : attention croisée bidirectionnelle CNN <-> Swin
    + gating adaptatif F = α·Fc' + (1-α)·Ft'. α et l'attention sont conservés pour l'XAI."""

    def __init__(self, c_cnn, c_trf, d=256, heads=8, kv_size=16):
        super().__init__()
        self.pc = nn.Sequential(nn.Conv2d(c_cnn, d, 1, bias=False), nn.BatchNorm2d(d))
        self.pt = nn.Sequential(nn.Conv2d(c_trf, d, 1, bias=False), nn.BatchNorm2d(d))
        self.kv_size = kv_size  # réduction spatiale des K,V (coût mémoire maîtrisé à haute résolution)
        self.att_c = nn.MultiheadAttention(d, heads, batch_first=True)  # Q = CNN, K,V = Swin
        self.att_t = nn.MultiheadAttention(d, heads, batch_first=True)  # Q = Swin, K,V = CNN
        self.nc, self.nt = nn.LayerNorm(d), nn.LayerNorm(d)
        self.gate = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(2 * d, d // 4, 1), nn.ReLU(inplace=True),
                                  nn.Conv2d(d // 4, d, 1), nn.Sigmoid())
        self.ffn = nn.Sequential(nn.Conv2d(d, 2 * d, 1), nn.GELU(), nn.Conv2d(2 * d, d, 1))
        self.norm = nn.BatchNorm2d(d)
        self.last_alpha, self.last_attn = None, None
        self.last_alpha_full = None  # (B, d) : porte par canal
        self.force_alpha = None      # contrôle à l'inférence : α fixé (0,5 / 1 / 0) sans réentraînement

    def forward(self, fc, ft):
        fc, ft = self.pc(fc), self.pt(ft)
        if ft.shape[-2:] != fc.shape[-2:]:
            ft = F.interpolate(ft, size=fc.shape[-2:], mode="bilinear", align_corners=False)
        B, D, H, W = fc.shape
        s = min(self.kv_size, H)
        qc, qt = fc.flatten(2).transpose(1, 2), ft.flatten(2).transpose(1, 2)
        kc = F.adaptive_avg_pool2d(fc, s).flatten(2).transpose(1, 2)
        kt = F.adaptive_avg_pool2d(ft, s).flatten(2).transpose(1, 2)
        oc, attn = self.att_c(self.nc(qc), self.nt(kt), self.nt(kt), need_weights=True)
        ot, _ = self.att_t(self.nt(qt), self.nc(kc), self.nc(kc), need_weights=False)
        fc2 = fc + oc.transpose(1, 2).reshape(B, D, H, W)
        ft2 = ft + ot.transpose(1, 2).reshape(B, D, H, W)
        alpha = self.gate(torch.cat([fc2, ft2], 1))
        self.last_alpha = alpha.detach().flatten(1).mean(1)  # (B,) part du CNN
        self.last_alpha_full = alpha.detach().flatten(1)     # (B, d) porte apprise, par canal
        if self.force_alpha is not None:
            alpha = torch.full_like(alpha, float(self.force_alpha))
        f = alpha * fc2 + (1 - alpha) * ft2
        self.last_attn = attn.detach()                        # (B, H*W, s*s)
        return self.norm(f + self.ffn(f))


class ConcatFusion(nn.Module):
    """Fusion naïve par concaténation (ablation)."""

    def __init__(self, c_cnn, c_trf, d=256):
        super().__init__()
        self.proj = nn.Sequential(nn.Conv2d(c_cnn + c_trf, d, 1, bias=False), nn.BatchNorm2d(d), nn.SiLU())

    def forward(self, fc, ft):
        if ft.shape[-2:] != fc.shape[-2:]:
            ft = F.interpolate(ft, size=fc.shape[-2:], mode="bilinear", align_corners=False)
        return self.proj(torch.cat([fc, ft], 1))


class BiFPN3(nn.Module):
    """Une couche BiFPN (fusion pondérée rapide, Tan et al. 2020) sur P3-P5."""

    def __init__(self, d=256, eps=1e-4):
        super().__init__()
        self.eps = eps

        def conv():
            return nn.Sequential(nn.Conv2d(d, d, 3, padding=1, groups=d, bias=False),
                                 nn.Conv2d(d, d, 1, bias=False), nn.BatchNorm2d(d), nn.SiLU())

        self.c4td, self.c3, self.c4, self.c5 = conv(), conv(), conv(), conv()
        self.w4td, self.w3 = nn.Parameter(torch.ones(2)), nn.Parameter(torch.ones(2))
        self.w4, self.w5 = nn.Parameter(torch.ones(3)), nn.Parameter(torch.ones(2))

    def _w(self, w):
        w = F.relu(w)
        return w / (w.sum() + self.eps)

    def forward(self, p3, p4, p5):
        def up(x, r):
            return F.interpolate(x, size=r.shape[-2:], mode="nearest")

        def down(x, r):
            return F.adaptive_max_pool2d(x, r.shape[-2:])

        w = self._w(self.w4td); p4td = self.c4td(w[0] * p4 + w[1] * up(p5, p4))
        w = self._w(self.w3);   p3o = self.c3(w[0] * p3 + w[1] * up(p4td, p3))
        w = self._w(self.w4);   p4o = self.c4(w[0] * p4 + w[1] * p4td + w[2] * down(p3o, p4))
        w = self._w(self.w5);   p5o = self.c5(w[0] * p5 + w[1] * down(p4o, p5))
        return p3o, p4o, p5o


class HybridBackbone(nn.Module):
    """Double branche EfficientNetV2-S / Swin-V2-T -> fusion (CAFM) aux strides 8, 16, 32 -> BiFPN."""

    def __init__(self, mode="hybrid", fusion="cafm", img_size=512, d=256, pretrained=True,
                 cnn_name="tf_efficientnetv2_s.in21k_ft_in1k", swin_name="swinv2_tiny_window8_256.ms_in1k"):
        super().__init__()
        import timm
        self.mode, self.out_channels, self.keep_grad, self.cache = mode, d, False, {}
        if mode in ("hybrid", "cnn"):
            self.cnn = timm.create_model(cnn_name, pretrained=pretrained, features_only=True, out_indices=(2, 3, 4))
            cc = self.cnn.feature_info.channels()
        if mode in ("hybrid", "swin"):
            self.swin = timm.create_model(swin_name, pretrained=pretrained, features_only=True,
                                          out_indices=(1, 2, 3), img_size=img_size)
            tc = self.swin.feature_info.channels()
        fuse = []
        for i in range(3):
            if mode == "hybrid":
                fuse.append(CAFM(cc[i], tc[i], d) if fusion == "cafm" else ConcatFusion(cc[i], tc[i], d))
            else:
                c = cc[i] if mode == "cnn" else tc[i]
                fuse.append(nn.Sequential(nn.Conv2d(c, d, 1, bias=False), nn.BatchNorm2d(d), nn.SiLU()))
        self.fuse = nn.ModuleList(fuse)
        self.bifpn = BiFPN3(d)

    def forward(self, x):
        fc = list(self.cnn(x)) if hasattr(self, "cnn") else [None] * 3
        ft = [None] * 3
        if hasattr(self, "swin"):  # timm renvoie les cartes Swin en NHWC
            ft = [f if f.shape[1] == c else f.permute(0, 3, 1, 2).contiguous()
                  for f, c in zip(self.swin(x), self.swin.feature_info.channels())]
        if self.keep_grad:  # nécessaire pour Grad-CAM
            for f in (fc[-1], ft[-1]):
                if f is not None:
                    f.retain_grad()
        if self.mode == "hybrid":
            p = [m(a, b) for m, a, b in zip(self.fuse, fc, ft)]
        else:
            p = [m(s) for m, s in zip(self.fuse, fc if self.mode == "cnn" else ft)]
        feats = OrderedDict(zip(("p3", "p4", "p5"), self.bifpn(*p)))
        self.cache = dict(cnn=fc, trf=ft, feats=feats)
        return feats


class XAIHybridNet(nn.Module):
    def __init__(self, mode="hybrid", fusion="cafm", img_size=512, pretrained=True, use_det=True, num_classes=3):
        super().__init__()
        backbone = HybridBackbone(mode, fusion, img_size, pretrained=pretrained)
        d = backbone.out_channels
        self.use_det = use_det
        if use_det:
            from torchvision.models.detection import FCOS
            from torchvision.models.detection.anchor_utils import AnchorGenerator
            ag = AnchorGenerator(sizes=((8,), (16,), (32,)), aspect_ratios=((1.0,),) * 3)
            self.det = FCOS(backbone, num_classes=2, min_size=img_size, max_size=img_size,
                            image_mean=[0.0, 0.0, 0.0], image_std=[1.0, 1.0, 1.0], anchor_generator=ag,
                            score_thresh=0.05, nms_thresh=0.5, detections_per_img=8)
        else:
            self.enc = backbone
        self.att_pool = nn.Conv2d(d, 1, 1)
        self.cls_head = nn.Sequential(nn.Linear(d, 512), nn.GELU(), nn.Dropout(0.3), nn.Linear(512, num_classes))
        self.log_vars = nn.Parameter(torch.zeros(2))  # pondération d'incertitude (Kendall et al. 2018)

    @property
    def backbone(self):
        return self.det.backbone if self.use_det else self.enc

    def pool(self, p5):
        a = torch.softmax(self.att_pool(p5).flatten(1), 1)  # attention pooling
        return (p5.flatten(2) * a.unsqueeze(1)).sum(-1)

    def forward_cls(self, x, return_z=False):
        z = self.pool(self.backbone(x)["p5"])
        logits = self.cls_head(z)
        return (logits, z) if return_z else logits

    def forward(self, x, targets=None):
        """Train : (logits, pertes FCOS, features). Eval : (logits, détections, features)."""
        if not self.use_det:
            feats = self.backbone(x)
            return self.cls_head(self.pool(feats["p5"])), None, feats
        det = self.det(list(x), targets) if self.training else self.det(list(x))
        feats = self.backbone.cache["feats"]
        return self.cls_head(self.pool(feats["p5"])), det, feats


def build_model(cfg, pretrained=True):
    return XAIHybridNet(cfg["mode"], cfg["fusion"], cfg["size"], pretrained, not cfg["no_det"])


# ============================================================================
# 4. Pertes
# ============================================================================
def focal_ce(logits, target, gamma=2.0, smoothing=0.1):
    logp = F.log_softmax(logits.float(), 1)
    n = logits.shape[1]
    t = torch.full_like(logp, smoothing / (n - 1)).scatter_(1, target[:, None], 1 - smoothing)
    return (-(t * (1 - logp.exp()) ** gamma * logp).sum(1)).mean()


def multitask_loss(model, logits, det_losses, feats, y, lambda_coh=0.5):
    l_cls = focal_ce(logits, y)
    if det_losses is None:
        return l_cls, dict(cls=l_cls.item())
    l_det = sum(det_losses.values())
    # Cohérence : P(opacité) de la tête de classification ≈ score maximal de la tête de détection
    head = model.det.head(list(feats.values()))
    det_score = torch.sigmoid(head["cls_logits"][..., 1].float()).amax(1)
    p_op = torch.softmax(logits.float(), 1)[:, OPACITY]
    l_coh = F.mse_loss(p_op, det_score)
    s = model.log_vars
    loss = torch.exp(-s[0]) * l_cls + s[0] + torch.exp(-s[1]) * l_det + s[1] + lambda_coh * l_coh
    return loss, dict(cls=l_cls.item(), det=l_det.item(), coh=l_coh.item())


class EMA:
    def __init__(self, model, decay=0.999):
        self.m = copy.deepcopy(model).eval()
        self.decay = decay
        for p in self.m.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        msd = model.state_dict()
        for k, v in self.m.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(self.decay).add_(msd[k].detach(), alpha=1 - self.decay)
            else:
                v.copy_(msd[k])


# ============================================================================
# 5. Métriques
# ============================================================================
def iou_matrix(a, b):
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def rsna_score(gts, preds, thresholds=np.arange(0.40, 0.751, 0.05)):
    """Métrique officielle RSNA : moyenne sur les images de la moyenne sur les seuils IoU
    de TP / (TP + FP + FN). Les images sans vérité terrain ni prédiction sont ignorées."""
    scores = []
    for g, (pb, ps) in zip(gts, preds):
        if len(g) == 0 and len(pb) == 0:
            continue
        if len(g) == 0 or len(pb) == 0:
            scores.append(0.0)
            continue
        pb = pb[np.argsort(-ps)]
        ious = iou_matrix(pb, g)
        s = []
        for t in thresholds:
            used, tp = np.zeros(len(g), bool), 0
            for i in range(len(pb)):
                cand = np.where(~used & (ious[i] > t))[0]
                if len(cand):
                    used[cand[np.argmax(ious[i, cand])]] = True
                    tp += 1
            s.append(tp / (len(pb) + len(g) - tp))
        scores.append(np.mean(s))
    return float(np.mean(scores)) if scores else 0.0


def postprocess(dets, probs, det_thr, cls_thr):
    out = []
    for d, p in zip(dets, probs):
        keep = (d["scores"] >= det_thr) & (d["labels"] == 1)
        if p[OPACITY] < cls_thr:
            keep[:] = False
        out.append((d["boxes"][keep], d["scores"][keep]))
    return out


def tune_thresholds(dets, probs, gts, fine=True):
    grid_d = np.arange(0.10, 0.86, 0.05) if fine else np.arange(0.2, 0.71, 0.1)
    grid_c = [0.0, 0.2, 0.3, 0.4, 0.5, 0.6] if fine else [0.0, 0.4]
    best = (-1.0, 0.3, 0.0)
    for dt in grid_d:
        for ct in grid_c:
            s = rsna_score(gts, postprocess(dets, probs, dt, ct))
            if s > best[0]:
                best = (s, float(dt), float(ct))
    return best


def cls_metrics(y, p):
    from sklearn.metrics import (average_precision_score, balanced_accuracy_score, f1_score,
                                 roc_auc_score, confusion_matrix)
    pred = p.argmax(1)
    auc = [roc_auc_score(y == k, p[:, k]) for k in range(p.shape[1])]
    yb, pb = y == OPACITY, pred == OPACITY
    tp, fn = (yb & pb).sum(), (yb & ~pb).sum()
    tn, fp = (~yb & ~pb).sum(), (~yb & pb).sum()
    return dict(auc_per_class=[float(a) for a in auc], auc_macro=float(np.mean(auc)),
                ap_per_class=[float(average_precision_score(y == k, p[:, k])) for k in range(p.shape[1])],
                auc_opacity_vs_rest=float(roc_auc_score(yb, p[:, OPACITY])),
                f1_macro=float(f1_score(y, pred, average="macro")),
                balanced_acc=float(balanced_accuracy_score(y, pred)),
                sensitivity=float(tp / max(tp + fn, 1)), specificity=float(tn / max(tn + fp, 1)),
                confusion=confusion_matrix(y, pred).tolist())


def bootstrap_ci(y, p, fn, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 2:
            continue
        vals.append(fn(y[i], p[i]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def ece_score(y, p, bins=15):
    conf, pred = p.max(1), p.argmax(1)
    e = 0.0
    for lo in np.linspace(0, 1, bins + 1)[:-1]:
        m = (conf > lo) & (conf <= lo + 1 / bins)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def fit_temperature(logits, y):
    # recherche sur grille de log T (minimise la NLL de validation) : l'ancien LBFGS sur T borné
    # se bloquait à la borne 0,05 (gradient nul du clamp) et dégradait l'ECE
    lg, yt = torch.tensor(logits).float(), torch.tensor(y).long()
    grid = torch.logspace(-1, 1, 401)  # T de 0,1 à 10
    nll = torch.stack([F.cross_entropy(lg / t, yt) for t in grid])
    return float(grid[nll.argmin()])


@torch.no_grad()
def predict(model, dl, dev):
    model.eval()
    logits, ys, pids, dets, gts = [], [], [], [], []
    for x, t, y, p in dl:
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            lg, det, _ = model(x.to(dev, non_blocking=True))
        logits.append(lg.float().cpu())
        ys.append(y)
        pids += p
        gts += [tt["boxes"].numpy() for tt in t]
        if det is not None:
            dets += [{k: v.float().cpu().numpy() if v.is_floating_point() else v.cpu().numpy()
                      for k, v in d.items()} for d in det]
    logits = torch.cat(logits).numpy()
    return dict(logits=logits, probs=torch.softmax(torch.tensor(logits), 1).numpy(),
                y=torch.cat(ys).numpy(), pids=pids, dets=dets or None, gts=gts)


# ============================================================================
# 6. Entraînement
# ============================================================================
def make_loaders(out, cfg, fold, subset=0, bs=8, workers=4):
    splits, boxes = pd.read_csv(out / "splits.csv"), pd.read_csv(out / "boxes.csv")
    if fold >= 0:
        dev = splits[splits.split != "test"]
        tr, va = dev[dev.fold != fold], dev[dev.fold == fold]
    else:
        tr, va = splits[splits.split == "train"], splits[splits.split == "val"]
    te = splits[splits.split == "test"]
    if subset:  # mode « essai rapide » (mise au point sur CPU / petit GPU)
        tr = pd.concat([g.sample(min(len(g), subset // 3), random_state=0) for _, g in tr.groupby("cls")])
        va = va.sample(min(len(va), max(subset // 4, 30)), random_state=0)
        te = te.sample(min(len(te), max(subset // 4, 30)), random_state=0)
    cache, size = out / "cache_png", cfg["size"]
    w = 1.0 / tr.cls.map(tr.cls.value_counts()).values  # échantillonnage pondéré par classe
    sampler = WeightedRandomSampler(torch.tensor(w, dtype=torch.double), len(tr), replacement=True)
    kw = dict(num_workers=workers, collate_fn=collate, pin_memory=True)
    dl_tr = DataLoader(RSNADataset(tr, boxes, cache, size, True), bs, sampler=sampler, drop_last=True, **kw)
    dl_va = DataLoader(RSNADataset(va, boxes, cache, size, False), bs * 2, shuffle=False, **kw)
    dl_te = DataLoader(RSNADataset(te, boxes, cache, size, False), bs * 2, shuffle=False, **kw)
    return dl_tr, dl_va, dl_te


def cmd_train(args):
    seed_everything(args.seed)
    out, dev = Path(args.out), get_device()
    if not (out / "dataset_stats.json").exists():
        raise SystemExit(f"{out / 'dataset_stats.json'} introuvable : lancer d'abord la commande « prepare »")
    size = json.load(open(out / "dataset_stats.json"))["size"]
    cfg = dict(mode=args.mode, fusion=args.fusion, size=size, no_det=args.no_det)
    name = args.run or f"{args.mode}_{args.fusion}{'_nodet' if args.no_det else ''}{f'_f{args.fold}' if args.fold >= 0 else ''}"
    run = out / "runs" / name
    run.mkdir(parents=True, exist_ok=True)
    json.dump(cfg, open(run / "config.json", "w"), indent=2)
    dl_tr, dl_va, _ = make_loaders(out, cfg, args.fold, args.subset, args.bs, args.workers)
    log(f"Run {name} | {len(dl_tr.dataset)} train / {len(dl_va.dataset)} val | device {dev}")

    model = build_model(cfg, pretrained=True).to(dev)
    log(f"Paramètres : {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    total, warm = args.epochs * len(dl_tr), max(1, args.warmup * len(dl_tr))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: s / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    ema = EMA(model)
    start, best, bad = 0, -1.0, 0
    if args.resume and (run / "last.pt").exists():
        ck = torch.load(run / "last.pt", map_location=dev, weights_only=False)
        model.load_state_dict(ck["raw"]); ema.m.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        start, best, bad = ck["epoch"] + 1, ck["best"], ck["bad"]
        log(f"Reprise à l'époque {start} (meilleur score {best:.4f})")

    t0 = time.time()
    for epoch in range(start, args.epochs):
        model.train()
        te, run_loss, n = time.time(), 0.0, 0
        for it, (x, t, y, _) in enumerate(dl_tr):
            x, y = x.to(dev, non_blocking=True), y.to(dev)
            t = [{k: v.to(dev) for k, v in tt.items()} for tt in t]
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                logits, det_losses, feats = model(x, t)
                loss, parts = multitask_loss(model, logits, det_losses, feats, y, args.lambda_coh)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt); scaler.update(); sched.step(); ema.update(model)
            run_loss, n = run_loss + loss.item(), n + 1
            if it % 100 == 0:
                log(f"ep {epoch} it {it}/{len(dl_tr)} loss {loss.item():.4f} {parts}")

        pr = predict(ema.m, dl_va, dev)
        m = cls_metrics(pr["y"], pr["probs"])
        rs = tune_thresholds(pr["dets"], pr["probs"], pr["gts"], fine=False)[0] if pr["dets"] else 0.0
        score = 0.5 * m["auc_macro"] + 0.5 * rs if pr["dets"] else m["auc_macro"]
        rec = dict(epoch=epoch, loss=run_loss / max(n, 1), auc_macro=m["auc_macro"], f1_macro=m["f1_macro"],
                   rsna=rs, score=score, minutes=(time.time() - te) / 60)
        log(rec)
        hist = run / "history.csv"
        pd.DataFrame([rec]).to_csv(hist, mode="a", header=not hist.exists(), index=False)
        if score > best:
            best, bad = score, 0
            torch.save({"model": ema.m.state_dict(), "cfg": cfg, "epoch": epoch, "score": score}, run / "best.pt")
            log(f"  -> meilleur modèle enregistré ({score:.4f})")
        else:
            bad += 1
        torch.save({"raw": model.state_dict(), "model": ema.m.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch,
                    "best": best, "bad": bad, "cfg": cfg}, run / "last.pt")
        if bad >= args.patience:
            log("Arrêt anticipé")
            break
        ep_time = time.time() - te
        if time.time() - t0 + 1.5 * ep_time > args.time_limit_h * 3600:
            log("Limite de temps de session atteinte : relancer la même commande avec --resume")
            break


# ============================================================================
# 7. Évaluation (test figé)
# ============================================================================
def load_run(out, run, dev):
    ck = torch.load(out / "runs" / run / "best.pt", map_location=dev, weights_only=False)
    model = build_model(ck["cfg"], pretrained=False).to(dev).eval()
    model.load_state_dict(ck["model"])
    return model, ck["cfg"]


def cmd_evaluate(args):
    from sklearn.metrics import roc_auc_score, roc_curve
    out, dev = Path(args.out), get_device()
    model, cfg = load_run(out, args.run, dev)
    _, dl_va, dl_te = make_loaders(out, cfg, -1, args.subset, args.bs, args.workers)
    va, te = predict(model, dl_va, dev), predict(model, dl_te, dev)
    res = {"run": args.run, "n_test": int(len(te["y"]))}

    # Classification + IC 95 % bootstrap
    res["classification"] = cls_metrics(te["y"], te["probs"])
    yb = (te["y"] == OPACITY).astype(int)
    res["ci95_auc_opacity"] = bootstrap_ci(yb, te["probs"][:, OPACITY], roc_auc_score, args.bootstrap)
    res["ci95_auc_macro"] = bootstrap_ci(
        te["y"], te["probs"], lambda y, p: np.mean([roc_auc_score(y == k, p[:, k]) for k in range(3)]), args.bootstrap)

    # Calibration : ECE avant / après temperature scaling (T ajusté sur la validation)
    T = fit_temperature(va["logits"], va["y"])
    p_cal = torch.softmax(torch.tensor(te["logits"]) / T, 1).numpy()
    res["calibration"] = dict(T=T, ece_before=ece_score(te["y"], te["probs"]), ece_after=ece_score(te["y"], p_cal),
                              brier_opacity=float(np.mean((p_cal[:, OPACITY] - yb) ** 2)))

    # Détection : seuils ajustés sur la validation puis appliqués au test
    if te["dets"]:
        s_val, dt, ct = tune_thresholds(va["dets"], va["probs"], va["gts"])
        pred_te = postprocess(te["dets"], te["probs"], dt, ct)
        res["detection"] = dict(det_thr=dt, cls_thr=ct, rsna_val=s_val, rsna_test=rsna_score(te["gts"], pred_te))
        try:
            from torchmetrics.detection import MeanAveragePrecision
            mAP = MeanAveragePrecision(iou_type="bbox")
            mAP.update([dict(boxes=torch.tensor(d["boxes"]), scores=torch.tensor(d["scores"]),
                             labels=torch.tensor(d["labels"])) for d in te["dets"]],
                       [dict(boxes=torch.tensor(g), labels=torch.ones(len(g), dtype=torch.int64)) for g in te["gts"]])
            r = mAP.compute()
            res["detection"].update(mAP_50=float(r["map_50"]), mAP_50_95=float(r["map"]))
        except Exception as e:
            log(f"mAP non calculé (installer torchmetrics + pycocotools) : {e}")

    # Équité : AUC opacité par sous-groupe
    meta = pd.read_csv(out / "splits.csv").set_index("patientId").loc[te["pids"]]
    sub = {}
    for col in ("sex", "view", "age_bin"):
        for g in meta[col].dropna().unique():
            m = (meta[col] == g).values
            if m.sum() > 30 and len(np.unique(yb[m])) == 2:
                sub[f"{col}={g}"] = dict(n=int(m.sum()), auc=float(roc_auc_score(yb[m], te["probs"][m, OPACITY])))
    res["subgroups"] = sub

    ev = out / "runs" / args.run / "eval"
    ev.mkdir(exist_ok=True)
    json.dump(res, open(ev / "results_test.json", "w"), indent=2)
    pd.DataFrame(dict(patientId=te["pids"], y=te["y"], **{f"p_{k}": p_cal[:, k] for k in range(3)})).to_csv(
        ev / "predictions_test.csv", index=False)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5, 5))
        for k, c in enumerate(CLASSES):
            fpr, tpr, _ = roc_curve(te["y"] == k, p_cal[:, k])
            ax.plot(fpr, tpr, lw=2, label=f"{c} (AUC {res['classification']['auc_per_class'][k]:.3f})")
        ax.plot([0, 1], [0, 1], "--", color="#898781", lw=1)
        ax.set_xlabel("1 - Spécificité"); ax.set_ylabel("Sensibilité"); ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(ev / "roc_test.png", dpi=300); plt.close(fig)
    except Exception as e:
        log(f"Figure ROC non générée : {e}")
    print(json.dumps(res, indent=2))


# ============================================================================
# 8. Explicabilité (XAI)
# ============================================================================
def gradcam_pp(A, g):
    g2, g3 = g.pow(2), g.pow(3)
    a = g2 / (2 * g2 + A.sum((2, 3), keepdim=True) * g3 + 1e-7)
    a = torch.where(g != 0, a, torch.zeros_like(a))
    w = (a * F.relu(g)).sum((2, 3), keepdim=True)
    return F.relu((w * A).sum(1, keepdim=True))


def gradcam(A, g):
    return F.relu((g.mean((2, 3), keepdim=True) * A).sum(1, keepdim=True))


def hirescam(A, g):
    """HiResCAM (Draelos & Carin 2020) : gradient × activation élément par élément, sans moyenne spatiale.
    Le Grad-CAM classique sur le dernier étage Swin produisait des pics sur les bords de l'image."""
    return F.relu((g * A).sum(1, keepdim=True))


def frame_mask(size, frac=1 / 16):
    """Cadre extérieur de l'image (largeur size·frac) : sert à mesurer les artefacts de bord."""
    w, m = max(1, int(size * frac)), np.zeros((size, size), bool)
    m[:w], m[-w:], m[:, :w], m[:, -w:] = True, True, True, True
    return m


class LungMasker:
    """Masque pulmonaire (PSPNet de TorchXRayVision). Si indisponible : masque plein."""

    def __init__(self, dev, dil=15):
        self.dev, self.ok, self.dil = dev, False, dil  # dil : noyau de dilatation (px à 512 ; 1 = aucune)
        self.last_lr = None
        try:
            import torchxrayvision as xrv
            self.seg = xrv.baseline_models.chestx_det.PSPNet().to(dev).eval()
            self.idx = [self.seg.targets.index("Left Lung"), self.seg.targets.index("Right Lung")]
            self.ok = True
        except Exception as e:
            log(f"Masque pulmonaire indisponible ({e}) -> masque plein")

    @torch.no_grad()
    def raw(self, gray):
        """Masque binaire non dilaté (1,1,512,512) ; self.last_lr garde les poumons gauche et droit séparés."""
        img = cv2.resize(gray, (512, 512)).astype(np.float32) / 255 * 2048 - 1024
        o = torch.sigmoid(self.seg(torch.from_numpy(img)[None, None].to(self.dev)))[:, self.idx] > 0.5
        self.last_lr = o[0].cpu().numpy()
        return o.amax(1, keepdim=True).float()

    def dilate(self, m, size, dil=None):
        dil = self.dil if dil is None else dil
        if dil > 1:
            m = F.max_pool2d(m, dil, 1, dil // 2)  # légère dilatation (plèvre) ; 15 = réglage de l'article
        return F.interpolate(m, size=(size, size), mode="nearest")

    @torch.no_grad()
    def __call__(self, gray, size, dil=None):
        if not self.ok:
            return torch.ones(1, 1, size, size, device=self.dev)
        return self.dilate(self.raw(gray), size, dil)


def integrated_gradients(model, x, cls_idx=OPACITY, steps=32, chunk=4):
    from torchvision.transforms.functional import gaussian_blur
    base = gaussian_blur(x, 51, 20.0)  # référence : image floutée
    total = torch.zeros_like(x)
    alphas = torch.linspace(1.0 / steps, 1.0, steps, device=x.device)
    for i in range(0, steps, chunk):
        xi = (base + alphas[i:i + chunk].view(-1, 1, 1, 1) * (x - base)).requires_grad_(True)
        with torch.enable_grad():
            g, = torch.autograd.grad(model.forward_cls(xi)[:, cls_idx].sum(), xi)
        total += g.sum(0, keepdim=True)
    ig = ((x - base) * total / steps).abs().sum(1, keepdim=True)
    return norm01(gaussian_blur(ig, 31, 8.0))


def explain_maps(model, x, lung, ig_steps=32, ig_floor=0.25, cls_idx=OPACITY):
    """Calcule M_cnn (Grad-CAM++), M_trf (HiResCAM Swin × attention CAFM reçue), M_ig et Fused-CAM.
    M_trf_gc (Grad-CAM Swin, ancienne version) est conservée pour comparaison mais n'entre pas dans la fusion."""
    bb, size = model.backbone, x.shape[-1]
    up = lambda m: norm01(F.interpolate(m.float(), size=(size, size), mode="bilinear", align_corners=False))
    bb.keep_grad = True
    model.zero_grad(set_to_none=True)
    with torch.enable_grad():
        logits = model.forward_cls(x)
        logits[:, cls_idx].sum().backward()
    bb.keep_grad = False
    c, maps = bb.cache, {}
    if c["cnn"][-1] is not None:
        maps["M_cnn"] = up(gradcam_pp(c["cnn"][-1].detach(), c["cnn"][-1].grad))
    alpha = {"cnn": 1.0, "swin": 0.0}.get(bb.mode, 0.5)  # 0,5 si fusion par concaténation
    if c["trf"][-1] is not None:
        A_t, g_t = c["trf"][-1].detach(), c["trf"][-1].grad
        maps["M_trf_gc"] = up(gradcam(A_t, g_t))
        mt = up(hirescam(A_t, g_t))
        fz = bb.fuse[2]
        if isinstance(fz, CAFM):
            s = int(math.isqrt(fz.last_attn.shape[-1]))
            recv = fz.last_attn.float().mean(1).reshape(-1, 1, s, s)  # attention reçue par chaque région Swin
            mt = norm01(mt * (0.5 + 0.5 * up(recv)))
            alpha = float(fz.last_alpha.mean())
        maps["M_trf"] = mt
    model.zero_grad(set_to_none=True)
    maps["M_ig"] = integrated_gradients(model, x, cls_idx, ig_steps)
    if "M_cnn" in maps and "M_trf" in maps:
        base = norm01(alpha * maps["M_cnn"] + (1 - alpha) * maps["M_trf"])
    else:
        base = maps.get("M_cnn", maps.get("M_trf"))
    # carte avant masque : sert à la stabilité et au sanity check (le masque commun gonflerait le SSIM)
    maps["_fused_raw"] = norm01(base * (ig_floor + (1 - ig_floor) * maps["M_ig"]))
    maps["Fused_CAM"] = norm01(maps["_fused_raw"] * lung)
    p = torch.softmax(logits.detach().float(), 1)[0].cpu().numpy()
    return maps, alpha, p


def box_mask(boxes, size):
    m = np.zeros((size, size), bool)
    for x1, y1, x2, y2 in np.asarray(boxes).astype(int):
        m[max(y1, 0):y2, max(x1, 0):x2] = True
    return m


def saliency_metrics(sal, gt, lung=None, frame=None):
    i = np.unravel_index(sal.argmax(), sal.shape)
    binm = sal >= 0.5 * sal.max()
    inter = (binm & gt).sum()
    r = dict(pointing_game=float(gt[i]), iou=float(inter / ((binm | gt).sum() + 1e-6)),
             dice=float(2 * inter / (binm.sum() + gt.sum() + 1e-6)),
             energy_in_box=float(sal[gt].sum() / (sal.sum() + 1e-6)))
    if lung is not None:
        r["energy_out_lung"] = float(sal[~lung].sum() / (sal.sum() + 1e-6))
    if frame is not None:  # à comparer à la surface du cadre (≈ 0,23 de l'image pour frac = 1/16)
        r["energy_border"] = float(sal[frame].sum() / (sal.sum() + 1e-6))
    return r


@torch.no_grad()
def deletion_insertion(model, x, sal, cls_idx=OPACITY, steps=20, chunk=7):
    from torchvision.transforms.functional import gaussian_blur
    blur = gaussian_blur(x, 51, 20.0)
    order = torch.argsort(sal.flatten(), descending=True)
    n, H, W = order.numel(), x.shape[-2], x.shape[-1]
    dels, ins = [], []
    for k in range(steps + 1):
        m = torch.zeros(n, device=x.device)
        m[order[: int(n * k / steps)]] = 1
        m = m.view(1, 1, H, W)
        dels.append(x * (1 - m) + blur * m)
        ins.append(blur * (1 - m) + x * m)

    def probs(batch):
        out = []
        for i in range(0, len(batch), chunk):
            with torch.autocast(device_type=x.device.type, dtype=torch.float16, enabled=x.device.type == "cuda"):
                out.append(torch.softmax(model.forward_cls(torch.cat(batch[i:i + chunk])).float(), 1)[:, cls_idx])
        return torch.cat(out).cpu().numpy()

    return float(_trapz(probs(dels), dx=1 / steps)), float(_trapz(probs(ins), dx=1 / steps))


def save_overlay(path, gray, gt, pred, maps, p, alpha):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as pa
    keys = [k for k in ("M_cnn", "M_trf", "M_ig", "_fused_raw", "Fused_CAM") if k in maps]
    titles = {"M_cnn": "Grad-CAM++ (CNN)", "M_trf": "Swin (HiResCAM)", "M_ig": "Integrated Gradients",
              "_fused_raw": "Fused-CAM sans masque", "Fused_CAM": f"Fused-CAM (α = {alpha:.2f})"}
    fig, axs = plt.subplots(1, len(keys) + 1, figsize=(3.2 * (len(keys) + 1), 3.4))
    axs[0].imshow(gray, cmap="gray")
    for b in gt:
        axs[0].add_patch(pa.Rectangle(b[:2], b[2] - b[0], b[3] - b[1], fill=False, ec="#1baf7a", lw=2))
    for b in pred:
        axs[0].add_patch(pa.Rectangle(b[:2], b[2] - b[0], b[3] - b[1], fill=False, ec="#e34948", lw=2, ls="--"))
    axs[0].set_title(f"P(opacité) = {p[OPACITY]:.2f}\nvert : radiologue, rouge : modèle", fontsize=9)
    for ax, k in zip(axs[1:], keys):
        ax.imshow(gray, cmap="gray")
        ax.imshow(maps[k][0, 0].cpu().numpy(), cmap="jet", alpha=0.45)
        ax.set_title(titles[k], fontsize=9)
    for ax in axs:
        ax.axis("off")
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def cmd_explain(args):
    from skimage.metrics import structural_similarity as ssim
    out, dev = Path(args.out), get_device()
    model, cfg = load_run(out, args.run, dev)
    size = cfg["size"]
    xdir = out / "runs" / args.run / "xai"
    (xdir / "figures").mkdir(parents=True, exist_ok=True)
    splits, boxes = pd.read_csv(out / "splits.csv"), pd.read_csv(out / "boxes.csv")
    test = splits[splits.split == "test"]
    pos = test[test.cls == OPACITY].sample(min(args.n, (test.cls == OPACITY).sum()), random_state=0)
    bdict = {p: g[["x1", "y1", "x2", "y2"]].values for p, g in boxes.groupby("patientId")}
    lung_model = LungMasker(dev)
    frame = frame_mask(size)

    # (0) Contrôle : image uniforme (aucune information). Une carte qui s'allume encore sur les bords
    # révèle un artefact de la méthode, pas une explication
    x0 = to_tensor(np.full((size, size), 128, np.uint8))[None].to(dev)
    m0, _, _ = explain_maps(model, x0, torch.ones(1, 1, size, size, device=dev), args.ig_steps)
    control = {k: float(v[0, 0].cpu().numpy()[frame].sum() / (v[0, 0].cpu().numpy().sum() + 1e-6))
               for k, v in m0.items() if k in ("M_cnn", "M_trf", "M_trf_gc")}
    log("Contrôle image uniforme, énergie sur le cadre (surface du cadre = "
        f"{frame.mean():.3f}) :", {k: round(v, 3) for k, v in control.items()})

    # (a) Distribution de α (part du CNN) par classe sur tout le test
    if cfg["mode"] == "hybrid" and cfg["fusion"] == "cafm":
        ds = RSNADataset(test, boxes, out / "cache_png", size, False)
        rows = []
        with torch.no_grad():
            for x, _, y, p in DataLoader(ds, args.bs * 2, collate_fn=collate, num_workers=args.workers):
                model.forward_cls(x.to(dev))
                a = model.backbone.fuse[2].last_alpha.cpu().numpy()
                rows += [dict(patientId=pp, cls=int(yy), alpha=float(aa)) for pp, yy, aa in zip(p, y, a)]
        al = pd.DataFrame(rows)
        al.to_csv(xdir / "alpha_test.csv", index=False)
        log("α moyen par classe :", al.groupby("cls").alpha.describe().round(3).to_dict())

    # (b) Cartes + métriques XAI sur les patients positifs (boîtes de radiologues)
    recs, fused_cache = [], {}
    for i, r in enumerate(pos.itertuples()):
        gray = cv2.imread(str(out / "cache_png" / f"{r.patientId}.png"), cv2.IMREAD_GRAYSCALE)
        x = to_tensor(gray)[None].to(dev)
        lung = lung_model(gray, size)
        maps, alpha, p = explain_maps(model, x, lung, args.ig_steps)
        gt = bdict.get(r.patientId, np.zeros((0, 4)))
        gtm, lm = box_mask(gt, size), (lung[0, 0].cpu().numpy() > 0) if lung_model.ok else None
        rec = dict(patientId=r.patientId, view=r.view, p_opacity=float(p[OPACITY]), alpha=alpha)
        for k, m in maps.items():
            if k.startswith("_"):
                continue
            sal = m[0, 0].cpu().numpy()
            for mk, mv in saliency_metrics(sal, gtm, lm, frame).items():
                rec[f"{k}_{mk}"] = mv
            if i < args.n_faith and k != "M_trf_gc":  # fidélité (coûteux)
                rec[f"{k}_deletion"], rec[f"{k}_insertion"] = deletion_insertion(model, x, m[0, 0])
        # Fused-CAM AVANT masque pulmonaire : seule version qui peut révéler un raccourci hors poumon
        raw = maps["_fused_raw"][0, 0].cpu().numpy()
        for mk, mv in saliency_metrics(raw, gtm, lm, frame).items():
            rec[f"Fused_raw_{mk}"] = mv
        if i < args.n_stab:  # robustesse : SSIM sous bruit imperceptible
            m2, _, _ = explain_maps(model, x + 0.01 * torch.randn_like(x), lung, args.ig_steps)
            rec["Fused_CAM_ssim_noise"] = float(ssim(maps["_fused_raw"][0, 0].cpu().numpy(),
                                                     m2["_fused_raw"][0, 0].cpu().numpy(), data_range=1.0))
            fused_cache[r.patientId] = (x, lung, maps["_fused_raw"][0, 0].cpu().numpy())
        if i < args.n_fig:
            pred = np.zeros((0, 4))
            if cfg["no_det"] is False:
                with torch.no_grad():
                    _, det, _ = model(x)
                d = det[0]
                pred = d["boxes"][d["scores"] > args.det_thr].cpu().numpy()
            save_overlay(xdir / "figures" / f"{r.patientId}.png", gray, gt, pred, maps, p, alpha)
        recs.append(rec)
        if i % 20 == 0:
            log(f"XAI {i}/{len(pos)}")
    df = pd.DataFrame(recs)
    df.to_csv(xdir / "xai_metrics_per_case.csv", index=False)

    # (c) Sanity check (Adebayo et al.) : randomisation des couches hautes -> la carte doit changer
    model.backbone.cache = {}  # tenseurs non-feuilles : non copiables
    rnd = copy.deepcopy(model)
    for mod in [rnd.cls_head, rnd.att_pool, rnd.backbone.bifpn, rnd.backbone.fuse]:
        for p_ in mod.modules():
            if hasattr(p_, "reset_parameters"):
                p_.reset_parameters()
    sims = []
    for pid, (x, lung, f0) in fused_cache.items():
        m_r, _, _ = explain_maps(rnd, x, lung, args.ig_steps)
        sims.append(ssim(f0, m_r["_fused_raw"][0, 0].cpu().numpy(), data_range=1.0))
    # Fused_CAM_energy_out_lung / _border valent ~0 par construction (masque) : ne pas les présenter comme résultats
    skip = ("patientId", "view", "Fused_CAM_energy_out_lung", "Fused_CAM_energy_border")
    num = [c for c in df.columns if c not in skip]
    summary = {c: float(df[c].mean()) for c in num}
    summary["sanity_ssim_randomized"] = float(np.mean(sims)) if sims else None
    summary["lung_mask_used"] = lung_model.ok
    summary["border_area_frac"] = float(frame.mean())
    summary["control_uniform_energy_border"] = control
    # Raccourci de vue : énergie hors poumon / sur le cadre des cartes NON masquées, AP contre PA
    sc = [c for c in num if c.endswith(("energy_out_lung", "energy_border", "pointing_game"))]
    summary["by_view"] = {v: {"n": int(len(g)), **{c: float(g[c].mean()) for c in sc}}
                          for v, g in df.groupby("view")}
    json.dump(summary, open(xdir / "xai_summary.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))


def load_folder_images(folder, size, exts=(".png", ".jpg", ".jpeg")):
    files = sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in exts)
    return files, [preprocess_gray(cv2.imread(str(f), cv2.IMREAD_GRAYSCALE), size) for f in files]


def cmd_tcav(args):
    """TCAV : dossier --concepts contenant un sous-dossier par concept (ex. consolidation,
    epanchement, materiel_medical, ...) et un sous-dossier « random » d'images quelconques.
    Avec --concepts auto : concepts construits depuis RSNA (train) sous forme de paires contrastées,
    par ex. vue AP contre vue PA parmi les images sans opacité (direction « vue » pure)."""
    from scipy.stats import ttest_ind
    from sklearn.linear_model import LogisticRegression
    out, dev = Path(args.out), get_device()
    model, cfg = load_run(out, args.run, dev)
    size = cfg["size"]

    @torch.no_grad()
    def embed(grays):
        zs = []
        for i in range(0, len(grays), 16):
            x = torch.stack([to_tensor(g) for g in grays[i:i + 16]]).to(dev)
            zs.append(model.forward_cls(x, return_z=True)[1].float().cpu())
        return torch.cat(zs).numpy()

    def load_ids(ids):
        return [cv2.imread(str(out / "cache_png" / f"{p}.png"), cv2.IMREAD_GRAYSCALE) for p in ids]

    splits = pd.read_csv(out / "splits.csv")
    pos = splits[(splits.split == "test") & (splits.cls == OPACITY)].head(args.n)
    z_cls = torch.tensor(embed(load_ids(pos.patientId)), requires_grad=True)
    with torch.enable_grad():
        model.cls_head.cpu()
        g, = torch.autograd.grad(model.cls_head(z_cls)[:, OPACITY].sum(), z_cls)
        model.cls_head.to(dev)
    g = g.numpy()
    is_ap = (pos.view == "AP").values
    rng = np.random.default_rng(0)

    def tcav_runs(z_a, z_b):
        """TCAV (part des positifs dont la dérivée directionnelle est > 0) + précision du CAV sur 30 % tenus à part."""
        scores, s_ap, s_pa, accs = [], [], [], []
        for _ in range(args.runs):
            n = min(len(z_a), len(z_b))
            a, b = z_a[rng.choice(len(z_a), n, False)], z_b[rng.choice(len(z_b), n, False)]
            X, y = np.vstack([a, b]), np.r_[np.ones(n), np.zeros(n)]
            perm = rng.permutation(2 * n)
            k = int(0.7 * 2 * n)
            clf = LogisticRegression(max_iter=2000).fit(X[perm[:k]], y[perm[:k]])
            accs.append(float(clf.score(X[perm[k:]], y[perm[k:]])))
            v = clf.coef_[0] / np.linalg.norm(clf.coef_[0])
            d = g @ v > 0
            scores.append(float(d.mean()))
            s_ap.append(float(d[is_ap].mean()) if is_ap.any() else np.nan)
            s_pa.append(float(d[~is_ap].mean()) if (~is_ap).any() else np.nan)
        return scores, s_ap, s_pa, accs

    def record(name, z_a, z_b, null):
        s, s_ap, s_pa, acc = tcav_runs(z_a, z_b)
        rows.append(dict(concept=name, tcav_mean=np.mean(s), tcav_std=np.std(s),
                         tcav_pos_AP=np.nanmean(s_ap), tcav_pos_PA=np.nanmean(s_pa),
                         cav_accuracy=np.mean(acc), p_value=float(ttest_ind(s, null).pvalue)))
        log(rows[-1])

    rows = []
    if args.concepts == "auto":
        tr = splits[splits.split == "train"]
        nonop, n_c = tr[tr.cls != OPACITY], args.n_concept

        def z_of(d):
            return embed(load_ids(d.sample(min(n_c, len(d)), random_state=0).patientId))

        z_rand = embed(load_ids(tr.sample(2 * n_c, random_state=1).patientId))
        null = tcav_runs(z_rand[:n_c], z_rand[n_c:])[0]  # référence : CAV aléatoire contre aléatoire
        pairs = {  # (concept, contre-concept)
            "vue_AP_vs_PA_sans_opacite": (nonop[nonop.view == "AP"], nonop[nonop.view == "PA"]),
            "vue_AP_vs_PA_normaux": (tr[(tr.view == "AP") & (tr.cls == 0)], tr[(tr.view == "PA") & (tr.cls == 0)]),
            "opacite_vs_normal_PA": (tr[(tr.view == "PA") & (tr.cls == OPACITY)], tr[(tr.view == "PA") & (tr.cls == 0)]),
            "homme_vs_femme_sans_opacite": (nonop[nonop.sex == "M"], nonop[nonop.sex == "F"]),
        }
        for name, (da, db) in pairs.items():
            record(name, z_of(da), z_of(db), null)
    else:
        root = Path(args.concepts)
        z_rand = embed(load_folder_images(root / "random", size)[1])
        half = len(z_rand) // 2
        null = tcav_runs(z_rand[:half], z_rand[half:])[0]
        for cdir in sorted(d for d in root.iterdir() if d.is_dir() and d.name != "random"):
            record(cdir.name, embed(load_folder_images(cdir, size)[1]), z_rand, null)
    res = pd.DataFrame(rows)
    res["null_mean"], res["null_std"] = np.mean(null), np.std(null)
    res.to_csv(out / "runs" / args.run / "tcav.csv", index=False)
    print(res.round(3).to_string(index=False))


def cmd_occlusion(args):
    """Test causal du raccourci : on masque (flou fort) soit les poumons, soit tout le reste, soit le cadre
    de l'image, et on mesure l'AUC opacité sur tout le test. Si l'AUC reste haute poumons cachés,
    le modèle exploite des indices hors poumon (vue, marqueurs, matériel)."""
    from sklearn.metrics import roc_auc_score
    from torchvision.transforms.functional import gaussian_blur
    out, dev = Path(args.out), get_device()
    model, cfg = load_run(out, args.run, dev)
    size = cfg["size"]
    lung_model = LungMasker(dev, args.lung_dil)
    if not lung_model.ok:
        raise SystemExit("Le masque pulmonaire (torchxrayvision) est indispensable pour ce test")
    frame = torch.from_numpy(frame_mask(size)).to(dev)[None, None].float()
    if args.occ_fill == "fixed":
        cst = fixed_fill_values(out, lung_model, size, frame, dev)
    test = pd.read_csv(out / "splits.csv").query("split == 'test'")
    if args.subset:
        test = test.sample(min(args.subset, len(test)), random_state=0)
    rows = []
    for i, r in enumerate(test.itertuples()):
        gray = cv2.imread(str(out / "cache_png" / f"{r.patientId}.png"), cv2.IMREAD_GRAYSCALE)
        x = to_tensor(gray)[None].to(dev)
        lung = lung_model(gray, size)
        if args.occ_fill == "mean":
            # remplissage de la région par sa propre intensité moyenne : retire toute structure,
            # y compris les basses fréquences que le flou conserve
            def fill(m):
                mv = (x * m).sum(dim=(2, 3), keepdim=True) / m.sum(dim=(2, 3), keepdim=True).clamp_min(1e-6)
                return x * (1 - m) + mv * m
            var = dict(original=x, poumons_caches=fill(lung), contexte_cache=fill(1 - lung), cadre_cache=fill(frame))
        elif args.occ_fill == "fixed":
            # intensité FIXE, la même pour toutes les images (moyenne de la région sur l'entraînement) :
            # retire aussi l'intensité moyenne propre à chaque image
            def fixv(m, c):
                return x * (1 - m) + c * m
            var = dict(original=x, poumons_caches=fixv(lung, cst["lung"]), contexte_cache=fixv(1 - lung, cst["context"]),
                       cadre_cache=fixv(frame, cst["frame"]))
        else:
            blur = gaussian_blur(x, 101, 50.0)
            var = dict(original=x, poumons_caches=x * (1 - lung) + blur * lung,
                       contexte_cache=x * lung + blur * (1 - lung), cadre_cache=x * (1 - frame) + blur * frame)
        with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            p = torch.softmax(model.forward_cls(torch.cat(list(var.values()))).float(), 1)[:, OPACITY].cpu().numpy()
        rows.append(dict(patientId=r.patientId, view=r.view, y=int(r.cls == OPACITY),
                         lung_frac=float(lung.mean()), **{f"p_{k}": float(v) for k, v in zip(var, p)}))
        if i % 500 == 0:
            log(f"occlusion {i}/{len(test)}")
    df = pd.DataFrame(rows)
    name = "occlusion" if args.occ_fill == "blur" else f"occlusion_{args.occ_fill}"
    if args.lung_dil != 15:
        name += f"_dil{args.lung_dil}"
    odir = out / "runs" / args.run / name
    odir.mkdir(exist_ok=True)
    df.to_csv(odir / "occlusion_test.csv", index=False)

    def auc(d, col):
        return float(roc_auc_score(d.y, d[col])) if d.y.nunique() == 2 else None

    res = {"n": len(df), "auc_vue_seule": float(roc_auc_score(df.y, (df.view == "AP").astype(int))),
           "occ_fill": args.occ_fill, "lung_dil": args.lung_dil}
    if args.occ_fill == "fixed":
        res["fixed_values_gray"] = {k: float((v[0, 0, 0, 0].item() * STD[0] + MEAN[0]) * 255) for k, v in cst.items()}
    for k in ("original", "poumons_caches", "contexte_cache", "cadre_cache"):
        c = f"p_{k}"
        res[k] = dict(auc=auc(df, c), auc_AP=auc(df[df.view == "AP"], c), auc_PA=auc(df[df.view == "PA"], c),
                      p_moy_AP=float(df[df.view == "AP"][c].mean()), p_moy_PA=float(df[df.view == "PA"][c].mean()),
                      p_moy_positifs=float(df[df.y == 1][c].mean()), p_moy_negatifs=float(df[df.y == 0][c].mean()))
    json.dump(res, open(odir / "occlusion_summary.json", "w"), indent=2)
    print(json.dumps(res, indent=2))


def cmd_external(args):
    """Validation externe sur un dossier à sous-dossiers de classes (ex. Kermany : NORMAL / PNEUMONIA)."""
    from sklearn.metrics import roc_auc_score
    out, dev = Path(args.out), get_device()
    model, cfg = load_run(out, args.run, dev)
    files, grays = load_folder_images(args.ext_dir, cfg["size"])
    y = np.array([0 if "NORMAL" in f.parent.name.upper() else 1 for f in files])
    probs = []
    with torch.no_grad():
        for i in range(0, len(grays), 16):
            x = torch.stack([to_tensor(g) for g in grays[i:i + 16]]).to(dev)
            probs.append(torch.softmax(model.forward_cls(x).float(), 1).cpu())
    p = torch.cat(probs).numpy()
    s = 1 - p[:, 0]  # « anormal » = 1 - P(Normal)
    res = dict(n=len(y), n_pos=int(y.sum()),
               auc_p_opacity=float(roc_auc_score(y, p[:, OPACITY])),
               auc_1_minus_p_normal=float(roc_auc_score(y, s)),
               ci95_auc_1_minus_p_normal=bootstrap_ci(y, s, roc_auc_score, args.bootstrap),
               sensitivity_05=float((s[y == 1] > 0.5).mean()), specificity_05=float((s[y == 0] <= 0.5).mean()))
    json.dump(res, open(out / "runs" / args.run / f"external_{Path(args.ext_dir).name}.json", "w"), indent=2)
    print(json.dumps(res, indent=2))


# ============================================================================
# 10. Contrôles supplémentaires, tous SANS réentraînement
# ============================================================================
def fixed_fill_values(out, lung_model, size, frame, dev, n=300):
    """Intensités fixes (espace normalisé, par canal) des poumons, du contexte et du cadre, moyennées sur n images
    d'ENTRAÎNEMENT. Calculées une seule fois par dilatation et partagées par tous les modèles."""
    f = out / f"fixed_fill_d{lung_model.dil}.json"
    if f.exists():
        d = json.load(open(f))
    else:
        tr = pd.read_csv(out / "splits.csv").query("split == 'train'")
        tr = tr.sample(min(n, len(tr)), random_state=0)
        n = len(tr)
        acc = {k: [] for k in ("lung", "context", "frame")}
        for r in tr.itertuples():
            gray = cv2.imread(str(out / "cache_png" / f"{r.patientId}.png"), cv2.IMREAD_GRAYSCALE)
            x = to_tensor(gray)[None].to(dev)
            lung = lung_model(gray, size)
            for k, m in (("lung", lung), ("context", 1 - lung), ("frame", frame)):
                acc[k].append(((x * m).sum((2, 3)) / m.sum((2, 3)).clamp_min(1e-6))[0].cpu().numpy())
        d = {k: np.mean(v, 0).tolist() for k, v in acc.items()}
        d["n_train_images"] = n
        json.dump(d, open(f, "w"), indent=2)
        log("Intensités fixes (entraînement) :", d)
    return {k: torch.tensor(d[k], device=dev).view(1, 3, 1, 1) for k in ("lung", "context", "frame")}


def metrics_tie(sal, gt, lung, frame):
    """saliency_metrics, avec un Pointing Game espéré en cas d'ex aequo (cartes uniformes) :
    proportion des pixels de valeur maximale qui tombent dans une boîte."""
    r = saliency_metrics(sal, gt, lung, frame)
    r["pointing_game"] = float(gt[sal >= sal.max() - 1e-6].mean()) if gt.any() else 0.0
    return r


def ig_attr(model, x, baseline="blur", steps=32, chunk=4, cls_idx=OPACITY):
    """Attributions IG brutes et signées (1,3,H,W) + écart relatif de complétude
    |Σ attributions − (f(x) − f(référence))| / |f(x) − f(référence)| (f = logit de l'opacité)."""
    from torchvision.transforms.functional import gaussian_blur
    if baseline == "blur":
        base = gaussian_blur(x, 51, 20.0)  # référence de l'article
    else:  # image noire (niveau 0), normalisée comme les images
        base = to_tensor(np.zeros(tuple(x.shape[-2:]), np.uint8))[None].to(x.device)
    total = torch.zeros_like(x)
    alphas = torch.linspace(1.0 / steps, 1.0, steps, device=x.device)
    for i in range(0, steps, chunk):
        xi = (base + alphas[i:i + chunk].view(-1, 1, 1, 1) * (x - base)).requires_grad_(True)
        with torch.enable_grad():
            g, = torch.autograd.grad(model.forward_cls(xi)[:, cls_idx].sum(), xi)
        total += g.sum(0, keepdim=True)
    attr = (x - base) * total / steps
    with torch.no_grad():
        d = (model.forward_cls(x)[:, cls_idx] - model.forward_cls(base)[:, cls_idx]).item()
    return attr, abs(attr.sum().item() - d) / (abs(d) + 1e-6)


def ig_map(attr, mode="abs", smooth=True):
    """abs + lissage = carte IG de l'article ; « pos » = partie positive de l'attribution signée (preuve EN FAVEUR de l'opacité)."""
    from torchvision.transforms.functional import gaussian_blur
    m = attr.abs().sum(1, keepdim=True) if mode == "abs" else attr.sum(1, keepdim=True).clamp_min(0)
    return norm01(gaussian_blur(m, 31, 8.0) if smooth else m)


def cmd_explain_neg(args):
    """explications des FAUX POSITIFS et des VRAIS NÉGATIFS (patients sans opacité).
    Sans boîte de radiologue : énergie hors poumons et sur le cadre des cartes NON masquées."""
    out, dev = Path(args.out), get_device()
    model, cfg = load_run(out, args.run, dev)
    size = cfg["size"]
    xdir = out / "runs" / args.run / "xai_neg"
    (xdir / "figures").mkdir(parents=True, exist_ok=True)
    splits, boxes = pd.read_csv(out / "splits.csv"), pd.read_csv(out / "boxes.csv")
    neg = splits[(splits.split == "test") & (splits.cls != OPACITY)].reset_index(drop=True)
    probs = []
    with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
        for x, _, _, _ in DataLoader(RSNADataset(neg, boxes, out / "cache_png", size, False), args.bs * 2,
                                     collate_fn=collate, num_workers=args.workers):
            probs.append(torch.softmax(model.forward_cls(x.to(dev)).float(), 1).cpu())
    P = torch.cat(probs).numpy()
    neg = neg.assign(p_opacity=P[:, OPACITY], pred=P.argmax(1))  # même décision que le Tableau 4 (argmax)
    neg[["patientId", "cls", "view", "p_opacity", "pred"]].to_csv(xdir / "negatives_predictions.csv", index=False)
    fp, tn = neg[neg.pred == OPACITY], neg[neg.pred != OPACITY]
    log(f"Négatifs du test : {len(neg)} | faux positifs {len(fp)} | vrais négatifs {len(tn)}")
    sel = pd.concat([fp.sample(min(args.n, len(fp)), random_state=0).assign(group="FP"),
                     tn.sample(min(args.n, len(tn)), random_state=0).assign(group="TN")])
    lm, frame = LungMasker(dev), frame_mask(size)
    recs, nfig = [], 0
    for i, r in enumerate(sel.itertuples()):
        gray = cv2.imread(str(out / "cache_png" / f"{r.patientId}.png"), cv2.IMREAD_GRAYSCALE)
        x = to_tensor(gray)[None].to(dev)
        lung = lm(gray, size)
        maps, alpha, p = explain_maps(model, x, lung, args.ig_steps)
        lmk = lung[0, 0].cpu().numpy() > 0
        rec = dict(patientId=r.patientId, group=r.group, cls=int(r.cls), view=r.view, p_opacity=float(p[OPACITY]),
                   alpha=alpha, lung_frac=float(lmk.mean()))
        for k in ("M_cnn", "M_trf", "M_trf_gc", "M_ig", "_fused_raw"):
            if k in maps:
                sal, name = maps[k][0, 0].cpu().numpy(), ("Fused_raw" if k == "_fused_raw" else k)
                rec[f"{name}_energy_out_lung"] = float(sal[~lmk].sum() / (sal.sum() + 1e-6))
                rec[f"{name}_energy_border"] = float(sal[frame].sum() / (sal.sum() + 1e-6))
        if r.group == "FP" and nfig < args.n_fig:
            pred = np.zeros((0, 4))
            if cfg["no_det"] is False:
                with torch.no_grad():
                    _, det, _ = model(x)
                pred = det[0]["boxes"][det[0]["scores"] > args.det_thr].cpu().numpy()
            save_overlay(xdir / "figures" / f"FP_{r.patientId}.png", gray, np.zeros((0, 4)), pred, maps, p, alpha)
            nfig += 1
        recs.append(rec)
        if i % 50 == 0:
            log(f"XAI négatifs {i}/{len(sel)}")
    df = pd.DataFrame(recs)
    df.to_csv(xdir / "xai_neg_per_case.csv", index=False)
    cols = [c for c in df.columns if c.endswith(("energy_out_lung", "energy_border"))] + ["p_opacity", "lung_frac"]
    summary = dict(n_negatives=len(neg), n_fp=len(fp), n_tn=len(tn),
                   by_group={g: {"n": int(len(d)), **{c: float(d[c].mean()) for c in cols}} for g, d in df.groupby("group")},
                   by_group_view={f"{g}_{v}": {"n": int(len(d)), **{c: float(d[c].mean()) for c in cols}}
                                  for (g, v), d in df.groupby(["group", "view"])})
    json.dump(summary, open(xdir / "xai_neg_summary.json", "w"), indent=2)
    print(json.dumps(summary["by_group"], indent=2))


def cmd_xai_controls(args):
    """Contrôles des explications, sur les positifs du test.
    (1) Cartes de référence SANS modèle (uniforme, poumons uniformes, gaussienne centrée, bruit lissé) sur tous les positifs ;
        calculées une seule fois (fichier partagé xai_controls_baselines.csv).
    (2) Sensibilité d'Integrated Gradients (référence floue 32 pas = carte de l'article ; 128 pas ; image noire ;
        IG signé ; sans lissage) et de la dilatation du masque pulmonaire (1, 15, 31 px) sur les --n premiers positifs
        (même tirage que explain)."""
    from scipy.stats import spearmanr
    out, dev = Path(args.out), get_device()
    model, cfg = load_run(out, args.run, dev)
    size = cfg["size"]
    splits, boxes = pd.read_csv(out / "splits.csv"), pd.read_csv(out / "boxes.csv")
    test = splits[splits.split == "test"]
    npos = int((test.cls == OPACITY).sum())
    bdict = {p: g[["x1", "y1", "x2", "y2"]].values for p, g in boxes.groupby("patientId")}
    lm, frame = LungMasker(dev), frame_mask(size)
    if not lm.ok:
        raise SystemExit("Masque pulmonaire indispensable")
    cdir = out / "runs" / args.run / "xai_controls"
    cdir.mkdir(parents=True, exist_ok=True)

    base_csv = out / "xai_controls_baselines.csv"
    if not base_csv.exists():
        yy, xx = np.mgrid[:size, :size]
        gauss = np.exp(-((xx - size / 2) ** 2 + (yy - size / 2) ** 2) / (2 * (size / 4) ** 2))
        rng, recs = np.random.default_rng(0), []
        for r in test[test.cls == OPACITY].sample(npos, random_state=0).itertuples():
            gray = cv2.imread(str(out / "cache_png" / f"{r.patientId}.png"), cv2.IMREAD_GRAYSCALE)
            lung = lm.dilate(lm.raw(gray), size)[0, 0].cpu().numpy() > 0
            gt = box_mask(bdict.get(r.patientId, np.zeros((0, 4))), size)
            rec = dict(patientId=r.patientId, view=r.view, lung_frac=float(lung.mean()), box_frac=float(gt.mean()),
                       box_in_lung=float((gt & lung).sum() / (gt.sum() + 1e-6)))
            for k, s in (("uniform", np.ones((size, size))), ("lung_uniform", lung.astype(float)), ("centre_gaussian", gauss)):
                for mk, mv in metrics_tie(s, gt, lung, frame).items():
                    rec[f"{k}_{mk}"] = mv
            rnd = []
            for _ in range(10):
                s = cv2.GaussianBlur(rng.random((size, size)).astype(np.float32), (0, 0), 16)
                rnd.append(metrics_tie((s - s.min()) / (s.max() - s.min() + 1e-8), gt, lung, frame))
            for mk in rnd[0]:
                rec[f"random_{mk}"] = float(np.mean([d[mk] for d in rnd]))
            recs.append(rec)
        pd.DataFrame(recs).to_csv(base_csv, index=False)
        log(f"Cartes de référence : {len(recs)} positifs -> {base_csv}")

    pos = test[test.cls == OPACITY].sample(min(args.n, npos), random_state=0)
    recs = []
    for i, r in enumerate(pos.itertuples()):
        gray = cv2.imread(str(out / "cache_png" / f"{r.patientId}.png"), cv2.IMREAD_GRAYSCALE)
        x = to_tensor(gray)[None].to(dev)
        raw = lm.raw(gray)
        lungs = {d: lm.dilate(raw, size, d)[0, 0].cpu().numpy() > 0 for d in (1, 15, 31)}
        gt = box_mask(bdict.get(r.patientId, np.zeros((0, 4))), size)
        rec = dict(patientId=r.patientId, view=r.view, **{f"lung_frac_d{d}": float(m.mean()) for d, m in lungs.items()})
        maps, _, _ = explain_maps(model, x, torch.from_numpy(lungs[15].astype(np.float32))[None, None].to(dev), args.ig_steps)
        a32, rec["gap_blur32"] = ig_attr(model, x, "blur", args.ig_steps)
        a_hi, rec["gap_blur_hi"] = ig_attr(model, x, "blur", args.ig_steps_hi)
        a_bl, rec["gap_black32"] = ig_attr(model, x, "black", args.ig_steps)
        s = a32.sum(1)[0]
        rec["ig_positive_share"] = float(s.clamp_min(0).sum() / (s.abs().sum() + 1e-8))
        var = dict(ig_ref=ig_map(a32), ig_nosmooth=ig_map(a32, smooth=False), ig_signed_pos=ig_map(a32, "pos"),
                   ig_blur_hi=ig_map(a_hi), ig_black=ig_map(a_bl))
        ref_small = cv2.resize(var["ig_ref"][0, 0].cpu().numpy(), (64, 64)).ravel()
        for k, m in var.items():
            sal = m[0, 0].cpu().numpy()
            for mk, mv in metrics_tie(sal, gt, lungs[15], frame).items():
                rec[f"{k}_{mk}"] = mv
            if k != "ig_ref":
                rec[f"{k}_spearman_ref"] = float(spearmanr(ref_small, cv2.resize(sal, (64, 64)).ravel())[0])
        for k in ("M_cnn", "M_trf", "M_ig", "_fused_raw"):  # sensibilité à la dilatation du masque
            if k in maps:
                sal, name = maps[k][0, 0].cpu().numpy(), ("Fused_raw" if k == "_fused_raw" else k)
                for d, lmk in lungs.items():
                    rec[f"{name}_out_lung_d{d}"] = float(sal[~lmk].sum() / (sal.sum() + 1e-6))
        recs.append(rec)
        if i % 20 == 0:
            log(f"contrôles XAI {i}/{len(pos)}")
    df = pd.DataFrame(recs)
    df.to_csv(cdir / "xai_controls_per_case.csv", index=False)
    num = [c for c in df.columns if c not in ("patientId", "view")]
    summary = dict(n=len(df), ig_steps=args.ig_steps, ig_steps_hi=args.ig_steps_hi, mean={c: float(df[c].mean()) for c in num},
                   by_view={v: {c: float(g[c].mean()) for c in num} for v, g in df.groupby("view")})
    json.dump(summary, open(cdir / "xai_controls_summary.json", "w"), indent=2)
    print(json.dumps(summary["mean"], indent=2))


def cmd_gate(args):
    """porte CAFM par canal, par image et par échelle (strides 8, 16, 32),
    puis contrôle à l'inférence, SANS réentraînement : α forcé à 0,5 (mélange fixe), à 1 (CNN) ou à 0 (Swin)."""
    from sklearn.metrics import roc_auc_score
    out, dev = Path(args.out), get_device()
    model, cfg = load_run(out, args.run, dev)
    if not (cfg["mode"] == "hybrid" and cfg["fusion"] == "cafm"):
        raise SystemExit("gate : modèle CAFM requis")
    splits, boxes = pd.read_csv(out / "splits.csv"), pd.read_csv(out / "boxes.csv")
    test = splits[splits.split == "test"].reset_index(drop=True)
    dl = DataLoader(RSNADataset(test, boxes, out / "cache_png", cfg["size"], False), args.bs * 2,
                    collate_fn=collate, num_workers=args.workers)
    fz = list(model.backbone.fuse)
    A, res = [[] for _ in fz], {}
    for setting in (None, 0.5, 1.0, 0.0):
        for m in fz:
            m.force_alpha = setting
        probs, ys = [], []
        with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            for x, _, y, _ in dl:
                probs.append(torch.softmax(model.forward_cls(x.to(dev)).float(), 1).cpu())
                ys.append(y)
                if setting is None:
                    for s_, m in enumerate(fz):
                        A[s_].append(m.last_alpha_full.float().cpu())
        p, y = torch.cat(probs).numpy(), torch.cat(ys).numpy()
        res["learned" if setting is None else f"alpha_fixed_{setting}"] = dict(
            auc_opacity=float(roc_auc_score(y == OPACITY, p[:, OPACITY])),
            auc_macro=float(np.mean([roc_auc_score(y == k, p[:, k]) for k in range(3)])),
            accuracy=float((p.argmax(1) == y).mean()))
        log(setting, res[list(res)[-1]])
    for m in fz:
        m.force_alpha = None
    gate = {}
    for s_, a in enumerate(A):
        a = torch.cat(a).numpy()  # (N, d) : α par image et par canal
        cm, cs = a.mean(0), a.std(0)
        gate[f"stride_{8 * 2 ** s_}"] = dict(
            n_images=int(a.shape[0]), n_channels=int(a.shape[1]), mean=float(a.mean()),
            sd_of_image_means=float(a.mean(1).std()),
            channel_mean_min=float(cm.min()), channel_mean_max=float(cm.max()), channel_mean_sd=float(cm.std()),
            frac_channels_mean_below_0_3=float((cm < 0.3).mean()), frac_channels_mean_above_0_7=float((cm > 0.7).mean()),
            mean_within_image_sd_across_channels=float(a.std(1).mean()),
            mean_across_image_sd_per_channel=float(cs.mean()), max_across_image_sd_per_channel=float(cs.max()),
            class_means={CLASSES[c]: float(a[y == c].mean()) for c in range(3)},
            max_abs_channel_diff_opacity_vs_normal=float(np.abs(a[y == OPACITY].mean(0) - a[y == 0].mean(0)).max()),
            percentiles_1_5_25_50_75_95_99=np.percentile(a, [1, 5, 25, 50, 75, 95, 99]).round(4).tolist())
        np.save(out / "runs" / args.run / f"gate_alpha_stride{8 * 2 ** s_}.npy", a.astype(np.float16))
    pd.DataFrame(dict(patientId=test.patientId, cls=y, view=test.view)).to_csv(out / "runs" / args.run / "gate_index.csv", index=False)
    summary = dict(inference_control=res, gate=gate)
    json.dump(summary, open(out / "runs" / args.run / "gate_summary.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))


def cmd_mask_qa(args):
    """contrôle des masques PSPNet sur tout le test (fraction de poumon, composantes connexes,
    poumons gauche/droit présents) + planches pour inspection visuelle (vue × classe, et cas suspects)."""
    out, dev = Path(args.out), get_device()
    size = json.load(open(out / "dataset_stats.json"))["size"]
    qdir = out / "mask_qa"
    qdir.mkdir(exist_ok=True)
    lm = LungMasker(dev)
    test = pd.read_csv(out / "splits.csv").query("split == 'test'")
    recs = []
    for i, r in enumerate(test.itertuples()):
        gray = cv2.imread(str(out / "cache_png" / f"{r.patientId}.png"), cv2.IMREAD_GRAYSCALE)
        raw = lm.raw(gray)
        u = raw[0, 0].cpu().numpy().astype(np.uint8)
        left, right = lm.last_lr
        recs.append(dict(patientId=r.patientId, view=r.view, cls=int(r.cls), lung_frac_raw=float(u.mean()),
                         lung_frac_d15=float(lm.dilate(raw, size)[0, 0].cpu().numpy().mean()),
                         left_frac=float(left.mean()), right_frac=float(right.mean()),
                         n_components=int(cv2.connectedComponents(u)[0] - 1)))
        if i % 500 == 0:
            log(f"masques {i}/{len(test)}")
    df = pd.DataFrame(recs)
    df["missing_side"] = (df.left_frac < 0.01) | (df.right_frac < 0.01)
    df.to_csv(qdir / "mask_qa_test.csv", index=False)

    def board(ids, name):
        tiles = []
        for pid in ids:
            gray = cv2.imread(str(out / "cache_png" / f"{pid}.png"), cv2.IMREAD_GRAYSCALE)
            raw = lm.raw(gray)
            rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            for m, col in ((raw, (0, 255, 255)), (lm.dilate(raw, size), (0, 200, 0))):
                mk = cv2.resize(m[0, 0].cpu().numpy().astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST)
                cs, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(rgb, cs, -1, col, 2)
            rr = df.set_index("patientId").loc[pid]
            cv2.putText(rgb, f"{pid[:8]} {rr['view']} c{rr['cls']}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            tiles.append(cv2.resize(rgb, (256, 256)))
        while len(tiles) % 4:
            tiles.append(np.zeros((256, 256, 3), np.uint8))
        rows = [np.hstack(tiles[k:k + 4]) for k in range(0, len(tiles), 4)]
        cv2.imwrite(str(qdir / f"{name}.png"), np.vstack(rows))

    for v in ("AP", "PA"):
        for c in range(3):
            d = df[(df.view == v) & (df.cls == c)]
            board(d.sample(min(8, len(d)), random_state=0).patientId, f"board_{v}_cls{c}")
    med = df.groupby("view").lung_frac_raw.transform("median")
    board(df.assign(rel=df.lung_frac_raw / med).nsmallest(16, "rel").patientId, "suspect_small_masks")
    board(df.nlargest(16, "n_components").patientId, "suspect_fragmented_masks")
    summary = {v: dict(n=int(len(g)), lung_frac_raw_median=float(g.lung_frac_raw.median()),
                       lung_frac_raw_p5=float(g.lung_frac_raw.quantile(0.05)),
                       frac_missing_side=float(g.missing_side.mean()), frac_more_than_2_components=float((g.n_components > 2).mean()))
               for v, g in df.groupby("view")}
    json.dump(summary, open(qdir / "mask_qa_summary.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))


VINDR_OPACITY = ("Lung Opacity", "Consolidation", "Infiltration")


def find_vindr(path=""):
    import glob
    cands = [Path(path) / "train.csv"] if path else []
    cands += [Path(p) for p in glob.glob("/kaggle/input/**/train.csv", recursive=True)]
    for c in cands:
        if c.exists() and (c.parent / "train").exists():
            if {"rad_id", "class_name"} <= set(pd.read_csv(c, nrows=2).columns):
                return c.parent
    raise FileNotFoundError("VinDr-CXR introuvable : ajouter la compétition « vinbigdata-chest-xray-abnormalities-detection »")


def prepare_vindr(args, size):
    """Une seule fois : étiquettes par image (3 radiologues), échantillon, images 512 px (même prétraitement que RSNA)."""
    import pydicom
    out = Path(args.out)
    lab_f, box_f, cache = out / "vindr_labels.csv", out / "vindr_boxes.csv", out / "vindr_png"
    if lab_f.exists():
        return pd.read_csv(lab_f), pd.read_csv(box_f), cache
    root = find_vindr(args.vindr_dir)
    df = pd.read_csv(root / "train.csv")
    rows = []
    for iid, g in df.groupby("image_id"):
        n_op = g[g.class_name.isin(VINDR_OPACITY)].rad_id.nunique()
        normal = bool((g.class_name == "No finding").all())
        rows.append(dict(image_id=iid, n_rads_opacity=int(n_op), cls=OPACITY if n_op >= 1 else (0 if normal else 1)))
    lab = pd.DataFrame(rows)
    pos, negs = lab[lab.cls == OPACITY], lab[lab.cls != OPACITY]
    npos = min(len(pos), args.n_ext // 2)
    lab = pd.concat([pos.sample(npos, random_state=0), negs.sample(min(len(negs), args.n_ext - npos), random_state=0)])
    cache.mkdir(exist_ok=True)

    def work(iid):
        try:
            from pydicom.pixel_data_handlers.util import apply_voi_lut
            ds = pydicom.dcmread(root / "train" / f"{iid}.dicom")
            img = ds.pixel_array
            try:
                img = apply_voi_lut(img, ds)
            except Exception:
                pass
            if str(ds.get("PhotometricInterpretation", "")) == "MONOCHROME1":
                img = img.max() - img
            H, W = img.shape[:2]
            cv2.imwrite(str(cache / f"{iid}.png"), preprocess_gray(img, size))
            return dict(image_id=iid, ok=True, H=H, W=W, view=str(ds.get("ViewPosition", "")),
                        sex=str(ds.get("PatientSex", "")), age=str(ds.get("PatientAge", "")))
        except Exception as e:
            return dict(image_id=iid, ok=False, err=str(e)[:200])

    with ThreadPoolExecutor(args.workers) as ex:
        meta = pd.DataFrame(list(ex.map(work, lab.image_id)))
    log(f"VinDr : {int(meta.ok.sum())}/{len(meta)} images lues")
    lab = lab.merge(meta, on="image_id")
    lab = lab[lab.ok].reset_index(drop=True)
    b = df[df.class_name.isin(VINDR_OPACITY) & df.image_id.isin(lab.image_id)].merge(lab[["image_id", "H", "W"]], on="image_id")
    b = b.assign(x1=b.x_min * size / b.W, x2=b.x_max * size / b.W, y1=b.y_min * size / b.H, y2=b.y_max * size / b.H)
    b[["image_id", "rad_id", "class_name", "x1", "y1", "x2", "y2"]].to_csv(box_f, index=False)
    lab.to_csv(lab_f, index=False)
    return lab, pd.read_csv(box_f), cache


def cmd_external_vindr(args):
    """test externe ADULTE, zéro-shot, sur VinDr-CXR (Viêt Nam, 3 radiologues par image).
    Opacité = au moins un radiologue a annoté « Lung Opacity », « Consolidation » ou « Infiltration ».
    Classification (AUC) + localisation des explications sur --n positifs (boîtes des radiologues, toutes réunies)."""
    from sklearn.metrics import roc_auc_score
    out, dev = Path(args.out), get_device()
    model, cfg = load_run(out, args.run, dev)
    size = cfg["size"]
    lab, bx, cache = prepare_vindr(args, size)
    probs = []
    with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
        for i in range(0, len(lab), 16):
            x = torch.stack([to_tensor(cv2.imread(str(cache / f"{iid}.png"), cv2.IMREAD_GRAYSCALE))
                             for iid in lab.image_id[i:i + 16]]).to(dev)
            probs.append(torch.softmax(model.forward_cls(x).float(), 1).cpu())
    P = torch.cat(probs).numpy()
    edir = out / "runs" / args.run / "external_vindr"
    edir.mkdir(parents=True, exist_ok=True)
    pred = lab.assign(p_0=P[:, 0], p_1=P[:, 1], p_2=P[:, 2])
    pred.to_csv(edir / "predictions_vindr.csv", index=False)
    y = (pred.cls == OPACITY).astype(int).values
    res = dict(n=len(pred), n_opacity=int(y.sum()), n_normal=int((pred.cls == 0).sum()), n_other=int((pred.cls == 1).sum()),
               auc_opacity=float(roc_auc_score(y, P[:, OPACITY])),
               ci95_auc_opacity=bootstrap_ci(y, P[:, OPACITY], roc_auc_score, args.bootstrap),
               auc_abnormal_1_minus_p_normal=float(roc_auc_score((pred.cls != 0).astype(int), 1 - P[:, 0])),
               views=pred.view.value_counts().to_dict())
    strict = pred[(pred.n_rads_opacity >= 2) | (pred.n_rads_opacity == 0)]  # accord d'au moins 2 radiologues
    res["auc_opacity_2rads"] = float(roc_auc_score(strict.n_rads_opacity >= 2, strict.p_2))
    res["n_opacity_2rads"] = int((strict.n_rads_opacity >= 2).sum())
    for v in ("AP", "PA"):
        d = pred[pred.view == v]
        if len(d) >= 30 and d.cls.eq(OPACITY).nunique() == 2:
            res[f"auc_opacity_{v}"] = float(roc_auc_score(d.cls == OPACITY, d.p_2))
            res[f"n_{v}"] = int(len(d))
    # Localisation zéro-shot des explications
    bdict = {k: g[["x1", "y1", "x2", "y2"]].values for k, g in bx.groupby("image_id")}
    lm, frame = LungMasker(dev), frame_mask(size)
    posl = pred[(pred.cls == OPACITY) & pred.image_id.isin(bdict)].sample(
        min(args.n, int((pred.cls == OPACITY).sum())), random_state=0)
    recs = []
    for i, r in enumerate(posl.itertuples()):
        gray = cv2.imread(str(cache / f"{r.image_id}.png"), cv2.IMREAD_GRAYSCALE)
        x = to_tensor(gray)[None].to(dev)
        lung = lm(gray, size)
        maps, alpha, p = explain_maps(model, x, lung, args.ig_steps)
        gtm, lmk = box_mask(bdict[r.image_id], size), lung[0, 0].cpu().numpy() > 0
        rec = dict(image_id=r.image_id, view=r.view, p_opacity=float(p[OPACITY]), n_rads_opacity=r.n_rads_opacity)
        for k in ("M_cnn", "M_trf", "M_ig", "_fused_raw"):
            if k in maps:
                name = "Fused_raw" if k == "_fused_raw" else k
                for mk, mv in metrics_tie(maps[k][0, 0].cpu().numpy(), gtm, lmk, frame).items():
                    rec[f"{name}_{mk}"] = mv
        recs.append(rec)
        if i < args.n_fig:
            save_overlay(edir / f"{r.image_id}.png", gray, bdict[r.image_id], np.zeros((0, 4)), maps, p, alpha)
    xdf = pd.DataFrame(recs)
    xdf.to_csv(edir / "xai_vindr_per_case.csv", index=False)
    res["xai_n"] = len(xdf)
    res["xai_mean"] = {c: float(xdf[c].mean()) for c in xdf.columns if c not in ("image_id", "view")}
    json.dump(res, open(edir / "external_vindr_summary.json", "w"), indent=2, default=str)
    print(json.dumps(res, indent=2, default=str))


# ============================================================================
# Interface en ligne de commande
# ============================================================================
def main():
    ap = argparse.ArgumentParser(description="XAI-HybridNet — pneumonie RSNA")
    ap.add_argument("command", choices=["prepare", "train", "evaluate", "explain", "tcav", "external", "occlusion",
                                        "explain_neg", "xai_controls", "gate", "mask_qa", "external_vindr"])
    ap.add_argument("--data", default="", help="dossier RSNA (auto-détecté sur Kaggle)")
    ap.add_argument("--out", default="/kaggle/working")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    # entraînement
    ap.add_argument("--mode", default="hybrid", choices=["hybrid", "cnn", "swin"])
    ap.add_argument("--fusion", default="cafm", choices=["cafm", "concat"])
    ap.add_argument("--no-det", action="store_true", help="ablation mono-tâche (classification seule)")
    ap.add_argument("--fold", type=int, default=-1)
    ap.add_argument("--run", default="")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lambda-coh", type=float, default=0.5)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--time-limit-h", type=float, default=11.0, help="limite de session Kaggle")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--subset", type=int, default=0, help="nb d'images pour un essai rapide (0 = tout)")
    # évaluation / XAI
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--n-faith", type=int, default=100)
    ap.add_argument("--n-stab", type=int, default=30)
    ap.add_argument("--n-fig", type=int, default=30)
    ap.add_argument("--ig-steps", type=int, default=32)
    ap.add_argument("--det-thr", type=float, default=0.4)
    ap.add_argument("--concepts", default="", help="dossier de concepts, ou « auto » (concepts tirés de RSNA)")
    ap.add_argument("--n-concept", type=int, default=150, help="images par concept en mode auto")
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--ext-dir", default="")
    ap.add_argument("--occ-fill", default="blur", choices=["blur", "mean", "fixed"],
                    help="occlusion : flou (défaut), moyenne propre à l'image, ou intensité fixe issue de l'entraînement")
    ap.add_argument("--lung-dil", type=int, default=15, help="dilatation du masque pulmonaire (px impair à 512 ; 1 = aucune)")
    ap.add_argument("--ig-steps-hi", type=int, default=128, help="xai_controls : pas d'IG pour le test de convergence")
    ap.add_argument("--n-ext", type=int, default=3000, help="external_vindr : nombre d'images (moitié positives au plus)")
    ap.add_argument("--vindr-dir", default="")
    args = ap.parse_args()
    if args.command not in ("prepare", "train", "mask_qa") and not args.run:
        args.run = f"{args.mode}_{args.fusion}{'_nodet' if args.no_det else ''}"
    dict(prepare=cmd_prepare, train=cmd_train, evaluate=cmd_evaluate, explain=cmd_explain,
         tcav=cmd_tcav, external=cmd_external, occlusion=cmd_occlusion, explain_neg=cmd_explain_neg,
         xai_controls=cmd_xai_controls, gate=cmd_gate, mask_qa=cmd_mask_qa,
         external_vindr=cmd_external_vindr)[args.command](args)


if __name__ == "__main__":
    main()
