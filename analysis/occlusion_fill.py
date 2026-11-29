r"""Occlusion with a fixed training-set intensity (6 models) compared with mean filling and blurring,
and mask-dilation sensitivity (radius 15 px instead of 7 px).
Input: results/occlusion_fixed_dil31/runs/<run>/. Output: outputs/analyses/occlusion_fill.json and .txt
Run from the repository root: python analysis/occlusion_fill.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

_ROOT = Path(__file__).resolve().parents[1]  # repository root
ROOT = _ROOT
R = ROOT / "results"
Q2 = R / "occlusion_fixed_dil31" / "runs"
OUT = ROOT / "outputs" / "analyses"
rng = np.random.default_rng(0)
S, TXT = {}, []


def say(*a):
    s = " ".join(str(x) for x in a); TXT.append(s); print(s)


RUNS = {"CAFM": "hybrid_cafm", "Concat": "hybrid_concat", "CNN-only": "cnn_cafm", "Swin-only": "swin_cafm",
        "No-coherence": "hybrid_nocoh", "No-detection": "hybrid_cafm_nodet"}
BLUR = {"CAFM": R / "cafm_s42_extra/occlusion/occlusion_test.txt", **{m: R / "occlusion_ablations" / r / "occlusion_test.txt"
                                                                    for m, r in RUNS.items() if m != "CAFM"}}
COND = ("original", "poumons_caches", "contexte_cache", "cadre_cache")
splits = pd.read_csv(R / "splits.txt")[["patientId", "cls"]]


def load(p):
    return pd.read_csv(p).sort_values("patientId").reset_index(drop=True).merge(splits, on="patientId")


fixed = {m: load(Q2 / r / "occlusion_fixed" / "occlusion_test.csv") for m, r in RUNS.items()}
dil31 = {m: load(Q2 / RUNS[m] / "occlusion_mean_dil31" / "occlusion_test.csv") for m in ("CAFM", "CNN-only", "Swin-only", "No-detection")}
mean15 = {m: load(R / "meanfill_xai902" / r / "occlusion_test.txt") for m, r in RUNS.items()}
blur = {m: load(p) for m, p in BLUR.items()}
ids = fixed["CAFM"].patientId.values
for dct in (fixed, dil31, mean15, blur):
    for m, d in dct.items():
        assert (d.patientId.values == ids).all(), m
        # le run occ2 a refait prepare (cache PNG regénéré) : p_original diffère légèrement des anciens runs
        # (médiane |Δ| ≈ 0,001) ; on contrôle la corrélation et l'AUC originale
        r = np.corrcoef(d.p_original.values, fixed[m].p_original.values)[0, 1]
        da = abs(roc_auc_score(d.y, d.p_original) - roc_auc_score(d.y, fixed[m].p_original))
        assert r > 0.995 and da < 0.003, f"p_original incohérent : {m} r={r:.4f} ΔAUC={da:.4f}"
y = fixed["CAFM"].y.values; view = fixed["CAFM"].view.values; cls = fixed["CAFM"].cls.values
B = [rng.integers(0, len(y), len(y)) for _ in range(1000)]
auc = lambda p, i=slice(None): roc_auc_score(y[i], p[i])
ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
gap = lambda p, mask: float(p[mask & (view == "AP")].mean() - p[mask & (view == "PA")].mean())
ALL, NEG, NORM = np.ones_like(y, bool), y == 0, cls == 0


def summarise(d):
    res = {}
    for c in COND:
        p = d[f"p_{c}"].values
        res[c] = dict(auc=float(auc(p)), ci=ci([auc(p, i) for i in B]),
                      auc_AP=float(auc(p, view == "AP")), auc_PA=float(auc(p, view == "PA")),
                      gap_all=gap(p, ALL), gap_neg=gap(p, NEG), gap_normal=gap(p, NORM))
    po, pc = d.p_original.values, d.p_contexte_cache.values
    res["context_loss"] = dict(est=float(auc(po) - auc(pc)), ci=ci([auc(po, i) - auc(pc, i) for i in B]))
    pf = d.p_cadre_cache.values
    res["frame_loss"] = dict(est=float(auc(po) - auc(pf)), ci=ci([auc(po, i) - auc(pf, i) for i in B]))
    res["share_neg_gap_context"] = float(1 - res["contexte_cache"]["gap_neg"] / res["original"]["gap_neg"])
    return res


def show(m, r, tag):
    l = r["poumons_caches"]
    say(f"  {m:<13} [{tag}] poumons {l['auc']:.3f} [{l['ci'][0]:.3f};{l['ci'][1]:.3f}] (AP {l['auc_AP']:.3f}, PA {l['auc_PA']:.3f})"
        f" | perte contexte {r['context_loss']['est']:+.3f} [{r['context_loss']['ci'][0]:+.3f};{r['context_loss']['ci'][1]:+.3f}]"
        f" | perte cadre {r['frame_loss']['est']:+.3f} [{r['frame_loss']['ci'][0]:+.3f};{r['frame_loss']['ci'][1]:+.3f}]")
    o, c = r["original"], r["contexte_cache"]
    say(f"  {'':<13}        AP−PA tous {o['gap_all']:+.3f} → poumons {l['gap_all']:+.3f}, contexte {c['gap_all']:+.3f}"
        f" | négatifs {o['gap_neg']:+.3f} → contexte {c['gap_neg']:+.3f} (réduction {r['share_neg_gap_context']:.0%}), poumons {l['gap_neg']:+.3f}"
        f" | normaux {o['gap_normal']:+.3f} → poumons {l['gap_normal']:+.3f}, contexte {c['gap_normal']:+.3f}")


def pairs(dct, lst, tag):
    out = {}
    for a, b_ in lst:
        pa, pb = dct[a].p_poumons_caches.values, dct[b_].p_poumons_caches.values
        bs = np.array([auc(pa, i) - auc(pb, i) for i in B])
        est = float(auc(pa) - auc(pb))
        p = float(min(1, 2 * min((bs <= 0).mean(), (bs >= 0).mean())))
        out[f"{a} - {b_}"] = dict(diff=est, ci=ci(bs), p_boot=p)
        say(f"    [{tag}] {a} − {b_}: {est:+.3f} [{ci(bs)[0]:+.3f};{ci(bs)[1]:+.3f}] p_boot={p:.3f}")
    return out


say("== O1. Occlusion à intensité fixe (graine 42, n = 4 003), IC bootstrap apparié B = 1000")
fv = json.load(open(Q2 / "hybrid_cafm" / "occlusion_fixed" / "occlusion_summary.json"))["fixed_values_gray"]
say(f"  Intensités fixes (niveaux de gris 0–255, 300 images d'entraînement) : poumons {fv['lung']:.1f}, contexte {fv['context']:.1f}, cadre {fv['frame']:.1f}")
S["fixed_values_gray"] = fv
S["O1"] = {}
for m in RUNS:
    S["O1"][m] = summarise(fixed[m]); show(m, S["O1"][m], "fixe")
    say(f"  {'':<13}        comparaison AUC poumons : flou {auc(blur[m].p_poumons_caches.values):.3f}, moyenne {auc(mean15[m].p_poumons_caches.values):.3f}, fixe {S['O1'][m]['poumons_caches']['auc']:.3f}")
say("  Différences appariées AUC poumons cachés (intensité fixe) :")
PAIRS = [("Swin-only", "CAFM"), ("CNN-only", "CAFM"), ("Swin-only", "CNN-only"), ("No-detection", "CAFM"), ("Concat", "CAFM"), ("No-coherence", "CAFM")]
S["O1_pairs"] = pairs(fixed, PAIRS, "fixe")
say("  Fixe − moyenne (même modèle), AUC poumons cachés :")
S["O1_fixed_minus_mean"] = {}
for m in RUNS:
    pa, pb = fixed[m].p_poumons_caches.values, mean15[m].p_poumons_caches.values
    bs = np.array([auc(pa, i) - auc(pb, i) for i in B]); est = float(auc(pa) - auc(pb))
    S["O1_fixed_minus_mean"][m] = dict(diff=est, ci=ci(bs))
    say(f"    {m:<13} {est:+.3f} [{ci(bs)[0]:+.3f};{ci(bs)[1]:+.3f}]")

say("\n== O2. Remplissage par la moyenne, dilatation du masque 31 px contre 15 px")
S["O2"] = {}
for m in dil31:
    S["O2"][m] = summarise(dil31[m]); show(m, S["O2"][m], "moy31")
    pa, pb = dil31[m].p_poumons_caches.values, mean15[m].p_poumons_caches.values
    bs = np.array([auc(pa, i) - auc(pb, i) for i in B]); est = float(auc(pa) - auc(pb))
    S["O2"][m]["dil31_minus_dil15_lungs"] = dict(diff=est, ci=ci(bs), auc15=float(auc(pb)))
    r15 = 1 - gap(mean15[m].p_contexte_cache.values, NEG) / gap(mean15[m].p_original.values, NEG)
    S["O2"][m]["share_neg_gap_context_dil15"] = float(r15)
    say(f"  {'':<13}        31 − 15 px (poumons) : {est:+.3f} [{ci(bs)[0]:+.3f};{ci(bs)[1]:+.3f}] (15 px : {auc(pb):.3f}) | réduction écart négatifs contexte 15 px {r15:.0%}")
say("  Différences appariées AUC poumons cachés (moyenne 31 px) :")
S["O2_pairs"] = pairs(dil31, [("Swin-only", "CAFM"), ("CNN-only", "CAFM"), ("Swin-only", "CNN-only"), ("No-detection", "CAFM")], "moy31")
lf = fixed["CAFM"].lung_frac.values; lf31 = dil31["CAFM"].lung_frac.values
S["lung_frac"] = dict(d15=float(lf.mean()), d31=float(lf31.mean()))
say(f"  Fraction de l'image occultée (poumons) : 15 px {lf.mean():.3f}, 31 px {lf31.mean():.3f}")

OUT.mkdir(exist_ok=True)
json.dump(S, open(OUT / "occlusion_fill.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
open(OUT / "occlusion_fill.txt", "w", encoding="utf-8").write("\n".join(TXT))
