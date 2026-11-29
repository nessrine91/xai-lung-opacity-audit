r"""Mean-filling occlusion (6 models) and attribution metrics on all 902 test positives (CAFM, CNN-only, Swin-only).
Input: results/meanfill_xai902/<run>/. Output: outputs/analyses/meanfill_xai902.json and .txt
Run from the repository root: python analysis/meanfill_and_xai902.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

_ROOT = Path(__file__).resolve().parents[1]  # repository root
ROOT = _ROOT
R = ROOT / "results"
RV = R / "meanfill_xai902"
OUT = ROOT / "outputs" / "analyses"
rng = np.random.default_rng(0)
S, TXT = {}, []
from probas import raw_probs
RD = lambda p: raw_probs(p) if "predictions_test" in str(p) else pd.read_csv(p)


def say(*a):
    s = " ".join(str(x) for x in a); TXT.append(s); print(s)


RUNS = {"CAFM": "hybrid_cafm", "Concat": "hybrid_concat", "CNN-only": "cnn_cafm", "Swin-only": "swin_cafm",
        "No-coherence": "hybrid_nocoh", "No-detection": "hybrid_cafm_nodet"}
BLUR = {"CAFM": R / "cafm_s42_extra/occlusion/occlusion_test.txt", "Concat": R / "occlusion_ablations/hybrid_concat/occlusion_test.txt",
        "CNN-only": R / "occlusion_ablations/cnn_cafm/occlusion_test.txt", "Swin-only": R / "occlusion_ablations/swin_cafm/occlusion_test.txt",
        "No-coherence": R / "occlusion_ablations/hybrid_nocoh/occlusion_test.txt", "No-detection": R / "occlusion_ablations/hybrid_cafm_nodet/occlusion_test.txt"}
COND = ("original", "poumons_caches", "contexte_cache", "cadre_cache")
splits = RD(R / "splits.txt")[["patientId", "cls"]]

# ===================================================================== K1
say("== K1. Occlusion : remplissage par la moyenne contre flou (graine 42, n = 4 003), IC bootstrap apparié B = 1000")
mean = {m: RD(RV / r / "occlusion_test.txt").sort_values("patientId").reset_index(drop=True).merge(splits, on="patientId") for m, r in RUNS.items()}
blur = {m: RD(p).sort_values("patientId").reset_index(drop=True) for m, p in BLUR.items()}
ids = mean["CAFM"].patientId.values
for m in RUNS:
    assert (mean[m].patientId.values == ids).all() and (blur[m].patientId.values == ids).all(), m
    assert np.allclose(mean[m].p_original.values, blur[m].p_original.values, atol=1e-3), f"p_original différent : {m}"
y = mean["CAFM"].y.values; view = mean["CAFM"].view.values; cls = mean["CAFM"].cls.values
B = [rng.integers(0, len(y), len(y)) for _ in range(1000)]


def auc(p, i=slice(None)):
    return roc_auc_score(y[i], p[i])


def ci(vals):
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def gap(p, mask):
    return p[mask & (view == "AP")].mean() - p[mask & (view == "PA")].mean()


S["K1"] = {}
for m in RUNS:
    d, b = mean[m], blur[m]
    res = {}
    for c in COND:
        pm, pb = d[f"p_{c}"].values, b[f"p_{c}"].values
        res[c] = dict(auc_mean=float(auc(pm)), auc_blur=float(auc(pb)),
                      auc_mean_ci=ci([auc(pm, i) for i in B]),
                      auc_AP_mean=float(roc_auc_score(y[view == "AP"], pm[view == "AP"])),
                      auc_PA_mean=float(roc_auc_score(y[view == "PA"], pm[view == "PA"])),
                      gap_all=float(gap(pm, np.ones_like(y, bool))), gap_neg=float(gap(pm, y == 0)), gap_normal=float(gap(pm, cls == 0)))
    po = d.p_original.values
    res["context_loss_mean"] = dict(est=float(auc(po) - auc(d.p_contexte_cache.values)), ci=ci([auc(po, i) - auc(d.p_contexte_cache.values, i) for i in B]))
    res["share_neg_gap_context_mean"] = float(1 - res["contexte_cache"]["gap_neg"] / res["original"]["gap_neg"])
    S["K1"][m] = res
    r = res
    say(f"  {m:<13} poumons cachés : moyenne {r['poumons_caches']['auc_mean']:.3f} [{r['poumons_caches']['auc_mean_ci'][0]:.3f};{r['poumons_caches']['auc_mean_ci'][1]:.3f}]"
        f" (AP {r['poumons_caches']['auc_AP_mean']:.3f}, PA {r['poumons_caches']['auc_PA_mean']:.3f}) | flou {r['poumons_caches']['auc_blur']:.3f}"
        f" || perte contexte caché (moyenne) {r['context_loss_mean']['est']:+.3f} [{r['context_loss_mean']['ci'][0]:+.3f};{r['context_loss_mean']['ci'][1]:+.3f}] (flou {r['original']['auc_blur'] - r['contexte_cache']['auc_blur']:+.3f})"
        f" | cadre {r['original']['auc_mean'] - r['cadre_cache']['auc_mean']:+.3f}")
    say(f"  {'':<13} écart AP−PA (moyenne) : tous {r['original']['gap_all']:+.3f} → poumons cachés {r['poumons_caches']['gap_all']:+.3f}, contexte caché {r['contexte_cache']['gap_all']:+.3f}"
        f" | négatifs {r['original']['gap_neg']:+.3f} → contexte caché {r['contexte_cache']['gap_neg']:+.3f} (part contexte {r['share_neg_gap_context_mean']:.0%})"
        f" | normaux {r['original']['gap_normal']:+.3f} → poumons cachés {r['poumons_caches']['gap_normal']:+.3f}")
# différences appariées contre CAFM et Swin contre CNN (AUC poumons cachés, moyenne)
say("  Différences appariées de l'AUC poumons cachés (remplissage moyenne) :")
S["K1_pairs"] = {}
pc = mean["CAFM"].p_poumons_caches.values
for a, b_ in [("Swin-only", "CAFM"), ("CNN-only", "CAFM"), ("Swin-only", "CNN-only"), ("No-detection", "CAFM"), ("Concat", "CAFM"), ("No-coherence", "CAFM")]:
    pa, pb = mean[a].p_poumons_caches.values, mean[b_].p_poumons_caches.values
    bs = np.array([auc(pa, i) - auc(pb, i) for i in B])
    est = auc(pa) - auc(pb)
    p = float(min(1, 2 * min((bs <= 0).mean(), (bs >= 0).mean())))
    S["K1_pairs"][f"{a} - {b_}"] = dict(diff=float(est), ci=ci(bs), p=p)
    say(f"    {a} − {b_}: {est:+.3f} [{ci(bs)[0]:+.3f};{ci(bs)[1]:+.3f}] p_boot={p:.3f}")

# ===================================================================== K2
say("\n== K2. XAI sur les 902 positifs (707 AP / 195 PA)")
X = {m: RD(RV / RUNS[m] / "xai_metrics_per_case.txt").set_index("patientId") for m in ("CAFM", "CNN-only", "Swin-only")}
common = X["CAFM"].index
for m in X:
    assert set(X[m].index) == set(common), m
MET = [("Integrated Gradients", "M_ig"), ("Fused-CAM, no lung mask", "Fused_raw"), ("Fused-CAM with lung mask", "Fused_CAM"),
       ("HiResCAM (Swin)", "M_trf"), ("Grad-CAM++ (CNN)", "M_cnn"), ("Grad-CAM (Swin)", "M_trf_gc")]
KEYS = ("pointing_game", "energy_in_box", "energy_out_lung", "energy_border", "deletion", "insertion")
S["K2_methods"] = {}
for m, x in X.items():
    S["K2_methods"][m] = {lab: {k: float(x[f"{c}_{k}"].mean()) for k in KEYS if f"{c}_{k}" in x and x[f"{c}_{k}"].notna().any()}
                          for lab, c in MET if f"{c}_pointing_game" in x}
    say(f"  {m}:")
    for lab, v in S["K2_methods"][m].items():
        say(f"     {lab:<26} " + " ".join(f"{k}={v[k]:.3f}" for k in v))
# comparaison avec les 200 cas de l'article (CAFM)
old = RD(R / "cafm_s42/xai_metrics_per_case.txt").set_index("patientId")
sub = X["CAFM"].loc[old.index]
S["K2_reproduce_200"] = {c: dict(old=float(old[c].mean()), new_same_patients=float(sub[c].mean()), new_902=float(X["CAFM"][c].mean()))
                         for c in ("Fused_CAM_pointing_game", "Fused_raw_pointing_game", "M_ig_energy_out_lung", "M_ig_pointing_game", "M_trf_pointing_game")}
say("  CAFM, contrôle de reproductibilité (200 mêmes patients : ancien → nouveau ; puis 902) :")
for c, v in S["K2_reproduce_200"].items():
    say(f"     {c:<26} {v['old']:.3f} → {v['new_same_patients']:.3f} ; 902 : {v['new_902']:.3f}")

# tests appariés Swin et CNN contre CAFM, par vue
S["K2_paired"] = {}
v = X["CAFM"].loc[common, "view"]
for m in ("Swin-only", "CNN-only"):
    for col in ("M_ig_energy_out_lung", "M_ig_energy_in_box", "Fused_raw_energy_out_lung", "M_ig_pointing_game", "Fused_raw_pointing_game"):
        a, b = X[m].loc[common, col], X["CAFM"].loc[common, col]
        res = {}
        for lab, msk in (("all", slice(None)), ("AP", (v == "AP").values), ("PA", (v == "PA").values)):
            aa, bb = a.values[msk], b.values[msk]
            if "pointing" in col:
                n01, n10 = int(((bb == 0) & (aa == 1)).sum()), int(((bb == 1) & (aa == 0)).sum())
                p = float(stats.binomtest(min(n01, n10), n01 + n10, 0.5).pvalue) if n01 + n10 else 1.0
            else:
                p = float(stats.wilcoxon(aa, bb).pvalue)
            res[lab] = dict(model=float(aa.mean()), cafm=float(bb.mean()), diff=float((aa - bb).mean()), p=p, n=int(len(aa)))
        S["K2_paired"][f"{m}|{col}"] = res
p_all = [r[k]["p"] for r in S["K2_paired"].values() for k in ("all",)]
o = np.argsort(p_all); adj = np.empty(len(p_all)); run = 0
for rk, i in enumerate(o):
    run = max(run, (len(p_all) - rk) * p_all[i]); adj[i] = min(1, run)
for (k, r), a in zip(S["K2_paired"].items(), adj):
    r["all"]["p_holm"] = float(a)
    say(f"  {k:<36} tous {r['all']['model']:.3f} vs {r['all']['cafm']:.3f} (Δ {r['all']['diff']:+.3f}, p={r['all']['p']:.1e}, Holm {a:.1e})"
        f" | AP Δ {r['AP']['diff']:+.3f} p={r['AP']['p']:.1e} | PA Δ {r['PA']['diff']:+.3f} p={r['PA']['p']:.1e} (n={r['PA']['n']})")

# AP contre PA au sein de chaque modèle (Mann-Whitney)
S["K2_AP_vs_PA"] = {}
for m, x in X.items():
    S["K2_AP_vs_PA"][m] = {}
    for col in ("M_ig_energy_out_lung", "Fused_raw_energy_out_lung", "M_cnn_energy_out_lung", "M_trf_energy_out_lung"):
        if col not in x or x[col].isna().all():
            continue
        ap, pa = x[x.view == "AP"][col].dropna(), x[x.view == "PA"][col].dropna()
        S["K2_AP_vs_PA"][m][col] = dict(AP=float(ap.mean()), PA=float(pa.mean()), p=float(stats.mannwhitneyu(ap, pa).pvalue))
    say(f"  {m:<10} AP contre PA : " + " | ".join(f"{c} {r['AP']:.3f} vs {r['PA']:.3f} p={r['p']:.1e}" for c, r in S["K2_AP_vs_PA"][m].items()))

# ===================================================================== K3
say("\n== K3. Faux négatifs contre vrais positifs (902 positifs)")
PRED = {"CAFM": R / "hybrid_cafm/eval/predictions_test.txt", "CNN-only": R / "ablations/cnn/predictions_test.txt", "Swin-only": R / "ablations/swin/predictions_test.txt"}
S["K3"] = {}
for m, x in X.items():
    p = RD(PRED[m]).set_index("patientId").loc[x.index]
    tp = p[["p_0", "p_1", "p_2"]].values.argmax(1) == 2
    res = dict(n_TP=int(tp.sum()), n_FN=int((~tp).sum()), FN_AP=int(((~tp) & (x.view == "AP").values).sum()), FN_PA=int(((~tp) & (x.view == "PA").values).sum()))
    for col in ("M_ig_energy_in_box", "M_ig_energy_out_lung", "Fused_raw_pointing_game", "Fused_raw_energy_out_lung"):
        a, b = x[col].values[tp], x[col].values[~tp]
        res[col] = dict(TP=float(a.mean()), FN=float(b.mean()), p=float(stats.mannwhitneyu(a, b).pvalue))
    S["K3"][m] = res
    say(f"  {m:<10} TP {res['n_TP']} / FN {res['n_FN']} (AP {res['FN_AP']}, PA {res['FN_PA']}) | " +
        " | ".join(f"{c}: TP {res[c]['TP']:.3f} FN {res[c]['FN']:.3f} p={res[c]['p']:.1e}" for c in ("M_ig_energy_in_box", "M_ig_energy_out_lung", "Fused_raw_pointing_game", "Fused_raw_energy_out_lung")))

OUT.mkdir(parents=True, exist_ok=True)
json.dump(S, open(OUT / "meanfill_xai902.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False, default=float)
(OUT / "meanfill_xai902.txt").write_text("\n".join(TXT), encoding="utf-8")
