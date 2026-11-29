r"""Subgroup and control analyses (no GPU needed):
R1  AP - PA probability gap by true class, adjusted for age and sex (normal patients have no severity).
R2  XAI metrics by view and reweighted to the test-set proportion of positives (AP 707 / PA 195).
R3  paired macro-AUC differences (bootstrap) against CAFM, seed 42 and seeds 1-2.
R4  hierarchical CIs (seeds then patients) for the four configurations trained with three seeds.
R5  XAI metrics of false negatives versus true positives among the 200 attribution cases.
Output: outputs/analyses/controls.json and .txt
Run from the repository root: python analysis/subgroups_and_controls.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.metrics import roc_auc_score

_ROOT = Path(__file__).resolve().parents[1]  # repository root
ROOT = _ROOT
R = ROOT / "results"
OUT = ROOT / "outputs" / "analyses"
from probas import raw_probs
RD = lambda p: raw_probs(p) if "predictions_test" in str(p) else pd.read_csv(p)
rng = np.random.default_rng(0)
S, TXT = {}, []


def say(*a):
    line = " ".join(str(x) for x in a); TXT.append(line); print(line)


SEED42 = {  # nom: (predictions, xai per case, occlusion per case)
    "CAFM": (R / "hybrid_cafm/eval/predictions_test.txt", R / "cafm_s42/xai_metrics_per_case.txt", R / "cafm_s42_extra/occlusion/occlusion_test.txt"),
    "Concat": (R / "ablations/concat/predictions_test.txt", R / "ablations/concat/xai_metrics_per_case.txt", R / "occlusion_ablations/hybrid_concat/occlusion_test.txt"),
    "CNN-only": (R / "ablations/cnn/predictions_test.txt", R / "ablations/cnn/xai_metrics_per_case.txt", R / "occlusion_ablations/cnn_cafm/occlusion_test.txt"),
    "Swin-only": (R / "ablations/swin/predictions_test.txt", R / "ablations/swin/xai_metrics_per_case.txt", R / "occlusion_ablations/swin_cafm/occlusion_test.txt"),
    "No-coherence": (R / "ablations/nocoh/predictions_test.txt", R / "ablations/nocoh/xai_metrics_per_case.txt", R / "occlusion_ablations/hybrid_nocoh/occlusion_test.txt"),
    "No-detection": (R / "ablations/nodet/predictions_test.txt", R / "ablations/nodet/xai_metrics_per_case.txt", R / "occlusion_ablations/hybrid_cafm_nodet/occlusion_test.txt"),
}
SEEDCFG = {"CAFM": "cafm", "CNN-only": "cnn", "Swin-only": "swin", "No-detection": "nodet"}


def files(m, s):
    if s == 42:
        return SEED42[m]
    d = R / "seeds" / f"{SEEDCFG[m]}_s{s}"
    return d / "predictions_test.txt", d / "xai_metrics_per_case.txt", d / "occlusion_test.txt"


def runs():
    for m in SEED42:
        yield m, 42
    for s in (1, 2):
        for m in SEEDCFG:
            yield m, s


splits = RD(R / "splits.txt")[["patientId", "cls", "sex", "age", "view"]].rename(columns={"view": "view_meta"})


def boot_ci(f, n, B=1000):
    v = np.array([f(rng.integers(0, n, n)) for _ in range(B)])
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


# ======================================================================= R1
say("== R1. Écart moyen de probabilité d'opacité AP − PA, par classe vraie (IC bootstrap 95 %)")
say("   Normal = aucune anomalie radiologique : un écart ici ne peut pas venir de la gravité de la maladie.")
S["R1_gap_by_class"] = {}
for m, s in runs():
    o = RD(files(m, s)[2]).merge(splits, on="patientId")
    assert (o.view == o.view_meta).all()
    res = {}
    for cls, lab in ((0, "Normal"), (1, "Abnormal_no_opacity"), (2, "Opacity")):
        g = o[o.cls == cls]
        ap, pa = g[g.view == "AP"].p_original.values, g[g.view == "PA"].p_original.values
        def f(_, ap=ap, pa=pa):
            return rng.choice(ap, len(ap)).mean() - rng.choice(pa, len(pa)).mean()
        ci = boot_ci(f, 1)
        res[lab] = dict(n_AP=len(ap), n_PA=len(pa), gap=float(ap.mean() - pa.mean()), ci=ci,
                        gap_lungs_hidden=float(g[g.view == "AP"].p_poumons_caches.mean() - g[g.view == "PA"].p_poumons_caches.mean()),
                        gap_context_hidden=float(g[g.view == "AP"].p_contexte_cache.mean() - g[g.view == "PA"].p_contexte_cache.mean()))
    # régression chez les normaux : p ~ vue + âge + sexe
    g = o[o.cls == 0].copy(); g["AP"] = (g.view == "AP").astype(int)
    fit = smf.ols("p_original ~ AP + age + C(sex)", data=g).fit(cov_type="HC3")
    res["Normal_regression"] = dict(coef_AP=float(fit.params["AP"]), ci=[float(x) for x in fit.conf_int().loc["AP"]],
                                    p=float(fit.pvalues["AP"]), coef_age_per_10y=float(10 * fit.params["age"]), n=int(fit.nobs))
    S["R1_gap_by_class"][f"{m}_s{s}"] = res
    n = res["Normal"]; r = res["Normal_regression"]
    say(f"  {m:<13} s{s:<2}  Normal {n['gap']:+.3f} [{n['ci'][0]:+.3f};{n['ci'][1]:+.3f}] (n AP {n['n_AP']}, PA {n['n_PA']})"
        f" | ajusté âge+sexe {r['coef_AP']:+.3f} [{r['ci'][0]:+.3f};{r['ci'][1]:+.3f}] p={r['p']:.1e}"
        f" | poumons cachés {n['gap_lungs_hidden']:+.3f} | contexte caché {n['gap_context_hidden']:+.3f}"
        f" || Opacité {res['Opacity']['gap']:+.3f} | Anormal sans opacité {res['Abnormal_no_opacity']['gap']:+.3f}")

# ======================================================================= R2
say("\n== R2. Métriques XAI par vue et repondérées (poids AP 707/902, PA 195/902)")
W_AP = 707 / 902
MET = {"PG Fused-CAM (masquée)": "Fused_CAM_pointing_game", "PG Fused-CAM non masquée": "Fused_raw_pointing_game",
       "PG IG": "M_ig_pointing_game", "IG hors poumon": "M_ig_energy_out_lung",
       "Fused non masquée hors poumon": "Fused_raw_energy_out_lung", "IG énergie boîte": "M_ig_energy_in_box"}
S["R2_xai_reweighted"] = {}
for m, s in runs():
    x = RD(files(m, s)[1])
    res = {"n_AP": int((x.view == "AP").sum()), "n_PA": int((x.view == "PA").sum())}
    for lab, col in MET.items():
        if col not in x:
            continue
        ap, pa = x[x.view == "AP"][col], x[x.view == "PA"][col]
        res[lab] = dict(raw=float(x[col].mean()), AP=float(ap.mean()), PA=float(pa.mean()),
                        reweighted=float(W_AP * ap.mean() + (1 - W_AP) * pa.mean()))
    S["R2_xai_reweighted"][f"{m}_s{s}"] = res
say(f"  {'run':<18}" + "".join(f"{k[:24]:>26}" for k in MET))
for k, res in S["R2_xai_reweighted"].items():
    say(f"  {k:<18}" + "".join(f"{res[l]['raw']:.3f}→{res[l]['reweighted']:.3f} (Δ{res[l]['reweighted'] - res[l]['raw']:+.3f})".rjust(26) if l in res else " " * 26 for l in MET))
# l'écart Swin − CAFM sur IG hors poumon résiste-t-il à la repondération ? (bootstrap stratifié par vue, apparié)
S["R2_swin_minus_cafm_ig_out"] = {}
for s in (42, 1, 2):
    a = RD(files("Swin-only", s)[1]).set_index("patientId"); b = RD(files("CAFM", s)[1]).set_index("patientId")
    common = a.index.intersection(b.index); d = (a.loc[common, "M_ig_energy_out_lung"] - b.loc[common, "M_ig_energy_out_lung"])
    v = a.loc[common, "view"]
    dap, dpa = d[v == "AP"].values, d[v == "PA"].values
    est = W_AP * dap.mean() + (1 - W_AP) * dpa.mean()
    bs = [W_AP * rng.choice(dap, len(dap)).mean() + (1 - W_AP) * rng.choice(dpa, len(dpa)).mean() for _ in range(2000)]
    S["R2_swin_minus_cafm_ig_out"][s] = dict(raw=float(d.mean()), reweighted=float(est), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                                             PA_only=float(dpa.mean()), p_PA_wilcoxon=float(stats.wilcoxon(dpa).pvalue), n_PA=len(dpa))
    r = S["R2_swin_minus_cafm_ig_out"][s]
    say(f"  Swin − CAFM, IG hors poumon, graine {s}: brut {r['raw']:+.3f} ; repondéré {r['reweighted']:+.3f} [{r['ci'][0]:+.3f};{r['ci'][1]:+.3f}] ;"
        f" PA seuls {r['PA_only']:+.3f} (n={r['n_PA']}, Wilcoxon p={r['p_PA_wilcoxon']:.1e})")

# ======================================================================= R3
say("\n== R3. Macro-AUC (3 classes, un contre tous) : différence appariée contre CAFM, bootstrap B = 2000")


def macro(y, P):
    return roc_auc_score(y, P, multi_class="ovr", average="macro")


S["R3_macro_auc"] = {}
for s in (42, 1, 2):
    ref = RD(files("CAFM", s)[0]).sort_values("patientId").reset_index(drop=True)
    y = ref.y.values; Pc = ref[["p_0", "p_1", "p_2"]].values
    idx = [rng.integers(0, len(y), len(y)) for _ in range(2000)]
    models = [m for m in (SEED42 if s == 42 else SEEDCFG) if m != "CAFM"]
    res = {}
    for m in models:
        p = RD(files(m, s)[0]).sort_values("patientId").reset_index(drop=True)
        assert (p.patientId.values == ref.patientId.values).all()
        Pm = p[["p_0", "p_1", "p_2"]].values
        d0 = macro(y, Pm) - macro(y, Pc)
        bs = np.array([macro(y[i], Pm[i]) - macro(y[i], Pc[i]) for i in idx])
        res[m] = dict(auc=float(macro(y, Pm)), auc_cafm=float(macro(y, Pc)), diff=float(d0),
                      ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                      ci90=[float(np.percentile(bs, 5)), float(np.percentile(bs, 95))],
                      p=float(min(1, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))))
        res[m]["equiv_001"] = bool(res[m]["ci90"][0] > -0.01 and res[m]["ci90"][1] < 0.01)
        r = res[m]
        say(f"  s{s:<2} {m:<13} {r['auc']:.4f} vs {r['auc_cafm']:.4f}  diff {r['diff']:+.4f} IC95 [{r['ci95'][0]:+.4f};{r['ci95'][1]:+.4f}]"
            f" p={r['p']:.3f} | IC90 dans ±0,01 : {'oui' if r['equiv_001'] else 'non'}")
    S["R3_macro_auc"][s] = res

# ======================================================================= R4
say("\n== R4. IC 95 % hiérarchiques (tirage des graines puis des patients), 4 configurations × 3 graines")
S["R4_hier_ci"] = {}
for m in SEEDCFG:
    data = []
    for s in (42, 1, 2):
        p, x, o = (RD(f) for f in files(m, s))
        data.append(dict(y=(p.y.values == 2).astype(int), p2=p.p_2.values, y3=p.y.values, P=p[["p_0", "p_1", "p_2"]].values,
                         ig=x.M_ig_energy_out_lung.values, pg=x.Fused_CAM_pointing_game.values,
                         oy=o.y.values, olh=o.p_poumons_caches.values))
    out = {k: [] for k in ("auc_opacity", "auc_macro", "ig_out_lung", "pg_fused", "auc_lungs_hidden")}
    for _ in range(500):
        ss = rng.integers(0, 3, 3); vals = {k: [] for k in out}
        for si in ss:
            d = data[si]; i = rng.integers(0, len(d["y"]), len(d["y"])); j = rng.integers(0, len(d["ig"]), len(d["ig"]))
            k = rng.integers(0, len(d["oy"]), len(d["oy"]))
            vals["auc_opacity"].append(roc_auc_score(d["y"][i], d["p2"][i])); vals["auc_macro"].append(macro(d["y3"][i], d["P"][i]))
            vals["ig_out_lung"].append(d["ig"][j].mean()); vals["pg_fused"].append(d["pg"][j].mean())
            vals["auc_lungs_hidden"].append(roc_auc_score(d["oy"][k], d["olh"][k]))
        for kk in out:
            out[kk].append(np.mean(vals[kk]))
    point = dict(auc_opacity=np.mean([roc_auc_score(d["y"], d["p2"]) for d in data]), auc_macro=np.mean([macro(d["y3"], d["P"]) for d in data]),
                 ig_out_lung=np.mean([d["ig"].mean() for d in data]), pg_fused=np.mean([d["pg"].mean() for d in data]),
                 auc_lungs_hidden=np.mean([roc_auc_score(d["oy"], d["olh"]) for d in data]))
    S["R4_hier_ci"][m] = {kk: dict(mean=float(point[kk]), ci=[float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]) for kk, v in out.items()}
    say(f"  {m:<13}" + " | ".join(f"{kk} {S['R4_hier_ci'][m][kk]['mean']:.3f} [{S['R4_hier_ci'][m][kk]['ci'][0]:.3f};{S['R4_hier_ci'][m][kk]['ci'][1]:.3f}]" for kk in out))

# ======================================================================= R5
say("\n== R5. Faux négatifs (opacité non prédite par arg-max) contre vrais positifs, parmi les 200 cas XAI")
S["R5_fn_vs_tp"] = {}
for m in SEED42:
    p = RD(files(m, 42)[0]); x = RD(files(m, 42)[1]).merge(p, on="patientId")
    x["TP"] = x[["p_0", "p_1", "p_2"]].values.argmax(1) == 2
    res = {"n_TP": int(x.TP.sum()), "n_FN": int((~x.TP).sum()), "FN_AP": int(((~x.TP) & (x.view == "AP")).sum()), "FN_PA": int(((~x.TP) & (x.view == "PA")).sum())}
    for lab, col in (("PG Fused non masquée", "Fused_raw_pointing_game"), ("IG hors poumon", "M_ig_energy_out_lung"),
                     ("IG énergie boîte", "M_ig_energy_in_box"), ("Fused non masquée hors poumon", "Fused_raw_energy_out_lung")):
        a, b = x[x.TP][col], x[~x.TP][col]
        res[lab] = dict(TP=float(a.mean()), FN=float(b.mean()), p_mannwhitney=float(stats.mannwhitneyu(a, b).pvalue))
    S["R5_fn_vs_tp"][m] = res
    say(f"  {m:<13} TP {res['n_TP']} / FN {res['n_FN']} (AP {res['FN_AP']}, PA {res['FN_PA']}) | " +
        " | ".join(f"{l}: TP {res[l]['TP']:.3f} FN {res[l]['FN']:.3f} p={res[l]['p_mannwhitney']:.3f}" for l in
                   ("PG Fused non masquée", "IG hors poumon", "IG énergie boîte", "Fused non masquée hors poumon")))

OUT.mkdir(parents=True, exist_ok=True)
json.dump(S, open(OUT / "controls.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False, default=float)
(OUT / "controls.txt").write_text("\n".join(TXT), encoding="utf-8")
