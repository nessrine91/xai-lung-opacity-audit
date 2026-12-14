#Nessrine elloumi
# Quantitative explainability audit of CNN and Transformer models for lung opacity classification

Code, per-patient outputs and analysis scripts for the article
**"Beyond Predictive Accuracy: A Quantitative Explainability Audit of CNN and Transformer Models for Lung Opacity Classification in Chest Radiographs"**.

The study trains six configurations on the RSNA Pneumonia Detection Challenge data (three classes: normal,
no lung opacity / not normal, lung opacity). These are a hybrid EfficientNetV2-S + SwinV2-T model with cross-attention fusion (CAFM),
BiFPN and an FCOS detection head, and its ablations. The study then compares *where* the models look and *what* drives their decisions,
using attribution maps scored against radiologist boxes, occlusion tests, view (AP/PA) analyses, seed repeats and two external datasets.

## Repository layout

```
src/xai_hybridnet.py      all model code (data preparation, training, evaluation, attribution, occlusion, TCAV, external tests)
notebooks/                Kaggle notebooks that run src/xai_hybridnet.py exactly as for the article
analysis/                 statistics and figures, computed from the files in results/ (CPU only)
results/                  per-patient outputs of the 14 training runs and of the post-hoc analyses (CSV/JSON)
outputs/                  written by the analysis scripts (analyses/*.json|txt, figures/*.png)
```

Some code comments and console messages are in French. Function names, options and outputs are in English.

## Models and runs

| Configuration | `train` options | Run name (seed 42) | Seeds |
|---|---|---|---|
| CAFM (reference configuration) | `--mode hybrid --fusion cafm` | `hybrid_cafm` | 42, 1, 2 |
| Concatenation fusion | `--mode hybrid --fusion concat` | `hybrid_concat` | 42 |
| CNN-only | `--mode cnn` | `cnn_cafm` | 42, 1, 2 |
| Swin-only | `--mode swin` | `swin_cafm` | 42, 1, 2 |
| No coherence loss | `--mode hybrid --fusion cafm --lambda-coh 0` | `hybrid_nocoh` | 42 |
| No detection head | `--mode hybrid --fusion cafm --no-det` | `hybrid_cafm_nodet` | 42, 1, 2 |

Every run uses `--epochs 40 --bs 8`. Early-stopping patience was 8 epochs for the seed-42 CAFM run and 4 epochs for all other runs
(`--patience 4`). Runs at seeds 1 and 2 are named `<config>_s<seed>` (for example `swin_s1`).

## Data

The datasets are **not** redistributed. Obtain them from their providers under their own terms:

- **RSNA Pneumonia Detection Challenge** (Kaggle competition `rsna-pneumonia-detection-challenge`): training and internal test data.
  `results/splits.txt` gives the patient-level 70/15/15 split, view, sex and age used for every run.
- **Kermany chest X-ray pneumonia** (Kaggle dataset `paultimothymooney/chest-xray-pneumonia`): paediatric external test set.
- **VinDr-CXR** (Kaggle competition `vinbigdata-chest-xray-abnormalities-detection`; also on PhysioNet): adult external test set.
  `results/external_vindr/vindr_image_ids.csv` lists the 3,000 images that were used.

## Reproducing the experiments (GPU, Kaggle)

1. Create a Kaggle dataset that contains `src/xai_hybridnet.py`.
2. Run `notebooks/01_train_evaluate_explain.ipynb` once per configuration and seed (14 runs). Set `CONFIG` and `SEED` in the first cell.
   Each run executes `prepare`, `train`, `evaluate`, `explain --n 200` and `occlusion`.
3. Run `notebooks/02_post_hoc_analyses.ipynb` with the six seed-42 outputs as inputs. It covers mean-fill and fixed-intensity occlusion,
   mask-dilation sensitivity, attribution on all 902 test positives, the CAFM gate, mask quality control, explanations of negatives,
   and reference maps and IG controls.
4. Run `notebooks/03_external_validation.ipynb` for the Kermany and VinDr-CXR external tests and TCAV.

The same commands can be run outside Kaggle, for example:

```bash
python src/xai_hybridnet.py prepare  --out work --data /path/to/rsna-pneumonia-detection-challenge
python src/xai_hybridnet.py train    --out work --mode hybrid --fusion cafm --epochs 40 --bs 8 --seed 42
python src/xai_hybridnet.py evaluate --out work --run hybrid_cafm
python src/xai_hybridnet.py explain  --out work --run hybrid_cafm --n 200
python src/xai_hybridnet.py occlusion --out work --run hybrid_cafm                    # blur, lung mask radius 7 px
python src/xai_hybridnet.py occlusion --out work --run hybrid_cafm --occ-fill mean    # or --occ-fill fixed
```

`python src/xai_hybridnet.py -h` lists all commands and options:
`prepare, train, evaluate, explain, tcav, occlusion, external, explain_neg, xai_controls, gate, mask_qa, external_vindr`.

**Lung mask.** PSPNet lung segmentation from TorchXRayVision, dilated by 2-D max pooling with a square kernel (`--lung-dil`, the
kernel side). The default kernel of 15 corresponds to a radius of 7 px at 512 px and is used for all attribution and occlusion analyses.
Kernels 1, 15 and 31 (radii 0, 7 and 15 px) are used in the sensitivity analyses.

## Reproducing the tables and figures (CPU, from `results/`)

```bash
pip install -r requirements-analysis.txt
python analysis/check_raw_auc.py                    # AUCs recomputed from the per-patient probabilities (14 runs)
python analysis/main_statistics.py                  # -> outputs/analyses/main_statistics.json
python analysis/tost_auc.py                         # equivalence tests on the opacity AUC
python analysis/subgroups_and_controls.py           # view gap by class, reweighting, paired bootstrap -> controls.json
python analysis/meanfill_and_xai902.py              # mean-fill occlusion, 902-positive attribution metrics
python analysis/xai_controls.py                     # gate, mask QC, negatives, reference maps, VinDr-CXR
python analysis/occlusion_fill.py                   # fixed vs mean vs blur occlusion, mask radius 15 px
python analysis/hierarchical_bootstrap.py           # patient x seed intervals, Holm correction (needs controls.json)
python analysis/reviewer_analyses.py               # mask-quality flags, view-stratified confusion, training dynamics,
                                                   # VinDr-CXR subgroups, seed ranking, TOST margins (needs tost_auc.json)
python analysis/lung_mask_montgomery.py <MontgomerySet>  # PSPNet lung mask vs manual masks (needs torch, torchxrayvision)
python analysis/figures_main.py                     # Figs 1, 3, 4, 5, 6 and 10
python analysis/figures_architectures_occlusion.py  # Figs 2, 7 and 11
python analysis/figure_xai_methods.py               # Fig. 8 (explanation methods, 902 positives)
python analysis/figure_cases.py                     # Fig. 9 (needs the radiograph outputs, see below)
```

Run the scripts in this order: later scripts read the JSON files written by earlier ones. Discrimination metrics use the raw softmax
probabilities (`analysis/probas.py`). Temperature scaling is applied only for the expected calibration error (top-label, 15 bins)
and the Brier score. Bootstrap procedures use fixed random seeds.

Figures that show radiographs (`F_cases`, `F_artefact_markers`) need the image outputs of the Kaggle runs, which contain RSNA
images and are not redistributed. The scripts skip these figures when the images are absent.

The lung-mask validation uses the public Montgomery County dataset (138 radiographs with manual lung masks; Jaeger et al.,
Quant. Imaging Med. Surg. 2014), available at https://openi.nlm.nih.gov/imgs/collections/NLM-MontgomeryCXRSet.zip. The released
VinDr-CXR prediction files do not contain image dimensions, so the image-size subgroup of `reviewer_analyses.py` is skipped.

## Contents of `results/`

| Folder | Content |
|---|---|
| `splits.txt`, `dataset_stats.txt`, `history_hybrid_cafm.csv` | split and metadata, cohort statistics, training history of CAFM (seed 42) |
| `hybrid_cafm/`, `cafm_s42/`, `ablations/<config>/` | seed-42 test predictions, metrics and per-case attribution metrics |
| `seeds/<config>_s<seed>/` | the same for seeds 1 and 2, with occlusion results and library versions |
| `cafm_s42_extra/`, `occlusion_ablations/` | Kermany external test, TCAV and blur occlusion |
| `meanfill_xai902/` | mean-fill occlusion (6 models) and attribution metrics on the 902 test positives |
| `occlusion_fixed_dil31/` | fixed-intensity occlusion (6 models) and mean-fill occlusion with mask radius 15 px |
| `xai_controls/` | CAFM gate, mask quality control, explanations of negatives, reference maps and IG controls |
| `external_vindr/` | VinDr-CXR per-image predictions, attribution metrics and summaries |

Files with a `.txt` extension in the seed-42 folders contain CSV or JSON.

## Software

The seed-1 and seed-2 runs recorded these versions (`results/seeds/*/versions.txt`): torch 2.11.0 (CUDA 13.0), torchvision 0.26.0,
timm 1.0.31, albumentations 2.0.8, torchmetrics 1.9.0, torchxrayvision 1.5.7, numpy 2.1.3, scikit-learn 1.6.1 (Kaggle GPU image,
T4 or P100). cuDNN was not set to deterministic mode, so retraining gives close but not bit-identical results.

## Licence and citation

Code: MIT licence (see `LICENSE`). The derived per-patient outputs are released for research use. Please respect the terms of the
original datasets. If you use this code, please cite the article above; the full reference will be added on publication.
