# Mini Project 1 — The cheap end of the ladder

Binary classification (normal vs. defective) on the shared grouped 5 folds (`data/folds.csv`).

| Model | Raw | + CLAHE | + Retinex |
|---|---|---|---|
| HOG + LBP + HSV → SVM | ✅ | ✅ | ✅ |
| Small CNN (from scratch) | ✅ | ✅ | ✅ |
| MobileNetV3-Small (fine-tuned) | ✅ | ✅ | ✅ |
| ResNet-18 (fine-tuned) | ✅ | ✅ | ✅ |

Recorded for each cell: accuracy, F1, AUC (mean ± std over folds × seeds), training time,
single-thread CPU latency per image, parameter count, model size, and accuracy on
Normal photos split by camera (see below).

Prior results on this dataset for comparison: Inception v3 (Stefenon 2022a), Semi-ProtoPNet (Stefenon 2022b).
Those used random splits, so they are not directly comparable to grouped folds.

## How to run

```bash
python scripts/build_index.py        # data/index.csv (adds camera + capture time)
python scripts/cache_images.py       # data/cache/{raw,clahe,retinex}/  (~10 s)
python scripts/make_folds.py         # data/folds.csv
python experiments/mp1_cheap_ladder/run_svm.py      # ~25 s on CPU
python experiments/mp1_cheap_ladder/run_dl.py       # 135 runs; ~1.5 h on an RTX 5060 laptop GPU (~10 h CPU)
python experiments/mp1_cheap_ladder/summarize.py    # results/mp1/summary.{csv,md}
```

`run_dl.py` can be split up, e.g. one model at a time:
`run_dl.py --models small_cnn` (~45 min), `--models mobilenet_v3_small` (~20 min),
`--models resnet18` (~15 min). Re-running a model/variant overwrites its folder.

Quick test of the deep models: `run_dl.py --folds 0 --seeds 0 --epochs 2 --tag smoke`
(tagged runs are left out of the summary; add `--results-dir <folder>` to keep them out of `results/`).

### Other fold schemes (optional)

The main results use the grouped folds. Two alternatives can be run on their own; each
has its own folds file and its own results folder (with its own weights and summary), so
nothing overwrites the main run:

| `--split` | Bursts kept together? | Folds balanced on | Folds file | Results |
|---|---|---|---|---|
| `grouped` (default) | yes | label | `data/folds.csv` | `results/mp1/` |
| `camera` | yes | label + camera | `data/folds_camera.csv` | `results/mp1_camera/` |
| `random` | no | label | `data/folds_random.csv` | `results/mp1_random/` |

- `camera` spreads every camera's photos evenly over the folds (e.g. the Panasonic and
  FinePix defectives, which the grouped folds pile into folds 2–3). Bursts still limit
  it: the Canon normals are 8 bursts of 6–17 photos and 8 of the 12 Nikon defectives
  are one burst, so those cannot be spread further. It checks whether fold make-up
  drives the fold-to-fold spread; it does **not** remove the camera shortcut (every
  Canon photo is still Normal).
- `random` ignores bursts, so near-duplicate photos land in both train and test. It is
  expected to score higher; the gap to `grouped` measures how much a careless split
  inflates results (a quick SVM test: 0.912 random vs. 0.867 grouped).

```bash
python scripts/make_folds.py --split all                           # folds files (committed already)
python experiments/mp1_cheap_ladder/run_svm.py --split camera
python experiments/mp1_cheap_ladder/run_dl.py --split camera
python experiments/mp1_cheap_ladder/summarize.py --split camera    # results/mp1_camera/summary.{csv,md}
```

On Polaris: `SPLIT=camera sbatch cluster/polaris/mp1.sbatch` (or `SPLIT=random`).

## Design decisions

- **Same input shape for every image.** Aspect ratio and orientation leak the label
  (3:2 is mostly Normal, 16:9 mostly Defective, all portraits Normal; shape alone ≈ 85%).
  Every image is rotated upright, centre-cropped to 3:2 landscape and resized
  (768×512 cache; 336×224 for the CNNs). The crop keeps ≥ 50% of at least one defect
  box in all 119 labelled defective images.
- **Grouped folds.** Photos taken < 60 s apart with the same camera are one group
  (64 groups, none mixing classes), and a group never spans two folds. Each fold has
  24 normal + 24 defective images.
- **Camera check.** 96/120 Normal photos come from one Canon (2021); no Defective photo
  does. The rule "Canon → normal" scores 0.900 without looking at pixels, so the summary
  reports this rule and each model's accuracy on Canon vs. non-Canon Normal photos.
- **SVM features** are scaled per family (HOG / LBP / colour) so HOG's 2,772 dims do not
  drown the other 280. C, kernel and gamma are tuned by a grouped 3-fold inner CV.
- **CNN training:** best epoch chosen on a grouped 20% split of the training fold; flip +
  mild 3:2 random crop only (no colour jitter, to keep the lighting comparison clean);
  3 seeds per fold.

## Results (grouped folds, Polaris H200)

Full table: [`results/mp1/summary.md`](../../results/mp1/summary.md). Best variant per model;
deep models are 5 folds × 3 seeds, the SVM 5 folds. CPU latency is single-thread on the Polaris node.

| Model | Variant | Accuracy | AUC | Normal acc (Canon) | Normal acc (other cams) | CPU ms/img | Params |
|---|---|---|---|---|---|---|---|
| camera rule (no pixels) | – | 0.900 ± 0.070 | 0.900 | 1.000 | 0.000 | – | – |
| SVM | raw | 0.867 ± 0.062 | 0.954 | 0.969 | 0.500 | 34 | 0.37 M |
| Small CNN | raw | 0.821 ± 0.095 | 0.957 | 0.899 | 0.639 | 48 | 0.84 M |
| MobileNetV3-Small | raw | 0.885 ± 0.070 | 0.963 | 0.934 | 0.806 | 4.7 | 1.5 M |
| MobileNetV3-Small | Retinex | 0.879 ± 0.094 | 0.955 | 0.965 | 0.931 | 4.6 | 1.5 M |
| ResNet-18 | CLAHE | 0.885 ± 0.098 | 0.981 | 0.927 | 0.889 | 36 | 11.2 M |

- No model beats the camera rule on accuracy; the pretrained models are the ones that
  get most non-Canon Normal photos right (only 24 such photos, so ±4 points each).
- CLAHE / Retinex differences are within one std.
- Errors cluster on FinePix/Nikon defective photos (missed in ~50% of runs vs. 5% for
  Panasonic) with small defects (median box 13.5% of the image vs. 23.6%); fold 3 holds
  most of them and is the weakest fold for every model.

## Fold scheme comparison (Polaris H200)

Same models, same settings; only the folds change. Accuracy (mean ± std), and in
brackets the share of the 24 non-Canon Normal photos classified correctly.
Full tables: `results/mp1_camera/summary.md`, `results/mp1_random/summary.md`.

| Model (raw) | grouped | camera | random |
|---|---|---|---|
| camera rule | 0.900 ± 0.070 (0.00) | 0.899 ± 0.036 (0.00) | 0.900 ± 0.061 (0.00) |
| SVM | 0.867 ± 0.062 (0.50) | 0.869 ± 0.070 (0.50) | 0.912 ± 0.048 (0.58) |
| Small CNN | 0.821 ± 0.095 (0.64) | 0.871 ± 0.055 (0.60) | 0.885 ± 0.031 (0.72) |
| MobileNetV3-Small | 0.885 ± 0.070 (0.81) | 0.877 ± 0.074 (0.86) | 0.943 ± 0.030 (0.89) |
| ResNet-18 | 0.879 ± 0.095 (0.86) | 0.862 ± 0.085 (0.82) | 0.958 ± 0.022 (0.88) |

- **Random folds inflate scores** by 4–8 points (ResNet-18 most), shrink the std 2–4×
  and push AUC to ~0.99, enough to make ResNet-18 look clearly better than the camera
  rule. The gain comes from burst photos: deep-model error on photos from bursts of 6+
  drops from 9.9% (grouped) to 1.6% (random), while photos with no burst only go from
  24% to 19%. Earlier work on this dataset used random splits, so its numbers are
  likely optimistic for the same reason.
- **Camera-balanced folds change little** for the pretrained models (within ±0.02).
  The small CNN gains ~5 points and its std halves. The weakest fold improves
  (0.73 → 0.83 mean over models), but FinePix/Nikon defectives are still missed in
  ~43% of runs, so they are hard photos, not an unlucky split.
- **The ranking holds under every scheme:** pretrained models get 0.8–0.94 of
  non-Canon Normals right, the small CNN 0.6–0.7, the SVM 0.4–0.6. MobileNetV3-Small
  stays the best accuracy per unit of cost. The grouped folds remain the main result.
