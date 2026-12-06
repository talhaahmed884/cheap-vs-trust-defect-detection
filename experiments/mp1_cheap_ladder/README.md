# Mini Project 1 — The cheap end of the ladder

Binary classification (normal vs. defective) on the shared grouped 5 folds (`data/folds.csv`).

| Model | Raw | + CLAHE | + Retinex |
|---|---|---|---|
| HOG + LBP + HSV → SVM | ✅ | ✅ | ✅ |
| Small CNN (from scratch) | | | |
| MobileNetV3-Small (fine-tuned) | | | |
| ResNet-18 (fine-tuned) | | | |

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

## Results so far

| Model | Variant | Accuracy | F1 | AUC | Normal acc (Canon) | Normal acc (other cams) | CPU ms/img |
|---|---|---|---|---|---|---|---|
| camera rule (no pixels) | – | 0.900 ± 0.070 | 0.912 ± 0.058 | 0.900 | 1.000 | 0.000 | – |
| SVM | raw | 0.867 ± 0.062 | 0.860 ± 0.080 | 0.954 | 0.969 | 0.500 | 26 |
| SVM | CLAHE | 0.825 ± 0.128 | 0.775 ± 0.243 | 0.940 | 0.948 | 0.667 | 27 |
| SVM | Retinex | 0.796 ± 0.077 | 0.791 ± 0.082 | 0.914 | 0.854 | 0.625 | 27 |

Outputs go to `results/mp1/`.
