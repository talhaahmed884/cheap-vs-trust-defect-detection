# Mini Project 1 — The cheap end of the ladder

Binary classification (normal vs. defective) on the shared 5 folds (`data/folds.csv`).

| Model | Raw | + CLAHE | + Retinex |
|---|---|---|---|
| HOG + LBP + HSV → SVM | | | |
| Small CNN (from scratch) | | | |
| MobileNetV3 / ResNet-18 (fine-tuned) | | | |

Record for each cell: accuracy and F1 (mean ± std over folds), training time,
CPU inference time per image, parameter count.

Prior results on this dataset for comparison: Inception v3 (Stefenon 2022a), Semi-ProtoPNet (Stefenon 2022b).

Outputs go to `results/mp1/`.
