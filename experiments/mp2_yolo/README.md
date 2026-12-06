# Mini Project 2 — YOLO as the reference

- Train small YOLO (v5/v8) on the same 5 folds, several seeds.
- Also train once on the authors' `train.txt` / `val.txt` split to reproduce the paper's setting.
- Labels are polygons: convert to boxes (`ladder.data.polygon_to_box`) when building the per-fold YOLO folders.
- Report mAP@0.5 and mAP@0.5:0.95, plus image-level accuracy/F1
  (defective if any class-0 box is above a threshold chosen on training data).
- Question to answer: are differences between models bigger than seed-to-seed noise?

Outputs go to `results/mp2/`.
