# How Cheap Can a Defect Detector Be? Cost vs. Trust for Power Grid Inspection

CS 5190 group project: Francisco Gomez Hernandez, Talha Ahmed, Trung Vong. Instructor: Dr. Sai Kosaraju.

**Question:** with only 240 images, how cheap can a defect detection model be and still give an answer we can trust?

We compare a ladder of models, from HOG/LBP/HSV + SVM up to YOLO, on **accuracy**, **cost** and **trust**.
See [docs/proposal.pdf](docs/proposal.pdf).

## Repo layout

```
configs/default.yaml   shared settings (paths, folds, seeds)
Dataset/               InspectionDataSet as released (do not edit)
data/                  generated, small: index.csv, folds.csv
src/ladder/            library code
  data.py              index + label parsing (polygons -> boxes)
  splits.py            grouped stratified 5-fold
  preprocess.py        CLAHE / Retinex
  masking.py           HSV background masking
  features.py          HOG + LBP + HSV histogram
  models/              classical, small_cnn, pretrained, yolo
  metrics.py           accuracy/F1, timing, model size
  explain.py           Grad-CAM / EigenCAM, heatmap-in-box
scripts/               one-off data prep (build_index, make_folds)
experiments/           one folder per mini project (MP1, MP2, MP3)
notebooks/             exploration
results/               run outputs (git-ignored)
report/                final IEEE report
```

## Setup

```bash
conda create -n cheap-vs-trust-defect-detection python=3.12
conda activate cheap-vs-trust-defect-detection
pip install -r requirements.txt
pip install -e .
python scripts/build_index.py
```

On Colab: clone the repo, then `pip install -r requirements.txt && pip install -e .`.

## Dataset notes

- 240 images: `Defective/A_F (n).JPG` and `Normal/A_G (n).JPG`, 120 each.
- Labels are YOLO **segmentation polygons**, not boxes. `ladder.data.polygon_to_box` converts them.
- YOLO class 0 = defective component, class 1 = normal component (opposite of our image labels, where defective = 1).
- `A_F (80)` has no label file and is not in the authors' split. Authors' split: 191 train / 48 val (87 val objects).
- `Dataset/ComputerVision.py` is the authors' preprocessing script; kept for reference only.

## Plan

- [ ] MP1: cheap end of the ladder (SVM, small CNN, MobileNetV3/ResNet-18; with and without CLAHE/Retinex)
- [ ] MP2: YOLO reference (5 folds x seeds, mAP + image-level accuracy)
- [ ] MP3: trust (heatmap-in-box, background masking, stability)
- [ ] Final IEEE report
