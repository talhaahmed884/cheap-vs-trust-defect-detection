# Mini Project 2 — YOLO as the reference

YOLO11n (ultralytics) trained as a detector on the same images and folds as MP1, so
it can sit in the same table as the cheap classifiers. Recipe follows Francisco's
notebook on the `mini-project-2` branch (YOLO11n, imgsz 640, polygons → boxes,
classes 0 = defective component, 1 = normal component), moved onto the shared
pipeline.

The proposal listed "YOLO (v5/v8, small version)". We use YOLO11n only: the
current release of the same ultralytics family (same trainer and settings), and the
nano size suits a study of the cheapest trustworthy detector. Current ultralytics
only ships an anchor-free `yolov5nu`, not the original YOLOv5 the paper's 0.920
baseline used, so a v5 row would not reproduce that number anyway.

| Setting | Value |
|---|---|
| Images | the 3:2 centre crops from `data/cache/<variant>/` (768×512), same as MP1 |
| Labels | polygon → box, mapped into the crop; a box is kept if ≥ 25% of it is inside the crop (drops 2 of 280 defective and 13 of 397 normal boxes; no image loses all its boxes) |
| Folds | MP1's folds (`--split grouped` default, `camera`, `random`), plus `authors` |
| Runs | 5 folds × 3 seeds; up to 100 epochs, stop after 30 without improvement |
| Best epoch | best validation mAP50-95 on the same grouped 20% split MP1 uses |
| Image-level label | Defective if the most confident class-0 box ≥ a threshold picked on that validation split (best accuracy) |
| Recorded | mAP@0.5, mAP@0.5:0.95 (all, defective class), accuracy / F1 / AUC, accuracy by camera, train time, CPU (1 thread) and GPU latency, params, size |

YOLO latency is end to end on a 768×512 image (resize, model, NMS); the MP1
classifier latency covers normalisation + model on an already resized image.

## How to run

```bash
python experiments/mp2_yolo/run_yolo.py                     # 15 runs on the grouped folds
python experiments/mp2_yolo/run_yolo.py --split authors     # authors' train.txt / val.txt, 3 seeds
python experiments/mp2_yolo/summarize.py                    # results/mp2/summary.{csv,md}
python experiments/mp2_yolo/summarize.py --split authors    # results/mp2_authors/summary.{csv,md}
```

Quick test: `run_yolo.py --folds 0 --seeds 0 --epochs 2 --tag smoke --results-dir <folder>`.
The first run downloads `weights/yolo11n.pt` (git-ignored). The YOLO dataset is
written to `data/yolo_folds/<variant>/` (git-ignored, rebuilt on every run).

On Polaris: `sbatch cluster/polaris/mp2.sbatch` and `SPLIT=authors sbatch cluster/polaris/mp2.sbatch`.

Outputs: `results/mp2[_<split>]/yolo11n_<variant>/` with `predictions.csv`, `folds.csv`,
`run.json`, `weights/fold<k>_seed<s>.pt` (for EigenCAM in MP3) and `ultralytics/`
(training curves per run). The summary table also copies in the MP1 rows of the
same fold scheme, so it is the whole ladder on one set of folds.

## The authors' split leaks

42 of the 48 images in the authors' `val.txt` come from a burst (same camera,
< 60 s apart) that also has images in `train.txt`. Scores on that split are
expected to be inflated the way MP1's `random` folds were. The `authors` run is
there to reproduce the published setting and measure that gap, not as the main
result. (Francisco's notebook, full-resolution images, 30 epochs: mAP@0.5 0.888,
with best epoch picked on the same images it was scored on.)

## Question to answer

Is YOLO, the most expensive rung, more accurate or more trustworthy than the
cheap classifiers on the same folds, and are the differences larger than
seed-to-seed noise?
