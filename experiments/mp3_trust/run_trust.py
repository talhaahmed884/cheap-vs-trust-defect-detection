"""MP3: is each rung right for the right reasons?

For every trained MP1 / MP2 model and MP3 control (run_controls.py), each fold x seed,
on its test fold:

1. Heatmaps (ladder/explain.py): Grad-CAM, EigenCAM and occlusion, whichever the rung
   supports. Per test image: share of the heatmap inside the label boxes (defect boxes
   on Defective photos, component boxes on Normal photos), the boxes' area share,
   and whether the heatmap's peak is inside a box.
2. Masking (ladder/masking.py): re-score the test images with the sky removed
   (HSV, outside the boxes), with the labelled components removed, and with
   everything but the components removed.

SVM models are not saved by MP1; they are refitted here with the same features,
grid search and seed (checked against MP1's predictions, see run.json).

Usage:
  python experiments/mp3_trust/run_trust.py                          # every MP1 + MP2 run (grouped folds)
  python experiments/mp3_trust/run_trust.py --models resnet18 yolo11n --variants raw
  python experiments/mp3_trust/run_trust.py --folds 0 --seeds 0 --max-images 6 --tag smoke   # quick test
Output: results/mp3[_<split>]/<model>_<variant>[_<tag>]/ heat.csv, masking.csv, run.json
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed

from ladder.config import load_config
from ladder.data import load_cached, load_index
from ladder.explain import HEAT_SIZE, box_scores
from ladder.features import block_slices, extract
from ladder.masking import CONDITIONS, box_mask, masked_versions
from ladder.metrics import timer
from ladder.models.classical import build_svm_search
from ladder.models.pretrained import PretrainedClassifier
from ladder.models.small_cnn import SmallCNN
from ladder.splits import SCHEMES, load_folds, results_root
from ladder.train import pick_device
from ladder.trust import SvmRung, TorchRung, YoloRung, n_cpus

METHODS = ("gradcam", "eigencam", "occlusion")
PROJECTS = ("mp1", "mp2", "mp3_controls")  # where trained runs are looked for


def discover(cfg: dict, split: str, models: list[str] | None, variants: list[str] | None) -> list:
    """(project, run folder, run.json) of every finished, untagged MP1 / MP2 / control run."""
    runs = []
    for project in PROJECTS:
        for f in sorted(results_root(cfg, project, split).glob("*/run.json")):
            info = json.loads(f.read_text())
            if info.get("tag") or (models and info["model"] not in models) or \
                    (variants and info["variant"] not in variants):
                continue
            runs.append((project, f.parent, info))
    return runs


def test_images(test_df: pd.DataFrame, max_images: int | None) -> pd.DataFrame:
    """The test fold, or (quick tests) the first max_images, half of each label."""
    if not max_images:
        return test_df
    return pd.concat([g.head(max(1, max_images // 2)) for _, g in test_df.groupby("label")])


class Rungs:
    """Builds the trained model of one run for a given fold and seed."""

    def __init__(self, project: str, run_dir, info: dict, folds: pd.DataFrame, cfg: dict, device):
        self.project, self.run_dir, self.info, self.folds, self.cfg, self.device = \
            project, run_dir, info, folds, cfg, device
        self.fold_rows = pd.read_csv(run_dir / "folds.csv")
        if info["model"] == "svm":  # features of every image, as in run_svm.py
            ids = folds.image_id.tolist()
            self.X = np.stack(Parallel(n_jobs=n_cpus())(
                delayed(extract)(load_cached(i, info["variant"], cfg)) for i in ids))

    def build(self, k: int, seed: int):
        name, cfg = self.info["model"], self.cfg
        arch = self.info.get("arch", name)  # controls: e.g. model resnet18_swap, arch resnet18
        if name == "svm":
            tr = (self.folds.fold != k).to_numpy()
            search = build_svm_search(block_slices(), seed=cfg["cv"]["seed"])
            search.fit(self.X[tr], self.folds.label.to_numpy()[tr], groups=self.folds.group.to_numpy()[tr])
            return SvmRung(search.best_estimator_)
        weights = self.run_dir / "weights" / f"fold{k}_seed{seed}.pt"
        if self.project == "mp2":
            row = self.fold_rows[(self.fold_rows.fold == k) & (self.fold_rows.seed == seed)].iloc[0]
            return YoloRung(weights, float(row.threshold), self.device, imgsz=cfg["mp2"]["imgsz"])
        model = SmallCNN() if arch == "small_cnn" else PretrainedClassifier(arch, pretrained=False)
        model.load_state_dict(torch.load(weights, map_location="cpu"))
        return TorchRung(model, tuple(self.info.get("image_size") or cfg["image_size"]), self.device)


def predict(rung, score: np.ndarray) -> np.ndarray:
    # MP1: logit / decision value > 0; MP2: best defective confidence >= the validation threshold
    return (score >= rung.threshold if isinstance(rung, YoloRung) else score > rung.threshold).astype(int)


def run(project, run_dir, info, folds, index, cfg, args, device) -> None:
    variant = info["variant"]
    name = f"{info['model']}_{variant}"
    pairs = pd.read_csv(run_dir / "folds.csv")[["fold", "seed"]].drop_duplicates()
    if args.folds is not None:
        pairs = pairs[pairs.fold.isin(args.folds)]
    if args.seeds is not None:
        pairs = pairs[pairs.seed.isin(args.seeds)]
    if pairs.empty:  # e.g. --seeds 1 for the SVM, which has seed 0 only
        print(f"{name}: no models for --folds / --seeds, skipped", flush=True)
        return
    rungs = Rungs(project, run_dir, info, folds, cfg, device)
    stored = pd.read_csv(run_dir / "predictions.csv")

    heat_rows, mask_rows, agree = [], [], []
    with timer() as t:
        for k, seed in pairs.itertuples(index=False):
            rung = rungs.build(int(k), int(seed))
            test = test_images(folds[folds.fold == k], args.max_images)
            rows = index.loc[test.image_id]
            labels = test.label.to_numpy()
            images = [load_cached(i, variant, cfg) for i in test.image_id]
            raw = images if variant == "raw" else [load_cached(i, "raw", cfg) for i in test.image_id]
            boxes = list(rows.boxes)

            # 1. masking: score every condition, check the original against MP1 / MP2
            versions = [masked_versions(img, r, [b for _, b in bx]) for img, r, bx in zip(images, raw, boxes)]
            base = pd.DataFrame({"image_id": test.image_id.values, "fold": k, "seed": seed,
                                 "label": labels, "camera": test.camera.values})
            scored = {}
            for cond in CONDITIONS:
                keep = [i for i, v in enumerate(versions) if cond in v]
                score = rung.scores([versions[i][cond] for i in keep])
                scored[cond] = base.iloc[keep].assign(condition=cond, score=score, pred=predict(rung, score))
            mask_rows += scored.values()
            orig = scored["original"].merge(stored[(stored.fold == k) & (stored.seed == seed)], on="image_id",
                                       suffixes=("", "_stored"))
            agree.append(float((orig.pred == orig.pred_stored).mean()))
            correct = (orig.set_index("image_id").pred == orig.set_index("image_id").label)

            # 2. heatmaps vs the label boxes of the photo's own class
            target = [box_mask([b for c, b in bx if c == (0 if lab == 1 else 1)], (HEAT_SIZE[1], HEAT_SIZE[0]))
                      for bx, lab in zip(boxes, labels)]
            for method in [m for m in rung.methods if m in args.methods]:
                with timer() as tm:
                    maps = rung.heatmaps(method, images, labels)
                for i, (heat, m) in enumerate(zip(maps, target)):
                    heat_rows.append({**base.iloc[i].to_dict(), "method": method, **box_scores(heat, m),
                                      "correct": bool(correct.get(test.image_id.iloc[i], np.nan))})
                print(f"    {name} fold {k} seed {seed} {method}: {tm():.0f}s", flush=True)
            print(f"  {name} fold {k} seed {seed}: agreement with stored predictions {agree[-1]:.3f}", flush=True)
            del rung
            if device.type == "cuda":
                torch.cuda.empty_cache()

    out = results_root(cfg, "mp3", args.split) / f"{name}{'_' + args.tag if args.tag else ''}"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(heat_rows).to_csv(out / "heat.csv", index=False)
    pd.concat(mask_rows).to_csv(out / "masking.csv", index=False)
    (out / "run.json").write_text(json.dumps(
        {"model": info["model"], "variant": variant, "source": str(run_dir.relative_to(run_dir.parents[1])),
         "split": args.split, "tag": args.tag, "max_images": args.max_images, "device": device.type,
         "methods": [m for m in rung_methods(info, project) if m in args.methods],
         "agreement_with_stored_predictions": float(np.mean(agree)), "time_s": t()}, indent=2))
    print(f"{name}: {len(pairs)} models, agreement {np.mean(agree):.3f}, {t():.0f}s -> {out}", flush=True)


def rung_methods(info: dict, project: str) -> tuple[str, ...]:
    return SvmRung.methods if info["model"] == "svm" else YoloRung.methods if project == "mp2" else TorchRung.methods


def main() -> None:
    cfg = load_config()
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=None, help="e.g. svm small_cnn mobilenet_v3_small resnet18 yolo11n")
    p.add_argument("--variants", nargs="+", default=None, help="raw / clahe / retinex")
    p.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    p.add_argument("--folds", nargs="+", type=int, default=None)
    p.add_argument("--seeds", nargs="+", type=int, default=None)
    p.add_argument("--max-images", type=int, default=None, help="test images per fold (quick tests)")
    p.add_argument("--split", choices=SCHEMES, default="grouped")
    p.add_argument("--tag", default="", help="suffix for the output folder")
    p.add_argument("--results-dir", default=None, help="read MP1/MP2 runs and write here instead of results_dir")
    args = p.parse_args()
    if args.results_dir:
        cfg["results_dir"] = args.results_dir

    from ladder.data import crop_boxes
    from ladder.models.yolo import quiet_ultralytics
    quiet_ultralytics()
    device = pick_device()
    folds = load_folds(cfg, args.split)
    index = load_index(cfg).set_index("image_id", drop=False)
    index["boxes"] = [crop_boxes(r, cfg) for r in index.itertuples()]
    runs = discover(cfg, args.split, args.models, args.variants)
    print(f"device: {device} | split: {args.split} | {len(runs)} runs | cpus: {n_cpus()}", flush=True)
    for project, run_dir, info in runs:
        run(project, run_dir, info, folds, index, cfg, args, device)


if __name__ == "__main__":
    main()
