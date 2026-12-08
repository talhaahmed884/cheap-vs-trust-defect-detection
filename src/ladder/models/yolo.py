"""Rung 6: small YOLO (ultralytics) as the reference detector.

YOLO sees the same images as the MP1 classifiers: the 3:2 centre crops in
data/cache/<variant>/. Label polygons are turned into boxes, mapped into the crop
and written in YOLO format to data/yolo_folds/<variant>/ (git-ignored):

    images/<name>.jpg    copy of the cached crop
    labels/<name>.txt    "<class> <cx> <cy> <w> <h>", normalised to the crop
    lists/<run>_<part>.txt   image paths of one train / val / test set

<name> is the image id without spaces or brackets ("A_F (41)" -> "A_F_41").

Image-level decision: the score of a photo is the highest confidence of any
class-0 (defective component) box, 0 if there is none; the photo is called
Defective if the score reaches a threshold chosen on the validation split.
"""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import repo_path
from ..data import box_to_crop, cache_path, center_crop_box, read_label_file

YOLO_NAMES = {0: "defective", 1: "normal"}  # YOLO class ids (opposite of image labels)


def safe_name(image_id: str) -> str:
    return re.sub(r"[ ()]+", "_", image_id).strip("_")


def dataset_root(variant: str) -> Path:
    return repo_path("data/yolo_folds") / variant


def build_dataset(index: pd.DataFrame, variant: str, cfg: dict) -> dict[str, Path]:
    """Write images + cropped labels for every image of ``index``; return image_id -> image path.

    A box is kept (clipped to the crop) if at least ``mp2.min_box_visible`` of its
    area is inside the crop. Normal photos keep their class-1 boxes, so YOLO also
    learns what a healthy component looks like.
    """
    root = dataset_root(variant)
    (root / "images").mkdir(parents=True, exist_ok=True)
    (root / "labels").mkdir(parents=True, exist_ok=True)
    labels_dir = repo_path(cfg["data"]["yolo_labels_dir"])
    min_visible = cfg["mp2"]["min_box_visible"]
    paths = {}
    for r in index.itertuples():
        w, h = (r.height, r.width) if r.exif_orientation in (6, 8) else (r.width, r.height)  # upright size
        c = center_crop_box(w, h)
        crop = (c[0] / w, c[1] / h, c[2] / w, c[3] / h)
        lines = []
        label_file = labels_dir / f"{r.image_id}.txt"
        for inst in read_label_file(label_file) if label_file.exists() else []:
            b = box_to_crop(inst.box, crop)
            area = (inst.box[2] - inst.box[0]) * (inst.box[3] - inst.box[1])
            if b is None or area <= 0:
                continue
            visible = (b[2] - b[0]) * (b[3] - b[1]) * (crop[2] - crop[0]) * (crop[3] - crop[1]) / area
            if visible < min_visible:
                continue
            lines.append(f"{inst.cls} {(b[0] + b[2]) / 2:.6f} {(b[1] + b[3]) / 2:.6f} "
                         f"{b[2] - b[0]:.6f} {b[3] - b[1]:.6f}")
        name = safe_name(r.image_id)
        img = root / "images" / f"{name}.jpg"
        src = cache_path(r.image_id, variant, cfg)
        if not img.exists() or img.stat().st_mtime < src.stat().st_mtime:
            shutil.copy2(src, img)
        (root / "labels" / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        paths[r.image_id] = img
    return paths


def write_data_yaml(variant: str, run: str, parts: dict[str, list[Path]]) -> Path:
    """Write list files for each part (train / val / test) and a data yaml pointing at them."""
    root = dataset_root(variant)
    (root / "lists").mkdir(exist_ok=True)
    entries = {}
    for part, imgs in parts.items():
        f = root / "lists" / f"{run}_{part}.txt"
        f.write_text("\n".join(p.resolve().as_posix() for p in imgs) + "\n")
        entries[part] = f.resolve().as_posix()
    yaml = root / "lists" / f"{run}.yaml"
    yaml.write_text("".join(f"{k}: {v}\n" for k, v in entries.items())
                    + "names:\n" + "".join(f"  {k}: {v}\n" for k, v in YOLO_NAMES.items()))
    return yaml


def quiet_ultralytics() -> None:
    """Switch off ultralytics' anonymous usage reporting for this process (nothing is
    written to its settings file)."""
    from ultralytics.utils.events import events
    events.enabled = False


def image_scores(model, images: list[Path], imgsz: int, device) -> np.ndarray:
    """Highest class-0 (defective component) confidence per image, 0 if none."""
    scores = []
    for r in model.predict([str(p) for p in images], imgsz=imgsz, conf=0.001, device=device,
                           verbose=False, stream=True):
        cls, conf = r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()
        scores.append(float(conf[cls == 0].max()) if (cls == 0).any() else 0.0)
    return np.asarray(scores)


def pick_threshold(y: np.ndarray, score: np.ndarray, default: float = 0.25) -> float:
    """Threshold with the best accuracy on (y, score); ties go to the one closest to ``default``."""
    candidates = np.unique(np.concatenate([score, [default]]))
    acc = np.array([((score >= t).astype(int) == y).mean() for t in candidates])
    best = candidates[acc == acc.max()]
    return float(best[np.argmin(np.abs(best - default))])


def latency_ms(weights: Path, images: list[Path], imgsz: int, device: str, n: int = 20,
               threads: int | None = 1) -> float:
    """Median time to run detection on one in-memory image (pre-process, model,
    NMS), batch of 1. On CPU uses ``threads`` threads, as in MP1."""
    import cv2
    import torch
    from ultralytics import YOLO

    from ..metrics import timer

    old = torch.get_num_threads()
    if device == "cpu" and threads:
        torch.set_num_threads(threads)
    try:
        model = YOLO(str(weights))
        arrays = [cv2.imread(str(p)) for p in images[:n]]
        for _ in range(3):  # warm-up
            model.predict(arrays[0], imgsz=imgsz, device=device, verbose=False)
        times = []
        for a in arrays:
            if device != "cpu":
                torch.cuda.synchronize()
            with timer() as t:
                model.predict(a, imgsz=imgsz, device=device, verbose=False)
                if device != "cpu":
                    torch.cuda.synchronize()
            times.append(t() * 1000)
    finally:
        torch.set_num_threads(old)
    return float(np.median(times))


def default_workers() -> int:
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    return max(0, min(4, cpus - 1))
