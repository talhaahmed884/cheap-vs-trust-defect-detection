"""Dataset index and label parsing.

Facts about the InspectionDataSet that the rest of the code relies on:

* 240 JPGs: ``Defective/A_F (n).JPG`` (n = 1..120) and ``Normal/A_G (n).JPG``.
* Labels in ``YOLO (labels)/`` are YOLO *segmentation* polygons
  (``cls x1 y1 x2 y2 ...``, normalised), not boxes. Use :func:`polygon_to_box`
  to get a box for detection training or for the heatmap-in-box metric.
* YOLO class 0 = defective component, class 1 = normal component. A_F images
  only contain class 0, A_G images only contain class 1.
* ``A_F (80)`` has no label file and is in neither train.txt nor val.txt.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .config import REPO_ROOT, load_config, repo_path

DEFECTIVE, NORMAL = 1, 0  # image-level labels used by every classifier


@dataclass
class Instance:
    cls: int                 # YOLO class id (0 defective, 1 normal)
    polygon: np.ndarray      # (N, 2) normalised x, y
    box: tuple[float, float, float, float]  # normalised x1, y1, x2, y2


def polygon_to_box(polygon: np.ndarray) -> tuple[float, float, float, float]:
    x1, y1 = polygon.min(axis=0)
    x2, y2 = polygon.max(axis=0)
    return float(x1), float(y1), float(x2), float(y2)


def read_label_file(path: Path) -> list[Instance]:
    instances = []
    for line in path.read_text().splitlines():
        parts = line.split()
        if not parts:
            continue
        coords = np.asarray(parts[1:], dtype=float).reshape(-1, 2)
        instances.append(Instance(int(parts[0]), coords, polygon_to_box(coords)))
    return instances


def _read_split_list(path: Path) -> set[str]:
    # Entries are absolute Windows paths from the authors' machine; keep the file name.
    return {line.strip().replace("\\", "/").rsplit("/", 1)[-1]
            for line in path.read_text().splitlines() if line.strip()}


def build_index(cfg: dict | None = None) -> pd.DataFrame:
    """One row per image: path, label, size, EXIF orientation, YOLO split, object count."""
    cfg = cfg or load_config()
    d = cfg["data"]
    labels_dir = repo_path(d["yolo_labels_dir"])
    train = _read_split_list(repo_path(d["yolo_train_list"]))
    val = _read_split_list(repo_path(d["yolo_val_list"]))

    rows = []
    for folder, label in ((d["defective_dir"], DEFECTIVE), (d["normal_dir"], NORMAL)):
        for img_path in sorted(repo_path(folder).glob("*.JPG")):
            with Image.open(img_path) as im:
                width, height = im.size
                orientation = im.getexif().get(274, 1)
            label_file = labels_dir / f"{img_path.stem}.txt"
            instances = read_label_file(label_file) if label_file.exists() else []
            name = img_path.name
            rows.append({
                "image_id": img_path.stem,
                "path": img_path.relative_to(REPO_ROOT).as_posix(),
                "label": label,
                "width": width,
                "height": height,
                "exif_orientation": orientation,
                "has_labels": label_file.exists(),
                "n_objects": len(instances),
                "yolo_split": "train" if name in train else "val" if name in val else "none",
            })
    return pd.DataFrame(rows)


def load_index(cfg: dict | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    return pd.read_csv(repo_path(cfg["data"]["index_csv"]))
