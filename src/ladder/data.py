"""Dataset index, label parsing and image loading.

Facts about the InspectionDataSet that the rest of the code relies on:

* 240 JPGs: ``Defective/A_F (n).JPG`` (n = 1..120) and ``Normal/A_G (n).JPG``.
* Labels in ``YOLO (labels)/`` are YOLO *segmentation* polygons
  (``cls x1 y1 x2 y2 ...``, normalised), not boxes. Use :func:`polygon_to_box`
  to get a box for detection training or for the heatmap-in-box metric.
* YOLO class 0 = defective component, class 1 = normal component. A_F images
  only contain class 0, A_G images only contain class 1.
* ``A_F (80)`` has no label file and is in neither train.txt nor val.txt.

Shortcuts a model could learn instead of the defect (see README):

* 96 of the 120 Normal photos come from one camera (Canon EOS REBEL T5i, 2021);
  no Defective photo does.
* Aspect ratio and orientation follow the camera: 3:2 is mostly Normal, 16:9 mostly
  Defective, and all 16 portrait photos are Normal. :func:`prepare_image` removes
  this by rotating upright, centre-cropping to 3:2 landscape and resizing.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from .config import REPO_ROOT, load_config, repo_path

DEFECTIVE, NORMAL = 1, 0  # image-level labels used by every classifier
CROP_ASPECT = 1.5          # width / height of the crop every image gets

_EXIF_ORIENTATION, _EXIF_MODEL, _EXIF_DATETIME, _EXIF_IFD = 274, 272, 306, 0x8769
_EXIF_DATETIME_ORIGINAL = 36867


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


def _exif_info(im: Image.Image) -> dict:
    exif = im.getexif()
    taken = exif.get_ifd(_EXIF_IFD).get(_EXIF_DATETIME_ORIGINAL) or exif.get(_EXIF_DATETIME)
    return {
        "exif_orientation": exif.get(_EXIF_ORIENTATION, 1),
        "camera": exif.get(_EXIF_MODEL, "unknown"),
        "taken_at": datetime.strptime(taken, "%Y:%m:%d %H:%M:%S") if taken else pd.NaT,
    }


def build_index(cfg: dict | None = None) -> pd.DataFrame:
    """One row per image: path, label, camera, capture time, size, YOLO split, object count."""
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
                info = _exif_info(im)
            label_file = labels_dir / f"{img_path.stem}.txt"
            instances = read_label_file(label_file) if label_file.exists() else []
            name = img_path.name
            rows.append({
                "image_id": img_path.stem,
                "path": img_path.relative_to(REPO_ROOT).as_posix(),
                "label": label,
                "camera": info["camera"],
                "taken_at": info["taken_at"],
                "width": width,
                "height": height,
                "exif_orientation": info["exif_orientation"],
                "has_labels": label_file.exists(),
                "n_objects": len(instances),
                "yolo_split": "train" if name in train else "val" if name in val else "none",
            })
    return pd.DataFrame(rows)


def load_index(cfg: dict | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    return pd.read_csv(repo_path(cfg["data"]["index_csv"]), parse_dates=["taken_at"])


# --------------------------------------------------------------------------- images

def center_crop_box(width: int, height: int, aspect: float = CROP_ASPECT) -> tuple[int, int, int, int]:
    """Largest centred (left, top, right, bottom) box with the given width/height ratio."""
    if width / height > aspect:
        w = round(height * aspect)
        left = (width - w) // 2
        return left, 0, left + w, height
    h = round(width / aspect)
    top = (height - h) // 2
    return 0, top, width, top + h


def prepare_image(path: str | Path, size: tuple[int, int]) -> tuple[Image.Image, tuple[float, float, float, float]]:
    """Open, rotate upright (EXIF), centre-crop to 3:2 landscape, resize to ``size`` (w, h).

    Returns the RGB image and the crop box in normalised coordinates of the
    upright image, so label polygons can be mapped into the cropped frame.
    """
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
    W, H = im.size
    box = center_crop_box(W, H)
    out = im.crop(box).resize(size, Image.Resampling.LANCZOS)
    return out, (box[0] / W, box[1] / H, box[2] / W, box[3] / H)


def box_to_crop(box: tuple[float, float, float, float],
                crop: tuple[float, float, float, float]) -> tuple[float, float, float, float] | None:
    """Map a normalised box from the full image into the normalised crop frame (clipped).

    Returns None if the box lies entirely outside the crop. Label polygons are in
    the upright (EXIF-rotated) frame, the same frame ``prepare_image`` crops, so
    this holds for the 16 rotated Normal photos too (checked visually).
    """
    cx0, cy0, cx1, cy1 = crop
    cw, ch = cx1 - cx0, cy1 - cy0
    x0, y0, x1, y1 = ((box[0] - cx0) / cw, (box[1] - cy0) / ch, (box[2] - cx0) / cw, (box[3] - cy0) / ch)
    x0, y0, x1, y1 = max(x0, 0.0), max(y0, 0.0), min(x1, 1.0), min(y1, 1.0)
    return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None


def crop_boxes(row, cfg: dict, min_visible: float | None = None) -> list[tuple[int, tuple[float, float, float, float]]]:
    """Label boxes of one index row, in the normalised frame of its cached 3:2 crop.

    Returns (YOLO class, (x1, y1, x2, y2)) for every box that keeps at least
    ``min_visible`` (default ``mp2.min_box_visible``) of its area inside the crop,
    clipped to the crop. Empty for images without a label file (A_F (80)).
    """
    min_visible = cfg["mp2"]["min_box_visible"] if min_visible is None else min_visible
    label_file = repo_path(cfg["data"]["yolo_labels_dir"]) / f"{row.image_id}.txt"
    if not label_file.exists():
        return []
    w, h = (row.height, row.width) if row.exif_orientation in (6, 8) else (row.width, row.height)  # upright
    c = center_crop_box(w, h)
    crop = (c[0] / w, c[1] / h, c[2] / w, c[3] / h)
    crop_area = (crop[2] - crop[0]) * (crop[3] - crop[1])
    out = []
    for inst in read_label_file(label_file):
        b = box_to_crop(inst.box, crop)
        area = (inst.box[2] - inst.box[0]) * (inst.box[3] - inst.box[1])
        if b is None or area <= 0:
            continue
        if (b[2] - b[0]) * (b[3] - b[1]) * crop_area / area >= min_visible:
            out.append((inst.cls, b))
    return out


def cache_path(image_id: str, variant: str = "raw", cfg: dict | None = None) -> Path:
    cfg = cfg or load_config()
    return repo_path(cfg["cache"]["dir"]) / variant / f"{image_id}.jpg"


def load_cached(image_id: str, variant: str = "raw", cfg: dict | None = None) -> np.ndarray:
    """RGB uint8 array (H, W, 3) of a cached, cropped image."""
    with Image.open(cache_path(image_id, variant, cfg)) as im:
        return np.asarray(im.convert("RGB"))
