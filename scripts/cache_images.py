"""Write upright, 3:2-cropped, resized copies of every image, one folder per
preprocessing variant (raw, clahe, retinex), under data/cache/.

Usage: python scripts/cache_images.py
"""

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

from ladder.config import load_config
from ladder.data import cache_path, load_index, prepare_image
from ladder.preprocess import VARIANTS


def _one(args):
    image_id, path, cfg = args
    size = tuple(cfg["cache"]["size"])
    img, _ = prepare_image(path, size)
    rgb = np.asarray(img)
    for name, fn in VARIANTS.items():
        out = cache_path(image_id, name, cfg)
        out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(fn(rgb)).save(out, quality=cfg["cache"]["jpeg_quality"])
    return image_id


def main() -> None:
    cfg = load_config()
    index = load_index(cfg)
    jobs = [(r.image_id, r.path, cfg) for r in index.itertuples()]
    # Only the CPUs this process may use (on a Slurm job: the cores it was given,
    # not every core of the node), so the job's memory limit is not exceeded.
    workers = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        done = list(pool.map(_one, jobs))
    print(f"cached {len(done)} images x {len(VARIANTS)} variants in {cfg['cache']['dir']}")


if __name__ == "__main__":
    main()
