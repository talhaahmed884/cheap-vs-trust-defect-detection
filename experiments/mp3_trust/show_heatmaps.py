"""Figure: heatmaps of several rungs on a few test photos, with the label boxes.
Each panel's title gives the model's prediction and its score against the threshold;
a wrong prediction is in red.

Each photo is explained by the seed-0 model of the fold that tests it, so no model
has seen the photo in training.

Usage:
  python experiments/mp3_trust/show_heatmaps.py --images "A_F (27)" "A_G (49)" "A_G (2)"
  python experiments/mp3_trust/show_heatmaps.py --runs resnet18_raw yolo11n_raw --methods gradcam eigencam
Output: results/mp3[_<split>]/figures/heatmaps.png (or --out)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ladder.config import load_config  # noqa: E402
from ladder.data import crop_boxes, load_cached, load_index  # noqa: E402
from ladder.explain import HEAT_SIZE  # noqa: E402
from ladder.splits import SCHEMES, load_folds, results_root  # noqa: E402
from ladder.train import pick_device  # noqa: E402
from ladder.trust import YoloRung  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from run_trust import Rungs, discover, predict, rung_methods  # noqa: E402

# Photos all four default rungs get right (seed 0), plus A_F (1), where ResNet-18 is right
# but looks at the background, and YOLO's false alarm A_G (49) (burst group 59).
DEFAULT_IMAGES = ["A_F (8)", "A_F (40)", "A_F (1)", "A_G (116)", "A_G (60)", "A_G (49)"]
DEFAULT_RUNS = ["svm_raw", "mobilenet_v3_small_raw", "resnet18_raw", "yolo11n_raw"]


def verdict(rung, score: float, pred: int) -> str:
    """'Defective: 7.53 > 0' / 'Normal: 0.00 < 0.77': the prediction and the score against
    the rung's threshold (SVM decision value or CNN logit vs 0; YOLO's best defective
    confidence vs its fold's validation threshold)."""
    if isinstance(rung, YoloRung):
        return f"Defective: {score:.2f} ≥ {rung.threshold:.2f}" if pred else \
            f"Normal: {score:.2f} < {rung.threshold:.2f}"
    return f"Defective: {score:.2f} > 0" if pred else f"Normal: {score:.2f} ≤ 0"


def main() -> None:
    cfg = load_config()
    p = argparse.ArgumentParser()
    p.add_argument("--images", nargs="+", default=DEFAULT_IMAGES)
    p.add_argument("--runs", nargs="+", default=DEFAULT_RUNS, help="<model>_<variant> folders of MP1 / MP2")
    p.add_argument("--methods", nargs="+", default=["gradcam", "eigencam", "occlusion"])
    p.add_argument("--split", choices=SCHEMES, default="grouped")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    p.add_argument("--results-dir", default=None)
    args = p.parse_args()
    if args.results_dir:
        cfg["results_dir"] = args.results_dir

    from ladder.models.yolo import quiet_ultralytics
    quiet_ultralytics()
    device = pick_device()
    folds = load_folds(cfg, args.split).set_index("image_id", drop=False)
    index = load_index(cfg).set_index("image_id", drop=False)
    runs = {f"{info['model']}_{info['variant']}": (proj, d, info)
            for proj, d, info in discover(cfg, args.split, None, None)}
    cols = [(r, m) for r in args.runs if r in runs
            for m in args.methods if m in rung_methods(runs[r][2], runs[r][0])]
    if not cols:
        raise SystemExit("none of --runs / --methods found")

    fig, axes = plt.subplots(len(args.images), len(cols) + 1, figsize=(2.6 * (len(cols) + 1), 1.9 * len(args.images)),
                             squeeze=False)
    for row, image_id in enumerate(args.images):
        f = folds.loc[image_id]
        rgb = load_cached(image_id, runs[cols[0][0]][2]["variant"], cfg)
        boxes = [b for c, b in crop_boxes(index.loc[image_id], cfg) if c == (0 if f.label == 1 else 1)]
        axes[row, 0].imshow(rgb)
        axes[row, 0].set_ylabel(f"{image_id}\n{'Defective' if f.label == 1 else 'Normal'}", fontsize=8)
        built = {}
        for col, (run, method) in enumerate(cols, start=1):
            proj, d, info = runs[run]
            if run not in built:
                built[run] = Rungs(proj, d, info, folds.reset_index(drop=True), cfg, device).build(int(f.fold), args.seed)
            rung = built[run]
            img = load_cached(image_id, info["variant"], cfg)
            heat = rung.heatmaps(method, [img], np.array([f.label]))[0]
            score = rung.scores([img])[0]
            ax = axes[row, col]
            ax.imshow(cv2.resize(img, HEAT_SIZE))
            ax.imshow(heat / heat.max() if heat.max() > 0 else heat, cmap="jet", alpha=0.45, vmin=0, vmax=1)
            pred = int(predict(rung, np.array([score]))[0])
            wrong = pred != int(f.label)
            text = verdict(rung, score, pred) + (" (wrong)" if wrong else "")
            ax.set_title(f"{run}\n{method}, {text}" if row == 0 else text, fontsize=7,
                         color="red" if wrong else "black")
        for ax in axes[row]:
            for x1, y1, x2, y2 in boxes:
                w, h = ax.get_images()[0].get_array().shape[1::-1]
                ax.add_patch(plt.Rectangle((x1 * w, y1 * h), (x2 - x1) * w, (y2 - y1) * h,
                                           fill=False, edgecolor="white", linewidth=1))
            ax.set_xticks([]), ax.set_yticks([])
    fig.tight_layout()
    out = Path(args.out) if args.out else results_root(cfg, "mp3", args.split) / "figures" / "heatmaps.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
