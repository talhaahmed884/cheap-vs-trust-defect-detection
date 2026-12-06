"""Picture what the SVM's hand-crafted features (HOG, LBP, HSV) look like for a
defective and a normal photo. Uses exactly the settings in ladder/features.py.

Usage: python scripts/show_features.py ["A_F (41)" "A_G (15)"] [--variant raw]
Output: results/figures/features_<ids>.png
"""

from __future__ import annotations

import argparse

import cv2
import matplotlib.pyplot as plt
import numpy as np
from skimage.feature import hog, local_binary_pattern

from ladder.config import load_config, repo_path
from ladder.data import load_cached
from ladder.features import (HOG_SIZE, HSV_BINS, LBP_SETTINGS, TEXTURE_SIZE, hog_features, hsv_features,
                             lbp_features)


def panels(fig, gs_row, image_id: str, variant: str, cfg: dict) -> None:
    rgb = load_cached(image_id, variant, cfg)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    kind = "Defective" if image_id.startswith("A_F") else "Normal"

    # HOG: same settings as features.py, plus skimage's picture of the cell histograms
    small = cv2.resize(gray, HOG_SIZE, interpolation=cv2.INTER_AREA)
    _, hog_img = hog(small, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2),
                     block_norm="L2-Hys", visualize=True)
    # LBP codes at the smaller radius
    tex = cv2.resize(gray, TEXTURE_SIZE, interpolation=cv2.INTER_AREA)
    p, r = LBP_SETTINGS[0]
    codes = local_binary_pattern(tex, p, r, method="uniform")
    # HSV channels
    hsv = cv2.cvtColor(cv2.resize(rgb, TEXTURE_SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2HSV)

    top = gs_row[0].subgridspec(1, 5)
    images = [
        (rgb, None, f"{image_id} ({kind}) — input, 3:2 crop"),
        (hog_img, "magma", f"HOG: edge directions\n{HOG_SIZE[0]}x{HOG_SIZE[1]} px, 16 px cells"),
        (codes, "tab10", f"LBP code per pixel (P={p}, R={r})\n{p + 2} texture patterns"),
        (hsv[..., 0], "hsv", "Hue (colour)"),
        (hsv[..., 1], "gray", "Saturation (colour strength)"),
    ]
    for j, (im, cmap, title) in enumerate(images):
        ax = fig.add_subplot(top[j])
        ax.imshow(im, cmap=cmap)
        ax.set_title(title, fontsize=9)
        ax.axis("off")

    # The numbers the SVM actually sees
    hog_vec, lbp_vec, hsv_vec = hog_features(gray), lbp_features(gray), hsv_features(rgb)
    bottom = gs_row[1].subgridspec(1, 3, width_ratios=[2, 1.2, 1.5])
    ax = fig.add_subplot(bottom[0])
    ax.plot(hog_vec, lw=0.4, color="tab:purple")
    ax.set_title(f"HOG vector: {len(hog_vec):,} numbers", fontsize=9)
    ax.set_xlim(0, len(hog_vec))

    ax = fig.add_subplot(bottom[1])
    n0 = p + 2
    ax.bar(np.arange(n0), lbp_vec[:n0], color="tab:blue")
    ax.set_title(f"LBP histogram, whole image (R={r})\n1 of 10 histograms, {len(lbp_vec)} numbers total",
                 fontsize=9)
    ax.set_xlabel("pattern (0 = bright spot, 1-7 = edges/corners, 8 = flat, 9 = irregular)", fontsize=8)

    ax = fig.add_subplot(bottom[2])
    ax.bar(np.arange(len(hsv_vec)), hsv_vec, color=plt.cm.hsv(np.repeat(np.linspace(0, 1, HSV_BINS[0],
                                                                                    endpoint=False),
                                                                        HSV_BINS[1] * HSV_BINS[2])))
    ax.set_title(f"HSV colour histogram: {len(hsv_vec)} numbers\n(8 hues x 4 saturations x 4 brightnesses)",
                 fontsize=9)
    ax.set_xlabel("bin (grouped by hue)", fontsize=8)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="*", default=["A_F (41)", "A_G (15)"])
    ap.add_argument("--variant", default="raw")
    args = ap.parse_args()
    cfg = load_config()

    fig = plt.figure(figsize=(18, 5.2 * len(args.ids)))
    outer = fig.add_gridspec(len(args.ids), 1, hspace=0.25)
    for i, image_id in enumerate(args.ids):
        panels(fig, outer[i].subgridspec(2, 1, height_ratios=[1.1, 1], hspace=0.45), image_id, args.variant, cfg)

    out = repo_path(cfg["results_dir"]) / "figures" / \
        f"features_{'_'.join(i.replace(' ', '').replace('(', '').replace(')', '') for i in args.ids)}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110, bbox_inches="tight")
    print(out)


if __name__ == "__main__":
    main()
