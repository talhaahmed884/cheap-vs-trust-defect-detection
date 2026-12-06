"""Hand-crafted features for the classical model (rung 1, MP1).

HOG (shape) + LBP histograms (texture) + HSV colour histogram, concatenated.
Input: RGB uint8 image of any size (resized here, so the cost of resizing is part
of the measured inference time).
"""

from __future__ import annotations

import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern

HOG_SIZE = (192, 128)      # (w, h) for HOG: 12 x 8 cells of 16 px
TEXTURE_SIZE = (384, 256)  # (w, h) for LBP and colour
LBP_SETTINGS = ((8, 1), (16, 2))  # (points, radius), "uniform" patterns
HSV_BINS = (8, 4, 4)


def hog_features(gray: np.ndarray) -> np.ndarray:
    small = cv2.resize(gray, HOG_SIZE, interpolation=cv2.INTER_AREA)
    return hog(small, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2),
               block_norm="L2-Hys", feature_vector=True).astype(np.float32)


def lbp_features(gray: np.ndarray) -> np.ndarray:
    """Uniform-LBP histograms over the whole image and a 2x2 grid, at two radii."""
    small = cv2.resize(gray, TEXTURE_SIZE, interpolation=cv2.INTER_AREA)
    h, w = small.shape
    regions = [(slice(0, h), slice(0, w))] + [
        (slice(i * h // 2, (i + 1) * h // 2), slice(j * w // 2, (j + 1) * w // 2))
        for i in range(2) for j in range(2)]
    feats = []
    for p, r in LBP_SETTINGS:
        codes = local_binary_pattern(small, p, r, method="uniform")
        for ys, xs in regions:
            hist, _ = np.histogram(codes[ys, xs], bins=p + 2, range=(0, p + 2))
            feats.append(hist / max(hist.sum(), 1))
    return np.concatenate(feats).astype(np.float32)


def hsv_features(rgb: np.ndarray) -> np.ndarray:
    small = cv2.resize(rgb, TEXTURE_SIZE, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, list(HSV_BINS), [0, 180, 0, 256, 0, 256]).ravel()
    return (hist / max(hist.sum(), 1)).astype(np.float32)


def extract(rgb: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return np.concatenate([hog_features(gray), lbp_features(gray), hsv_features(rgb)])


def block_slices() -> dict[str, slice]:
    """Where each feature family sits in the vector returned by :func:`extract`."""
    dummy = np.zeros((TEXTURE_SIZE[1], TEXTURE_SIZE[0], 3), np.uint8)
    gray = dummy[..., 0]
    n_hog, n_lbp, n_hsv = len(hog_features(gray)), len(lbp_features(gray)), len(hsv_features(dummy))
    return {"hog": slice(0, n_hog),
            "lbp": slice(n_hog, n_hog + n_lbp),
            "hsv": slice(n_hog + n_lbp, n_hog + n_lbp + n_hsv)}
