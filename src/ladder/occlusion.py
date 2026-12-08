"""Occlusion heatmaps (MP3), without torch, so joblib workers stay small.

Grey out one patch at a time and record how much the evidence for the true class
drops (+score for a Defective photo, -score for a Normal one). The patch grid is
defined in cells of the image, so the same patches are used at any resolution.
"""

from __future__ import annotations

import cv2
import numpy as np

from .features import extract
from .masking import FILL

HEAT_SIZE = (192, 128)       # (w, h) every heatmap is compared with the boxes at
OCC_GRID = (48, 32)          # occlusion grid in cells: 16 px on the 768 x 512 crop
OCC_PATCH, OCC_STRIDE = 6, 3  # patch of 6 x 6 cells (96 px), moved by 3 cells (48 px)


def evidence_sign(label: int) -> float:
    """Evidence for the true class: +score for Defective, -score for Normal."""
    return 1.0 if label == 1 else -1.0


def occlusion_rects(width: int, height: int) -> list[tuple[int, int, int, int]]:
    """Pixel rectangles (x0, y0, x1, y1) of the occlusion patches for an image of this size.
    Positions step by OCC_STRIDE cells; a last position flush with the edge is added if needed."""
    def starts(n):
        s = list(range(0, n - OCC_PATCH + 1, OCC_STRIDE))
        return s if s[-1] == n - OCC_PATCH else s + [n - OCC_PATCH]
    gx, gy = OCC_GRID
    sx, sy = width / gx, height / gy
    return [(round(cx * sx), round(cy * sy), round((cx + OCC_PATCH) * sx), round((cy + OCC_PATCH) * sy))
            for cy in starts(gy) for cx in starts(gx)]


def occlusion_heat(drops: np.ndarray, width: int, height: int) -> np.ndarray:
    """Average the per-patch drops in evidence onto the pixels each patch covered,
    keep the positive part, return at HEAT_SIZE."""
    total = np.zeros((height, width), np.float64)
    count = np.zeros((height, width), np.float64)
    for (x0, y0, x1, y1), d in zip(occlusion_rects(width, height), drops):
        total[y0:y1, x0:x1] += d
        count[y0:y1, x0:x1] += 1
    heat = np.maximum(total / np.maximum(count, 1), 0).astype(np.float32)
    return cv2.resize(heat, HEAT_SIZE, interpolation=cv2.INTER_AREA)


def svm_occlusion(model, rgb: np.ndarray, label: int) -> np.ndarray:
    """Occlusion heatmap of a fitted SVM pipeline on one 768 x 512 RGB crop."""
    h, w = rgb.shape[:2]
    feats = [extract(rgb)]
    for x0, y0, x1, y1 in occlusion_rects(w, h):
        occ = rgb.copy()
        occ[y0:y1, x0:x1] = FILL
        feats.append(extract(occ))
    s = model.decision_function(np.stack(feats))
    return occlusion_heat(evidence_sign(label) * (s[0] - s[1:]), w, h)
