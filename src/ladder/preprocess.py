"""Lighting normalisation applied before training (ladder rung 2).

All functions take and return RGB uint8 arrays (H, W, 3). Both methods only change
brightness/contrast (the luminance channel) and keep the original colour, so the
colour features of the SVM still see real colours.
"""

from __future__ import annotations

import cv2
import numpy as np


def clahe(rgb: np.ndarray, clip_limit: float = 2.0, tiles: int = 8) -> np.ndarray:
    """Contrast-Limited Adaptive Histogram Equalisation on the L channel of LAB."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    op = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tiles, tiles))
    lab[..., 0] = op.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def retinex(rgb: np.ndarray, sigmas: tuple[float, ...] = (15, 80, 250),
            low_pct: float = 1.0, high_pct: float = 99.0) -> np.ndarray:
    """Multi-scale Retinex on the luminance (Y of YCrCb).

    log(Y) - log(blur(Y)) removes slowly varying illumination; averaging over several
    blur sizes keeps both fine and coarse detail. The result is stretched back to
    0..255 between the given percentiles.
    """
    ycc = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    y = ycc[..., 0].astype(np.float32) + 1.0
    log_y = np.log(y)
    msr = np.mean([log_y - np.log(cv2.GaussianBlur(y, (0, 0), s)) for s in sigmas], axis=0)
    lo, hi = np.percentile(msr, [low_pct, high_pct])
    ycc[..., 0] = np.clip((msr - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)


VARIANTS = {
    "raw": lambda rgb: rgb,
    "clahe": clahe,
    "retinex": retinex,
}
