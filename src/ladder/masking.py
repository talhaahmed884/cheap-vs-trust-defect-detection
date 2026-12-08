"""Background masking (rung 3, MP3): remove sky with HSV thresholds + morphology.

Used as a test, not for training: each trained model is re-scored on masked test
images and we report how much its accuracy changes. Removed sky / background is
filled with one neutral grey (``FILL``, the ImageNet mean colour), the same fill the
occlusion heatmaps use; removed components are inpainted (see below).

HSV alone cannot tell white / light-grey porcelain and polymer insulators from a
bright sky: on the raw mask a median 38% of the pixels inside the Canon normals'
component boxes are "sky", and some insulators vanish completely (A_G (1), (35),
(70), (106)). So ``sky_masked`` removes HSV sky only outside the labelled boxes:
it tests "does the model need the sky?" without erasing the components.

Two more label-based controls (they use the ground-truth boxes, so they are
diagnostics, not something a deployed system could do):

* ``components_removed``: every labelled box inpainted from its surroundings. A
  model that still calls a Defective photo defective is using something other than
  the labelled components (background, camera, an unlabelled part). A flat grey box
  does not work here: YOLO detects the grey rectangle itself as a "defective
  component" (A_F (1), (11), (111): 0.86-0.91), so it would measure the patch's
  shape, not the background. Not every component in a photo is labelled (e.g. the
  lower insulators of A_G (44)); those stay.
* ``components_only``: everything outside the boxes greyed out.

All functions take RGB uint8 arrays (H, W, 3) and boolean masks (H, W), True = remove.
"""

from __future__ import annotations

import cv2
import numpy as np

FILL = (124, 116, 104)  # ImageNet mean colour, RGB

# OpenCV HSV ranges: H 0..180, S and V 0..255.
BLUE_SKY = dict(h=(90, 135), s_min=35, v_min=90)   # clear blue sky
GREY_SKY = dict(s_max=30, v_min=185)              # overcast / hazy, bright and colourless
MIN_REGION = 0.01                                 # drop sky blobs smaller than 1% of the image


def sky_mask(rgb: np.ndarray, min_region: float = MIN_REGION) -> np.ndarray:
    """True where the pixel is sky.

    Blue sky (hue in BLUE_SKY, saturated enough, not dark) or bright colourless sky.
    Opening removes speckle, a small closing joins the pieces either side of
    wires, then only connected regions of at least ``min_region`` of the image are
    kept. Holes are not filled: an insulator against the sky stays visible.
    """
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    blue = (h >= BLUE_SKY["h"][0]) & (h <= BLUE_SKY["h"][1]) & (s >= BLUE_SKY["s_min"]) & (v >= BLUE_SKY["v_min"])
    grey = (s <= GREY_SKY["s_max"]) & (v >= GREY_SKY["v_min"])
    m = (blue | grey).astype(np.uint8)
    k = max(3, round(min(rgb.shape[:2]) / 100)) | 1  # ~5 px on a 768x512 crop
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_region * m.size
    return keep[lab]


def box_mask(boxes: list[tuple[float, float, float, float]], shape: tuple[int, int]) -> np.ndarray:
    """True inside any of the normalised (x1, y1, x2, y2) boxes, for an (H, W) image."""
    h, w = shape
    m = np.zeros((h, w), bool)
    for x1, y1, x2, y2 in boxes:
        m[int(np.floor(y1 * h)):int(np.ceil(y2 * h)), int(np.floor(x1 * w)):int(np.ceil(x2 * w))] = True
    return m


def apply_mask(rgb: np.ndarray, mask: np.ndarray, fill: tuple[int, int, int] = FILL) -> np.ndarray:
    out = rgb.copy()
    out[mask] = fill
    return out


def inpaint(rgb: np.ndarray, mask: np.ndarray, scale: int = 4) -> np.ndarray:
    """Fill ``mask`` from the surrounding pixels (Telea), at 1/``scale`` resolution and
    blurred, so no object-shaped edge is left (~10 ms on a 768x512 crop)."""
    h, w = mask.shape
    small = cv2.resize(rgb, (w // scale, h // scale), interpolation=cv2.INTER_AREA)
    m = cv2.resize(mask.astype(np.uint8), (w // scale, h // scale), interpolation=cv2.INTER_NEAREST)
    m = cv2.dilate(m, np.ones((3, 3), np.uint8))
    fill = cv2.inpaint(small, m, 3, cv2.INPAINT_TELEA)
    fill = cv2.GaussianBlur(cv2.resize(fill, (w, h), interpolation=cv2.INTER_LINEAR), (0, 0), 3)
    out = rgb.copy()
    out[mask] = fill[mask]
    return out


CONDITIONS = ("original", "sky_masked", "components_removed", "components_only")


def masked_versions(rgb_variant: np.ndarray, rgb_raw: np.ndarray,
                    boxes: list[tuple[float, float, float, float]]) -> dict[str, np.ndarray]:
    """The test image under every condition. The sky mask is computed on the raw
    image, so CLAHE / Retinex variants lose exactly the same pixels. Sky inside a
    labelled box is kept. The two box-based conditions are left out for an image
    without labels (A_F (80))."""
    sky = sky_mask(rgb_raw)
    if not boxes:
        return {"original": rgb_variant, "sky_masked": apply_mask(rgb_variant, sky)}
    comp = box_mask(boxes, rgb_raw.shape[:2])
    return {"original": rgb_variant,
            "sky_masked": apply_mask(rgb_variant, sky & ~comp),
            "components_removed": inpaint(rgb_variant, comp),
            "components_only": apply_mask(rgb_variant, ~comp)}
