"""Heatmaps and the heatmap-in-box measurements (MP3).

Three ways to ask a model "where did you look?":

* Grad-CAM (CNN classifiers): last conv stage, gradients of the evidence for the
  true class (+logit for a Defective photo, -logit for a Normal one).
* EigenCAM (CNN classifiers and YOLO): first principal component of a layer's
  activations. It needs no gradients or class, which is why the Stefenon paper used
  it on YOLO; running it on the classifiers too gives a like-for-like comparison.
* Occlusion (every rung, including the SVM): grey out one patch at a time and
  record how much the evidence for the true class drops. Works on any model that
  outputs a score, so it is the one heatmap the whole ladder shares (ladder/occlusion.py,
  torch-free so the SVM's worker processes stay small).

All heatmaps are returned at ``HEAT_SIZE`` (192 x 128, a quarter of the 768 x 512
crop) and compared with the label boxes there:

* energy: share of the heatmap's total mass inside the boxes. A heatmap spread
  evenly over the image scores the boxes' area share, so compare with ``area``.
* hit (pointing game): is the heatmap's peak inside a box?
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .occlusion import HEAT_SIZE


def _to_heat(cam: torch.Tensor) -> np.ndarray:
    """(N, h, w) -> (N, H, W) at HEAT_SIZE, bilinear."""
    cam = F.interpolate(cam[:, None].float(), size=(HEAT_SIZE[1], HEAT_SIZE[0]), mode="bilinear",
                        align_corners=False)[:, 0]
    return cam.clamp_min(0).cpu().numpy()


class _Capture:
    """Keep a module's forward output while in a ``with`` block."""

    def __init__(self, module: torch.nn.Module):
        self.module, self.out = module, None

    def __enter__(self):
        self._h = self.module.register_forward_hook(lambda m, i, o: setattr(self, "out", o))
        return self

    def __exit__(self, *exc):
        self._h.remove()


def grad_cam(model: torch.nn.Module, layer: torch.nn.Module, x: torch.Tensor, labels: np.ndarray) -> np.ndarray:
    """Grad-CAM for a one-logit classifier. ``x`` is the normalised batch, ``labels``
    the true image labels (1 Defective, 0 Normal): the target is the evidence for
    the true class, so a Normal photo shows what made the model say Normal."""
    model.eval()
    sign = torch.as_tensor(np.where(np.asarray(labels) == 1, 1.0, -1.0), dtype=torch.float32, device=x.device)
    with torch.enable_grad(), _Capture(layer) as cap:
        logits = model(x)
        acts = cap.out
        grads, = torch.autograd.grad((logits * sign).sum(), acts)
    weights = grads.mean(dim=(2, 3), keepdim=True)
    return _to_heat(torch.relu((weights * acts).sum(1)).detach())


def eigen_cam(acts: torch.Tensor) -> np.ndarray:
    """EigenCAM heatmaps (N, H, W) at HEAT_SIZE from activations (N, C, h, w)."""
    return _to_heat(eigen_projection(acts))


def eigen_projection(acts: torch.Tensor) -> torch.Tensor:
    """EigenCAM at the layer's own resolution (N, h, w): projection of each pixel's
    (channel-centred) activation vector on the first principal component. The sign
    of a principal component is arbitrary; it is chosen so the map correlates
    positively with the total activation (the library version leaves it to chance)."""
    n, c, h, w = acts.shape
    a = acts.detach().float().reshape(n, c, h * w).transpose(1, 2)        # (N, hw, C)
    centred = a - a.mean(dim=1, keepdim=True)
    _, _, vt = torch.linalg.svd(centred, full_matrices=False)
    proj = (centred @ vt[:, 0, :, None])[..., 0]                         # (N, hw)
    total = a.sum(-1)
    corr = ((proj - proj.mean(1, keepdim=True)) * (total - total.mean(1, keepdim=True))).sum(1)
    proj = proj * torch.where(corr < 0, -1.0, 1.0)[:, None]
    return proj.reshape(n, h, w)


def box_scores(heat: np.ndarray, mask: np.ndarray) -> dict:
    """energy in the boxes, the boxes' area share, and the pointing-game hit.
    ``mask`` is a boolean (H, W) at HEAT_SIZE. NaN if the heatmap is all zero."""
    total = float(heat.sum())
    area = float(mask.mean())
    if total <= 0 or not mask.any():
        return {"energy": np.nan, "area": area, "hit": np.nan}
    return {"energy": float(heat[mask].sum() / total), "area": area,
            "hit": float(mask.flat[int(heat.argmax())])}
