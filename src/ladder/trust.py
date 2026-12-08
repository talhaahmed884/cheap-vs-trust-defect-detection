"""One interface over every rung of the ladder for MP3: score images, make heatmaps.

Each rung takes the 768 x 512 RGB crops from data/cache (any variant) and does its
own resizing, exactly as in MP1 / MP2:

* ``TorchRung``  small CNN, MobileNetV3-Small, ResNet-18 (Grad-CAM, EigenCAM, occlusion)
* ``SvmRung``    HOG + LBP + HSV SVM (occlusion only: no gradients, no layers)
* ``YoloRung``   YOLO11n (EigenCAM, occlusion); image score = best class-0 box

``scores`` gives the same image-level score as the training scripts (logit,
SVM decision value, YOLO best defective confidence); ``pred = score >= threshold``.
"""

from __future__ import annotations

import os

import cv2
import numpy as np
import torch
from joblib import Parallel, delayed
from torchvision.transforms import v2

from .explain import _Capture, eigen_cam, grad_cam
from .features import extract
from .masking import FILL
from .occlusion import evidence_sign, occlusion_heat, occlusion_rects, svm_occlusion
from .train import normalise


def n_cpus() -> int:
    """CPUs this process may use (a Slurm job's cores, not the node's), capped by
    LOKY_MAX_CPU_COUNT if set, the same cap joblib applies to n_jobs=-1."""
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    cap = os.environ.get("LOKY_MAX_CPU_COUNT")
    return max(1, min(n, int(cap))) if cap else n


class TorchRung:
    methods = ("gradcam", "eigencam", "occlusion")
    threshold = 0.0  # logit > 0, as in MP1

    def __init__(self, model: torch.nn.Module, size: tuple[int, int], device: torch.device, batch: int = 32):
        self.model = model.to(device).eval()
        self.size, self.device, self.batch = size, device, batch
        self._resize = v2.Resize((size[1], size[0]), antialias=True)

    def _x(self, arrays: list[np.ndarray]) -> torch.Tensor:
        """uint8 (N, 3, h, w) at the classifier's input size, resized like ladder.train.load_images."""
        return torch.stack([self._resize(torch.from_numpy(np.array(a)).permute(2, 0, 1))
                            for a in arrays]).to(self.device)

    @torch.no_grad()
    def _logits(self, x_uint8: torch.Tensor) -> np.ndarray:
        return torch.cat([self.model(normalise(x_uint8[i:i + self.batch])).float()
                          for i in range(0, len(x_uint8), self.batch)]).cpu().numpy()

    def scores(self, arrays: list[np.ndarray]) -> np.ndarray:
        return np.concatenate([self._logits(self._x(arrays[i:i + self.batch]))
                               for i in range(0, len(arrays), self.batch)])

    def heatmaps(self, method: str, arrays: list[np.ndarray], labels: np.ndarray) -> np.ndarray:
        out = []
        for i in range(0, len(arrays), self.batch):
            x = self._x(arrays[i:i + self.batch])
            lab = labels[i:i + self.batch]
            if method == "gradcam":
                out.append(grad_cam(self.model, self.model.target_layer, normalise(x), lab))
            elif method == "eigencam":
                with torch.no_grad(), _Capture(self.model.target_layer) as cap:
                    self.model(normalise(x))
                out.append(eigen_cam(cap.out))
            elif method == "occlusion":
                out.append(np.stack([self._occlusion(xi, li) for xi, li in zip(x, lab)]))
            else:
                raise ValueError(method)
        return np.concatenate(out)

    def _occlusion(self, x: torch.Tensor, label: int) -> np.ndarray:
        h, w = x.shape[1:]
        rects = occlusion_rects(w, h)
        fill = torch.tensor(FILL, dtype=torch.uint8, device=x.device)[:, None, None]
        base = self._logits(x[None])[0]
        drops = []
        for i in range(0, len(rects), self.batch):
            chunk = rects[i:i + self.batch]
            xb = x[None].repeat(len(chunk), 1, 1, 1)
            for j, (x0, y0, x1, y1) in enumerate(chunk):
                xb[j, :, y0:y1, x0:x1] = fill
            drops.append(evidence_sign(label) * (base - self._logits(xb)))
        return occlusion_heat(np.concatenate(drops), w, h)


class SvmRung:
    methods = ("occlusion",)
    threshold = 0.0  # decision value > 0 (SVC.predict)

    def __init__(self, model, n_jobs: int | None = None):
        self.model, self.n_jobs = model, n_jobs or n_cpus()

    def scores(self, arrays: list[np.ndarray]) -> np.ndarray:
        feats = Parallel(n_jobs=self.n_jobs)(delayed(extract)(a) for a in arrays)
        return self.model.decision_function(np.stack(feats))

    def heatmaps(self, method: str, arrays: list[np.ndarray], labels: np.ndarray) -> np.ndarray:
        if method != "occlusion":
            raise ValueError(method)
        return np.stack(Parallel(n_jobs=self.n_jobs)(
            delayed(svm_occlusion)(self.model, a, int(lab)) for a, lab in zip(arrays, labels)))


def letterbox(rgb: np.ndarray, imgsz: int = 640, stride: int = 32) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Ultralytics' predict-time letterbox (auto padding to a stride multiple, grey 114).
    Returns the padded image and the (top, bottom, left, right) padding."""
    h, w = rgb.shape[:2]
    r = min(imgsz / h, imgsz / w)
    nw, nh = round(w * r), round(h * r)
    dw, dh = (imgsz - nw) % stride / 2, (imgsz - nh) % stride / 2
    top, bottom = round(dh - 0.1), round(dh + 0.1)
    left, right = round(dw - 0.1), round(dw + 0.1)
    im = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (w, h) else rgb
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return im, (top, bottom, left, right)


class YoloRung:
    methods = ("eigencam", "occlusion")
    EIGEN_LAYER = 22  # last C3k2 of the neck: the P5 (stride 32) input of the Detect head

    def __init__(self, weights, threshold: float, device: torch.device, imgsz: int = 640, batch: int = 16,
                 layer: int = EIGEN_LAYER):
        from ultralytics import YOLO
        self.net = YOLO(str(weights)).model.to(device).float().eval()
        self.threshold, self.device, self.imgsz, self.batch = threshold, device, imgsz, batch
        self.layer = self.net.model[layer]

    def _x(self, arrays: list[np.ndarray]) -> tuple[torch.Tensor, tuple[int, int, int, int]]:
        boxed = [letterbox(a, self.imgsz) for a in arrays]
        x = torch.from_numpy(np.stack([b[0] for b in boxed])).permute(0, 3, 1, 2).to(self.device).float() / 255
        return x, boxed[0][1]

    @torch.no_grad()
    def _scores(self, x: torch.Tensor) -> np.ndarray:
        """Best class-0 confidence over the boxes NMS would label class 0 (conf >= 0.001):
        the same number as ladder.models.yolo.image_scores, without NMS."""
        y = self.net(x)
        y = y[0] if isinstance(y, (tuple, list)) else y          # (N, 4 + nc, anchors)
        s0, s1 = y[:, 4], y[:, 5]
        best = torch.where(s0 >= s1, s0, torch.zeros_like(s0)).amax(1)
        return torch.where(best >= 0.001, best, torch.zeros_like(best)).float().cpu().numpy()

    def scores(self, arrays: list[np.ndarray]) -> np.ndarray:
        return np.concatenate([self._scores(self._x(arrays[i:i + self.batch])[0])
                               for i in range(0, len(arrays), self.batch)])

    def heatmaps(self, method: str, arrays: list[np.ndarray], labels: np.ndarray) -> np.ndarray:
        if method == "eigencam":
            # Plain resize to a stride multiple close to 3:2 (768x512 -> 640x416), no letterbox
            # padding: EigenCAM is only a picture, it does not need predict's exact input.
            h, w = arrays[0].shape[:2]
            size = (self.imgsz, round(self.imgsz * h / w / 32) * 32)
            out = []
            for i in range(0, len(arrays), self.batch):
                x = torch.from_numpy(np.stack([cv2.resize(a, size, interpolation=cv2.INTER_LINEAR)
                                               for a in arrays[i:i + self.batch]]))
                x = x.permute(0, 3, 1, 2).to(self.device).float() / 255
                with torch.no_grad(), _Capture(self.layer) as cap:
                    self.net(x)
                out.append(eigen_cam(cap.out))
            return np.concatenate(out)
        if method == "occlusion":
            return np.stack([self._occlusion(a, int(lab)) for a, lab in zip(arrays, labels)])
        raise ValueError(method)

    def _occlusion(self, rgb: np.ndarray, label: int) -> np.ndarray:
        h, w = rgb.shape[:2]
        rects = occlusion_rects(w, h)
        base = self.scores([rgb])[0]
        drops = []
        for i in range(0, len(rects), self.batch):
            occ = []
            for x0, y0, x1, y1 in rects[i:i + self.batch]:
                o = rgb.copy()
                o[y0:y1, x0:x1] = FILL
                occ.append(o)
            drops.append(evidence_sign(label) * (base - self.scores(occ)))
        return occlusion_heat(np.concatenate(drops), w, h)
