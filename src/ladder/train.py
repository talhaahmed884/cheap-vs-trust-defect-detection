"""Shared PyTorch training / evaluation for the deep classifiers (MP1) and their
Grad-CAM analysis (MP3).

Images are small (240 at 336x224), so a whole variant is preloaded into memory as a
uint8 tensor; augmentation runs per sample on the training device.
"""

from __future__ import annotations

import copy
import io
import random
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torchvision.transforms import v2

from .data import load_cached
from .metrics import timer

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


@dataclass
class TrainConfig:
    epochs: int = 30
    lr: float = 1e-3
    batch_size: int = 16
    weight_decay: float = 1e-4
    backbone_lr_factor: float = 0.1   # pretrained models only


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_images(image_ids: list[str], variant: str, size: tuple[int, int], cfg: dict) -> torch.Tensor:
    """uint8 tensor (N, 3, H, W) of cached images resized to ``size`` = (w, h)."""
    resize = v2.Resize((size[1], size[0]), antialias=True)
    return torch.stack([resize(torch.from_numpy(load_cached(i, variant, cfg).copy()).permute(2, 0, 1))
                        for i in image_ids])


def normalise(x_uint8: torch.Tensor) -> torch.Tensor:
    x = x_uint8.float() / 255.0
    return (x - IMAGENET_MEAN.to(x.device)) / IMAGENET_STD.to(x.device)


def make_augment(size: tuple[int, int]) -> v2.Compose:
    """Flip + mild random crop that keeps the 3:2 shape (no colour jitter: lighting
    is what rung 2 studies, so augmentation should not blur that comparison)."""
    return v2.Compose([
        v2.RandomHorizontalFlip(),
        v2.RandomResizedCrop((size[1], size[0]), scale=(0.7, 1.0), ratio=(1.4, 1.6), antialias=True),
    ])


@torch.no_grad()
def predict_logits(model: nn.Module, x_uint8: torch.Tensor, device: torch.device, batch: int = 32) -> np.ndarray:
    model.eval()
    out = [model(normalise(x_uint8[i:i + batch].to(device))).float().cpu() for i in range(0, len(x_uint8), batch)]
    return torch.cat(out).numpy()


def train_model(model: nn.Module, x_tr: torch.Tensor, y_tr: np.ndarray, x_va: torch.Tensor, y_va: np.ndarray,
                tc: TrainConfig, device: torch.device, seed: int,
                swap: tuple[torch.Tensor, torch.Tensor] | None = None,
                swap_prob: float = 1.0) -> tuple[nn.Module, dict]:
    """Train with AdamW + cosine schedule; return the weights of the epoch with the
    lowest validation loss, plus a history dict.

    ``swap`` = (backgrounds, inside), aligned with ``x_tr``: uint8 (N, 3, H, W) photos
    with their labelled components inpainted away, and bool (N, H, W) masks of the
    label boxes. Each training sample then keeps its own boxes and takes everything
    else from the background of a random other training photo, so the background
    says nothing about the label ("Mixed-Rand", Xiao et al. 2021; MP3's control).
    Photos without boxes (mask all True) are left as they are and never lend their
    background. ``swap_prob``: share of training samples that are swapped."""
    set_seed(seed)
    model = model.to(device)
    params = model.param_groups(tc.lr, tc.backbone_lr_factor) if hasattr(model, "param_groups") \
        else model.parameters()
    opt = torch.optim.AdamW(params, lr=tc.lr, weight_decay=tc.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tc.epochs)
    loss_fn = nn.BCEWithLogitsLoss()
    size = (x_tr.shape[3], x_tr.shape[2])
    augment = make_augment(size)  # runs on CPU: ~1 ms per image, not a bottleneck even on 4 cores
    y_tr_t = torch.tensor(y_tr, dtype=torch.float32)  # copies (pandas arrays can be read-only)
    y_va_t = torch.tensor(y_va, dtype=torch.float32)
    gen = torch.Generator().manual_seed(seed)
    if swap is not None:  # backgrounds come only from photos with boxes (the others are not inpainted)
        bg_pool = torch.nonzero(~swap[1].flatten(1).all(1)).squeeze(1)

    best = {"val_loss": float("inf"), "epoch": -1, "state": None}
    history = {"train_loss": [], "val_loss": [], "val_acc": []}
    with timer() as t:
        for epoch in range(tc.epochs):
            model.train()
            order = torch.randperm(len(x_tr), generator=gen)
            total = 0.0
            for i in range(0, len(order), tc.batch_size):
                idx = order[i:i + tc.batch_size]
                if len(idx) < 2:  # BatchNorm needs > 1 sample
                    continue
                if swap is None:
                    xb = torch.stack([augment(x_tr[j]) for j in idx]).to(device)
                else:
                    other = bg_pool[torch.randint(len(bg_pool), (len(idx),), generator=gen)]
                    use = torch.rand(len(idx), generator=gen) < swap_prob
                    xb = torch.stack([augment(torch.where(swap[1][j], x_tr[j], swap[0][b]) if u else x_tr[j])
                                      for j, b, u in zip(idx, other, use)]).to(device)
                yb = y_tr_t[idx].to(device)
                loss = loss_fn(model(normalise(xb)), yb)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                total += loss.item() * len(idx)
            sched.step()

            logits = torch.from_numpy(predict_logits(model, x_va, device))
            val_loss = loss_fn(logits, y_va_t).item()
            history["train_loss"].append(total / len(x_tr))
            history["val_loss"].append(val_loss)
            history["val_acc"].append(float(((logits > 0).float() == y_va_t).float().mean()))
            if val_loss < best["val_loss"]:
                best = {"val_loss": val_loss, "epoch": epoch, "state": copy.deepcopy(model.state_dict())}
        train_time = t()

    model.load_state_dict(best["state"])
    history.update(best_epoch=best["epoch"], best_val_loss=best["val_loss"], train_time_s=train_time)
    return model, history


@torch.no_grad()
def latency_ms(model: nn.Module, x_uint8: torch.Tensor, device: torch.device, n: int = 20,
               threads: int | None = 1) -> float:
    """Median time to classify one image (batch of 1). On CPU uses ``threads``
    threads (1 by default, the same budget as the SVM's feature extraction)."""
    model.eval().to(device)
    old = torch.get_num_threads()
    if device.type == "cpu" and threads:
        torch.set_num_threads(threads)
    try:
        sample = x_uint8[:1].to(device)
        for _ in range(3):  # warm-up
            model(normalise(sample))
        times = []
        for i in range(min(n, len(x_uint8))):
            xb = x_uint8[i:i + 1].to(device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            with timer() as t:
                model(normalise(xb))
                if device.type == "cuda":
                    torch.cuda.synchronize()
            times.append(t() * 1000)
    finally:
        torch.set_num_threads(old)
    return float(np.median(times))


def param_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def size_bytes(model: nn.Module) -> int:
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getbuffer().nbytes
