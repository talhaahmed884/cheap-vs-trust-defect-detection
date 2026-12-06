"""Rung 4: small CNN trained from scratch (PyTorch).

Four conv blocks (conv-BN-ReLU x2, max-pool), global average pooling, dropout,
one logit. About 1.2 M parameters; no pretraining.
"""

from __future__ import annotations

import torch
from torch import nn


def _block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SmallCNN(nn.Module):
    def __init__(self, widths: tuple[int, ...] = (32, 64, 128, 192), dropout: float = 0.3):
        super().__init__()
        layers, c = [], 3
        for w in widths:
            layers.append(_block(c, w))
            c = w
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(c, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x)).squeeze(1)

    @property
    def target_layer(self) -> nn.Module:
        """Last conv block, for Grad-CAM (MP3)."""
        return self.features[-1]
