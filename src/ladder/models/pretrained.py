"""Rung 5: ImageNet-pretrained MobileNetV3-Small / ResNet-18, fully fine-tuned (torchvision).

The classifier head is replaced by a single logit. The first time a model is built,
torchvision downloads its ImageNet weights from download.pytorch.org into the
torch cache (~10 MB MobileNetV3-Small, ~45 MB ResNet-18).
"""

from __future__ import annotations

import torch
from torch import nn
from torchvision import models


class PretrainedClassifier(nn.Module):
    def __init__(self, arch: str = "mobilenet_v3_small", pretrained: bool = True):
        super().__init__()
        self.arch = arch
        if arch == "mobilenet_v3_small":
            net = models.mobilenet_v3_small(weights="DEFAULT" if pretrained else None)
            net.classifier[-1] = nn.Linear(net.classifier[-1].in_features, 1)
            self._target = net.features[-1]
            self._head_params = list(net.classifier.parameters())
        elif arch == "resnet18":
            net = models.resnet18(weights="DEFAULT" if pretrained else None)
            net.fc = nn.Linear(net.fc.in_features, 1)
            self._target = net.layer4
            self._head_params = list(net.fc.parameters())
        else:
            raise ValueError(f"unknown arch {arch}")
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)

    @property
    def target_layer(self) -> nn.Module:
        """Last conv stage, for Grad-CAM (MP3)."""
        return self._target

    def param_groups(self, lr: float, backbone_lr_factor: float = 0.1) -> list[dict]:
        """Head trains at ``lr``, the pretrained backbone at ``lr * backbone_lr_factor``."""
        head_ids = {id(p) for p in self._head_params}
        backbone = [p for p in self.parameters() if id(p) not in head_ids]
        return [{"params": backbone, "lr": lr * backbone_lr_factor},
                {"params": self._head_params, "lr": lr}]
