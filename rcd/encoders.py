"""Small CNN encoders split into explicit stages so other networks can wire into them.

Each stage is a linear op (conv or fully connected) that produces a pre-activation, followed
by a post op (nonlinearity, pooling). Cross connections add to a stage's pre-activation.
A connection unit is a channel for conv stages and a neuron for fully connected stages;
sources are global-average-pooled, so a conv channel acts as one unit.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class StagedCNN(nn.Module):
    def __init__(self, num_classes: int = 10, widths=(16, 32, 64, 128)):
        super().__init__()
        c1, c2, c3, fc = widths
        self.linears = nn.ModuleList([
            nn.Conv2d(1, c1, 3, padding=1),
            nn.Conv2d(c1, c2, 3, padding=1),
            nn.Conv2d(c2, c3, 3, padding=1),
            nn.Linear(c3 * 9, fc),
            nn.Linear(fc, num_classes),
        ])
        self.widths = [c1, c2, c3, fc, num_classes]
        self.is_conv = [True, True, True, False, False]

    @property
    def num_stages(self) -> int:
        return len(self.linears)

    def depth(self, stage: int) -> float:
        """Normalized depth of a stage, so networks of different lengths can be compared."""
        return (stage + 1) / self.num_stages

    def pre(self, stage: int, h: torch.Tensor) -> torch.Tensor:
        if stage == 3:
            h = h.flatten(1)
        return self.linears[stage](h)

    def post(self, stage: int, z: torch.Tensor) -> torch.Tensor:
        if stage in (0, 1):
            return F.max_pool2d(F.relu(z), 2)
        if stage == 2:
            return F.adaptive_avg_pool2d(F.relu(z), 3)
        if stage == 3:
            return F.relu(z)
        return z  # logits

    @staticmethod
    def pool(h: torch.Tensor) -> torch.Tensor:
        return h.mean(dim=(2, 3)) if h.dim() == 4 else h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for s in range(self.num_stages):
            h = self.post(s, self.pre(s, h))
        return h

    def features(self, x: torch.Tensor, stage: int = 3) -> torch.Tensor:
        h = x
        for s in range(stage + 1):
            h = self.post(s, self.pre(s, h))
        return self.pool(h)
