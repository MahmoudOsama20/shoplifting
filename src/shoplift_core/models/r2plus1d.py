"""R(2+1)D-10 lite: a 3D CNN with every 3x3x3 convolution split into space then time.

Tran et al., "A Closer Look at Spatiotemporal Convolutions for Action Recognition"
(CVPR 2018). Splitting doubles the non-linearities for the same parameters and is
easier to optimise from scratch than a full 3D kernel. One residual block per
stage (the "10" layout), channels 32-64-128-256: about 3.5 M parameters.
"""

from __future__ import annotations

import torch
from torch import nn


class Conv2Plus1D(nn.Sequential):
    """(1, k, k) spatial conv -> BN -> ReLU -> (k, 1, 1) temporal conv."""

    def __init__(self, c_in: int, c_out: int, stride=(1, 1, 1), k: int = 3):
        # middle width keeps the parameter count of a full k x k x k conv (paper, eq. 1)
        mid = max(c_out // 2, (k * k * k * c_in * c_out) // (k * k * c_in + k * c_out))
        super().__init__(
            nn.Conv3d(c_in, mid, (1, k, k), stride=(1, stride[1], stride[2]), padding=(0, k // 2, k // 2), bias=False),
            nn.BatchNorm3d(mid),
            nn.ReLU(inplace=True),
            nn.Conv3d(mid, c_out, (k, 1, 1), stride=(stride[0], 1, 1), padding=(k // 2, 0, 0), bias=False),
        )


class Block(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride=(1, 1, 1)):
        super().__init__()
        self.conv1 = Conv2Plus1D(c_in, c_out, stride)
        self.bn1 = nn.BatchNorm3d(c_out)
        self.conv2 = Conv2Plus1D(c_out, c_out)
        self.bn2 = nn.BatchNorm3d(c_out)
        self.relu = nn.ReLU(inplace=True)
        self.short = None
        if c_in != c_out or stride != (1, 1, 1):
            self.short = nn.Sequential(nn.Conv3d(c_in, c_out, 1, stride=stride, bias=False), nn.BatchNorm3d(c_out))

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + (x if self.short is None else self.short(x)))


class R2Plus1D(nn.Module):
    """Input (B, 3, T, H, W) -> one logit per clip (B,)."""

    def __init__(self, widths=(32, 64, 128, 256), dropout: float = 0.5):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv3d(3, 45, (1, 7, 7), stride=(1, 2, 2), padding=(0, 3, 3), bias=False),
            nn.BatchNorm3d(45), nn.ReLU(inplace=True),
            nn.Conv3d(45, widths[0], (3, 1, 1), padding=(1, 0, 0), bias=False),
            nn.BatchNorm3d(widths[0]), nn.ReLU(inplace=True),
        )
        stages, c = [], widths[0]
        for i, w in enumerate(widths):
            stages.append(Block(c, w, (1, 1, 1) if i == 0 else (2, 2, 2)))
            c = w
        self.stages = nn.Sequential(*stages)
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(c, 1))
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        for b in self.stages:                       # zero-init the last BN: each block starts as identity
            nn.init.zeros_(b.bn2.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.pool(self.stages(self.stem(x))).flatten(1)).squeeze(1)
