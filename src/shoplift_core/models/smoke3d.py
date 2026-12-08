"""A deliberately tiny 3D CNN, used only to prove that training runs (Phase 1)."""

from __future__ import annotations

import torch
from torch import nn


def _block(c_in: int, c_out: int, stride: tuple[int, int, int]) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv3d(c_in, c_out, kernel_size=3, stride=stride, padding=1, bias=False),
        nn.BatchNorm3d(c_out),
        nn.ReLU(inplace=True),
    )


class TinyC3D(nn.Module):
    """Input (B, 3, T, H, W) -> one logit per clip (B, 1)."""

    def __init__(self, in_channels: int = 3, width: int = 16, num_outputs: int = 1):
        super().__init__()
        self.features = nn.Sequential(
            _block(in_channels, width, (1, 2, 2)),
            _block(width, width * 2, (2, 2, 2)),
            _block(width * 2, width * 4, (2, 2, 2)),
            nn.AdaptiveAvgPool3d(1),
        )
        self.head = nn.Linear(width * 4, num_outputs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x).flatten(1))
