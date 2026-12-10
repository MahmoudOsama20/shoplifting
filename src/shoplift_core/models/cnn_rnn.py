"""CNN + RNN: a small 2D ResNet on every frame, a bidirectional GRU over time,
and attention pooling (the model learns which moments matter).

Long-term recurrent convolutional networks (Donahue et al., CVPR 2015) with the
LSTM swapped for a GRU and mean pooling for attention pooling, which suits
clips where the theft fills only a few frames. About 1.5 M parameters.
"""

from __future__ import annotations

import torch
from torch import nn


class BasicBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        nn.init.zeros_(self.bn2.weight)
        self.relu = nn.ReLU(inplace=True)
        self.short = None
        if stride != 1 or c_in != c_out:
            self.short = nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm2d(c_out))

    def forward(self, x):
        out = self.bn2(self.conv2(self.relu(self.bn1(self.conv1(x)))))
        return self.relu(out + (x if self.short is None else self.short(x)))


class FrameEncoder(nn.Module):
    """ResNet-10 lite: (N, 3, H, W) -> (N, widths[-1])."""

    def __init__(self, widths=(32, 64, 128, 256)):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, widths[0], 5, 2, 2, bias=False), nn.BatchNorm2d(widths[0]),
                                  nn.ReLU(inplace=True), nn.MaxPool2d(3, 2, 1))
        layers, c = [], widths[0]
        for i, w in enumerate(widths):
            layers.append(BasicBlock(c, w, 1 if i == 0 else 2))
            c = w
        self.layers = nn.Sequential(*layers)
        self.out_dim = c
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):
        return self.layers(self.stem(x)).mean(dim=(2, 3))


class CNNRNN(nn.Module):
    """Input (B, 3, T, H, W) -> one logit per clip (B,). `attention` holds the last weights (B, T)."""

    def __init__(self, widths=(32, 64, 128, 256), hidden: int = 128, dropout: float = 0.5):
        super().__init__()
        self.encoder = FrameEncoder(widths)
        self.drop = nn.Dropout(0.2)
        self.rnn = nn.GRU(self.encoder.out_dim, hidden, batch_first=True, bidirectional=True)
        self.score = nn.Sequential(nn.Linear(2 * hidden, 64), nn.Tanh(), nn.Linear(64, 1))
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, 1))
        self.attention = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, t, h, w = x.shape
        f = self.encoder(x.transpose(1, 2).reshape(b * t, c, h, w)).view(b, t, -1)
        seq, _ = self.rnn(self.drop(f))
        a = torch.softmax(self.score(seq).squeeze(-1).float(), dim=1)
        self.attention = a.detach()
        pooled = (a.unsqueeze(-1).to(seq.dtype) * seq).sum(dim=1)
        return self.head(pooled).squeeze(1)
