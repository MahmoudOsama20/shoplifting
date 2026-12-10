"""A compact video transformer for small data, trained from scratch.

* Convolutional tokenizer (Hassani et al., "Escaping the Big Data Paradigm with
  Compact Transformers", 2021): a few conv layers instead of a linear patch
  embedding give the inductive bias a transformer lacks on ~400 training clips.
* Tubelets of 2 frames (ViViT, Arnab et al., ICCV 2021): 16 frames -> 8 steps.
* Divided space-time attention (TimeSformer, Bertasius et al., ICML 2021): in
  every block each token attends over time at its own position, then over space
  within its own frame. 8 x 7 x 7 = 392 tokens of 192 dims, 6 blocks, ~3 M params.
* Stochastic depth and mean pooling over tokens (no class token).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class Tokenizer(nn.Module):
    """(B, 3, T, H, W) -> (B, T/2, H/16 * W/16, dim)."""

    def __init__(self, dim: int = 192):
        super().__init__()

        def conv(c_in, c_out, k, s):
            return nn.Sequential(nn.Conv3d(c_in, c_out, k, s, tuple(x // 2 for x in k), bias=False),
                                 nn.BatchNorm3d(c_out), nn.GELU())

        self.net = nn.Sequential(
            conv(3, 32, (1, 3, 3), (1, 2, 2)),
            conv(32, 64, (3, 3, 3), (2, 2, 2)),         # tubelets of two frames
            conv(64, 128, (1, 3, 3), (1, 2, 2)),
            nn.Conv3d(128, dim, (1, 3, 3), (1, 2, 2), (0, 1, 1)),
        )

    def forward(self, x):
        x = self.net(x)                                  # (B, dim, T', h, w)
        b, d, t, h, w = x.shape
        return x.permute(0, 2, 3, 4, 1).reshape(b, t, h * w, d), (t, h, w)


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int, drop: float = 0.0):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.drop = drop

    def forward(self, x):                                # (N, L, dim)
        n, l, d = x.shape
        q, k, v = self.qkv(x).view(n, l, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=self.drop if self.training else 0.0)
        return self.proj(out.transpose(1, 2).reshape(n, l, d))


class DropPath(nn.Module):
    def __init__(self, p: float):
        super().__init__()
        self.p = p

    def forward(self, x):
        if not self.training or self.p == 0:
            return x
        keep = torch.rand(x.shape[0], *([1] * (x.dim() - 1)), device=x.device) >= self.p
        return x * keep / (1 - self.p)


class DividedBlock(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float, drop_path: float, attn_drop: float):
        super().__init__()
        self.norm_t, self.attn_t = nn.LayerNorm(dim), Attention(dim, heads, attn_drop)
        self.norm_s, self.attn_s = nn.LayerNorm(dim), Attention(dim, heads, attn_drop)
        self.norm_m = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(), nn.Linear(int(dim * mlp_ratio), dim))
        self.drop_path = DropPath(drop_path)

    def forward(self, x):                                # (B, T, S, dim)
        b, t, s, d = x.shape
        xt = x.transpose(1, 2).reshape(b * s, t, d)      # time attention at each position
        xt = xt + self.drop_path(self.attn_t(self.norm_t(xt)))
        x = xt.view(b, s, t, d).transpose(1, 2)
        xs = x.reshape(b * t, s, d)                      # space attention within each frame
        xs = xs + self.drop_path(self.attn_s(self.norm_s(xs)))
        xs = xs + self.drop_path(self.mlp(self.norm_m(xs)))
        return xs.view(b, t, s, d)


class VideoTransformer(nn.Module):
    """Input (B, 3, 16, 112, 112) or (B, 3, 16, 112, 136) -> one logit per clip (B,)."""

    def __init__(self, dim: int = 192, depth: int = 6, heads: int = 4, mlp_ratio: float = 2.0,
                 drop_path: float = 0.1, attn_drop: float = 0.0, dropout: float = 0.3,
                 max_t: int = 16, max_hw: tuple[int, int] = (7, 7)):
        super().__init__()
        self.tokenizer = Tokenizer(dim)
        self.pos_t = nn.Parameter(torch.zeros(1, max_t, 1, dim))
        self.pos_s = nn.Parameter(torch.zeros(1, 1, max_hw[0] * max_hw[1], dim))
        self.max_hw = max_hw
        self.blocks = nn.ModuleList(DividedBlock(dim, heads, mlp_ratio, drop_path * i / max(depth - 1, 1), attn_drop)
                                    for i in range(depth))
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, 1))
        nn.init.trunc_normal_(self.pos_t, std=0.02)
        nn.init.trunc_normal_(self.pos_s, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _spatial_pos(self, h: int, w: int) -> torch.Tensor:
        H, W = self.max_hw
        grid = self.pos_s.view(1, H, W, -1)
        if (h, w) != (H, W):
            grid = F.interpolate(grid.permute(0, 3, 1, 2), size=(h, w), mode="bilinear",
                                 align_corners=False).permute(0, 2, 3, 1)
        return grid.reshape(1, 1, h * w, -1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, (t, h, w) = self.tokenizer(x)
        x = x + self.pos_t[:, :t] + self._spatial_pos(h, w)
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.norm(x).mean(dim=(1, 2))).squeeze(1)
