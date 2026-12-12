"""Small heads trained on top of the frozen streams (seconds per fold).

linear      standardise + logistic regression on one vector per clip (mean token, or
            pose statistics): no tuning, a floor for the learned heads
attentive   one learned query cross-attends to every token of every window of the clip
            (as in the V-JEPA evaluations), so a short theft moment can dominate
posenet     a small temporal network on the skeleton sequence, from scratch
Every head trains for a fixed number of epochs (the folds have no validation set).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .pose import FRAME_DIM, flip_features


def device_default():
    return "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------- linear
def fit_linear(X: np.ndarray, y: np.ndarray, C: float = 0.1):
    m = make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=5000))
    return m.fit(X, y)


def predict_linear(model, X: np.ndarray) -> np.ndarray:
    return model.decision_function(X)


def mean_token(tokens: np.ndarray) -> np.ndarray:
    return tokens.astype(np.float32).reshape(-1, tokens.shape[-1]).mean(0)


# ---------------------------------------------------------------- attentive probe
class AttentiveProbe(nn.Module):
    def __init__(self, dim: int, width: int = 256, heads: int = 4, steps: int = 8, dropout: float = 0.2):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim, width)
        self.slot = nn.Parameter(torch.zeros(steps, width))
        self.query = nn.Parameter(torch.randn(1, 1, width) * 0.02)
        self.attn = nn.MultiheadAttention(width, heads, batch_first=True, dropout=dropout)
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Dropout(dropout), nn.Linear(width, 1))
        self.steps = steps

    def forward(self, x, pad):
        """x (B, W, steps, dim), pad (B, W) True where the window is padding."""
        b, w, s, d = x.shape
        h = self.proj(self.norm(x)) + self.slot[:s]
        h = h.reshape(b, w * s, -1)
        key_pad = pad[:, :, None].expand(b, w, s).reshape(b, w * s)
        o, _ = self.attn(self.query.expand(b, -1, -1), h, h, key_padding_mask=key_pad)
        return self.out(o[:, 0]).squeeze(1)


def _pad_windows(items, max_w=None):
    w = max(len(t) for t in items) if max_w is None else max_w
    s, d = items[0].shape[1:]
    x = np.zeros((len(items), w, s, d), np.float32)
    pad = np.ones((len(items), w), bool)
    for i, t in enumerate(items):
        x[i, :len(t)] = t[:w]
        pad[i, :min(len(t), w)] = False
    return torch.from_numpy(x), torch.from_numpy(pad)


def fit_attentive(tokens: list, y: np.ndarray, epochs: int = 60, lr: float = 5e-4, batch: int = 16,
                  max_windows: int = 6, seed: int = 0, device=None):
    device = device or device_default()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = AttentiveProbe(tokens[0].shape[-1], steps=tokens[0].shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    steps = epochs * int(np.ceil(len(tokens) / batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    y = np.asarray(y, np.float32)
    pos_weight = torch.tensor((y == 0).sum() / max(1, (y == 1).sum()), device=device)
    model.train()
    for _ in range(epochs):
        order = rng.permutation(len(tokens))
        for s in range(0, len(tokens), batch):
            idx = order[s:s + batch]
            items = []
            for i in idx:                           # a random run of windows: the theft may be anywhere
                t = tokens[i]
                k = min(len(t), max_windows)
                st = rng.integers(0, len(t) - k + 1)
                items.append(t[st:st + k])
            x, pad = _pad_windows(items)
            target = torch.from_numpy(y[idx]).to(device) * 0.9 + 0.05
            loss = F.binary_cross_entropy_with_logits(model(x.to(device), pad.to(device)), target, pos_weight=pos_weight)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
    return model.eval()


@torch.no_grad()
def predict_attentive(model, tokens: list, device=None) -> np.ndarray:
    device = device or next(model.parameters()).device
    out = []
    for t in tokens:                                # one clip at a time: every window
        x, pad = _pad_windows([t])
        out.append(float(model(x.to(device), pad.to(device))[0]))
    return np.array(out)


# ---------------------------------------------------------------- pose network
class PoseNet(nn.Module):
    def __init__(self, dim: int = FRAME_DIM, width: int = 128, dropout: float = 0.3):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(dim, width), nn.GELU(), nn.Dropout(0.1))
        self.convs = nn.ModuleList([nn.Sequential(nn.Conv1d(width, width, 5, padding=2), nn.BatchNorm1d(width), nn.GELU())
                                    for _ in range(2)])
        self.gru = nn.GRU(width, width // 2, batch_first=True, bidirectional=True)
        self.att = nn.Linear(width, 1)
        self.out = nn.Sequential(nn.Dropout(dropout), nn.Linear(width, 1))

    def forward(self, x):
        """x (B, T, dim); frames with valid = 0 are kept (they say the person was lost)."""
        h = self.inp(x).transpose(1, 2)
        for c in self.convs:
            h = h + c(h)
        h, _ = self.gru(h.transpose(1, 2))
        a = torch.softmax(self.att(h).squeeze(2), dim=1)
        return self.out((a[..., None] * h).sum(1)).squeeze(1)


def _sample(seq: np.ndarray, t: int, rng: np.random.Generator | None, offset: float = 0.5) -> np.ndarray:
    n = len(seq)
    if rng is None:
        idx = np.floor((np.arange(t) + offset) * n / t).astype(int)
    else:
        idx = np.floor((np.arange(t) + rng.random(t)) * n / t).astype(int)
    return seq[np.clip(idx, 0, n - 1)]


def fit_posenet(seqs: list, y: np.ndarray, epochs: int = 80, lr: float = 1e-3, batch: int = 32, t: int = 48,
                seed: int = 0, device=None):
    device = device or device_default()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = PoseNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    per_epoch = int(np.ceil(len(seqs) / batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * per_epoch, pct_start=0.1)
    y = np.asarray(y, np.float32)
    pos_weight = torch.tensor((y == 0).sum() / max(1, (y == 1).sum()), device=device)
    model.train()
    for _ in range(epochs):
        order = rng.permutation(len(seqs))
        for s in range(0, len(seqs), batch):
            idx = order[s:s + batch]
            xs = []
            for i in idx:
                x = _sample(seqs[i], t, rng)
                if rng.random() < 0.5:
                    x = flip_features(x)
                x = x.copy()
                x[:, :34] *= rng.uniform(0.9, 1.1)          # body-size jitter
                xs.append(x)
            x = torch.from_numpy(np.stack(xs)).to(device)
            target = torch.from_numpy(y[idx]).to(device) * 0.9 + 0.05
            loss = F.binary_cross_entropy_with_logits(model(x), target, pos_weight=pos_weight)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
    return model.eval()


@torch.no_grad()
def predict_posenet(model, seqs: list, t: int = 48, device=None) -> np.ndarray:
    device = device or next(model.parameters()).device
    out = []
    for seq in seqs:                                 # 3 temporal offsets x (plain, mirrored)
        views = [_sample(seq, t, None, o) for o in (0.25, 0.5, 0.75)]
        views += [flip_features(v) for v in views]
        out.append(float(model(torch.from_numpy(np.stack(views)).to(device)).mean()))
    return np.array(out)
