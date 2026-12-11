"""PyTorch datasets over the Phase 3 clip cache (Phase 4 onwards)."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from .augment import ClipAugment, background_swap, eval_transform, soft_mask
from .tubes import crop_square
from .cache import ClipCache
from .sampling import MAX_SPAN, EVAL_STRIDE, eval_spans, train_indices


PERSON_ONLY = ("mask", "gray", "silhouette")     # backgrounds that keep the person alone
BACKGROUNDS = ("swap", "relocate") + PERSON_ONLY


class CachedClipDataset(Dataset):
    """Items are (x, y, clip_number): x float32 (C, T, H, W) normalised, y float 0/1.

    train=True : one item per clip; a random span, TSN sampling, augmentation and,
                 for the tube view, background swap with an other-class session.
    train=False: one item per evaluation span (eval_spans), no augmentation;
                 average the logits per clip_number for the clip score.
    view: 'tube' (person tube, 128 px stored) or 'context' (whole frame, 136x112).
    background (tube view): what the model sees around the person.
      'swap'     with probability bg_swap_p (training only) the shop of an other-class
                 session at the same tube windows (Phase 4a);
      'relocate' with probability bg_swap_p (training only) the shop of a random session
                 seen through the tube windows of a random clip of either class, so
                 neither the shop state nor *where* the person stands says anything
                 about the label;
      'mask'     train and test: only the moving pixels (grown and feathered) are kept,
                 everything else is flat grey: no shop, no location.
      'gray'     as 'mask', then converted to grayscale: no shop and no clothing colour
                 (Phase 4c: does the model read colours or movement?).
      'silhouette' only the shape of the moving pixels, white on flat grey: no shop, no
                 colours, no texture, no face; nothing but shape and motion (Phase 4c).
    probe (evaluation only, tube view): 'none'; 'background' = the empty shop seen
    through the same tube windows, no person (a model that ignores the shop should
    score ROC-AUC near 0.5); 'swap' = the person kept, the shop replaced by an
    other-class session (a model that ignores the shop keeps its ROC-AUC).
    """

    def __init__(self, cache: ClipCache | str, rel_paths, train: bool = False, view: str = "tube",
                 t: int = 16, size: tuple[int, int] | None = None, augment: ClipAugment | None = None,
                 bg_swap_p: float = 0.5, max_span: int = MAX_SPAN, eval_stride: int = EVAL_STRIDE,
                 mean=None, std=None, probe: str = "none", background: str = "swap"):
        self.cache = cache if isinstance(cache, ClipCache) else ClipCache(cache)
        self.rel_paths = list(rel_paths)
        self.train, self.view, self.t = train, view, t
        self.size = size or ((112, 112) if view == "tube" else (112, 136))
        self.augment = augment if augment is not None else ClipAugment(size=self.size)
        self.bg_swap_p = bg_swap_p if view == "tube" else 0.0
        self.max_span = max_span
        if probe not in ("none", "background", "swap") or (probe != "none" and (train or view != "tube")):
            raise ValueError("probe 'background' or 'swap' needs train=False and view='tube'")
        self.probe = probe
        if background not in BACKGROUNDS or (background != "swap" and view != "tube"):
            raise ValueError(f"background must be one of {BACKGROUNDS} (all but 'swap' need view='tube')")
        if background in PERSON_ONLY and probe != "none":
            raise ValueError("the probes make no sense with background='mask' (there is no background)")
        self.background = background
        idx = self.cache.index.set_index("rel_path")
        self.labels = np.array([idx.at[r, "label"] for r in self.rel_paths], np.float32)
        self.sessions = [idx.at[r, "session"] for r in self.rel_paths]
        # donors: sessions of the other class among *these* clips (the training fold only)
        self.donors = {lab: sorted({s for s, l in zip(self.sessions, self.labels) if l != lab}) for lab in (0.0, 1.0)}
        if train:
            self.items = [(i, None) for i in range(len(self.rel_paths))]
        else:
            self.items = [(i, span) for i, r in enumerate(self.rel_paths)
                          for span in eval_spans(self.cache.n_frames(r), t, max_span, eval_stride)]
        stats = self.cache.meta.get("normalisation", {}).get(view, {})
        mean = mean if mean is not None else stats.get("mean", (0.45, 0.45, 0.45))
        std = std if std is not None else stats.get("std", (0.25, 0.25, 0.25))
        self.mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1, 1)
        self.grey = np.clip(np.round(np.asarray(mean) * 255), 0, 255).astype(np.uint8)   # becomes 0 after normalising

    def _mask_out(self, frames, masks):
        """Person only: 'mask' and 'gray' keep the moving pixels, 'silhouette' only their shape."""
        a = soft_mask(masks)[..., None]
        fg = np.float32(255.0) if self.background == "silhouette" else frames.astype(np.float32)
        return (a * fg + (1 - a) * self.grey.astype(np.float32)).round().astype(np.uint8)

    def _finish(self, frames):
        """'gray': drop colour after augmentation, so colour jitter cannot bring it back."""
        if self.background == "gray":
            g = frames.astype(np.float32).mean(axis=3, keepdims=True).round().astype(np.uint8)
            frames = np.repeat(g, 3, axis=3)
        return frames

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, k: int):
        i, span = self.items[k]
        rel = self.rel_paths[i]
        if self.train:
            # torch's RNG is reseeded per worker and epoch, so this follows torch.manual_seed
            rng = np.random.default_rng(int(torch.randint(0, 2**31 - 1, (1,)).item()))
            idx = train_indices(self.cache.n_frames(rel), self.t, rng, self.max_span)
            frames = self.cache.frames(rel, idx, self.view)
            if self.background in PERSON_ONLY:
                frames = self._mask_out(frames, self.cache.masks(rel, idx))
            elif self.background == "relocate":
                if rng.random() < self.bg_swap_p:
                    j = int(rng.integers(len(self.rel_paths)))           # where: any clip, either class
                    other = self.rel_paths[j]
                    boxes = self.cache.boxes(other, train_indices(self.cache.n_frames(other), self.t, rng, self.max_span))
                    donor = self.cache.background(self.sessions[int(rng.integers(len(self.sessions)))])
                    frames = background_swap(frames, self.cache.masks(rel, idx), donor, boxes)
            else:
                donors = self.donors[float(self.labels[i])]
                if self.bg_swap_p and donors and rng.random() < self.bg_swap_p:
                    donor = self.cache.background(donors[int(rng.integers(len(donors)))])
                    frames = background_swap(frames, self.cache.masks(rel, idx), donor, self.cache.boxes(rel, idx))
            frames = self.augment(frames, rng)
        else:
            frames = self.cache.frames(rel, span, self.view)
            if self.probe != "none":
                donors = self.donors[float(self.labels[i])] or sorted(set(self.sessions))
                own = self.sessions[i]
                boxes = self.cache.boxes(rel, span)
                if self.probe == "background":
                    bg = self.cache.background(own)
                    frames = np.stack([crop_square(bg, b, frames.shape[1]) for b in boxes])
                else:
                    donor = self.cache.background(donors[i % len(donors)])
                    frames = background_swap(frames, self.cache.masks(rel, span), donor, boxes)
            if self.background in PERSON_ONLY:
                frames = self._mask_out(frames, self.cache.masks(rel, span))
            frames = eval_transform(frames, self.size)
        frames = self._finish(frames)
        x = torch.from_numpy(np.ascontiguousarray(frames)).permute(3, 0, 1, 2).float().div_(255.0)
        x = (x - self.mean) / self.std
        return x, torch.tensor(self.labels[i]), i
