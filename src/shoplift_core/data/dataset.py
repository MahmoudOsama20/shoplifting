"""PyTorch dataset over the clip index."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .video import read_clip

# Placeholder normalisation. Phase 3 replaces it with statistics of each training fold.
DEFAULT_MEAN = (0.5, 0.5, 0.5)
DEFAULT_STD = (0.25, 0.25, 0.25)


class ShopClipDataset(Dataset):
    """Returns (clip, label): clip is float32 (C, T, H, W), label is a float 0/1.

    train=True samples one random frame per segment (TSN style); train=False
    takes segment centres, so evaluation is deterministic.
    """

    def __init__(
        self,
        index: pd.DataFrame,
        root: str | Path,
        num_frames: int = 16,
        size: int | tuple[int, int] = 112,
        train: bool = False,
        mean: tuple[float, float, float] = DEFAULT_MEAN,
        std: tuple[float, float, float] = DEFAULT_STD,
    ):
        self.index = index.reset_index(drop=True)
        self.root = Path(root)
        self.num_frames = num_frames
        self.size = size
        self.train = train
        self.mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1, 1)

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int):
        row = self.index.iloc[i]
        # Seeded from torch's RNG, which DataLoader reseeds per worker and per epoch,
        # so sampling varies between epochs yet follows torch.manual_seed.
        rng = np.random.default_rng(int(torch.randint(0, 2**31 - 1, (1,)).item()))
        clip = read_clip(
            self.root / row["rel_path"],
            num_frames=self.num_frames,
            size=self.size,
            mode="segment" if self.train else "uniform",
            rng=rng,
        )
        x = torch.from_numpy(clip).permute(3, 0, 1, 2).float().div_(255.0)
        x = (x - self.mean) / self.std
        return x, torch.tensor(float(row["label"]), dtype=torch.float32)
