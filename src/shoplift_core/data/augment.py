"""Clip-consistent augmentation in NumPy/OpenCV (runs in DataLoader workers).

Every random choice is drawn once per clip and applied to all its frames, so the
motion between frames stays real. Chosen against what Phase 2 found:
* background swap: the shop around the person is replaced by the same window of
  the empty shop from a session of the *other* class. The shop layout predicts the
  class (ROC-AUC 0.91 on grouped folds); with p = 0.5 and an other-class donor the
  background carries no label information at all during training;
* JPEG re-compression: the codec (MPEG-4 vs H.264, 4x bitrate gap) follows the
  file family and leans towards one class;
* colour jitter: outfits lean towards one class (clothing-colour ROC-AUC 0.74);
* horizontal flip: breaks "left aisle = theft" (motion maps), while a hand taking
  an item stays a hand taking an item.
No vertical flips and no time reversal: putting an item back is not taking it.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .tubes import crop_square


def soft_mask(mask: np.ndarray, dilate: int = 9, blur: int = 11) -> np.ndarray:
    """(T, H, W) 0/1 -> float32 in [0, 1], grown and feathered so hands and items survive."""
    kernel = np.ones((dilate, dilate), np.uint8)
    out = [cv2.GaussianBlur(cv2.dilate(m.astype(np.uint8), kernel).astype(np.float32), (blur, blur), 0)
           for m in mask]
    return np.clip(np.stack(out), 0, 1)


def background_swap(frames: np.ndarray, mask: np.ndarray, donor_bg: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Keep the moving pixels of `frames`, take everything else from `donor_bg` at the same boxes."""
    size = frames.shape[1]
    donor = np.stack([crop_square(donor_bg, b, size) for b in boxes]).astype(np.float32)
    a = soft_mask(mask)[..., None]
    return (a * frames.astype(np.float32) + (1 - a) * donor).round().astype(np.uint8)


@dataclass
class ClipAugment:
    size: tuple[int, int] = (112, 112)          # output (height, width)
    scale: tuple[float, float] = (0.6, 1.0)     # area of the random crop
    ratio: tuple[float, float] = (0.8, 1.25)
    flip_p: float = 0.5
    brightness: float = 0.25
    contrast: float = 0.25
    saturation: float = 0.25
    jpeg_p: float = 0.3
    jpeg_quality: tuple[int, int] = (25, 75)

    def __call__(self, frames: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        t, h, w, _ = frames.shape
        # random resized crop, one box for the whole clip
        for _ in range(10):
            area = h * w * rng.uniform(*self.scale)
            r = np.exp(rng.uniform(np.log(self.ratio[0]), np.log(self.ratio[1]))) * (w / h)
            cw, ch = int(round(np.sqrt(area * r))), int(round(np.sqrt(area / r)))
            if 0 < cw <= w and 0 < ch <= h:
                break
        else:
            cw, ch = w, h
        x0, y0 = int(rng.integers(0, w - cw + 1)), int(rng.integers(0, h - ch + 1))
        out_h, out_w = self.size
        x = np.stack([cv2.resize(f[y0:y0 + ch, x0:x0 + cw], (out_w, out_h), interpolation=cv2.INTER_AREA)
                      for f in frames]).astype(np.float32)
        if rng.random() < self.flip_p:
            x = x[:, :, ::-1]
        # colour jitter, same factors for every frame
        x *= rng.uniform(1 - self.brightness, 1 + self.brightness)
        mean = x.mean()
        x = (x - mean) * rng.uniform(1 - self.contrast, 1 + self.contrast) + mean
        grey = x.mean(axis=3, keepdims=True)
        x = (x - grey) * rng.uniform(1 - self.saturation, 1 + self.saturation) + grey
        x = np.clip(x, 0, 255).round().astype(np.uint8)
        if rng.random() < self.jpeg_p:
            q = int(rng.integers(self.jpeg_quality[0], self.jpeg_quality[1] + 1))
            x = np.stack([cv2.imdecode(cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_UNCHANGED)
                          for f in x])
        return np.ascontiguousarray(x)


def eval_transform(frames: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Evaluation: the whole stored frame, resized."""
    out_h, out_w = size
    if frames.shape[1:3] == (out_h, out_w):
        return frames
    return np.stack([cv2.resize(f, (out_w, out_h), interpolation=cv2.INTER_AREA) for f in frames])
