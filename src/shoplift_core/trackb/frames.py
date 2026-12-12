"""Full-resolution person tubes at the Phase 3 cache frames (5 per second)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ..data.augment import soft_mask
from ..data.tubes import crop_square
from ..data.video import mask_overlays

WINDOW = 16                 # frames per encoder window (3.2 s at 5 fps)
STRIDE = 8                  # 50% overlap
GREY = np.array([124, 116, 104], np.uint8)   # ImageNet mean: becomes 0 after normalising
VARIANTS = ("gray", "rgb", "shop")


def read_frames(path: str | Path, indices) -> np.ndarray:
    """Full-resolution RGB frames (n, H, W, 3) at the given frame numbers, overlays masked."""
    wanted = sorted(set(int(i) for i in indices))
    cap = cv2.VideoCapture(str(path))
    got, i, last = {}, 0, None
    stop = wanted[-1] if wanted else -1
    want = set(wanted)
    while i <= stop and cap.grab():
        if i in want:
            ok, frame = cap.retrieve()
            if ok:
                last = got[i] = cv2.cvtColor(mask_overlays(frame), cv2.COLOR_BGR2RGB)
        i += 1
    cap.release()
    if last is None:
        raise IOError(f"No frames could be decoded from: {path}")
    out, prev = [], last
    for k in indices:
        prev = got.get(int(k), prev)
        out.append(prev)
    return np.stack(out)


def windows(n: int, length: int = WINDOW, stride: int = STRIDE) -> list[np.ndarray]:
    """Frame positions of every window of a clip with n cached frames (short clips repeat frames)."""
    if n <= 0:
        raise ValueError("n must be positive")
    if n < length:
        return [np.floor(np.arange(length) * n / length).astype(int)]
    starts = list(range(0, n - length + 1, stride))
    if starts[-1] + length < n:
        starts.append(n - length)
    return [np.arange(s, s + length) for s in starts]


def person_tubes(frames: np.ndarray, boxes_half: np.ndarray, masks128: np.ndarray, size: int,
                 background_half: np.ndarray | None = None, variants=VARIANTS) -> dict:
    """Cut the tube of every frame at full resolution and build the input variants.

    frames: (n, H, W, 3) full resolution; boxes_half: (n, 4) cache boxes (half resolution);
    masks128: (n, 128, 128) cache masks (0/1); background_half: the session's empty shop.
    Returns {variant: (n, size, size, 3) uint8}.
    """
    boxes = boxes_half.astype(np.int64) * 2
    crops = np.stack([crop_square(f, b, size) for f, b in zip(frames, boxes)])
    m = np.stack([cv2.resize(x.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST) for x in masks128])
    scale = size / 128
    k = int(round(9 * scale)) | 1
    a = soft_mask(m, dilate=k, blur=int(round(11 * scale)) | 1)[..., None]
    grey = GREY.astype(np.float32)
    out = {}
    if "rgb" in variants:
        out["rgb"] = (a * crops + (1 - a) * grey).round().astype(np.uint8)
    if "gray" in variants:
        g = crops.astype(np.float32).mean(axis=3, keepdims=True)
        lum = np.repeat(g, 3, axis=3)
        gg = np.float32(grey.mean())
        out["gray"] = (a * lum + (1 - a) * gg).round().astype(np.uint8)
    if "shop" in variants:
        if background_half is None:
            raise ValueError("'shop' needs the session background")
        out["shop"] = np.stack([crop_square(background_half, b, size) for b in boxes_half.astype(np.int64)])
    return out
