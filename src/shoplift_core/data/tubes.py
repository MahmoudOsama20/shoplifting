"""Person tubes from background subtraction (Track A: no pretrained detector).

The camera never moves, and inside one recording session (at most 10 minutes)
the shop layout does not change either. So the median of frames taken from all
clips of a session is the empty shop for that session, even if somebody stands
still for a whole clip. Whatever differs from it is the person (and what they
carry). The tube is a square window that follows the moving pixels through the
clip, smoothed so it does not jitter; models see the inside of the tube, not the
shop layout that betrays the time of day.

All work happens at half resolution (352x288) with the overlays masked.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .video import mask_overlays, uniform_indices

HALF = (352, 288)                 # (width, height) working resolution
FG_THRESHOLD = 40                 # summed |RGB - background| (after a light blur) for a moving pixel
MIN_AREA = 150                    # px at half resolution: smaller blobs are noise
BG_TARGET_FRAMES = 48             # frames per session background
TUBE_MIN, TUBE_MAX = 96, 288      # side of the square tube, half-resolution px
TUBE_MARGIN = 1.25                # tube side = 80th percentile of the person box side x margin + 16


def read_half_frames(path: str | Path, indices) -> np.ndarray:
    """Frames at the given indices, half resolution, overlays masked, RGB uint8 (n, 288, 352, 3)."""
    wanted = sorted(set(int(i) for i in indices))
    cap = cv2.VideoCapture(str(path))
    got, i, last = {}, 0, None
    stop = wanted[-1] if wanted else -1
    while i <= stop and cap.grab():
        if i in got or i in wanted:
            ok, frame = cap.retrieve()
            if ok:
                last = got[i] = _half(frame)
        i += 1
    cap.release()
    if last is None:
        raise IOError(f"No frames could be decoded from: {path}")
    out, prev = [], last
    for k in indices:
        prev = got.get(int(k), prev)
        out.append(prev)
    return np.stack(out)


def _half(frame_bgr: np.ndarray) -> np.ndarray:
    small = cv2.resize(frame_bgr, HALF, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(mask_overlays(small), cv2.COLOR_BGR2RGB)


def session_background(clip_paths: list[str | Path], frame_counts: list[int]) -> np.ndarray:
    """Empty shop for one session: per-pixel median of frames spread over all its clips."""
    per_clip = int(np.clip(np.ceil(BG_TARGET_FRAMES / max(len(clip_paths), 1)), 3, 24))
    frames = [read_half_frames(p, uniform_indices(n, per_clip)) for p, n in zip(clip_paths, frame_counts)]
    return np.median(np.concatenate(frames), axis=0).astype(np.uint8)


def foreground_mask(frame: np.ndarray, background: np.ndarray) -> np.ndarray:
    """Moving pixels of one half-resolution frame: uint8 0/1, small blobs removed."""
    a = cv2.GaussianBlur(frame, (5, 5), 0).astype(np.int16)
    b = cv2.GaussianBlur(background, (5, 5), 0).astype(np.int16)
    m = (np.abs(a - b).sum(axis=2) > FG_THRESHOLD).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= MIN_AREA
    return keep[labels].astype(np.uint8)


def person_box(mask: np.ndarray, persistence: np.ndarray | None = None,
               join_px: int = 24) -> tuple[int, int, int, int] | None:
    """Box around the person in one frame's mask.

    Each blob is scored by area x (1 - staticness)^2, where staticness is how often
    its pixels are foreground across the clip: a door left ajar or a moved product
    stays put, a person does not, so a distant walking person beats a large static
    change. Blobs within `join_px` of the best one (an arm, a carried bag) join it.
    """
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return None
    areas = stats[1:, cv2.CC_STAT_AREA].astype(float)
    if persistence is not None:
        static = np.bincount(labels.ravel(), weights=persistence.ravel(), minlength=n)[1:] / areas
        score = areas * (1.0 - np.clip(static, 0, 1)) ** 2
    else:
        score = areas
    x0s = stats[1:, cv2.CC_STAT_LEFT]
    y0s = stats[1:, cv2.CC_STAT_TOP]
    x1s = x0s + stats[1:, cv2.CC_STAT_WIDTH]
    y1s = y0s + stats[1:, cv2.CC_STAT_HEIGHT]
    k = int(np.argmax(score))
    near = ((x0s <= x1s[k] + join_px) & (x1s >= x0s[k] - join_px)
            & (y0s <= y1s[k] + join_px) & (y1s >= y0s[k] - join_px))
    return int(x0s[near].min()), int(y0s[near].min()), int(x1s[near].max()), int(y1s[near].max())


def _smooth(v: np.ndarray, k: int) -> np.ndarray:
    if len(v) < 3:
        return v
    pad = k // 2
    p = np.pad(v, pad, mode="edge")
    return np.array([np.median(p[i:i + k]) for i in range(len(v))])


def plan_tube(boxes: list, size=HALF) -> tuple[np.ndarray, int]:
    """Square tube boxes (n, 4) as x0, y0, x1, y1 (may extend past the frame) and the side.

    Frames without a person box take the centre interpolated from their neighbours;
    a clip with no box at all gets a full-height window in the middle.
    """
    w, h = size
    n = len(boxes)
    valid = np.array([b is not None for b in boxes])
    if not valid.any():
        side = TUBE_MAX
        cx, cy = np.full(n, w / 2), np.full(n, h / 2)
    else:
        b = np.array([bb for bb in boxes if bb is not None], float)
        sides = np.maximum(b[:, 2] - b[:, 0], b[:, 3] - b[:, 1])
        side = int(np.clip(np.percentile(sides, 80) * TUBE_MARGIN + 16, TUBE_MIN, TUBE_MAX))
        t = np.where(valid)[0]
        cx = np.interp(np.arange(n), t, (b[:, 0] + b[:, 2]) / 2)
        cy = np.interp(np.arange(n), t, (b[:, 1] + b[:, 3]) / 2)
        cx = np.convolve(np.pad(_smooth(cx, 5), 1, mode="edge"), np.ones(3) / 3, mode="valid")
        cy = np.convolve(np.pad(_smooth(cy, 5), 1, mode="edge"), np.ones(3) / 3, mode="valid")
    x0 = np.round(cx - side / 2).astype(int)
    y0 = np.round(cy - side / 2).astype(int)
    return np.stack([x0, y0, x0 + side, y0 + side], axis=1), side


def crop_square(img: np.ndarray, box, out: int, interpolation=cv2.INTER_AREA) -> np.ndarray:
    """Crop box (x0, y0, x1, y1), which may leave the image, and resize to out x out.

    Outside the image the edge pixels are repeated, so the crop never shows a
    black border whose position would tell where in the shop the person stands.
    """
    x0, y0, x1, y1 = (int(v) for v in box)
    h, w = img.shape[:2]
    pad = max(0, -x0, -y0, x1 - w, y1 - h)
    if pad:
        img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        x0, y0, x1, y1 = x0 + pad, y0 + pad, x1 + pad, y1 + pad
    if interpolation == cv2.INTER_AREA and out > x1 - x0:
        interpolation = cv2.INTER_LINEAR
    return cv2.resize(img[y0:y1, x0:x1], (out, out), interpolation=interpolation)


def process_clip(path: str | Path, background: np.ndarray, stride: int, tube_size: int = 128,
                 context_size: tuple[int, int] = (136, 112)) -> dict:
    """Decode every `stride`-th frame and return the cache arrays of one clip.

    tube    (n, tube_size, tube_size, 3) uint8  person tube
    mask    (n, tube_size, tube_size) uint8     moving pixels inside the tube (0/1)
    context (n, context_size[1], context_size[0], 3) uint8  whole frame, overlays masked
    boxes   (n, 4) int16  tube box in half-resolution pixels
    has_person (n,) bool  a moving blob was found in that frame
    frame_index (n,) int32  frame number in the original clip
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {path}")
    frames, masks, boxes, index = [], [], [], []
    i = 0
    while cap.grab():
        if i % stride == 0:
            ok, frame = cap.retrieve()
            if ok:
                half = _half(frame)
                frames.append(half)
                masks.append(foreground_mask(half, background))
                index.append(i)
        i += 1
    cap.release()
    if not frames:
        raise IOError(f"No frames could be decoded from: {path}")
    persistence = np.mean(masks, axis=0)
    boxes = [person_box(m, persistence) for m in masks]
    tube_boxes, side = plan_tube(boxes)
    tube = np.stack([crop_square(f, b, tube_size) for f, b in zip(frames, tube_boxes)])
    mask = np.stack([crop_square(m, b, tube_size, cv2.INTER_NEAREST) for m, b in zip(masks, tube_boxes)])
    context = np.stack([cv2.resize(f, context_size, interpolation=cv2.INTER_AREA) for f in frames])
    return {
        "tube": tube, "mask": mask, "context": context,
        "boxes": tube_boxes.astype(np.int16),
        "has_person": np.array([b is not None for b in boxes]),
        "frame_index": np.array(index, np.int32),
        "tube_side": side,
    }
