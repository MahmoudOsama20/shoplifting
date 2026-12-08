"""Read frames from a clip, with the burned-in overlays masked.

Every clip is 704x576 from one fixed CCTV camera. Two overlays are burned into
every frame and must never reach a model:
* the clock "2024-02-23 HH:MM:SS" in the top-right corner, which leaks the label
  because the two classes were filmed in different time blocks;
* the "IPC" camera label in the bottom-left corner.
Both are masked at full resolution, before resizing.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

REF_WIDTH, REF_HEIGHT = 704, 576
# (x0, y0, x1, y1) in 704x576 pixels: clock, then the "IPC" label.
OVERLAY_BOXES = ((430, 0, 704, 55), (0, 515, 90, 576))


def mask_overlays(frame: np.ndarray, fill: int = 0) -> np.ndarray:
    """Paint over the clock and the camera label, in place. Scales to any frame size."""
    h, w = frame.shape[:2]
    sx, sy = w / REF_WIDTH, h / REF_HEIGHT
    for x0, y0, x1, y1 in OVERLAY_BOXES:
        frame[int(y0 * sy):int(round(y1 * sy)), int(x0 * sx):int(round(x1 * sx))] = fill
    return frame


def uniform_indices(num_frames: int, t: int) -> np.ndarray:
    """Centre frame of each of `t` equal segments (test-time sampling).

    Short clips repeat frames, so the output always has length `t`.
    """
    if num_frames <= 0:
        raise ValueError("num_frames must be positive")
    idx = np.floor((np.arange(t) + 0.5) * num_frames / t).astype(int)
    return np.clip(idx, 0, num_frames - 1)


def segment_indices(num_frames: int, t: int, rng: np.random.Generator) -> np.ndarray:
    """One random frame inside each of `t` equal segments (TSN-style training sampling)."""
    if num_frames <= 0:
        raise ValueError("num_frames must be positive")
    starts = np.floor(np.arange(t) * num_frames / t).astype(int)
    ends = np.floor((np.arange(t) + 1) * num_frames / t).astype(int)
    ends = np.maximum(ends, starts + 1)
    idx = np.array([rng.integers(s, e) for s, e in zip(starts, ends)])
    return np.clip(idx, 0, num_frames - 1)


def probe(path: str | Path) -> dict:
    """Frame count, fps and size as reported by the container."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {path}")
    info = {
        "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "fps": float(cap.get(cv2.CAP_PROP_FPS)),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    cap.release()
    info["seconds"] = info["frames"] / info["fps"] if info["fps"] > 0 else float("nan")
    return info


def read_clip(
    path: str | Path,
    num_frames: int = 16,
    size: int | tuple[int, int] = 112,
    mode: str = "uniform",
    rng: np.random.Generator | None = None,
    mask: bool = True,
) -> np.ndarray:
    """Return `num_frames` RGB frames as a uint8 array of shape (T, H, W, 3).

    mode="uniform": centre of each segment (evaluation).
    mode="segment": random frame per segment (training; pass `rng`).
    `size` is an int for a square output or (width, height).
    Frames are decoded sequentially (grab/retrieve), which is faster and more
    reliable than seeking in these MPEG-4 / H.264 files. If the file ends early,
    the last decoded frame is repeated.
    """
    out_size = (size, size) if isinstance(size, int) else tuple(size)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        raise IOError(f"No frame count for video: {path}")

    if mode == "uniform":
        idx = uniform_indices(total, num_frames)
    elif mode == "segment":
        idx = segment_indices(total, num_frames, rng if rng is not None else np.random.default_rng())
    else:
        raise ValueError(f"Unknown mode: {mode!r}")

    wanted = set(int(i) for i in idx)
    decoded: dict[int, np.ndarray] = {}
    last = None
    for i in range(int(idx.max()) + 1):
        if not cap.grab():
            break
        if i in wanted:
            ok, frame = cap.retrieve()
            if not ok:
                break
            if mask:
                mask_overlays(frame)
            frame = cv2.resize(frame, out_size, interpolation=cv2.INTER_AREA)
            last = decoded[i] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    cap.release()
    if last is None:
        raise IOError(f"No frames could be decoded from: {path}")

    frames, prev = [], None
    for i in idx:
        f = decoded.get(int(i))
        if f is None:
            f = prev if prev is not None else last
        frames.append(f)
        prev = f
    return np.stack(frames)
