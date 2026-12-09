"""Which cached frames go into one model input of T frames.

Clips last 3 to 74 s (median 13 s). Spreading 16 frames over 74 s would leave
4.6 s between frames, enough to miss a hand taking an item. So a clip is seen
through spans of at most `max_span` cached frames (20 s at 5 fps by default):
* training: one random span per epoch, then one random frame per segment (TSN);
* evaluation: overlapping spans covering the clip, segment centres in each; the
  clip score is the mean of the span logits (see aggregate_spans).
Clips up to 20 s, about 95% of them, are seen whole, exactly like plain TSN.
"""

from __future__ import annotations

import numpy as np

from .video import segment_indices, uniform_indices

MAX_SPAN = 100          # cached frames (20 s at 5 fps)
EVAL_STRIDE = 50        # cached frames between evaluation spans (10 s)


def train_indices(n_frames: int, t: int, rng: np.random.Generator, max_span: int = MAX_SPAN) -> np.ndarray:
    """T frame positions for one training sample (sorted, may repeat in short clips)."""
    span = min(n_frames, max_span)
    start = int(rng.integers(0, n_frames - span + 1))
    return start + segment_indices(span, t, rng)


def eval_spans(n_frames: int, t: int, max_span: int = MAX_SPAN, stride: int = EVAL_STRIDE) -> list[np.ndarray]:
    """Deterministic spans covering the whole clip; the last one ends at the last frame."""
    if n_frames <= max_span:
        return [uniform_indices(n_frames, t)]
    starts = list(range(0, n_frames - max_span + 1, stride))
    if starts[-1] != n_frames - max_span:
        starts.append(n_frames - max_span)
    return [s + uniform_indices(max_span, t) for s in starts]


def aggregate_spans(clip_ids, logits, how: str = "mean") -> dict:
    """Clip-level logit from span logits: {clip_id: value}. 'mean' or 'max'."""
    out: dict = {}
    for c, z in zip(clip_ids, logits):
        out.setdefault(c, []).append(float(z))
    f = np.mean if how == "mean" else np.max
    return {c: float(f(v)) for c, v in out.items()}
