"""Skeletons: YOLO26 pose on the full frame, keep the person inside the tube, normalise.

COCO-17 keypoints: 0 nose, 1-2 eyes, 3-4 ears, 5-6 shoulders, 7-8 elbows, 9-10 wrists,
11-12 hips, 13-14 knees, 15-16 ankles (odd = left, even = right).
A skeleton carries no shelves, clock or clothing colour, so this stream cannot use the
shortcuts that Track A fell for.
"""

from __future__ import annotations

import numpy as np

POSE_WEIGHTS = ("yolo26s-pose.pt", "yolo11s-pose.pt")     # first one that loads
FLIP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
MIN_CONF = 0.3
FRAME_DIM = 17 * 2 + 17 + 17 * 2 + 1                         # xy, confidence, velocity, valid = 86


def load_pose_model(device="cuda"):
    from ultralytics import YOLO
    last = None
    for w in POSE_WEIGHTS:
        try:
            m = YOLO(w)
            m.to(device)
            return m, w
        except Exception as e:  # weights not in this ultralytics release: try the next
            last = e
    raise RuntimeError(f"no pose weights could be loaded: {last}")


def select_person(det_boxes: np.ndarray, det_conf: np.ndarray, tube_box) -> int:
    """Index of the detection that is the tube's person (-1 if none): centre inside the
    tube, then the largest overlap with the tube times the confidence."""
    if len(det_boxes) == 0:
        return -1
    x0, y0, x1, y1 = (float(v) for v in tube_box)
    cx = (det_boxes[:, 0] + det_boxes[:, 2]) / 2
    cy = (det_boxes[:, 1] + det_boxes[:, 3]) / 2
    inside = (cx >= x0) & (cx <= x1) & (cy >= y0) & (cy <= y1)
    if not inside.any():
        return -1
    ix = np.clip(np.minimum(det_boxes[:, 2], x1) - np.maximum(det_boxes[:, 0], x0), 0, None)
    iy = np.clip(np.minimum(det_boxes[:, 3], y1) - np.maximum(det_boxes[:, 1], y0), 0, None)
    score = np.where(inside, ix * iy * det_conf, -1)
    return int(np.argmax(score))


def run_pose(model, frames_rgb: np.ndarray, tube_boxes_full: np.ndarray, batch: int = 32,
             device="cuda") -> tuple[np.ndarray, np.ndarray]:
    """(n, 17, 3) keypoints (x, y, confidence; full-resolution px) and (n,) found flags."""
    n = len(frames_rgb)
    kps = np.zeros((n, 17, 3), np.float32)
    found = np.zeros(n, bool)
    h, w = frames_rgb.shape[1:3]
    for s in range(0, n, batch):
        chunk = [np.ascontiguousarray(f[..., ::-1]) for f in frames_rgb[s:s + batch]]   # ultralytics wants BGR
        res = model.predict(chunk, imgsz=max(h, w), conf=0.25, verbose=False, device=device,
                            half=str(device).startswith("cuda"))
        for j, r in enumerate(res):
            if r.keypoints is None or len(r.boxes) == 0:
                continue
            k = select_person(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), tube_boxes_full[s + j])
            if k >= 0:
                kps[s + j] = r.keypoints.data[k].cpu().numpy()
                found[s + j] = True
    return kps, found


def normalise(kps: np.ndarray, found: np.ndarray) -> np.ndarray:
    """Per-frame features (n, 86): keypoints centred on the hips and scaled by the clip's
    median torso length, their confidences, velocities, and a found flag. Missing = 0."""
    n = len(kps)
    xy, conf = kps[..., :2].astype(np.float32), kps[..., 2].astype(np.float32)
    ok = found & (conf[:, [5, 6, 11, 12]] > MIN_CONF).all(1)
    hip = xy[:, [11, 12]].mean(1)
    sho = xy[:, [5, 6]].mean(1)
    torso = np.linalg.norm(sho - hip, axis=1)
    scale = float(np.median(torso[ok])) if ok.any() else 1.0
    if ok.sum() == 0:                                           # fall back to the keypoint spread
        spread = [np.ptp(xy[i][conf[i] > MIN_CONF][:, 1]) for i in range(n) if found[i] and (conf[i] > MIN_CONF).sum() > 2]
        scale = float(np.median(spread)) / 3 if spread else 1.0
    centre = np.where(ok[:, None], hip, np.nan)
    if np.isnan(centre).all():
        centre = np.where(found[:, None], np.nanmean(np.where(conf[..., None] > MIN_CONF, xy, np.nan), axis=1), np.nan)
    centre = _fill(centre)
    rel = (xy - centre[:, None, :]) / max(scale, 1e-3)
    rel[conf <= MIN_CONF] = 0
    rel[~found] = 0
    vel = np.zeros_like(rel)
    both = found[1:] & found[:-1]
    vel[1:][both] = rel[1:][both] - rel[:-1][both]
    c = np.where(found[:, None], conf, 0)
    feat = np.concatenate([rel.reshape(n, -1), c, vel.reshape(n, -1), found[:, None].astype(np.float32)], axis=1)
    return np.nan_to_num(feat).astype(np.float32)


def _fill(v: np.ndarray) -> np.ndarray:
    """Forward- then backward-fill rows that are NaN; all NaN -> zeros."""
    v = v.copy()
    good = ~np.isnan(v).any(1)
    if not good.any():
        return np.zeros_like(v)
    idx = np.where(good, np.arange(len(v)), 0)
    np.maximum.accumulate(idx, out=idx)
    v = v[idx]
    first = np.argmax(good)
    v[:first] = v[first]
    return v


def flip_features(feat: np.ndarray) -> np.ndarray:
    """Mirror left and right (x negated, keypoints swapped), for augmentation."""
    n = len(feat)
    rel = feat[:, :34].reshape(n, 17, 2)[:, FLIP].copy()
    rel[..., 0] *= -1
    conf = feat[:, 34:51][:, FLIP]
    vel = feat[:, 51:85].reshape(n, 17, 2)[:, FLIP].copy()
    vel[..., 0] *= -1
    return np.concatenate([rel.reshape(n, -1), conf, vel.reshape(n, -1), feat[:, 85:]], axis=1)


def summary_features(feat: np.ndarray) -> np.ndarray:
    """One vector per clip for the linear baseline: posture and movement statistics."""
    found = feat[:, 85] > 0
    f = feat[found] if found.any() else np.zeros((1, FRAME_DIM), np.float32)
    rel = f[:, :34].reshape(len(f), 17, 2)
    vel = f[:, 51:85].reshape(len(f), 17, 2)
    speed = np.linalg.norm(vel, axis=2)                          # (n, 17)
    wrists = rel[:, [9, 10]]
    hips = rel[:, [11, 12]].mean(1, keepdims=True)
    reach = np.linalg.norm(wrists - hips, axis=2)                # (n, 2)
    return np.concatenate([rel.mean(0).ravel(), rel.std(0).ravel(), speed.mean(0), speed.max(0),
                           reach.mean(0), reach.min(0), reach.max(0), [found.mean()]]).astype(np.float32)
