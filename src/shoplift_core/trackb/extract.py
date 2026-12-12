"""One pass over the clips: skeletons and frozen-encoder features, one .npz per clip.

    python -m shoplift_core.trackb.extract --cache CACHE --data-root DATA --out OUT \
        --shard 0 --nshards 2 [--encoders vjepa2,videomae] [--variants gray,rgb,shop]

Each shard takes every nshards-th clip of the cache index (run one shard per GPU).
OUT/clips/c<row>.npz holds, for cache row <row>:
    <encoder>__<variant>  (windows, 8, dim) float16   encoder tokens per window
    kp                    (n, 17, 3) float32            keypoints at the cached frames
    found                 (n,) bool
Clips already written are skipped, so a run that stops can simply be started again.
Clip labels are never read here: the stress test is decoded like every other clip, but
nothing is fitted on it before Phase 6.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.cache import ClipCache
from .frames import VARIANTS, person_tubes, read_frames, windows


def clip_path(out: str | Path, row: int) -> Path:
    return Path(out) / "clips" / f"c{row}.npz"


def process(cache: ClipCache, root: Path, row: int, encoders: dict, variants, pose_model=None,
            device="cuda", batch: int = 8) -> dict:
    r = cache.index.iloc[row]
    rel, n = r["rel_path"], int(r["n_frames"])
    idx = np.arange(n)
    off = int(r["offset"])
    frame_numbers = np.asarray(cache.arrays["frame_index"][off:off + n])
    boxes = cache.boxes(rel, idx).astype(np.int64)
    masks = cache.masks(rel, idx)
    frames = read_frames(root / rel, frame_numbers)
    bg = cache.background(r["session"]) if "shop" in variants else None
    out = {}
    if pose_model is not None:
        from .pose import run_pose
        kp, found = run_pose(pose_model, frames, boxes * 2, device=device)
        out["kp"], out["found"] = kp, found
    wins = windows(n)
    for name, enc in encoders.items():
        tubes = person_tubes(frames, boxes, masks, enc.size, bg, variants)
        for v in variants:
            clips = np.stack([tubes[v][w] for w in wins])
            feats = [enc(clips[s:s + batch]) for s in range(0, len(clips), batch)]
            out[f"{name}__{v}"] = np.concatenate(feats)
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--nshards", type=int, default=1)
    p.add_argument("--encoders", default="vjepa2,videomae")
    p.add_argument("--variants", default=",".join(VARIANTS))
    p.add_argument("--no-pose", action="store_true")
    p.add_argument("--limit", type=int, default=0, help="only the first N clips of this shard (checks)")
    p.add_argument("--device", default="cuda")
    a = p.parse_args(argv)

    from .encoders import FrozenVideoEncoder
    cache = ClipCache(a.cache)
    out = Path(a.out)
    (out / "clips").mkdir(parents=True, exist_ok=True)
    variants = [v for v in a.variants.split(",") if v]
    encoders = {e: FrozenVideoEncoder(e, a.device) for e in a.encoders.split(",") if e}
    pose_model, weights = (None, None)
    if not a.no_pose:
        from .pose import load_pose_model
        pose_model, weights = load_pose_model(a.device)
    rows = [i for i in range(len(cache.index)) if i % a.nshards == a.shard]
    if a.limit:
        rows = rows[:a.limit]
    todo = [i for i in rows if not clip_path(out, i).exists()]
    print(f"shard {a.shard}/{a.nshards}: {len(rows)} clips, {len(todo)} to do | pose weights: {weights}", flush=True)
    t0 = time.time()
    for k, i in enumerate(todo):
        res = process(cache, Path(a.data_root), i, encoders, variants, pose_model, a.device)
        tmp = clip_path(out, i).with_suffix(".tmp.npz")
        np.savez(tmp, **res)
        tmp.rename(clip_path(out, i))
        if (k + 1) % 20 == 0 or k + 1 == len(todo):
            el = time.time() - t0
            print(f"shard {a.shard}: {k + 1}/{len(todo)} clips, {el / 60:.1f} min, "
                  f"~{el / (k + 1) * (len(todo) - k - 1) / 60:.0f} min left", flush=True)
    meta = {"encoders": {e: {"checkpoint": enc.checkpoint, "size": enc.size, "dim": enc.dim} for e, enc in encoders.items()},
            "variants": variants, "pose_weights": weights, "window": 16, "stride": 8}
    (out / f"extract_meta_shard{a.shard}.json").write_text(json.dumps(meta, indent=2))


def load_streams(out: str | Path, cache_index: pd.DataFrame, keys) -> dict:
    """{key: {rel_path: array}} for the requested npz keys, over every clip written."""
    res = {k: {} for k in keys}
    for row, rel in enumerate(cache_index["rel_path"]):
        f = clip_path(out, row)
        if not f.exists():
            continue
        with np.load(f) as z:
            for k in keys:
                if k in z:
                    res[k][rel] = z[k]
    return res


if __name__ == "__main__":
    main()
