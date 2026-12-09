"""The Phase 3 clip cache: every clip decoded once, at about 5 frames per second.

Layout of a cache folder (all arrays are .npy files, memory-mapped when read):

    tube.npy        (F, 128, 128, 3) uint8   person tube, all clips back to back
    mask.npy        (F, 128, 16)     uint8   moving pixels in the tube, bit-packed along x
    context.npy     (F, 112, 136, 3) uint8   whole frame, overlays masked
    boxes.npy       (F, 4)           int16   tube box in half-resolution (352x288) pixels
    has_person.npy  (F,)             bool
    frame_index.npy (F,)             int32   frame number in the original clip
    background.npy  (S, 288, 352, 3) uint8   empty shop of each session
    index.csv       one row per clip: rel_path, label, session, split, offset, n_frames, ...
    meta.json       version, settings, normalisation statistics

Frame k of clip c is row offset[c] + k of every per-frame array.
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .tubes import HALF, process_clip, session_background

CACHE_VERSION = 1
TARGET_FPS = 5
TUBE_SIZE = 128
CONTEXT_SIZE = (136, 112)          # (width, height); keeps the 704x576 aspect ratio
PER_FRAME = ("tube", "mask", "context", "boxes", "has_person", "frame_index")


def stride_for(fps: float) -> int:
    return max(1, int(round(fps / TARGET_FPS)))


def plan_cache(clips: pd.DataFrame) -> pd.DataFrame:
    """Rows of the cache index, with the number of cached frames and their offsets."""
    idx = clips[["rel_path", "clip_id", "label", "label_name", "session", "block", "split",
                 "frames_decoded", "fps"]].copy().reset_index(drop=True)
    idx["stride"] = idx["fps"].map(stride_for)
    idx["n_frames"] = -(-idx["frames_decoded"] // idx["stride"])        # ceil
    idx["offset"] = np.concatenate([[0], np.cumsum(idx["n_frames"].to_numpy())[:-1]])
    idx["cached_fps"] = (idx["fps"] / idx["stride"]).round(3)
    return idx


def _shapes(total: int) -> dict:
    w, h = CONTEXT_SIZE
    return {
        "tube": ((total, TUBE_SIZE, TUBE_SIZE, 3), np.uint8),
        "mask": ((total, TUBE_SIZE, TUBE_SIZE // 8), np.uint8),
        "context": ((total, h, w, 3), np.uint8),
        "boxes": ((total, 4), np.int16),
        "has_person": ((total,), np.bool_),
        "frame_index": ((total,), np.int32),
    }


def open_arrays(cache_dir: str | Path, mode: str = "r") -> dict:
    """Memory-map every per-frame array of a cache ('r' to read, 'r+' to fill)."""
    d = Path(cache_dir)
    return {name: np.load(d / f"{name}.npy", mmap_mode=mode) for name in PER_FRAME}


def build_backgrounds(clips: pd.DataFrame, root: str | Path, workers: int = 4) -> tuple[list[str], np.ndarray]:
    """Empty shop of every session (in the order returned)."""
    sessions = sorted(clips["session"].unique(), key=lambda s: (s[0], int(s[1:])))
    groups = [clips[clips["session"] == s] for s in sessions]
    jobs = [([str(Path(root) / r) for r in g["rel_path"]], g["frames_decoded"].tolist()) for g in groups]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        bgs = list(pool.map(_bg_job, jobs))
    return sessions, np.stack(bgs)


def _bg_job(job):
    paths, counts = job
    return session_background(paths, counts)


def _fill_one(job):
    cache_dir, root, row, background = job
    try:
        out = process_clip(Path(root) / row["rel_path"], background, int(row["stride"]),
                           tube_size=TUBE_SIZE, context_size=CONTEXT_SIZE)
    except Exception as e:  # reported per clip, the build goes on
        return row["rel_path"], None, f"{type(e).__name__}: {e}"
    arrays = open_arrays(cache_dir, "r+")
    n_plan, off = int(row["n_frames"]), int(row["offset"])
    n = min(len(out["tube"]), n_plan)
    values = {"tube": out["tube"], "mask": np.packbits(out["mask"].astype(bool), axis=2),
              "context": out["context"], "boxes": out["boxes"], "has_person": out["has_person"],
              "frame_index": out["frame_index"]}
    for name, v in values.items():
        arrays[name][off:off + n] = v[:n]
        if n < n_plan:                                    # file ended early: repeat the last frame
            arrays[name][off + n:off + n_plan] = v[n - 1]
    for a in arrays.values():
        a.flush()
    stats = {"n_decoded": len(out["tube"]), "tube_side": int(out["tube_side"]),
             "person_fraction": float(out["has_person"].mean())}
    return row["rel_path"], stats, ""


def build_cache(clips: pd.DataFrame, root: str | Path, cache_dir: str | Path, workers: int = 4) -> pd.DataFrame:
    """Decode every clip into a new cache folder; returns the index (also written as index.csv)."""
    d = Path(cache_dir)
    d.mkdir(parents=True, exist_ok=True)
    index = plan_cache(clips)
    total = int(index["n_frames"].sum())
    for name, (shape, dtype) in _shapes(total).items():
        np.lib.format.open_memmap(d / f"{name}.npy", mode="w+", dtype=dtype, shape=shape).flush()

    sessions, backgrounds = build_backgrounds(clips, root, workers)
    np.save(d / "background.npy", backgrounds)
    session_row = {s: i for i, s in enumerate(sessions)}
    index["bg_row"] = index["session"].map(session_row)

    jobs = [(str(d), str(root), row, backgrounds[row["bg_row"]]) for row in index.to_dict("records")]
    results = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for rel, stats, err in pool.map(_fill_one, jobs, chunksize=2):
            results[rel] = (stats or {}, err)
    index["error"] = index["rel_path"].map(lambda r: results[r][1]).fillna("")
    for key in ("n_decoded", "tube_side", "person_fraction"):
        index[key] = index["rel_path"].map(lambda r, k=key: results[r][0].get(k, np.nan))
    index.to_csv(d / "index.csv", index=False)
    return index


def write_meta(cache_dir: str | Path, **extra) -> dict:
    meta = {"version": CACHE_VERSION, "target_fps": TARGET_FPS, "tube_size": TUBE_SIZE,
            "context_size": list(CONTEXT_SIZE), "half_size": list(HALF), **extra}
    (Path(cache_dir) / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


class ClipCache:
    """Read access to a built cache. Opens the memory maps lazily (safe with DataLoader workers)."""

    def __init__(self, cache_dir: str | Path):
        self.dir = Path(cache_dir)
        self.index = pd.read_csv(self.dir / "index.csv")
        self.meta = json.loads((self.dir / "meta.json").read_text()) if (self.dir / "meta.json").exists() else {}
        self.row = {r: i for i, r in enumerate(self.index["rel_path"])}
        self._arrays = None
        self._bg = None

    @property
    def arrays(self) -> dict:
        if self._arrays is None:
            self._arrays = open_arrays(self.dir)
        return self._arrays

    @property
    def backgrounds(self) -> np.ndarray:
        if self._bg is None:
            self._bg = np.load(self.dir / "background.npy", mmap_mode="r")
        return self._bg

    def n_frames(self, rel: str) -> int:
        return int(self.index.at[self.row[rel], "n_frames"])

    def frames(self, rel: str, idx, view: str = "tube") -> np.ndarray:
        """Frames `idx` (cache positions within the clip) of one clip, view 'tube' or 'context'."""
        off = int(self.index.at[self.row[rel], "offset"])
        return np.asarray(self.arrays[view][off + np.asarray(idx)])

    def masks(self, rel: str, idx) -> np.ndarray:
        off = int(self.index.at[self.row[rel], "offset"])
        return np.unpackbits(np.asarray(self.arrays["mask"][off + np.asarray(idx)]), axis=2)

    def boxes(self, rel: str, idx) -> np.ndarray:
        off = int(self.index.at[self.row[rel], "offset"])
        return np.asarray(self.arrays["boxes"][off + np.asarray(idx)])

    def background(self, session: str) -> np.ndarray:
        rows = self.index.loc[self.index["session"] == session, "bg_row"]
        return np.asarray(self.backgrounds[int(rows.iloc[0])])
