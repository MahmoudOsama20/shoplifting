"""Phase 2 audit: per-clip metadata, burned-in clock times and 'empty shop' features.

One sequential decode per clip collects everything:
* container facts: frame count, fps, size, codec, bitrate;
* the clock on the first and last frame, read with Tesseract;
* a person-free "empty shop" image: the median of 12 frames, clock masked,
  shrunk to 44x36 grey. It feeds the shortcut baseline that proves the
  background alone predicts the label;
* the colours of whatever moves (the person): an HSV histogram of the pixels
  that differ from that median. It feeds the baseline that tests whether
  clothing alone predicts the label;
* where things move: the share of sampled frames in which each cell of a 44x36
  grid differs from the median (the per-class motion maps of the EDA).
File hashes (exact duplicates) are computed separately, for all files.
"""

from __future__ import annotations

import hashlib
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .video import REF_HEIGHT, REF_WIDTH, mask_overlays, uniform_indices

TIME_BOX = (585, 27, 692, 51)            # x0, y0, x1, y1 of "HH:MM:SS" at 704x576
OCR_THRESHOLDS = (170, 150, 190, 130, 210)
OCR_CONFIG = "--psm 7 -c tessedit_char_whitelist=0123456789:"
BG_SIZE = (44, 36)                       # (width, height) of the empty-shop feature
BG_FRAMES = 12
SMALL_SIZE = (176, 144)                  # (width, height) of the frames used for both features
FG_THRESHOLD = 45                        # summed |BGR - median| above which a pixel counts as moving
COLOUR_BINS = (12, 4, 4)                 # H, S, V bins of the person-colour histogram
TAIL_MARGIN = 30                         # frames retrieved near the end to catch the true last frame
DURATION_TOLERANCE_S = 2.5               # allowed gap between clock span and frame-count duration


# ----------------------------------------------------------------------------- clock

def parse_clock(text: str) -> int | None:
    """'08:50:39' (colons optional) -> seconds after midnight; None if not a valid time."""
    digits = re.sub(r"\D", "", text or "")
    if len(digits) != 6:
        return None
    h, m, s = int(digits[:2]), int(digits[2:4]), int(digits[4:])
    if h > 23 or m > 59 or s > 59:
        return None
    return h * 3600 + m * 60 + s


def seconds_to_clock(seconds: float | int | None) -> str:
    if seconds is None or (isinstance(seconds, float) and np.isnan(seconds)):
        return ""
    s = int(round(seconds))
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def clock_crop(frame: np.ndarray) -> np.ndarray:
    """The HH:MM:SS part of the burned-in clock, from an unmasked BGR frame."""
    h, w = frame.shape[:2]
    sx, sy = w / REF_WIDTH, h / REF_HEIGHT
    x0, y0, x1, y1 = TIME_BOX
    return frame[int(y0 * sy):int(y1 * sy), int(x0 * sx):int(x1 * sx)]


def read_clock(frame: np.ndarray) -> int | None:
    """Read the clock of one unmasked BGR frame; tries several thresholds."""
    import pytesseract  # imported here so the rest of the module works without it

    gray = cv2.cvtColor(clock_crop(frame), cv2.COLOR_BGR2GRAY)
    big = cv2.resize(gray, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    for threshold in OCR_THRESHOLDS:
        bw = np.where(big > threshold, 0, 255).astype(np.uint8)   # white digits -> black on white
        bw = cv2.copyMakeBorder(bw, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
        seconds = parse_clock(pytesseract.image_to_string(bw, config=OCR_CONFIG))
        if seconds is not None:
            return seconds
    return None


# ----------------------------------------------------------------------------- files

def md5_file(path: str | Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def fourcc_to_str(value: float) -> str:
    v = int(value)
    return "".join(chr((v >> (8 * i)) & 0xFF) for i in range(4)).strip("\x00 ").lower()


def codec_name(fourcc: str) -> str:
    if fourcc in {"avc1", "h264", "x264"}:
        return "h264"
    if fourcc in {"mp4v", "xvid", "divx", "fmp4"}:
        return "mpeg4"
    return fourcc or "unknown"


# ----------------------------------------------------------------------------- what moves

def moving_masks(frames: np.ndarray, median: np.ndarray) -> np.ndarray:
    """Pixels that differ from the clip's median frame: (n, h, w) bool.

    frames: (n, h, w, 3) BGR uint8 with the overlays masked; median: (h, w, 3).
    The masked overlay boxes are identical in every frame, so they never move.
    """
    diff = np.abs(frames.astype(np.int16) - median.astype(np.int16)).sum(axis=3)
    kernel = np.ones((3, 3), np.uint8)
    return np.stack([cv2.morphologyEx((d > FG_THRESHOLD).astype(np.uint8), cv2.MORPH_OPEN, kernel)
                     for d in diff]).astype(bool)


def person_colour_histogram(frames: np.ndarray, moving: np.ndarray) -> np.ndarray:
    """Normalised HSV histogram of the moving pixels (zeros if almost nothing moved)."""
    hist = np.zeros(int(np.prod(COLOUR_BINS)), np.float32)
    if moving.sum() >= 50:
        hsv = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2HSV) for f in frames])[moving]
        h, _ = np.histogramdd(hsv.astype(np.float32), bins=COLOUR_BINS, range=((0, 180), (0, 256), (0, 256)))
        hist = (h.ravel() / h.sum()).astype(np.float32)
    return hist


# ----------------------------------------------------------------------------- one clip

def scan_clip(path: str | Path, read_clock_text: bool = True) -> dict:
    """Decode a clip once and return its audit facts.

    'bg' (empty shop, 1584 values), 'colour' (person colours, 192 values) and
    'motion' (share of frames in which each cell moved, 1584 values) are float32
    vectors; everything else is a column of clips.csv.
    """
    path = Path(path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {path}")
    reported = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = fourcc_to_str(cap.get(cv2.CAP_PROP_FOURCC))

    bg_idx = set(int(i) for i in uniform_indices(max(reported, 1), BG_FRAMES))
    tail_idx = set(range(max(0, reported - TAIL_MARGIN), reported + TAIL_MARGIN))
    wanted = bg_idx | tail_idx | {0}

    first = last = None
    last_idx = -1
    bg_frames = []
    decoded = 0
    while cap.grab():
        i = decoded
        decoded += 1
        if i not in wanted:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            continue
        if i == 0:
            first = frame.copy()
        if i in bg_idx:
            small = cv2.resize(frame, SMALL_SIZE, interpolation=cv2.INTER_AREA)
            bg_frames.append(mask_overlays(small))
        last, last_idx = frame, i
    cap.release()
    if first is None or last is None:
        raise IOError(f"No frames could be decoded from: {path}")

    duration = decoded / fps if fps > 0 else float("nan")
    start_s = read_clock(first) if read_clock_text else None
    end_s = read_clock(last) if read_clock_text else None
    stack = np.stack(bg_frames)
    median = np.median(stack, axis=0).astype(np.uint8)
    grey = cv2.cvtColor(median, cv2.COLOR_BGR2GRAY)
    bg = cv2.resize(grey, BG_SIZE, interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    moving = moving_masks(stack, median)
    colour = person_colour_histogram(stack, moving)
    motion = cv2.resize(moving.mean(axis=0).astype(np.float32), BG_SIZE, interpolation=cv2.INTER_AREA).ravel()

    return {
        "frames_reported": reported,
        "frames_decoded": decoded,
        "last_frame_seen": last_idx == decoded - 1,
        "fps": round(fps, 3),
        "width": width,
        "height": height,
        "fourcc": fourcc,
        "codec": codec_name(fourcc),
        "duration_s": round(duration, 3),
        "size_bytes": path.stat().st_size,
        "bitrate_kbps": round(path.stat().st_size * 8 / duration / 1000, 1) if duration > 0 else float("nan"),
        "moving_fraction": round(float(moving.mean()), 4),
        "ocr_start_s": start_s,
        "ocr_end_s": end_s,
        "bg": bg,
        "colour": colour,
        "motion": motion,
    }


def reconcile_clock(start_s, end_s, duration_s) -> tuple[float, float, str]:
    """Combine the two clock readings with the frame-count duration.

    Returns (start_s, end_s, source) where source is
    'both'     the two readings agree with the duration;
    'start' / 'end'  only one reading worked, the other end is derived;
    'conflict' both read but disagree: the start is kept, review the clip;
    'none'     no usable reading: give the clip a manual time.
    """
    has_start = start_s is not None and not pd.isna(start_s)
    has_end = end_s is not None and not pd.isna(end_s)
    if has_start and has_end:
        if abs((end_s - start_s) - duration_s) <= DURATION_TOLERANCE_S:
            return float(start_s), float(end_s), "both"
        return float(start_s), float(start_s + duration_s), "conflict"
    if has_start:
        return float(start_s), float(start_s + duration_s), "start"
    if has_end:
        return float(end_s - duration_s), float(end_s), "end"
    return float("nan"), float("nan"), "none"


# ----------------------------------------------------------------------------- all clips

def _scan_one(args):
    root, rel = args
    try:
        return rel, scan_clip(Path(root) / rel), ""
    except Exception as e:  # keep going; the failure is reported per clip
        return rel, None, f"{type(e).__name__}: {e}"


def audit_clips(clips: pd.DataFrame, root: str | Path, workers: int = 4) -> tuple[pd.DataFrame, dict]:
    """Scan every clip in `clips` (use unique_clips(...)); one decode per clip.

    Returns (table, features). `table` is `clips` plus the scan columns, with the
    raw clock readings in ocr_start_s / ocr_end_s; call resolve_clock() next.
    features = {"empty_shop": (n, 1584), "person_colour": (n, 192),
    "motion": (n, 1584)} float32 matrices, rows in the order of `table`
    (NaN rows for clips that failed to decode).
    """
    jobs = [(str(root), rel) for rel in clips["rel_path"]]
    results = {}
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for rel, info, err in pool.map(_scan_one, jobs, chunksize=4):
                results[rel] = (info, err)
    else:
        for job in jobs:
            rel, info, err = _scan_one(job)
            results[rel] = (info, err)

    rows, feats = [], {"empty_shop": [], "person_colour": [], "motion": []}
    sizes = {"empty_shop": BG_SIZE[0] * BG_SIZE[1], "person_colour": int(np.prod(COLOUR_BINS)),
             "motion": BG_SIZE[0] * BG_SIZE[1]}
    for _, clip in clips.iterrows():
        info, err = results[clip["rel_path"]]
        row = clip.to_dict()
        if info is None:
            row.update({"scan_error": err, "ocr_start_s": None, "ocr_end_s": None, "duration_s": np.nan})
            for key, n in sizes.items():
                feats[key].append(np.full(n, np.nan, np.float32))
        else:
            feats["empty_shop"].append(info.pop("bg"))
            feats["person_colour"].append(info.pop("colour"))
            feats["motion"].append(info.pop("motion"))
            row.update(info)
            row["scan_error"] = ""
        rows.append(row)
    return pd.DataFrame(rows), {key: np.stack(v) for key, v in feats.items()}


def resolve_clock(table: pd.DataFrame, manual_clock: dict[str, tuple[str, str]] | None = None) -> pd.DataFrame:
    """Turn the clock readings into start_s, end_s, clock_source, clock_start and clock_end.

    `manual_clock` maps rel_path -> ("HH:MM:SS", "HH:MM:SS") for clips whose clock
    could not be read (either value may be ""); manual times replace the OCR.
    """
    manual_clock = manual_clock or {}
    unknown = set(manual_clock) - set(table["rel_path"])
    if unknown:
        raise KeyError(f"MANUAL_CLOCK names clips that are not in the table: {sorted(unknown)[:5]}")
    out = table.copy()
    cols = {"start_s": [], "end_s": [], "clock_source": [], "clock_manual": []}
    for rel, a, b, dur in zip(out["rel_path"], out["ocr_start_s"], out["ocr_end_s"], out["duration_s"]):
        manual = rel in manual_clock
        if manual:
            a, b = (parse_clock(x) for x in manual_clock[rel])
        if pd.isna(dur):
            start, end, source = float("nan"), float("nan"), "none"
        else:
            start, end, source = reconcile_clock(a, b, dur)
        for key, value in zip(cols, (start, end, source, manual)):
            cols[key].append(value)
    for key, values in cols.items():
        out[key] = values
    out["clock_start"] = out["start_s"].map(seconds_to_clock)
    out["clock_end"] = out["end_s"].map(seconds_to_clock)
    return out


def hash_files(index: pd.DataFrame, root: str | Path, workers: int = 4) -> pd.Series:
    """MD5 of every file in the index (rel_path -> hex digest)."""
    paths = [str(Path(root) / rel) for rel in index["rel_path"]]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            digests = list(pool.map(md5_file, paths, chunksize=8))
    else:
        digests = [md5_file(p) for p in paths]
    return pd.Series(digests, index=index["rel_path"].to_list(), name="md5")


def duplicate_check(index: pd.DataFrame, md5: pd.Series) -> tuple[pd.DataFrame, dict]:
    """Groups of byte-identical files, and the three facts Phase 2 must confirm.

    flagged_copies_identical: every file flagged as a copy by its name (..._1.mp4)
        has the same bytes as its original;
    unflagged_identical: identical files that the name rule did not catch;
    cross_class_identical: identical files that sit in both class folders.
    """
    df = index.assign(md5=index["rel_path"].map(md5))
    groups = df[df.duplicated("md5", keep=False)].sort_values(["md5", "rel_path"])
    by_rel = df.set_index("rel_path")["md5"]
    flagged = df[df["is_duplicate"]]
    flagged_ok = bool((flagged["rel_path"].map(by_rel) == flagged["duplicate_of"].map(by_rel)).all())
    unflagged = 0
    for _, g in groups.groupby("md5"):
        unflagged += max(0, int((~g["is_duplicate"]).sum()) - 1)
    cross = int(groups.groupby("md5")["label"].nunique().gt(1).sum())
    facts = {"identical_groups": int(groups["md5"].nunique()), "flagged_copies": int(len(flagged)),
             "flagged_copies_identical": flagged_ok, "unflagged_identical": unflagged,
             "cross_class_identical": cross}
    return groups[["md5", "rel_path", "label_name", "is_duplicate", "duplicate_of", "size_bytes"]], facts
