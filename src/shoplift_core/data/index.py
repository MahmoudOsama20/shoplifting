"""Build a table of every clip in the dataset.

Known facts this module encodes (see the project plan):
* The folder holds 855 MP4 files: 531 in 'non shop lifters', 324 in 'shop lifters'.
* The 218 files 'non shop lifters/shop_lifter_n_K_1.mp4' are exact copies of
  'shop_lifter_n_K.mp4'. They are flagged here and dropped by unique_clips(),
  leaving 637 clips: 313 normal and 324 shoplifting.
* File-name families (the part before the trailing number) are NOT recording
  sessions. Sessions come from the burned-in clock in Phase 2.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from ..paths import CLASS_DIRS, LABEL_NAMES

DUPLICATE_RE = re.compile(r"^(?P<original>shop_lifter_n_\d+)_1\.mp4$", re.IGNORECASE)
NAME_RE = re.compile(r"^(?P<family>.+?)_(?P<number>\d+)(?:_1)?\.mp4$", re.IGNORECASE)

COLUMNS = [
    "clip_id", "rel_path", "label", "label_name", "family", "family_key",
    "number", "is_duplicate", "duplicate_of", "size_bytes",
]


def build_index(root: str | Path) -> pd.DataFrame:
    """One row per MP4 file under the two class folders of `root`."""
    root = Path(root)
    rows = []
    for class_dir, label in CLASS_DIRS.items():
        folder = root / class_dir
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing class folder: {folder}")
        files = sorted(f for f in folder.iterdir() if f.is_file() and f.suffix.lower() == ".mp4")
        names = {f.name for f in files}
        for f in files:
            m = NAME_RE.match(f.name)
            family = m.group("family") if m else f.stem
            number = int(m.group("number")) if m else -1
            dup = DUPLICATE_RE.match(f.name) if label == 0 else None
            original = f"{dup.group('original')}.mp4" if dup else ""
            is_dup = bool(dup) and original in names   # only a copy if the original is there
            label_name = LABEL_NAMES[label]
            rows.append({
                "clip_id": f"{label_name}/{f.stem}",
                "rel_path": f"{class_dir}/{f.name}",
                "label": label,
                "label_name": label_name,
                "family": family,
                "family_key": f"{label_name}/{family}",
                "number": number,
                "is_duplicate": is_dup,
                "duplicate_of": f"{class_dir}/{original}" if is_dup else "",
                "size_bytes": f.stat().st_size,
            })
    return pd.DataFrame(rows, columns=COLUMNS)


def unique_clips(index: pd.DataFrame) -> pd.DataFrame:
    """Drop the exact-copy files; keep one row per real clip."""
    return index[~index["is_duplicate"]].reset_index(drop=True)


def summarize(index: pd.DataFrame) -> dict:
    """Counts worth printing (and checking) after indexing."""
    uniq = unique_clips(index)
    return {
        "files": int(len(index)),
        "duplicate_copies": int(index["is_duplicate"].sum()),
        "unique_clips": int(len(uniq)),
        "unique_by_class": {k: int(v) for k, v in uniq["label_name"].value_counts().sort_index().items()},
        "unique_by_family": {k: int(v) for k, v in uniq["family_key"].value_counts().sort_index().items()},
    }
