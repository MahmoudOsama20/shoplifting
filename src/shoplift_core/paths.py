"""Locate the dataset on Kaggle or on a local disk."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

# Folder name -> label. 1 = shoplifting, 0 = normal.
CLASS_DIRS = {"shop lifters": 1, "non shop lifters": 0}
LABEL_NAMES = {1: "shoplifting", 0: "normal"}

DEFAULT_SEARCH_ROOTS = ("/kaggle/input",)


def is_data_root(path: Path) -> bool:
    """True if `path` holds both class folders."""
    return all((path / name).is_dir() for name in CLASS_DIRS)


def find_data_root(search_roots: Iterable[str | Path] | None = None, max_depth: int = 6) -> Path:
    """Return the folder that contains 'shop lifters' and 'non shop lifters'.

    Order of search: the SHOPLIFT_DATA_ROOT environment variable, then each
    search root (default /kaggle/input), breadth first, up to `max_depth`
    levels down. The Kaggle dataset slug therefore never has to be typed.
    (Kaggle mounts datasets at /kaggle/input/datasets/<owner>/<slug>/..., so the
    class folders sit 4 levels down; the default depth leaves room to spare.)
    """
    roots: list[Path] = []
    env = os.environ.get("SHOPLIFT_DATA_ROOT")
    if env:
        roots.append(Path(env))
    roots += [Path(r) for r in (search_roots or DEFAULT_SEARCH_ROOTS)]

    for root in roots:
        if not root.is_dir():
            continue
        if is_data_root(root):
            return root
        frontier = [root]
        for _ in range(max_depth):
            next_level: list[Path] = []
            for folder in frontier:
                try:
                    children = sorted(c for c in folder.iterdir() if c.is_dir())
                except (PermissionError, OSError):
                    continue
                for child in children:
                    if is_data_root(child):
                        return child
                    if child.name not in CLASS_DIRS:
                        next_level.append(child)
            frontier = next_level

    searched = ", ".join(str(r) for r in roots) or "(nothing)"
    raise FileNotFoundError(
        "Could not find a folder with 'shop lifters' and 'non shop lifters'. "
        f"Searched: {searched}. On Kaggle, add the dataset as an input; "
        "elsewhere, set SHOPLIFT_DATA_ROOT to the folder that holds the two class folders."
    )


def find_cache_dir(search_roots=("/kaggle/input", "/kaggle/working"), max_depth: int = 6) -> Path:
    """The Phase 3 clip cache: a folder holding meta.json and tube.npy.

    SHOPLIFT_CACHE_DIR wins; otherwise the attached notebook output is searched.
    """
    env = os.environ.get("SHOPLIFT_CACHE_DIR")
    if env:
        return Path(env)
    for root in search_roots:
        root = Path(root)
        if not root.exists():
            continue
        frontier = [(root, 0)]
        while frontier:
            d, depth = frontier.pop(0)
            if (d / "meta.json").exists() and (d / "tube.npy").exists():
                return d
            if depth < max_depth:
                try:
                    frontier += [(c, depth + 1) for c in sorted(d.iterdir()) if c.is_dir()]
                except OSError:
                    pass
    raise FileNotFoundError("No Phase 3 cache found. Add Input -> Notebook Output Files -> your Phase 3 notebook "
                            "(the saved version), or set SHOPLIFT_CACHE_DIR.")
