"""Frozen evaluation splits: a locked stress test plus grouped, stratified folds.

splits.json is written once in Phase 2, committed, and only read afterwards.
For seed s and fold k:  test = fold k,  validation = fold (k + 1) % n_splits,
train = every other development clip. The stress test is never used before
the final evaluation (Phase 6).
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

PROTOCOL = "for fold k: test = fold k, validation = fold (k + 1) % n_splits, train = the other folds"


def make_splits(clips: pd.DataFrame, stress_mask: pd.Series, group_col: str = "session",
                n_splits: int = 5, seeds=(0, 1, 2)) -> dict:
    """Assign every development clip to a fold, for each seed. Groups never straddle folds."""
    dev = clips[~stress_mask.astype(bool)].reset_index(drop=True)
    groups = dev[group_col].astype(str)
    if groups.nunique() < n_splits:
        raise ValueError(f"Only {groups.nunique()} groups in '{group_col}' for {n_splits} folds.")
    folds = {}
    for seed in seeds:
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        assignment = np.empty(len(dev), dtype=int)
        for k, (_, test_idx) in enumerate(sgkf.split(np.zeros(len(dev)), dev["label"], groups)):
            assignment[test_idx] = k
        folds[str(seed)] = dict(zip(dev["rel_path"], assignment.tolist()))
    return {
        "version": 1,
        "created": dt.date.today().isoformat(),
        "group_by": group_col,
        "n_splits": n_splits,
        "seeds": [int(s) for s in seeds],
        "protocol": PROTOCOL,
        "stress_test": sorted(clips.loc[stress_mask.astype(bool), "rel_path"]),
        "folds": folds,
    }


def save_splits(splits: dict, path: str | Path) -> None:
    Path(path).write_text(json.dumps(splits, indent=1, sort_keys=False))


def load_splits(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def get_fold(splits: dict, seed: int, k: int) -> dict[str, list[str]]:
    """rel_paths of train / val / test for one fold of one seed."""
    n = splits["n_splits"]
    assignment = splits["folds"][str(seed)]
    val_k = (k + 1) % n
    out = {"train": [], "val": [], "test": []}
    for rel, fold in assignment.items():
        out["test" if fold == k else "val" if fold == val_k else "train"].append(rel)
    return out


def fold_summary(splits: dict, clips: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Clips, normal / shoplifting counts and groups per fold, to check the balance."""
    label = clips.set_index("rel_path")["label"]
    group = clips.set_index("rel_path")[splits["group_by"]]
    rows = []
    assignment = pd.Series(splits["folds"][str(seed)])
    for k in range(splits["n_splits"]):
        rels = assignment.index[assignment == k]
        rows.append({"fold": k, "clips": len(rels), "normal": int((label[rels] == 0).sum()),
                     "shoplifting": int((label[rels] == 1).sum()), "groups": group[rels].nunique()})
    stress = splits["stress_test"]
    rows.append({"fold": "stress test", "clips": len(stress), "normal": int((label[stress] == 0).sum()),
                 "shoplifting": int((label[stress] == 1).sum()), "groups": group[stress].nunique()})
    return pd.DataFrame(rows)
