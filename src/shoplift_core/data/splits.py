"""Frozen evaluation splits: a locked stress test plus grouped folds.

splits.json (version 1) is written once in Phase 2, committed, and only read afterwards.
For seed s and fold k:  test = fold k,  validation = fold (k + 1) % n_splits,
train = every other development clip.

splits_v2.json (version 2, Phase 4d) fixes a leak in version 1: Phase 2 cut every
continuous recording into 10-minute sessions, and neighbouring pieces of one recording
(same actors, outfits and light, seconds apart) landed in different folds. Version 2
groups by *recording* (sessions less than `gap_s` apart in the same block are merged)
and uses leave-one-recording-out: test = recording k, no validation set, train = the
other recordings. The fold assignment is the same for every seed; the seeds only change
the training randomness.

splits_v3.json (version 3, Phase 4e) fixes a flaw of version 2: every held-out recording
holds one class, so ROC-AUC had to compare the scores of different fold models, and the
held-out class decides the training class mix, which shifts each model's scores. In
version 3 every test fold is one normal and one shoplifting recording, so each model is
scored on its own predictions only. Each seed is one pairing (a Latin square), so every
normal-shoplifting pair is tested exactly once across the seeds.

All versions share the same locked stress test, never used before Phase 6.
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


PROTOCOL_V2 = "leave one recording out: test = fold k, no validation, train = the other folds"


def recordings(clips: pd.DataFrame, gap_s: float = 180.0) -> pd.Series:
    """rel_path -> recording id ('R01', ...): sessions of one block less than gap_s apart are one recording."""
    ss = (clips.groupby("session").agg(block=("block", "first"), start=("start_s", "min"), end=("end_s", "max"))
          .sort_values("start"))
    new = ~((ss["block"] == ss["block"].shift()) & ((ss["start"] - ss["end"].shift()) < gap_s))
    rec = pd.Series([f"R{i:02d}" for i in new.cumsum()], index=ss.index)
    return clips.set_index("rel_path")["session"].map(rec)


def make_recording_splits(clips: pd.DataFrame, stress: list[str], gap_s: float = 180.0, seeds=(0, 1, 2)) -> dict:
    """Version 2: one fold per development recording (leave-one-recording-out), no validation."""
    stress = set(stress)
    dev = clips[~clips["rel_path"].isin(stress)]
    rec = recordings(dev, gap_s)
    order = (dev.assign(rec=dev["rel_path"].map(rec)).groupby("rec")["start_s"].min().sort_values().index)
    fold_of = {r: k for k, r in enumerate(order)}
    assignment = {rel: fold_of[r] for rel, r in rec.items()}
    return {
        "version": 2,
        "created": dt.date.today().isoformat(),
        "group_by": "recording",
        "n_splits": len(order),
        "validation": False,
        "seeds": [int(s) for s in seeds],
        "protocol": PROTOCOL_V2,
        "settings": {"recording_gap_s": gap_s},
        "recordings": {r: {"fold": fold_of[r], "label": int(dev.loc[dev["rel_path"].map(rec) == r, "label"].iloc[0]),
                           "clips": int((rec == r).sum()),
                           "sessions": sorted(dev.loc[dev["rel_path"].map(rec) == r, "session"].unique().tolist())}
                       for r in order},
        "groups": {rel: r for rel, r in rec.items()},
        "stress_test": sorted(stress),
        "folds": {str(s): assignment for s in seeds},
    }


PROTOCOL_V3 = ("paired recordings: test = fold k (one normal + one shoplifting recording), no validation, "
               "train = the other folds; seed s = pairing s")


def make_paired_splits(v2: dict, normal_units: list[list[str]], shop_units: list[list[str]]) -> dict:
    """Version 3 from version 2: test folds pair one normal unit with one shoplifting unit.

    A unit is one or more recordings of v2 (a tiny recording can be joined to another).
    With n normal and n shoplifting units, seed s tests pairs (normal i, shoplifting (i + s) % n),
    i = 0..n-1, so over n seeds every normal-shoplifting pair is a test fold exactly once.
    """
    n = len(normal_units)
    if len(shop_units) != n:
        raise ValueError("need as many normal units as shoplifting units")
    recs = v2["recordings"]
    for units, lab in ((normal_units, 0), (shop_units, 1)):
        for u in units:
            for r in u:
                if recs[r]["label"] != lab:
                    raise ValueError(f"{r} is not class {lab}")
    used = [r for u in normal_units + shop_units for r in u]
    if sorted(used) != sorted(recs) or len(set(used)) != len(used):
        raise ValueError("every v2 recording must be in exactly one unit")
    groups = v2["groups"]
    folds, pairs = {}, {}
    for s in range(n):
        fold_of = {}
        for i in range(n):
            for r in normal_units[i] + shop_units[(i + s) % n]:
                fold_of[r] = i
        folds[str(s)] = {rel: fold_of[r] for rel, r in groups.items()}
        pairs[str(s)] = {str(i): {"normal": normal_units[i], "shoplifting": shop_units[(i + s) % n]} for i in range(n)}
    return {
        "version": 3,
        "created": dt.date.today().isoformat(),
        "group_by": "recording",
        "n_splits": n,
        "validation": False,
        "test_has_both_classes": True,
        "seeds": list(range(n)),
        "protocol": PROTOCOL_V3,
        "settings": {**v2.get("settings", {}), "from": "splits_v2.json",
                     "normal_units": normal_units, "shoplifting_units": shop_units},
        "pairs": pairs,
        "recordings": recs,
        "groups": groups,
        "stress_test": v2["stress_test"],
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
    val_k = (k + 1) % n if splits.get("validation", True) else None
    out = {"train": [], "val": [], "test": []}
    for rel, fold in assignment.items():
        out["test" if fold == k else "val" if fold == val_k else "train"].append(rel)
    return out


def fold_summary(splits: dict, clips: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Clips, normal / shoplifting counts and groups per fold, to check the balance."""
    label = clips.set_index("rel_path")["label"]
    group = (pd.Series(splits["groups"]) if "groups" in splits else clips.set_index("rel_path")[splits["group_by"]])
    group = group.reindex(clips["rel_path"]).fillna(clips.set_index("rel_path")["session"])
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
