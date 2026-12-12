"""Phase 6: the locked stress test, used once.

The stress test holds two whole blocks never touched before: B2, shoplifting filmed in
the *morning* (10:50-11:34, 44 clips, sessions S11-S14), and B3, normal clips filmed
around midday (12:14-13:20, 108 clips, S15-S22). Every development normal recording but
one is from the morning and every development shoplifting recording from the afternoon,
so a model that learned the time of day scores *below* 0.5 here.

The finalists and controls are fixed in data/phase6_finalists.json before any stress
prediction exists; this module only trains them on all development clips and scores them.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .metrics import binary_metrics


def load_finalists(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def final_splits(splits: dict, seeds=(0, 1, 2)) -> dict:
    """Train on every development clip, test on the stress test: fold 0 = stress, fold 1 = development."""
    dev = sorted(splits["folds"][str(splits.get("seeds", [0])[0])])
    stress = sorted(splits["stress_test"])
    if set(dev) & set(stress):
        raise ValueError("development and stress clips overlap")
    assignment = {**{r: 1 for r in dev}, **{r: 0 for r in stress}}
    return {"version": "final", "n_splits": 2, "validation": False, "group_by": "recording",
            "protocol": "train = all development clips (fold 1), test = the locked stress test (fold 0)",
            "stress_test": stress, "folds": {str(s): assignment for s in seeds}}


def combine(preds: pd.DataFrame, members, name: str) -> pd.DataFrame:
    """One score per stress clip: the seed-mean logit of a single member, or for several
    members the mean of their seed-mean logits standardised over the stress clips."""
    cols = []
    for stream, head in members:
        p = preds[(preds["stream"] == stream) & (preds["head"] == head)]
        if p.empty:
            raise KeyError(f"no predictions for {stream} / {head}")
        m = p.groupby("rel_path").agg(label=("label", "first"), logit=("logit", "mean"))
        if len(members) > 1:
            m["logit"] = (m["logit"] - m["logit"].mean()) / (m["logit"].std() or 1.0)
        cols.append(m)
    label = cols[0]["label"]
    logit = pd.concat([c["logit"] for c in cols], axis=1).mean(axis=1)
    return pd.DataFrame({"name": name, "rel_path": label.index, "label": label.to_numpy(),
                         "logit": logit.reindex(label.index).to_numpy()})


def stress_metrics(scores: pd.DataFrame, sessions: pd.Series, n_boot: int = 2000, seed: int = 0,
                   exclude: set | None = None) -> dict:
    """ROC-AUC, balanced accuracy at logit 0, and a 95% interval from resampling whole
    sessions within each class (the stress test has 4 shoplifting and 8 normal sessions,
    pieces of only two recordings, so even this interval is on the optimistic side)."""
    s = scores if exclude is None else scores[~scores["rel_path"].isin(exclude)]
    y, z = s["label"].to_numpy(), s["logit"].to_numpy()
    m = binary_metrics(y, z, 0.0)
    ses = s["rel_path"].map(sessions).to_numpy()
    by_class = {c: [np.flatnonzero(ses == x) for x in np.unique(ses[y == c])] for c in (0, 1)}
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = np.concatenate([g[i] for c in (0, 1) for g in [by_class[c]]
                              for i in rng.integers(0, len(by_class[c]), len(by_class[c]))])
        boots.append(roc_auc_score(y[idx], z[idx]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"clips": len(s), "roc_auc": round(m["roc_auc"], 3), "ci95_low": round(float(lo), 3),
            "ci95_high": round(float(hi), 3), "balanced_accuracy": round(m["balanced_accuracy"], 3),
            "recall_shoplifting": round(m["recall"], 3),
            "specificity": round(float(((z <= 0) & (y == 0)).sum() / max(1, (y == 0).sum())), 3)}


def per_seed_auc(preds: pd.DataFrame, members) -> list[float]:
    """Stress ROC-AUC of each seed separately (single-member entries only)."""
    if len(members) != 1:
        return []
    stream, head = members[0]
    p = preds[(preds["stream"] == stream) & (preds["head"] == head)]
    return [round(roc_auc_score(g["label"], g["logit"]), 3) for _, g in p.groupby("seed")]


def errors(scores: pd.DataFrame, clips: pd.DataFrame, top: int = 10) -> pd.DataFrame:
    """The most confident mistakes at logit 0: clip, class, session, clock time, score."""
    info = clips.set_index("rel_path")[["session", "block", "start_s"]]
    s = scores.join(info, on="rel_path")
    wrong = s[(s["logit"] > 0).astype(int) != s["label"]].copy()
    wrong["confidence"] = wrong["logit"].abs()
    wrong["clock"] = pd.to_datetime(wrong["start_s"], unit="s").dt.strftime("%H:%M:%S")
    wrong["kind"] = np.where(wrong["label"] == 1, "missed theft", "false alarm")
    return (wrong.sort_values("confidence", ascending=False)
            [["name", "kind", "rel_path", "session", "clock", "logit"]].head(top).reset_index(drop=True))
