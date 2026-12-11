"""Clip-level metrics and threshold choice (NumPy / scikit-learn only)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, precision_score, recall_score, roc_auc_score


def choose_threshold(y, logit) -> float:
    """Logit threshold that maximises balanced accuracy (chosen on validation clips only)."""
    y, z = np.asarray(y), np.asarray(logit, float)
    if len(np.unique(y)) < 2:
        return 0.0
    cands = np.unique(z)
    cands = np.concatenate([[cands[0] - 1e-6], (cands[:-1] + cands[1:]) / 2, [cands[-1] + 1e-6]])
    scores = [balanced_accuracy_score(y, z > c) for c in cands]
    best = np.flatnonzero(np.isclose(scores, max(scores)))
    return float(cands[best[len(best) // 2]])          # middle of the best plateau


def binary_metrics(y, logit, threshold: float = 0.0) -> dict:
    y, z = np.asarray(y).astype(int), np.asarray(logit, float)
    pred = (z > threshold).astype(int)
    two = len(np.unique(y)) == 2
    return {
        "n": int(len(y)),
        "roc_auc": float(roc_auc_score(y, z)) if two else float("nan"),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)) if two else float("nan"),
        "accuracy": float((pred == y).mean()),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
    }


def summarize_runs(results: pd.DataFrame, by=("model", "view", "background"),
                   cols=("roc_auc", "balanced_accuracy", "f1", "background_auc", "swap_auc")) -> pd.DataFrame:
    """Mean ± std over folds and seeds, one row per model and view."""
    cols = [c for c in cols if c in results.columns]
    by = [b for b in by if b in results.columns]
    g = results.groupby(list(by))
    out = g[cols].agg(["mean", "std"]).round(3)
    out.columns = [f"{c}_{s}" for c, s in out.columns]
    out.insert(0, "runs", g.size())
    return out.reset_index()
