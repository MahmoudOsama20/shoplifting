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


def pooled_summary(preds: pd.DataFrame, sessions: pd.Series, by=("model", "view"), n_boot: int = 1000,
                   seed: int = 0) -> pd.DataFrame:
    """Out-of-fold results pooled over the 5 test folds (Phase 4c onwards).

    A test fold holds only 5-6 recording sessions, so per-fold ROC-AUC swings by
    ±0.15. Every development clip is in exactly one test fold per seed, so pooling
    the test predictions of the 5 folds scores each model on all ~485 clips at once.

    preds: rows of predictions.csv with columns run, seed, rel_path, label, logit,
           role, probe, plus the `by` columns.
    sessions: rel_path -> recording session, for the bootstrap.
    Per seed: pooled ROC-AUC, and balanced accuracy / F1 at the threshold chosen on
    the pooled validation predictions. Across seeds: mean ± std, and a 95% interval
    from resampling whole sessions on the seed-averaged clip logits.
    """
    by = list(by)
    p = preds[preds["probe"] == "none"].copy()
    p["session"] = p["rel_path"].map(sessions)
    rng = np.random.default_rng(seed)
    rows = []
    for key, g in p.groupby(by, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        per_seed = []
        for s, gs in g.groupby("seed"):
            test, val = gs[gs["role"] == "test"], gs[gs["role"] == "val"]
            thr = choose_threshold(val["label"], val["logit"])
            m = binary_metrics(test["label"], test["logit"], thr)
            per_seed.append({"seed": s, "auc": m["roc_auc"], "bal": m["balanced_accuracy"], "f1": m["f1"]})
        ps = pd.DataFrame(per_seed)
        clip = (g[g["role"] == "test"].groupby("rel_path")
                .agg(label=("label", "first"), logit=("logit", "mean"), session=("session", "first")))
        groups = [d for _, d in clip.groupby("session")]
        boots = []
        for _ in range(n_boot):
            b = pd.concat([groups[i] for i in rng.integers(0, len(groups), len(groups))])
            if b["label"].nunique() == 2:
                boots.append(roc_auc_score(b["label"], b["logit"]))
        rows.append({**dict(zip(by, key)), "seeds": len(ps), "clips": len(clip), "sessions": len(groups),
                     "pooled_auc_mean": round(ps["auc"].mean(), 3),
                     "pooled_auc_std": round(ps["auc"].std(ddof=1), 3) if len(ps) > 1 else float("nan"),
                     "seed_avg_auc": round(roc_auc_score(clip["label"], clip["logit"]), 3),
                     "ci95_low": round(float(np.percentile(boots, 2.5)), 3),
                     "ci95_high": round(float(np.percentile(boots, 97.5)), 3),
                     "balanced_accuracy_mean": round(ps["bal"].mean(), 3), "f1_mean": round(ps["f1"].mean(), 3)})
    return pd.DataFrame(rows)
