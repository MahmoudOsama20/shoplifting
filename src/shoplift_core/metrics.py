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
                   seed: int = 0, groups: pd.Series | None = None) -> pd.DataFrame:
    """Out-of-fold results pooled over the 5 test folds (Phase 4c onwards).

    A test fold holds only 5-6 recording sessions, so per-fold ROC-AUC swings by
    ±0.15. Every development clip is in exactly one test fold per seed, so pooling
    the test predictions of the 5 folds scores each model on all ~485 clips at once.

    preds: rows of predictions.csv with columns run, seed, rel_path, label, logit,
           role, probe, plus the `by` columns.
    sessions: rel_path -> recording session, for the bootstrap.
    Per seed: pooled ROC-AUC, and balanced accuracy / F1 at the threshold chosen on
    the pooled validation predictions (logit 0 when there is no validation set, as in
    the leave-one-recording-out splits of Phase 4d). Across seeds: mean ± std, a 95%
    interval from resampling whole groups (`groups`, default the sessions) on the
    seed-averaged clip logits, and `session_auc`: ROC-AUC of the mean logit per session.
    """
    by = list(by)
    p = preds[preds["probe"] == "none"].copy()
    p["session"] = p["rel_path"].map(sessions)
    p["group"] = p["rel_path"].map(groups) if groups is not None else p["session"]
    rng = np.random.default_rng(seed)
    rows = []
    for key, g in p.groupby(by, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        per_seed = []
        for s, gs in g.groupby("seed"):
            test, val = gs[gs["role"] == "test"], gs[gs["role"] == "val"]
            thr = choose_threshold(val["label"], val["logit"]) if len(val) else 0.0
            m = binary_metrics(test["label"], test["logit"], thr)
            per_seed.append({"seed": s, "auc": m["roc_auc"], "bal": m["balanced_accuracy"], "f1": m["f1"]})
        ps = pd.DataFrame(per_seed)
        clip = (g[g["role"] == "test"].groupby("rel_path")
                .agg(label=("label", "first"), logit=("logit", "mean"), session=("session", "first"),
                     group=("group", "first")))
        per_session = clip.groupby("session").agg(label=("label", "first"), logit=("logit", "mean"))
        boot_groups = [d for _, d in clip.groupby("group")]
        boots = []
        for _ in range(n_boot):
            b = pd.concat([boot_groups[i] for i in rng.integers(0, len(boot_groups), len(boot_groups))])
            if b["label"].nunique() == 2:
                boots.append(roc_auc_score(b["label"], b["logit"]))
        rows.append({**dict(zip(by, key)), "seeds": len(ps), "clips": len(clip), "sessions": len(per_session),
                     "groups": len(boot_groups),
                     "pooled_auc_mean": round(ps["auc"].mean(), 3),
                     "pooled_auc_std": round(ps["auc"].std(ddof=1), 3) if len(ps) > 1 else float("nan"),
                     "seed_avg_auc": round(roc_auc_score(clip["label"], clip["logit"]), 3),
                     "session_auc": round(roc_auc_score(per_session["label"], per_session["logit"]), 3),
                     "ci95_low": round(float(np.percentile(boots, 2.5)), 3),
                     "ci95_high": round(float(np.percentile(boots, 97.5)), 3),
                     "balanced_accuracy_mean": round(ps["bal"].mean(), 3), "f1_mean": round(ps["f1"].mean(), 3)})
    return pd.DataFrame(rows)


def recording_table(preds: pd.DataFrame, groups: pd.Series, by=("model", "view"), threshold: float = 0.0) -> pd.DataFrame:
    """Leave-one-recording-out: one row per model, view and held-out recording.

    Each recording holds one class only, so its own ROC-AUC does not exist; what it
    shows is how often its clips land on the right side of the threshold (`correct`,
    mean ± std over seeds) and the mean logit. A model that only works on some
    recordings shows it here even when the pooled ROC-AUC looks fine.
    """
    by = list(by)
    t = preds[(preds["probe"] == "none") & (preds["role"] == "test")].copy()
    t["recording"] = t["rel_path"].map(groups)
    t["correct"] = ((t["logit"] > threshold).astype(int) == t["label"]).astype(float)
    per_seed = t.groupby(by + ["recording", "seed"]).agg(label=("label", "first"), clips=("rel_path", "size"),
                                                         correct=("correct", "mean"), logit=("logit", "mean"))
    out = per_seed.groupby(by + ["recording"]).agg(
        label=("label", "first"), clips=("clips", "first"), correct_mean=("correct", "mean"),
        correct_std=("correct", "std"), mean_logit=("logit", "mean")).round(3)
    return out.reset_index()


def fold_table(results: pd.DataFrame, splits: dict, by=("model", "view")) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Paired-recording folds (Phase 4e): ROC-AUC inside each test fold, one model each.

    Returns (per_fold, summary). per_fold names the pair of each run; summary gives,
    per model and view, the mean ± std, min and max of the fold ROC-AUCs, how many folds
    beat 0.5, and the mean balanced accuracy at logit 0. No confidence interval: the 9
    folds reuse the same 7 recordings, so an interval over them would be far too narrow
    (pure noise scores a 9-fold mean anywhere in about 0.44-0.56; see
    trackb.evaluate.chance_band).
    """
    by = list(by)
    r = results.copy()

    def pair(row):
        pr = splits.get("pairs", {}).get(str(int(row["seed"])), {}).get(str(int(row["fold"])))
        return f"{'+'.join(pr['normal'])} | {'+'.join(pr['shoplifting'])}" if pr else ""

    r["pair"] = r.apply(pair, axis=1)
    per_fold = r[by + ["seed", "fold", "pair", "roc_auc", "balanced_accuracy", "f1"]].round(3)
    rows = []
    for key, g in r.groupby(by, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        a = g["roc_auc"].dropna().to_numpy()
        rows.append({**dict(zip(by, key)), "folds": len(a), "auc_mean": round(a.mean(), 3),
                     "auc_std": round(a.std(ddof=1), 3) if len(a) > 1 else float("nan"),
                     "auc_min": round(a.min(), 3), "auc_max": round(a.max(), 3),
                     "folds_above_0.5": int((a > 0.5).sum()),
                     "balanced_accuracy_mean": round(g["balanced_accuracy"].mean(), 3)})
    return per_fold, pd.DataFrame(rows)
