"""Shortcut baselines: models that never see what the person does.

If one of these scores well, the evaluation leaks or a shortcut is available.
Every results table in later phases shows them next to the real models; only
performance above them counts.

Features (one row per clip): the clock time, the empty shop (median frame,
person removed), clip duration, codec family, and the colours of whatever
moves (clothing). None of them encodes a hand taking an item.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


def _features(clips: pd.DataFrame, features: dict) -> dict:
    return {
        "Time of day from the clock (3-NN)": (clips[["start_s"]].to_numpy(float), lambda: KNeighborsClassifier(3)),
        "Empty shop, clock masked (PCA 20 + logistic regression)": (
            features["empty_shop"],
            lambda: make_pipeline(StandardScaler(), PCA(20, random_state=0), LogisticRegression(C=0.1, max_iter=3000))),
        "Person colours only (HSV histogram + logistic regression)": (
            np.sqrt(features["person_colour"]),
            lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))),
        "Clip duration (depth-3 tree)": (clips[["duration_s"]].to_numpy(float),
                                         lambda: DecisionTreeClassifier(max_depth=3, random_state=0)),
        "Codec family, MPEG-4 vs H.264": ((clips[["codec"]] == "mpeg4").to_numpy(float), lambda: LogisticRegression()),
        "Majority class": (np.zeros((len(clips), 1)), lambda: DummyClassifier(strategy="prior")),
    }


def _scores(y, p) -> dict:
    out = {"accuracy": accuracy_score(y, p >= 0.5), "balanced_accuracy": balanced_accuracy_score(y, p >= 0.5)}
    out["roc_auc"] = roc_auc_score(y, p) if len(np.unique(y)) == 2 else float("nan")
    return out


def _mean_over_folds(per_fold: list[dict], n: int) -> dict:
    df = pd.DataFrame(per_fold)
    out = {"n": n, **df.mean().to_dict()}
    out["roc_auc_std"] = float(df["roc_auc"].std(ddof=0))
    return out


def shortcut_baselines(clips: pd.DataFrame, features: dict, splits: dict, seed: int = 0) -> pd.DataFrame:
    """Accuracy, balanced accuracy and ROC-AUC under three protocols.

    random 5-fold   : development clips shuffled at random (what a naive split reports)
    grouped 5-fold  : the frozen folds of splits.json (sessions never straddle folds)
    stress test     : fit on all development clips, score the locked stress test once
    Fold metrics are averaged over the 5 test folds; roc_auc_std is their spread.
    `features` is the dict returned by audit_clips, rows aligned with `clips`.
    """
    return evaluate_features(clips, _features(clips, features), splits, seed)


def evaluate_features(clips: pd.DataFrame, feature_models: dict, splits: dict, seed: int = 0) -> pd.DataFrame:
    """Score {name: (X, model_factory)} under random folds, the frozen grouped folds and the stress test."""
    clips = clips.reset_index(drop=True)
    y = clips["label"].to_numpy()
    stress = clips["rel_path"].isin(set(splits["stress_test"])).to_numpy()
    fold_of = clips["rel_path"].map(splits["folds"][str(seed)]).to_numpy()
    dev = ~stress
    rows = []
    for name, (X, factory) in feature_models.items():
        usable = ~np.isnan(X).any(axis=1)

        idx = np.where(dev & usable)[0]
        per_fold = []
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(idx, y[idx]):
            p = factory().fit(X[idx[tr]], y[idx[tr]]).predict_proba(X[idx[te]])[:, 1]
            per_fold.append(_scores(y[idx[te]], p))
        rows.append({"baseline": name, "protocol": "random 5-fold", **_mean_over_folds(per_fold, len(idx))})

        per_fold = []
        for k in range(splits["n_splits"]):
            test = np.where(dev & usable & (fold_of == k))[0]
            train = np.where(dev & usable & (fold_of != k))[0]
            if len(test):
                p = factory().fit(X[train], y[train]).predict_proba(X[test])[:, 1]
                per_fold.append(_scores(y[test], p))
        rows.append({"baseline": name, "protocol": "grouped 5-fold", **_mean_over_folds(per_fold, len(idx))})

        train, test = np.where(dev & usable)[0], np.where(stress & usable)[0]
        if len(test):
            p = factory().fit(X[train], y[train]).predict_proba(X[test])[:, 1]
            rows.append({"baseline": name, "protocol": "stress test", "n": len(test), **_scores(y[test], p),
                         "roc_auc_std": float("nan")})
    out = pd.DataFrame(rows)
    for col in ("accuracy", "balanced_accuracy", "roc_auc", "roc_auc_std"):
        out[col] = out[col].astype(float).round(3)
    return out


def empty_shop_model():
    """The model of the empty-shop baseline, for other background features."""
    return make_pipeline(StandardScaler(), PCA(20, random_state=0), LogisticRegression(C=0.1, max_iter=3000))


def tube_background_features(cache, rel_paths, size: int = 32) -> np.ndarray:
    """What the empty shop looks like inside each clip's tube: the session background
    cropped at every tube box, averaged over the clip, grey, size x size.

    Compared with the whole-frame empty-shop baseline it measures how much of the
    shop-layout shortcut is still visible to a model that only sees the tube.
    """
    import cv2

    from .data.tubes import crop_square

    rows = []
    idx = cache.index.set_index("rel_path")
    for rel in rel_paths:
        bg = cv2.cvtColor(cache.background(idx.at[rel, "session"]), cv2.COLOR_RGB2GRAY)
        boxes = cache.boxes(rel, np.arange(cache.n_frames(rel)))
        rows.append(np.mean([crop_square(bg, b, size).astype(np.float32) for b in boxes], axis=0).ravel())
    return np.stack(rows)
