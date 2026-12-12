"""Train every Track B head on the paired-recording folds and score it inside each fold.

Streams: <encoder>__<variant> (tokens) for every extracted encoder and variant, and 'pose'.
Heads: 'linear' and 'attentive' on tokens; 'linear' (statistics) and 'posenet' on pose.
Vector streams (one 1-D array per clip, e.g. the person's brightness or the clock time)
get the linear head only: they are shortcut baselines.
Fusion: within a fold, each member's test logits are standardised (no labels used) and
averaged, so a stream with large logits cannot drown the other.

Reading the numbers. The 9 folds are not independent: they reuse the same 7 recordings,
so a stream with no signal at all still scores a 9-fold mean anywhere in about 0.44-0.56
(`chance_band`), and t-intervals or Wilcoxon tests over the folds would be far too
optimistic. Worse, most normal recordings were filmed in the morning (R01-R03) and all
shoplifting ones in the afternoon, so a fold ROC-AUC also rewards anything that tracks
the time of day. R06 (15:31-15:42) is the only afternoon normal recording: its column in
`by_normal_recording` is the time-matched test.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ..data.splits import get_fold
from ..metrics import binary_metrics
from . import heads as H
from .pose import normalise, summary_features


def pose_sequences(kp: dict, found: dict) -> dict:
    return {rel: normalise(kp[rel], found[rel]) for rel in kp}


def run_heads(streams: dict, labels: pd.Series, splits: dict, seeds, folds, epochs: dict | None = None,
              log=print) -> pd.DataFrame:
    """streams: {name: {rel_path: array}}; token streams hold (windows, 8, dim), 'pose' holds (n, 86).
    Returns one row per (stream, head, seed, fold, clip) with the test logit."""
    epochs = {"attentive": 60, "posenet": 80, **(epochs or {})}
    rows = []
    for seed in seeds:
        for fold in folds:
            parts = get_fold(splits, seed, fold)
            for name, data in streams.items():
                tr = [r for r in parts["train"] if r in data]
                te = [r for r in parts["test"] if r in data]
                ytr = labels[tr].to_numpy()
                first = next(iter(data.values()))
                if first.ndim == 1:                     # a shortcut baseline: one vector per clip
                    out = {"linear": H.predict_linear(H.fit_linear(np.stack([data[r] for r in tr]), ytr),
                                                      np.stack([data[r] for r in te]))}
                elif name == "pose":
                    Xtr = np.stack([summary_features(data[r]) for r in tr])
                    Xte = np.stack([summary_features(data[r]) for r in te])
                    out = {"linear": H.predict_linear(H.fit_linear(Xtr, ytr), Xte)}
                    m = H.fit_posenet([data[r] for r in tr], ytr, epochs=epochs["posenet"], seed=seed)
                    out["posenet"] = H.predict_posenet(m, [data[r] for r in te])
                else:
                    Xtr = np.stack([H.mean_token(data[r]) for r in tr])
                    Xte = np.stack([H.mean_token(data[r]) for r in te])
                    out = {"linear": H.predict_linear(H.fit_linear(Xtr, ytr), Xte)}
                    m = H.fit_attentive([data[r] for r in tr], ytr, epochs=epochs["attentive"], seed=seed)
                    out["attentive"] = H.predict_attentive(m, [data[r] for r in te])
                for head, z in out.items():
                    rows += [{"stream": name, "head": head, "seed": seed, "fold": fold, "rel_path": r,
                              "label": int(labels[r]), "logit": float(v)} for r, v in zip(te, z)]
                    auc = roc_auc_score(labels[te], z) if labels[te].nunique() == 2 else float("nan")
                    log(f"seed {seed} fold {fold} | {name:16s} {head:9s} ROC-AUC {auc:.3f}")
    return pd.DataFrame(rows)


def fuse(preds: pd.DataFrame, members: list[tuple[str, str]], name: str = "fusion") -> pd.DataFrame:
    """Average of the members' within-fold standardised logits; members = [(stream, head), ...]."""
    parts = []
    for stream, head in members:
        p = preds[(preds["stream"] == stream) & (preds["head"] == head)].copy()
        g = p.groupby(["seed", "fold"])["logit"]
        p["z"] = (p["logit"] - g.transform("mean")) / g.transform("std").replace(0, 1)
        parts.append(p.set_index(["seed", "fold", "rel_path"])[["label", "z"]])
    merged = pd.concat(parts, axis=1, keys=range(len(parts)))
    z = merged.xs("z", axis=1, level=1).mean(axis=1)
    label = merged.xs("label", axis=1, level=1).iloc[:, 0]
    out = pd.DataFrame({"label": label, "logit": z}).reset_index()
    out["stream"], out["head"] = name, "+".join(f"{s}:{h}" for s, h in members)
    return out[preds.columns]


def fold_results(preds: pd.DataFrame) -> pd.DataFrame:
    """One row per stream, head, seed and fold, in the column names of metrics.fold_table
    (model = stream, view = head)."""
    rows = []
    for (s, h, seed, fold), g in preds.groupby(["stream", "head", "seed", "fold"], sort=False):
        m = binary_metrics(g["label"], g["logit"], 0.0)
        rows.append({"model": s, "view": h, "seed": seed, "fold": fold, "clips": len(g),
                     "roc_auc": m["roc_auc"], "balanced_accuracy": m["balanced_accuracy"], "f1": m["f1"]})
    return pd.DataFrame(rows)


def compare_with(results: pd.DataFrame, reference: pd.DataFrame, label: str = "Track A") -> pd.DataFrame:
    """Paired comparison over the same folds: mean difference in ROC-AUC and folds won.
    No p-value: the folds share recordings, so a test over them would be far too optimistic."""
    ref = reference.set_index(["seed", "fold"])["roc_auc"]
    rows = []
    for (m, v), g in results.groupby(["model", "view"], sort=False):
        a = g.set_index(["seed", "fold"])["roc_auc"]
        d = (a - ref.reindex(a.index)).dropna()
        rows.append({"model": m, "view": v, "folds": len(d), "auc_mean": round(a.mean(), 3),
                     f"minus_{label.replace(' ', '_')}": round(d.mean(), 3), "folds_better": int((d > 0).sum())})
    return pd.DataFrame(rows)


def by_normal_recording(preds: pd.DataFrame, groups: pd.Series, by=("stream", "head")) -> pd.DataFrame:
    """ROC-AUC of each normal recording's clips against the shoplifting clips of the same
    test fold, averaged over the folds (seeds) where that recording was tested.
    Rows: stream and head; columns: the normal recordings."""
    by = list(by)
    p = preds.copy()
    p["recording"] = p["rel_path"].map(groups)
    rows = []
    for key, g in p.groupby(by + ["seed", "fold"], sort=False):
        shop = g[g["label"] == 1]
        for rec, n in g[g["label"] == 0].groupby("recording"):
            sub = pd.concat([n, shop])
            rows.append({**dict(zip(by + ["seed", "fold"], key)), "normal": rec,
                         "auc": roc_auc_score(sub["label"], sub["logit"])})
    t = pd.DataFrame(rows).groupby(by + ["normal"], sort=False)["auc"].mean().unstack("normal")
    return t.round(3).reset_index()


def chance_band(labels: pd.Series, splits: dict, seeds, folds, trials: int = 200, dims: int = 64,
                seed: int = 0) -> tuple[float, float, float]:
    """2.5 / 50 / 97.5 percentiles of the 9-fold mean ROC-AUC of the linear head on pure
    noise (independent per clip). It does not cover recording-level cues such as the time
    of day: those are what the shortcut baselines and the R06 column measure."""
    from ..data.splits import get_fold as gf
    parts = [gf(splits, s, f) for s in seeds for f in folds]
    dev = sorted(set(splits["folds"][str(seeds[0])]))
    means = []
    for t in range(trials):
        rng = np.random.default_rng(seed + t)
        X = dict(zip(dev, rng.normal(0, 1, (len(dev), dims))))
        a = []
        for p in parts:
            m = H.fit_linear(np.stack([X[r] for r in p["train"]]), labels[p["train"]].to_numpy())
            a.append(roc_auc_score(labels[p["test"]], H.predict_linear(m, np.stack([X[r] for r in p["test"]]))))
        means.append(np.mean(a))
    lo, mid, hi = np.percentile(means, [2.5, 50, 97.5])
    return float(lo), float(mid), float(hi)
