import numpy as np
import pandas as pd

from shoplift_core.metrics import binary_metrics, choose_threshold, summarize_runs


def test_threshold_and_metrics():
    y = np.array([0, 0, 0, 1, 1, 1])
    z = np.array([-2.0, -1.0, 0.5, 1.0, 2.0, 3.0])
    t = choose_threshold(y, z)
    assert 0.5 < t < 1.0
    m = binary_metrics(y, z, t)
    assert m["roc_auc"] == 1.0 and m["balanced_accuracy"] == 1.0 and m["f1"] == 1.0
    assert np.isnan(binary_metrics([1, 1], [0.1, 0.2])["roc_auc"])


def test_summarize_runs():
    df = pd.DataFrame({"model": ["a", "a", "b"], "view": "tube", "roc_auc": [0.8, 0.9, 0.7],
                       "balanced_accuracy": [0.7, 0.8, 0.6], "f1": [0.7, 0.8, 0.6]})
    s = summarize_runs(df)
    assert list(s["runs"]) == [2, 1] and s.loc[0, "roc_auc_mean"] == 0.85


def test_pooled_summary():
    from shoplift_core.metrics import pooled_summary
    rng = np.random.default_rng(0)
    rows = []
    for seed in (0, 1):
        for i in range(40):
            y = i % 2
            for role in ("val", "test"):
                rows.append({"model": "a", "view": "tube / gray", "seed": seed, "rel_path": f"c{i}", "label": y,
                             "logit": y + rng.normal(0, 0.3), "role": role, "probe": "none"})
    preds = pd.DataFrame(rows)
    sessions = pd.Series({f"c{i}": f"S{i // 4}" for i in range(40)})
    out = pooled_summary(preds, sessions, n_boot=50)
    r = out.iloc[0]
    assert r["seeds"] == 2 and r["clips"] == 40 and r["sessions"] == 10
    assert r["pooled_auc_mean"] > 0.9 and r["ci95_low"] <= r["seed_avg_auc"] <= r["ci95_high"]


def test_pooled_without_validation_and_recording_table():
    from shoplift_core.metrics import pooled_summary, recording_table
    rows = [{"model": "a", "view": "tube / gray", "seed": s, "rel_path": f"c{i}", "label": int(i >= 10),
             "logit": (1.0 if i >= 10 else -1.0) + 0.1 * s, "role": "test", "probe": "none"}
            for s in (0, 1) for i in range(20)]
    preds = pd.DataFrame(rows)
    sessions = pd.Series({f"c{i}": f"S{i // 5}" for i in range(20)})
    recs = pd.Series({f"c{i}": f"R{i // 10}" for i in range(20)})
    out = pooled_summary(preds, sessions, n_boot=20, groups=recs).iloc[0]
    assert out["pooled_auc_mean"] == 1.0 and out["balanced_accuracy_mean"] == 1.0 and out["groups"] == 2
    assert out["session_auc"] == 1.0
    tab = recording_table(preds, recs)
    assert list(tab["recording"]) == ["R0", "R1"] and (tab["correct_mean"] == 1.0).all()


def test_fold_table():
    from shoplift_core.metrics import fold_table
    splits = {"pairs": {"0": {"0": {"normal": ["R01"], "shoplifting": ["R04"]}, "1": {"normal": ["R02"], "shoplifting": ["R05"]}}}}
    results = pd.DataFrame({"model": "r2plus1d", "view": "tube / gray", "seed": 0, "fold": [0, 1],
                            "roc_auc": [0.8, 0.6], "balanced_accuracy": [0.7, 0.55], "f1": [0.7, 0.5]})
    per_fold, summary = fold_table(results, splits)
    assert list(per_fold["pair"]) == ["R01 | R04", "R02 | R05"]
    r = summary.iloc[0]
    assert r["auc_mean"] == 0.7 and r["folds_above_0.5"] == 2 and r["auc_min"] == 0.6 and r["auc_max"] == 0.8
