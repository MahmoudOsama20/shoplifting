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
