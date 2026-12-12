import json
from pathlib import Path

import numpy as np
import pandas as pd

from shoplift_core.data.splits import get_fold
from shoplift_core.final import combine, errors, final_splits, load_finalists, per_seed_auc, stress_metrics

REPO = Path(__file__).resolve().parents[1]


def test_finalists_file_is_complete():
    f = load_finalists(REPO / "data" / "phase6_finalists.json")
    names = [x["name"] for x in f["finalists"]]
    assert f["primary"] in names and f["seeds"] == [0, 1, 2] and f["threshold"] == 0.0
    assert {c["name"] for c in f["controls"]} == {"clock_time", "brightness", "videomae_shop"}


def test_final_splits_train_on_dev_test_on_stress():
    v3 = json.loads((REPO / "data" / "splits_v3.json").read_text())
    sp = final_splits(v3)
    for s in (0, 1, 2):
        parts = get_fold(sp, s, 0)
        assert set(parts["test"]) == set(v3["stress_test"]) and len(parts["test"]) == 152
        assert set(parts["train"]) == set(v3["folds"]["0"]) and len(parts["train"]) == 485 and parts["val"] == []


def test_combine_metrics_and_errors():
    rng = np.random.default_rng(0)
    rels = [f"c{i}" for i in range(40)]
    lab = {r: int(i < 12) for i, r in enumerate(rels)}
    rows = [{"stream": st, "head": "h", "seed": s, "rel_path": r, "label": lab[r],
             "logit": (2 * lab[r] - 1) * 1.5 + rng.normal(0, 1) + (5 if st == "b" else 0)}
            for st in ("a", "b") for s in (0, 1, 2) for r in rels]
    preds = pd.DataFrame(rows)
    one = combine(preds, [("a", "h")], "a")
    both = combine(preds, [("a", "h"), ("b", "h")], "ab")
    assert len(one) == 40 and abs(both["logit"].mean()) < 1e-6           # standardised members
    sessions = pd.Series({r: f"S{int(r[1:]) // 4}" for r in rels})
    m = stress_metrics(one, sessions, n_boot=200)
    assert m["roc_auc"] > 0.9 and m["ci95_low"] <= m["roc_auc"] <= m["ci95_high"] and m["clips"] == 40
    assert stress_metrics(one, sessions, n_boot=50, exclude={"c0", "c1"})["clips"] == 38
    assert len(per_seed_auc(preds, [("a", "h")])) == 3
    clips = pd.DataFrame({"rel_path": rels, "session": sessions[rels].to_numpy(), "block": "B2", "start_s": 40000.0})
    e = errors(one, clips, top=5)
    assert set(e.columns) >= {"kind", "clock", "logit"} and len(e) <= 5
