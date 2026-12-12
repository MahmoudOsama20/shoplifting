"""Tests for indexing and frame helpers. They need no PyTorch and no real videos."""

from pathlib import Path

import numpy as np
import pytest

from shoplift_core.data.index import build_index, summarize, unique_clips
from shoplift_core.data.video import mask_overlays, segment_indices, uniform_indices
from shoplift_core.paths import find_data_root


def make_tree(tmp_path: Path) -> Path:
    root = tmp_path / "input" / "my-dataset" / "Shop DataSet"
    normal, theft = root / "non shop lifters", root / "shop lifters"
    normal.mkdir(parents=True)
    theft.mkdir()
    for k in (0, 1, 10, 11):
        (normal / f"shop_lifter_n_{k}.mp4").write_bytes(b"x")
    for k in (0, 1, 10):                      # 11 has no copy
        (normal / f"shop_lifter_n_{k}_1.mp4").write_bytes(b"x")
    (normal / "videppppsss_3.mp4").write_bytes(b"x")
    (theft / "shop_lifter_1.mp4").write_bytes(b"x")
    (theft / "videppppsss_3.mp4").write_bytes(b"x")
    (theft / "notes.txt").write_text("not a video")
    return root


def test_duplicates_are_flagged_and_dropped(tmp_path):
    index = build_index(make_tree(tmp_path))
    assert len(index) == 10
    assert index["is_duplicate"].sum() == 3
    row = index[index["rel_path"] == "non shop lifters/shop_lifter_n_10_1.mp4"].iloc[0]
    assert row["duplicate_of"] == "non shop lifters/shop_lifter_n_10.mp4"
    assert row["family"] == "shop_lifter_n" and row["number"] == 10
    clips = unique_clips(index)
    assert len(clips) == 7
    assert (clips["label"] == 0).sum() == 5 and (clips["label"] == 1).sum() == 2


def test_same_family_name_in_both_classes_stays_separate(tmp_path):
    index = build_index(make_tree(tmp_path))
    keys = set(unique_clips(index)["family_key"])
    assert keys == {"normal/shop_lifter_n", "normal/videppppsss", "shoplifting/shop_lifter", "shoplifting/videppppsss"}
    assert summarize(index)["unique_by_class"] == {"normal": 5, "shoplifting": 2}


def test_find_data_root_searches_down(tmp_path, monkeypatch):
    monkeypatch.delenv("SHOPLIFT_DATA_ROOT", raising=False)
    root = make_tree(tmp_path)
    assert find_data_root([tmp_path / "input"]) == root
    monkeypatch.setenv("SHOPLIFT_DATA_ROOT", str(root))
    assert find_data_root(["/does/not/exist"]) == root


def test_find_data_root_explains_failure(tmp_path, monkeypatch):
    monkeypatch.delenv("SHOPLIFT_DATA_ROOT", raising=False)
    with pytest.raises(FileNotFoundError):
        find_data_root([tmp_path])


def test_mask_covers_clock_and_label_only():
    frame = np.full((576, 704, 3), 255, np.uint8)
    mask_overlays(frame)
    assert frame[20, 600].sum() == 0        # clock
    assert frame[560, 30].sum() == 0        # "IPC" label
    assert frame[300, 300].sum() == 765     # scene untouched
    small = np.full((288, 352, 3), 255, np.uint8)
    mask_overlays(small)                    # scales to other sizes
    assert small[10, 300].sum() == 0 and small[150, 150].sum() == 765


def test_sampling_indices():
    idx = uniform_indices(300, 16)
    assert len(idx) == 16 and idx.min() >= 0 and idx.max() < 300 and np.all(np.diff(idx) > 0)
    short = uniform_indices(5, 16)          # short clips repeat frames
    assert len(short) == 16 and short.max() == 4 and np.all(np.diff(short) >= 0)
    rng = np.random.default_rng(0)
    for n in (150, 300, 525, 7):
        seg = segment_indices(n, 16, rng)
        assert len(seg) == 16 and seg.min() >= 0 and seg.max() < n and np.all(np.diff(seg) >= 0)


def test_recording_splits():
    import pandas as pd
    from shoplift_core.data.splits import get_fold, make_recording_splits, recordings

    # S1 and S2 are one recording (10 s apart), S3 starts after a 10-minute pause, S4 is another class
    rows = []
    for sess, block, label, start in (("S1", "B1", 0, 0), ("S2", "B1", 0, 420), ("S3", "B1", 0, 1800),
                                      ("S4", "B2", 1, 3000), ("S5", "B2", 1, 3420)):
        for i in range(3):
            rows.append({"rel_path": f"{sess}_{i}.mp4", "session": sess, "block": block, "label": label,
                         "start_s": start + 200 * i, "end_s": start + 200 * i + 12})
    clips = pd.DataFrame(rows)
    rec = recordings(clips)
    assert rec["S1_0.mp4"] == rec["S2_2.mp4"] != rec["S3_0.mp4"] and rec["S4_0.mp4"] == rec["S5_1.mp4"]
    sp = make_recording_splits(clips, stress=["S3_2.mp4"])
    assert sp["n_splits"] == 3 and sp["validation"] is False and "S3_2.mp4" not in sp["folds"]["0"]
    assert sp["folds"]["0"] == sp["folds"]["2"]
    parts = get_fold(sp, 1, 0)
    assert parts["val"] == [] and set(parts["test"]) == {f"S{s}_{i}.mp4" for s in (1, 2) for i in range(3)}


def test_paired_splits():
    import pytest
    from shoplift_core.data.splits import get_fold, make_paired_splits

    recs = {"A": 0, "B": 0, "C": 0, "X": 1, "Y": 1}
    v2 = {"recordings": {r: {"label": l, "fold": i, "clips": 2, "sessions": []} for i, (r, l) in enumerate(recs.items())},
          "groups": {f"{r}_{i}.mp4": r for r in recs for i in range(2)}, "stress_test": ["s.mp4"], "settings": {}}
    v3 = make_paired_splits(v2, [["A"], ["B", "C"]], [["X"], ["Y"]])
    assert v3["n_splits"] == 2 and v3["test_has_both_classes"] and v3["validation"] is False
    tested = set()
    for s in (0, 1):
        for k in (0, 1):
            test = get_fold(v3, s, k)["test"]
            labels = {recs[t.split("_")[0]] for t in test}
            assert labels == {0, 1}                      # both classes in every test fold
            tested.add((v3["pairs"][str(s)][str(k)]["normal"][0], v3["pairs"][str(s)][str(k)]["shoplifting"][0]))
    assert tested == {("A", "X"), ("A", "Y"), ("B", "X"), ("B", "Y")}   # every pair once
    with pytest.raises(ValueError):
        make_paired_splits(v2, [["A"], ["X"]], [["B"], ["Y"]])         # wrong class
