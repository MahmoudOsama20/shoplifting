"""Tests for clock parsing, sessions, blocks, the stress test and the frozen splits."""

import numpy as np
import pandas as pd
import pytest

from shoplift_core.data.audit import parse_clock, reconcile_clock, seconds_to_clock
from shoplift_core.data.sessions import (assign_sessions, block_table, find_overlaps,
                                         select_stress_blocks, session_table, suspicious_times)
from shoplift_core.data.splits import fold_summary, get_fold, make_splits


def test_parse_clock():
    assert parse_clock("08:50:39") == 8 * 3600 + 50 * 60 + 39
    assert parse_clock("0918:00\n") == 9 * 3600 + 18 * 60       # a missing colon is fine
    assert parse_clock("08:57:204") is None                      # seven digits
    assert parse_clock("25:00:00") is None and parse_clock("") is None
    assert seconds_to_clock(31839) == "08:50:39" and seconds_to_clock(float("nan")) == ""


def test_reconcile_clock():
    assert reconcile_clock(100, 118, 18.0) == (100.0, 118.0, "both")
    assert reconcile_clock(100, None, 18.0) == (100.0, 118.0, "start")
    assert reconcile_clock(None, 118, 18.0) == (100.0, 118.0, "end")
    assert reconcile_clock(100, 1300, 18.0)[2] == "conflict"
    assert reconcile_clock(None, None, 18.0)[2] == "none"


def make_day() -> pd.DataFrame:
    """Normal 09:00, shoplifting 10:00, normal 11:00 (two sessions), shoplifting 12:00."""
    rows = []
    def add(label, start_h, n, gap=20, dur=12, tag=""):
        t = start_h * 3600
        for i in range(n):
            rows.append({"rel_path": f"{label}{tag}_{start_h}_{i}.mp4", "label": label,
                         "label_name": "shoplifting" if label else "normal", "family": f"f{label}{tag}",
                         "start_s": float(t), "end_s": float(t + dur)})
            t += dur + gap
    add(0, 9, 6); add(1, 10, 6); add(0, 11, 4); add(0, 11.5, 4, tag="b"); add(1, 12, 6); add(0, 13, 4)
    rows.append({"rel_path": "lost.mp4", "label": 1, "label_name": "shoplifting", "family": "x",
                 "start_s": np.nan, "end_s": np.nan})
    return pd.DataFrame(rows)


def test_sessions_blocks_and_stress():
    df = assign_sessions(make_day())
    sessions = session_table(df)
    assert list(sessions["session"]) == ["S01", "S02", "S03", "S04", "S05", "S06", "U001"]
    assert df.loc[df["rel_path"] == "lost.mp4", "session"].item() == "U001"
    blocks = block_table(df)
    assert list(blocks["label_name"]) == ["normal", "shoplifting", "normal", "shoplifting", "normal"]
    assert list(blocks["between_other_class"]) == [False, True, True, True, False]
    chosen = select_stress_blocks(blocks, (("shoplifting", "09:30:00", "10:30:00"), ("normal", "10:45:00", "11:50:00")))
    assert chosen == ["B2", "B3"]
    assert df[df["block"] == "B3"]["session"].nunique() == 2      # a block can hold several sessions


def test_long_runs_are_cut_into_sessions():
    # 40 clips of 12 s every 32 s: one run of 21 minutes, no gap anywhere
    df = pd.DataFrame({"rel_path": [f"c{i}.mp4" for i in range(40)], "label": 1, "label_name": "shoplifting",
                       "family": "f", "start_s": [36000.0 + 32 * i for i in range(40)]})
    df["end_s"] = df["start_s"] + 12
    out = assign_sessions(df, gap_s=180, max_len_s=600)
    lengths = out.groupby("session").apply(lambda g: g["end_s"].max() - g["start_s"].min())
    assert out["session"].nunique() == 3 and (lengths <= 600).all()
    assert out["block"].nunique() == 1
    assert assign_sessions(df, gap_s=180, max_len_s=1e9)["session"].nunique() == 1


def test_overlaps():
    df = pd.DataFrame({"rel_path": ["a", "b", "c"], "start_s": [0.0, 10.0, 30.0], "end_s": [12.0, 20.0, 40.0]})
    out = find_overlaps(df)
    assert list(zip(out["clip_a"], out["clip_b"])) == [("a", "b")] and out["overlap_s"].item() == 2.0


def test_splits_are_grouped_frozen_and_complete():
    df = assign_sessions(make_day())
    df = df[df["start_s"].notna()].reset_index(drop=True)
    stress = df["block"].isin(["B2"])
    # 5 sessions remain for development; one fold per session
    splits = make_splits(df, stress, group_col="session", n_splits=5, seeds=(0, 1))
    assert splits["stress_test"] == sorted(df.loc[stress, "rel_path"])
    for seed in (0, 1):
        assignment = pd.Series(splits["folds"][str(seed)])
        dev = df[~stress].set_index("rel_path")
        assert set(assignment.index) == set(dev.index)
        per_group = dev["session"].groupby(assignment[dev.index].values).nunique()
        assert (dev.groupby("session").apply(lambda g: assignment[g.index].nunique()) == 1).all()
        parts = get_fold(splits, seed, 0)
        assert not (set(parts["train"]) & set(parts["test"])) and not (set(parts["val"]) & set(parts["test"]))
        assert len(parts["train"]) + len(parts["val"]) + len(parts["test"]) == len(dev)
    again = make_splits(df, stress, group_col="session", n_splits=5, seeds=(0, 1))
    assert again["folds"] == splits["folds"]                      # deterministic
    summary = fold_summary(splits, df)
    assert summary["clips"].sum() == len(df)


def test_too_few_groups_is_an_error():
    df = assign_sessions(make_day())
    df = df[df["start_s"].notna()].reset_index(drop=True)
    with pytest.raises(ValueError):
        make_splits(df, df["block"].isin(["B2", "B3", "B4"]), n_splits=5)


def test_duplicate_check():
    from shoplift_core.data.audit import duplicate_check

    index = pd.DataFrame({
        "rel_path": ["n/a_0.mp4", "n/a_0_1.mp4", "n/b.mp4", "s/c.mp4", "s/d.mp4"],
        "label": [0, 0, 0, 1, 1], "label_name": ["normal"] * 3 + ["shoplifting"] * 2,
        "is_duplicate": [False, True, False, False, False],
        "duplicate_of": ["", "n/a_0.mp4", "", "", ""], "size_bytes": [1, 1, 2, 2, 3]})
    md5 = pd.Series({"n/a_0.mp4": "x", "n/a_0_1.mp4": "x", "n/b.mp4": "y", "s/c.mp4": "y", "s/d.mp4": "z"})
    groups, facts = duplicate_check(index, md5)
    assert facts == {"identical_groups": 2, "flagged_copies": 1, "flagged_copies_identical": True,
                     "unflagged_identical": 1, "cross_class_identical": 1}
    assert len(groups) == 4


def test_resolve_clock_with_manual_times():
    from shoplift_core.data.audit import resolve_clock

    table = pd.DataFrame({"rel_path": ["a", "b", "c"], "ocr_start_s": [100.0, None, None],
                          "ocr_end_s": [112.0, None, None], "duration_s": [12.0, 10.0, np.nan]})
    out = resolve_clock(table, {"b": ("10:00:00", "")})
    assert list(out["clock_source"]) == ["both", "start", "none"]
    assert out.loc[1, "start_s"] == 36000 and out.loc[1, "end_s"] == 36010
    assert list(out["clock_manual"]) == [False, True, False]
    with pytest.raises(KeyError):
        resolve_clock(table, {"missing.mp4": ("10:00:00", "10:00:10")})


def test_scan_clip_on_a_synthetic_video(tmp_path):
    cv2 = pytest.importorskip("cv2")
    from shoplift_core.data.audit import COLOUR_BINS, scan_clip

    path = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (704, 576))
    if not writer.isOpened():
        pytest.skip("no MPEG-4 encoder in this OpenCV build")
    for i in range(40):                       # a red square crossing a grey floor
        frame = np.full((576, 704, 3), 120, np.uint8)
        x = 100 + 10 * i
        frame[250:330, x:x + 60] = (0, 0, 255)
        writer.write(frame)
    writer.release()
    info = scan_clip(path, read_clock_text=False)
    assert info["frames_decoded"] == 40 and info["width"] == 704 and info["last_frame_seen"]
    assert info["bg"].shape == (44 * 36,) and info["motion"].shape == (44 * 36,)
    assert info["colour"].shape == (int(np.prod(COLOUR_BINS)),) and abs(info["colour"].sum() - 1) < 1e-4
    assert 0 < info["moving_fraction"] < 0.2
    assert abs(info["duration_s"] - 1.6) < 0.05


def test_suspicious_times():
    # numbers 0..5 every 30 s, except number 3 read as 5 hours later; number 9 starts a new run
    t = [36000.0, 36030.0, 36060.0, 54090.0, 36120.0, 36150.0, 50000.0]
    df = pd.DataFrame({"rel_path": [f"f_{n}.mp4" for n in (0, 1, 2, 3, 4, 5, 9)], "label": 0,
                       "family": "f", "number": [0, 1, 2, 3, 4, 5, 9], "start_s": t})
    assert suspicious_times(df) == ["f_3.mp4"]
