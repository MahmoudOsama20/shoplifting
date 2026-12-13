import pandas as pd
import pytest

from shoplift_core.labeling import clips_to_label, load, make_label, progress, save, to_frame, validate


def clips():
    return pd.DataFrame({
        "rel_path": ["shop lifters/a.mp4", "shop lifters/b.mp4", "shop lifters/s.mp4", "non shop lifters/n.mp4"],
        "label": [1, 1, 1, 0], "session": ["S30", "S23", "S11", "S01"], "split": ["dev", "dev", "stress", "dev"],
        "start_s": [500.0, 100.0, 50.0, 10.0], "frames_decoded": [250, 300, 200, 300], "fps": [25.0, 25.0, 25.0, 25.0]})


def test_order_dev_first_then_stress_in_clock_order():
    t = clips_to_label(clips())
    assert list(t["rel_path"]) == ["shop lifters/b.mp4", "shop lifters/a.mp4", "shop lifters/s.mp4"]
    assert t["duration_s"].tolist() == [12.0, 10.0, 8.0]


def test_save_load_roundtrip_and_validation(tmp_path):
    labels = {"shop lifters/a.mp4": make_label("theft", [(5.5, 7.25), (1.0, 2.0)], "MO"),
              "shop lifters/b.mp4": make_label("no_theft_visible", note="hands hidden by the stand"),
              "shop lifters/s.mp4": make_label("unclear")}
    f = tmp_path / "theft_times.csv"
    save(f, labels)
    back = load(f)
    assert back["shop lifters/a.mp4"]["events"] == [(1.0, 2.0), (5.5, 7.25)]
    assert back["shop lifters/b.mp4"]["status"] == "no_theft_visible" and back["shop lifters/b.mp4"]["events"] == []
    assert back["shop lifters/b.mp4"]["note"] == "hands hidden by the stand"
    assert validate(back, clips()) == []
    assert progress(back, clips_to_label(clips()))["labelled"] == 3
    assert len(to_frame(back)) == 4
    bad = {"shop lifters/a.mp4": {"status": "theft", "events": [(9.0, 12.0), (2.0, 2.1)]},
           "non shop lifters/n.mp4": make_label("unclear")}
    problems = validate(bad, clips())
    assert any("outside" in p for p in problems) and any("shorter" in p for p in problems)
    assert any("not a shoplifting clip" in p for p in problems)


def test_make_label_rules():
    with pytest.raises(ValueError):
        make_label("theft")
    with pytest.raises(ValueError):
        make_label("maybe")
    assert make_label("unclear", [(1, 2)])["events"] == []
