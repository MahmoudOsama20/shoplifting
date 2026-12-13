"""The labelling window without a screen: key presses -> data/theft_times.csv."""

import importlib.util
from pathlib import Path

import pandas as pd

from shoplift_core.labeling import load

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("label_theft", REPO / "tools" / "label_theft.py")
lt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lt)


def make_clips(root, n=3):
    from test_cache import write_video
    (root / "shop lifters").mkdir(parents=True)
    rows = []
    for i in range(n):
        write_video(root / "shop lifters" / f"c{i}.mp4", n=50)          # 2 s at 25 fps
        rows.append({"rel_path": f"shop lifters/c{i}.mp4", "session": "S1", "split": "dev", "start_s": float(i),
                     "duration_s": 2.0, "fps": 25.0, "frames_decoded": 50})
    return pd.DataFrame(rows)


def keys(lab, s):
    for ch in s:
        lab.handle(ord(ch))


def test_mark_save_resume(tmp_path):
    todo = make_clips(tmp_path / "videos")
    out = tmp_path / "theft_times.csv"
    lab = lt.Labeler(tmp_path / "videos", out, todo, "MO", scale=1.0)
    assert lab.n == 50 and lab.i == 0
    keys(lab, "t")                                                    # theft without an event: refused
    assert lab.i == 0 and "no event" in lab.message
    for _ in range(10):
        lab.handle(ord("x"))                                          # 10 frames = 0.4 s
    keys(lab, "1")
    lab.handle(ord("d"))                                              # +1 s
    keys(lab, "2")
    assert len(lab.events) == 1 and abs(lab.events[0][0] - 0.4) < 1e-6 and abs(lab.events[0][1] - 1.4) < 1e-6
    lab.handle(13)                                                    # enter: save as theft, next clip
    assert lab.i == 1
    keys(lab, "n")                                                    # clip 2: no theft visible
    img = lab.render()
    assert img.shape == (576 + lt.PANEL, 704, 3)
    back = load(out)
    assert back["shop lifters/c0.mp4"]["status"] == "theft" and back["shop lifters/c1.mp4"]["status"] == "no_theft_visible"
    lab2 = lt.Labeler(tmp_path / "videos", out, todo, "MO", scale=1.0)   # a new session resumes at clip 3
    assert lab2.i == 2
    keys(lab2, "b")
    assert lab2.events == [] and "already labelled" in lab2.message


def test_play_speed_click_and_remove(tmp_path):
    todo = make_clips(tmp_path / "videos", n=1)
    lab = lt.Labeler(tmp_path / "videos", tmp_path / "t.csv", todo, scale=1.0)
    keys(lab, " ")
    for _ in range(5):
        lab.tick()
    assert lab.playing and lab.pos == 5
    keys(lab, "ww")
    assert lab.speed == 2.0 and lab.delay_ms() == 20
    lab.click(352, 576 + 20, 704, 576)                                # middle of the timeline
    assert 22 <= lab.pos <= 27
    keys(lab, "1r")
    assert lab.pending is None
    keys(lab, "q")
    assert lab.quit
