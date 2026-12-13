"""Serving: export a (random) model, then score a synthetic video like an upload."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from shoplift_core.serve import Detector, events_from, probe_video, windows

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("export_model", REPO / "tools" / "export_model.py")
em = importlib.util.module_from_spec(spec)
spec.loader.exec_module(em)


def fake_package(tmp_path, seeds=(0, 1)):
    from shoplift_core.models import build_model
    runs = tmp_path / "runs"
    for s in seeds:
        torch.manual_seed(s)
        d = runs / em.RUN.format(seed=s)
        d.mkdir(parents=True)
        torch.save(build_model("r2plus1d").state_dict(), d / "best.pt")
    meta = tmp_path / "meta.json"
    meta.write_text(json.dumps({"normalisation": {"tube": {"mean": [0.5, 0.48, 0.45], "std": [0.2, 0.2, 0.2]}}}))
    out = tmp_path / "model"
    em.main(["--runs", str(runs), "--cache-meta", str(meta), "--out", str(out), "--seeds", *map(str, seeds)])
    return out


def test_export_and_score(tmp_path):
    pytest.importorskip("onnxruntime")
    from test_cache import write_video
    out = fake_package(tmp_path)
    info = json.loads((out / "model.json").read_text())
    assert info["parity_max_abs_diff"] < 1e-3 and info["input"] == "gray" and len(info["sha256"]) == 64
    video = tmp_path / "upload.mp4"
    write_video(video, n=250, start_x=80)                             # 10 s at 25 fps, a moving block
    assert abs(probe_video(video)["duration_s"] - 10) < 0.2
    det = Detector(out)
    steps = []
    r = det.score(video, window_s=6, step_s=2, progress=lambda p, msg: steps.append(p))
    assert 0 <= r["clip_score"] <= 1 and r["model"]["backend"] == "onnxruntime"
    assert len(r["windows"]) >= 3 and r["windows"][-1]["end_s"] <= 10.1 and steps[-1] == 1.0
    assert r["person_found"] > 0
    thumbs = det.thumbnails(video, tmp_path / "thumbs", every_s=2)
    assert len(thumbs) == 5 and (tmp_path / "thumbs" / thumbs[0]["file"]).exists()


def test_bad_file_is_refused(tmp_path):
    f = tmp_path / "x.mp4"
    f.write_bytes(b"not a video")
    with pytest.raises(ValueError):
        probe_video(f)


def test_windows_and_events():
    assert windows(10, 60, 10) == [(0, 10)]
    w = windows(100, 60, 10)
    assert w[0] == (0, 60) and w[-1] == (40, 100)
    t = np.arange(10, dtype=float)
    p = np.array([0.1, 0.2, 0.8, 0.9, 0.85, 0.3, 0.2, 0.1, 0.9, 0.95])
    ev = events_from(t, p, high=0.5, low=0.4)
    assert len(ev) == 2 and ev[0]["start_s"] >= 1 and ev[1]["end_s"] >= 9 and ev[1]["end_s"] - ev[1]["start_s"] >= 2
