"""Tests for Phase 3: person tubes, the clip cache, sampling and augmentation (no PyTorch)."""

import numpy as np
import pandas as pd
import pytest

cv2 = pytest.importorskip("cv2")

from shoplift_core.data.augment import ClipAugment, background_swap, eval_transform  # noqa: E402
from shoplift_core.data.cache import ClipCache, build_cache, plan_cache, stride_for, write_meta  # noqa: E402
from shoplift_core.data.sampling import aggregate_spans, eval_spans, train_indices  # noqa: E402
from shoplift_core.data.tubes import crop_square, foreground_mask, person_box, plan_tube  # noqa: E402


def floor_frame():
    rng = np.random.default_rng(0)
    return (rng.integers(90, 150, (576, 704, 3))).astype(np.uint8)   # textured, static "shop"


def write_video(path, n=40, start_x=100, colour=(0, 0, 255)):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (704, 576))
    if not writer.isOpened():
        pytest.skip("no MPEG-4 encoder in this OpenCV build")
    base = floor_frame()
    for i in range(n):
        f = base.copy()
        x = start_x + 8 * i
        f[250:410, x:x + 60] = colour          # a "person" walking right
        writer.write(f)
    writer.release()


def test_sampling():
    rng = np.random.default_rng(0)
    idx = train_indices(60, 16, rng)
    assert len(idx) == 16 and idx.min() >= 0 and idx.max() < 60 and (np.diff(idx) >= 0).all()
    idx = train_indices(370, 16, rng, max_span=100)
    assert idx.max() - idx.min() < 100
    assert len(eval_spans(60, 16)) == 1
    spans = eval_spans(370, 16, max_span=100, stride=50)
    assert len(spans) == 7 and spans[0].min() == 3 and spans[-1].min() >= 270 and spans[-1].max() == 366
    assert aggregate_spans([0, 0, 1], [1.0, 3.0, -1.0]) == {0: 2.0, 1: -1.0}
    assert stride_for(25) == 5 and stride_for(24.75) == 5


def test_person_box_prefers_moving_blob():
    mask = np.zeros((288, 352), np.uint8)
    mask[20:200, 300:350] = 1          # big static change (a door)
    mask[100:160, 50:70] = 1           # small walking person
    persistence = np.zeros((288, 352), np.float32)
    persistence[20:200, 300:350] = 0.95
    persistence[100:160, 50:70] = 0.2
    assert person_box(mask) == (300, 20, 350, 200)
    assert person_box(mask, persistence) == (50, 100, 70, 160)
    assert person_box(np.zeros_like(mask)) is None


def test_plan_tube_and_crop():
    boxes = [None, (100, 100, 140, 180), None, (110, 100, 150, 180), None]
    tube, side = plan_tube(boxes)
    assert tube.shape == (5, 4) and side >= 96 and (tube[:, 2] - tube[:, 0] == side).all()
    assert plan_tube([None, None])[1] == 288
    img = np.arange(288 * 352 * 3, dtype=np.uint32).reshape(288, 352, 3).astype(np.uint8)
    assert crop_square(img, (-50, -50, 150, 150), 128).shape == (128, 128, 3)   # leaves the image


def test_augment_and_swap():
    rng = np.random.default_rng(1)
    frames = rng.integers(0, 255, (16, 128, 128, 3)).astype(np.uint8)
    out = ClipAugment(size=(112, 112))(frames, rng)
    assert out.shape == (16, 112, 112, 3) and out.dtype == np.uint8
    assert eval_transform(frames, (112, 112)).shape == (16, 112, 112, 3)
    donor = np.zeros((288, 352, 3), np.uint8)
    boxes = np.tile([10, 10, 138, 138], (16, 1))
    kept = background_swap(frames, np.ones((16, 128, 128), np.uint8), donor, boxes)
    assert np.array_equal(kept, frames)                      # all foreground: unchanged
    swapped = background_swap(frames, np.zeros((16, 128, 128), np.uint8), donor, boxes)
    assert swapped.max() == 0                                # all background: donor only


def test_foreground_on_synthetic_frames():
    bg = cv2.resize(floor_frame(), (352, 288), interpolation=cv2.INTER_AREA)
    frame = bg.copy()
    frame[100:180, 60:90] = (255, 0, 0)
    box = person_box(foreground_mask(frame, bg))
    assert box is not None and abs(box[0] - 60) <= 3 and abs(box[3] - 180) <= 3


def test_build_cache_on_synthetic_videos(tmp_path):
    root = tmp_path / "data"
    (root / "a").mkdir(parents=True)
    write_video(root / "a" / "c0.mp4", n=40, start_x=100)
    write_video(root / "a" / "c1.mp4", n=23, start_x=300, colour=(255, 0, 0))
    clips = pd.DataFrame({"rel_path": ["a/c0.mp4", "a/c1.mp4"], "clip_id": ["c0", "c1"], "label": [0, 1],
                          "label_name": ["normal", "shoplifting"], "session": ["S01", "S02"],
                          "block": ["B1", "B2"], "split": ["dev", "dev"], "frames_decoded": [40, 23],
                          "fps": [25.0, 25.0]})
    plan = plan_cache(clips)
    assert list(plan["n_frames"]) == [8, 5] and list(plan["offset"]) == [0, 8]
    index = build_cache(clips, root, tmp_path / "cache", workers=2)
    write_meta(tmp_path / "cache", normalisation={})
    assert (index["error"] == "").all() and list(index["n_decoded"]) == [8, 5]
    cache = ClipCache(tmp_path / "cache")
    f = cache.frames("a/c0.mp4", [0, 7])
    assert f.shape == (2, 128, 128, 3) and cache.frames("a/c1.mp4", [0], "context").shape == (1, 112, 136, 3)
    assert cache.masks("a/c0.mp4", [3]).shape == (1, 128, 128) and cache.masks("a/c0.mp4", [3]).sum() > 0
    assert cache.background("S02").shape == (288, 352, 3)


def test_cached_dataset_backgrounds(tmp_path):
    torch = pytest.importorskip("torch")
    from shoplift_core.data.cache_dataset import CachedClipDataset

    root = tmp_path / "data"
    (root / "a").mkdir(parents=True)
    write_video(root / "a" / "c0.mp4", n=40, start_x=100)
    write_video(root / "a" / "c1.mp4", n=40, start_x=300, colour=(255, 0, 0))
    clips = pd.DataFrame({"rel_path": ["a/c0.mp4", "a/c1.mp4"], "clip_id": ["c0", "c1"], "label": [0, 1],
                          "label_name": ["normal", "shoplifting"], "session": ["S01", "S02"],
                          "block": ["B1", "B2"], "split": ["dev", "dev"], "frames_decoded": [40, 40],
                          "fps": [25.0, 25.0]})
    build_cache(clips, root, tmp_path / "cache", workers=1)
    write_meta(tmp_path / "cache", normalisation={})
    cache = ClipCache(tmp_path / "cache")
    rels = list(clips["rel_path"])
    torch.manual_seed(0)
    for bg in ("swap", "relocate", "mask", "gray", "silhouette"):
        for train in (True, False):
            ds = CachedClipDataset(cache, rels, train=train, background=bg, bg_swap_p=1.0)
            x, y, i = ds[1]
            assert x.shape == (3, 16, 112, 112) and torch.isfinite(x).all() and float(y) == 1.0
    for probe in ("background", "swap"):
        assert CachedClipDataset(cache, rels, probe=probe, background="relocate")[0][0].shape == (3, 16, 112, 112)
    with pytest.raises(ValueError):
        CachedClipDataset(cache, rels, background="mask", probe="background")
    for train in (True, False):                                  # gray: the three channels are equal
        xg = CachedClipDataset(cache, rels, train=train, background="gray")[1][0]
        raw = xg * ds.std + ds.mean
        assert torch.allclose(raw[0], raw[1], atol=1e-5) and torch.allclose(raw[1], raw[2], atol=1e-5)
    xs = CachedClipDataset(cache, rels, background="silhouette")[1][0]
    raw = (xs * ds.std + ds.mean) * 255                          # silhouette: only grey and white (plus the feather)
    assert raw.max() > 250 and (raw >= ds.grey.min() - 1).all()
    with pytest.raises(ValueError):
        CachedClipDataset(cache, rels, background="silhouette", probe="swap")
    ctx = CachedClipDataset(cache, rels, view="context", train=True)
    assert ctx[0][0].shape == (3, 16, 112, 136)


def test_train_without_validation(tmp_path):
    """Leave-one-recording-out (Phase 4d): no validation set, fixed epochs, threshold 0."""
    pytest.importorskip("torch")
    import json
    from shoplift_core.train import RunConfig, run

    root = tmp_path / "data"
    (root / "a").mkdir(parents=True)
    rels, rows = [], []
    for i, (label, x, col) in enumerate(((0, 100, (0, 0, 255)), (0, 120, (0, 0, 200)), (1, 300, (255, 0, 0)),
                                         (1, 320, (200, 0, 0)))):
        write_video(root / "a" / f"c{i}.mp4", n=40, start_x=x, colour=col)
        rels.append(f"a/c{i}.mp4")
        rows.append({"rel_path": rels[-1], "clip_id": f"c{i}", "label": label,
                     "label_name": ["normal", "shoplifting"][label], "session": f"S{i}", "block": f"B{label}",
                     "split": "dev", "frames_decoded": 40, "fps": 25.0})
    build_cache(pd.DataFrame(rows), root, tmp_path / "cache", workers=1)
    write_meta(tmp_path / "cache", normalisation={})
    splits = {"version": 2, "n_splits": 2, "validation": False, "group_by": "recording", "stress_test": [],
              "folds": {"0": {rels[0]: 0, rels[2]: 0, rels[1]: 1, rels[3]: 1}}}
    (tmp_path / "splits.json").write_text(json.dumps(splits))
    cfg = RunConfig(model="r2plus1d", background="gray", epochs=2, batch_size=2, num_workers=0, eval_every=1,
                    model_kwargs={})
    res = run(cfg, tmp_path / "cache", tmp_path / "splits.json", tmp_path / "runs", device="cpu")
    assert res["threshold"] == 0.0 and res["epochs_run"] == 2 and res["best_epoch"] == 2
    pred = pd.read_csv(tmp_path / "runs" / cfg.name / "predictions.csv")
    assert set(pred["role"]) == {"test"} and len(pred) == 2
