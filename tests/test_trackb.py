"""Track B on synthetic data: no model is downloaded (a fake encoder stands in)."""

import types

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from shoplift_core.trackb import heads as H  # noqa: E402
from shoplift_core.trackb.encoders import FrozenVideoEncoder  # noqa: E402
from shoplift_core.trackb.evaluate import (by_normal_recording, chance_band, compare_with,  # noqa: E402
                                           fold_results, fuse, run_heads)
from shoplift_core.trackb.frames import GREY, person_tubes, windows  # noqa: E402
from shoplift_core.trackb.pose import (FRAME_DIM, flip_features, normalise, select_person,  # noqa: E402
                                       summary_features)


def test_windows():
    assert [w[0] for w in windows(40)] == [0, 8, 16, 24] and all(len(w) == 16 for w in windows(40))
    assert [w[0] for w in windows(27)] == [0, 8, 11]                 # the end is always covered
    w = windows(10)
    assert len(w) == 1 and len(w[0]) == 16 and w[0].max() == 9


def test_person_tubes_variants():
    n = 3
    frames = np.zeros((n, 576, 704, 3), np.uint8)
    frames[:, 200:400, 300:360] = (200, 30, 30)                       # a red "person"
    boxes = np.tile(np.array([[120, 80, 220, 180]]), (n, 1))          # half resolution
    masks = np.zeros((n, 128, 128), np.uint8)
    masks[:, 30:110, 40:90] = 1
    bg = np.full((288, 352, 3), 77, np.uint8)
    t = person_tubes(frames, boxes, masks, 64, bg)
    assert {k: v.shape for k, v in t.items()} == {k: (n, 64, 64, 3) for k in ("rgb", "gray", "shop")}
    assert (t["gray"][..., 0] == t["gray"][..., 1]).all()             # no colour
    assert (t["rgb"][:, 0, 0] == GREY).all()                          # outside the person: flat grey
    assert (t["shop"] == 77).all()                                    # the control sees only the shop


def test_pose_helpers():
    boxes = np.array([[0, 0, 10, 10], [100, 100, 200, 300], [120, 90, 180, 260]], float)
    assert select_person(boxes, np.array([0.9, 0.3, 0.95]), (90, 80, 260, 320)) == 2
    assert select_person(boxes[:1], np.array([0.9]), (90, 80, 260, 320)) == -1
    rng = np.random.default_rng(0)
    kp = np.zeros((6, 17, 3), np.float32)
    kp[..., :2] = rng.uniform(100, 300, (6, 17, 2))
    kp[:, 11, :2], kp[:, 12, :2] = (200, 300), (220, 300)            # hips
    kp[:, 5, :2], kp[:, 6, :2] = (200, 200), (220, 200)              # shoulders: torso 100 px
    kp[..., 2] = 0.9
    found = np.array([1, 1, 0, 1, 1, 1], bool)
    f = normalise(kp, found)
    assert f.shape == (6, FRAME_DIM) and (f[2] == 0).all() and f[0, 85] == 1
    rel = f[0, :34].reshape(17, 2)
    assert np.allclose(rel[[11, 12]].mean(0), 0, atol=1e-5) and np.isclose(rel[5, 1], -1.0, atol=1e-5)
    assert np.allclose(flip_features(flip_features(f)), f)
    assert summary_features(f).ndim == 1


class _FakeModel(torch.nn.Module):
    def __init__(self, dim=12):
        super().__init__()
        self.lin = torch.nn.Linear(3, dim)

    def forward(self, pixel_values):
        b, t, c, h, w = pixel_values.shape
        x = pixel_values.mean((3, 4))                                 # (b, t, 3)
        x = x.reshape(b, t // 2, 2, 3).mean(2)                        # 2-frame tubelets
        tok = self.lin(x)[:, :, None, :].expand(b, t // 2, 4, -1).reshape(b, t // 2 * 4, -1)
        return types.SimpleNamespace(last_hidden_state=tok)


def fake_encoder():
    enc = FrozenVideoEncoder("videomae", device="cpu", model=_FakeModel().float())
    enc.size, enc.dim = 32, 12
    return enc


def test_encoder_wrapper_shapes():
    out = fake_encoder()(np.random.default_rng(0).integers(0, 255, (2, 16, 32, 32, 3), dtype=np.uint8))
    assert out.shape == (2, 8, 12) and out.dtype == np.float16


def test_extract_process_on_a_synthetic_cache(tmp_path):
    from test_cache import write_video
    from shoplift_core.data.cache import ClipCache, build_cache, write_meta
    from shoplift_core.trackb.extract import clip_path, load_streams, process

    root = tmp_path / "data"
    (root / "a").mkdir(parents=True)
    rows = []
    for i in range(2):
        write_video(root / "a" / f"c{i}.mp4", n=60, start_x=100 + 50 * i)
        rows.append({"rel_path": f"a/c{i}.mp4", "clip_id": f"c{i}", "label": i, "label_name": "x", "session": "S1",
                     "block": "B1", "split": "dev", "frames_decoded": 60, "fps": 25.0})
    build_cache(pd.DataFrame(rows), root, tmp_path / "cache", workers=1)
    write_meta(tmp_path / "cache", normalisation={})
    cache = ClipCache(tmp_path / "cache")
    res = process(cache, root, 0, {"videomae": fake_encoder()}, ("gray", "rgb", "shop"), pose_model=None, device="cpu")
    n = cache.n_frames("a/c0.mp4")
    assert set(res) == {"videomae__gray", "videomae__rgb", "videomae__shop"}
    assert res["videomae__gray"].shape == (len(windows(n)), 8, 12)
    out = tmp_path / "feat"
    clip_path(out, 0).parent.mkdir(parents=True)
    np.savez(clip_path(out, 0), **res)
    got = load_streams(out, cache.index, ["videomae__gray"])
    assert list(got["videomae__gray"]) == ["a/c0.mp4"]


def test_heads_and_evaluation_on_separable_streams():
    rng = np.random.default_rng(0)
    recs = {f"R{i}": i % 2 for i in range(6)}                        # 3 normal, 3 shoplifting recordings
    rels, labels, rec_of = [], {}, {}
    for r, lab in recs.items():
        for k in range(8):
            rel = f"{r}_{k}.mp4"
            rels.append(rel)
            labels[rel], rec_of[rel] = lab, r
    labels = pd.Series(labels)
    shift = np.r_[np.ones(8), -np.ones(8)]                         # a direction, not a mean (LayerNorm removes means)
    tokens = {r: (rng.normal(0, 1, (int(rng.integers(1, 4)), 8, 16)) + 1.5 * labels[r] * shift).astype(np.float16)
              for r in rels}
    pose = {}
    for r in rels:
        seq = rng.normal(0, 0.2, (int(rng.integers(10, 30)), FRAME_DIM)).astype(np.float32)
        seq[:, 51:85] += 0.5 * labels[r]                              # the thieves move more
        seq[:, 85] = 1
        pose[r] = seq
    normal = [r for r, lab in recs.items() if lab == 0]
    shop = [r for r, lab in recs.items() if lab == 1]
    folds = {str(s): {rel: next(i for i in range(3) if rec_of[rel] in (normal[i], shop[(i + s) % 3])) for rel in rels}
             for s in range(2)}
    splits = {"n_splits": 3, "validation": False, "folds": folds}
    preds = run_heads({"enc__gray": tokens, "pose": pose}, labels, splits, seeds=[0, 1], folds=[0, 1, 2],
                      epochs={"attentive": 30, "posenet": 20}, log=lambda *a: None)
    assert set(zip(preds["stream"], preds["head"])) == {("enc__gray", "linear"), ("enc__gray", "attentive"),
                                                        ("pose", "linear"), ("pose", "posenet")}
    assert (preds.groupby(["stream", "head", "seed"]).size() == len(rels)).all()   # every clip tested once per seed
    preds = pd.concat([preds, fuse(preds, [("enc__gray", "attentive"), ("pose", "posenet")])])
    res = fold_results(preds)
    assert res.groupby(["model", "view"])["roc_auc"].mean().min() > 0.8
    ref = res[(res["model"] == "pose") & (res["view"] == "linear")][["seed", "fold", "roc_auc"]]
    cmp = compare_with(res, ref)
    assert len(cmp) == 5 and cmp.loc[(cmp["model"] == "pose") & (cmp["view"] == "linear"), "minus_Track_A"].iloc[0] == 0
    tab = by_normal_recording(preds, pd.Series(rec_of))
    assert set(tab.columns) >= {"stream", "head", "R0", "R2", "R4"} and tab[["R0", "R2", "R4"]].min().min() > 0.8
    lo, mid, hi = chance_band(labels, splits, [0, 1], [0, 1, 2], trials=20, dims=8)
    assert 0.3 < lo < mid < hi < 0.7


def test_vector_streams_get_the_linear_head_only():
    rng = np.random.default_rng(1)
    rels = [f"c{i}" for i in range(24)]
    labels = pd.Series({r: i % 2 for i, r in enumerate(rels)})
    vec = {r: np.array([labels[r] + rng.normal(0, 0.3), rng.normal()], np.float32) for r in rels}
    splits = {"n_splits": 2, "validation": False, "folds": {"0": {r: i // 12 for i, r in enumerate(rels)}}}
    preds = run_heads({"clock_time": vec}, labels, splits, [0], [0, 1], log=lambda *a: None)
    assert set(preds["head"]) == {"linear"} and len(preds) == 24


def test_run_pose_with_a_fake_yolo():
    from shoplift_core.trackb.pose import run_pose

    class R:
        def __init__(self, boxes, conf):
            t = torch.tensor
            self.boxes = types.SimpleNamespace(xyxy=t(boxes, dtype=torch.float32), conf=t(conf, dtype=torch.float32))
            self.boxes.__len__ = lambda: len(boxes)
            kp = torch.zeros(len(boxes), 17, 3)
            for i, b in enumerate(boxes):
                kp[i, :, 0], kp[i, :, 1], kp[i, :, 2] = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, 0.9
            self.keypoints = types.SimpleNamespace(data=kp)

    class Boxes(types.SimpleNamespace):
        def __len__(self):
            return len(self.xyxy)

    class Fake:
        def predict(self, frames, **kw):
            out = []
            for i, f in enumerate(frames):
                assert f.shape == (576, 704, 3)
                r = R([[10, 10, 50, 90], [300, 200, 360, 400]] if i % 2 == 0 else [], [0.9, 0.8] if i % 2 == 0 else [])
                r.boxes = Boxes(xyxy=r.boxes.xyxy, conf=r.boxes.conf)
                out.append(r)
            return out

    frames = np.zeros((4, 576, 704, 3), np.uint8)
    tubes = np.tile(np.array([[250, 150, 450, 450]]), (4, 1))
    kp, found = run_pose(Fake(), frames, tubes, batch=4, device="cpu")
    assert found.tolist() == [True, False, True, False]
    assert np.allclose(kp[0, 0, :2], [330, 300])                    # the person inside the tube, not the other one
