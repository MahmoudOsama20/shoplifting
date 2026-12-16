"""Score a new video with an exported model: the same preprocessing as in training.

    det = Detector("webapp/models/current")          # model.onnx (or model.pt) + model.json
    result = det.score("upload.mp4", progress=print)

Steps (each one is what the model saw during training, Phases 3-4):
1. decode every stride-th frame (5 per second), half resolution, overlays masked;
2. the empty shop = per-pixel median of frames spread over the video itself (in training it was
   the median of the whole recording session; a person who stands still for the whole video
   blends into it);
3. moving pixels -> the person's square tube (128 px), its moving-pixel mask;
4. the input of the exported finalist (Phase 6: R(2+1)D on the grayscale person): only the
   person, grown and feathered, on flat grey, resized to 112, in grayscale, normalised with the
   cache statistics stored in model.json;
5. the whole-video score is the mean over evaluation spans, exactly as at test time; the
   timeline scores overlapping windows of `window_s` seconds every `step_s` seconds.

The result says what the model computed. It is NOT evidence that anybody stole anything:
the locked stress test (Phase 6) showed that every model trained on this dataset follows the
time of day and the actors, not theft. The web app shows it as "needs human review" only.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np

from .data.augment import eval_transform, soft_mask
from .data.cache import TARGET_FPS, TUBE_SIZE, stride_for
from .data.sampling import eval_spans
from .data.tubes import BG_TARGET_FRAMES, process_clip, read_half_frames
from .data.video import uniform_indices

MAX_SECONDS = 600
BROWSER_CODECS = {"avc1", "h264", "x264", "vp80", "vp90", "av01", "hev1", "hvc1"}   # MPEG-4 Part 2 (mp4v, xvid) is not


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=np.float64)))


def probe_video(path: str | Path) -> dict:
    """Frames, fps, size and duration, or ValueError for a file that is not a readable video."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("not a video this server can read")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    code = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
    codec = "".join(chr((code >> 8 * k) & 0xFF) for k in range(4)).strip("\x00 ").lower()
    ok, _ = cap.read()
    cap.release()
    if not ok or fps <= 0 or w <= 0:
        raise ValueError("the video has no readable frames")
    return {"frames": n, "fps": float(fps), "width": w, "height": h, "duration_s": n / fps if n else 0.0,
            "codec": codec, "browser_playable": codec in BROWSER_CODECS}


def own_background(path: str | Path, n_frames: int) -> np.ndarray:
    """Empty shop estimated from the video itself (half resolution, overlays masked)."""
    return np.median(read_half_frames(path, uniform_indices(max(n_frames, 1), BG_TARGET_FRAMES)), axis=0).astype(np.uint8)


def person_input(tube: np.ndarray, mask: np.ndarray, grey: np.ndarray, size: int, gray: bool) -> np.ndarray:
    """Training's 'mask' / 'gray' input (CachedClipDataset._mask_out, eval_transform, _finish)."""
    a = soft_mask(mask)[..., None]
    x = (a * tube.astype(np.float32) + (1 - a) * grey.astype(np.float32)).round().astype(np.uint8)
    x = eval_transform(x, (size, size))
    if gray:
        x = np.repeat(x.astype(np.float32).mean(axis=3, keepdims=True).round().astype(np.uint8), 3, axis=3)
    return x


def windows(n: int, length: int, step: int) -> list[tuple[int, int]]:
    """(start, end) cached-frame ranges covering n frames; the last one ends at the end."""
    if n <= length:
        return [(0, n)]
    starts = list(range(0, n - length + 1, step))
    if starts[-1] != n - length:
        starts.append(n - length)
    return [(s, s + length) for s in starts]


def events_from(centres, probs, duration_s: float, high: float, low: float) -> list[dict]:
    """Flagged stretches that follow the score curve and never overlap.

    Each window's score stands for the slice of time around its centre, up to halfway to the
    neighbouring centres (the first slice starts at 0, the last ends at the end of the video).
    Slices are flagged with hysteresis: a stretch starts where the score reaches `high` and
    continues while it stays at or above `low`; consecutive flagged slices merge.
    """
    c = np.asarray(centres, dtype=float)
    p = np.asarray(probs, dtype=float)
    if len(p) == 0:
        return []
    mids = (c[1:] + c[:-1]) / 2
    lo = np.concatenate([[0.0], mids])
    hi = np.concatenate([mids, [max(float(duration_s), float(c[-1]))]])
    out, first = [], None
    for k, v in enumerate(p):
        if first is None and v >= high:
            first = k
        elif first is not None and v < low:
            out.append((first, k - 1))
            first = None
    if first is not None:
        out.append((first, len(p) - 1))
    return [{"start_s": round(float(lo[a]), 2), "end_s": round(float(hi[b]), 2), "peak": round(float(p[a:b + 1].max()), 3)}
            for a, b in out]


def window_plan(duration_s: float, window_s: float | None = None, step_s: float | None = None) -> tuple[float, float]:
    """Timeline windows: 12 s every 2 s, shorter for short videos (at least ~5 points), never under 3.2 s."""
    w = window_s if window_s is not None else min(12.0, max(3.2, duration_s / 2))
    s = step_s if step_s is not None else min(2.0, max(0.4, (duration_s - w) / 6 if duration_s > w else 0.4))
    return w, s


class Detector:
    def __init__(self, model_dir: str | Path, device: str = "cpu"):
        self.dir = Path(model_dir)
        self.meta = json.loads((self.dir / "model.json").read_text())
        m = self.meta
        self.t, self.size, self.gray = int(m["t"]), int(m["size"]), m["input"] == "gray"
        self.mean = np.asarray(m["mean"], np.float32).reshape(1, 3, 1, 1, 1)
        self.std = np.asarray(m["std"], np.float32).reshape(1, 3, 1, 1, 1)
        self.grey = np.clip(np.round(np.asarray(m["mean"]) * 255), 0, 255).astype(np.uint8)
        onnx_file, pt_file = self.dir / "model.onnx", self.dir / "model.pt"
        if onnx_file.exists():
            import onnxruntime as ort
            self.session = ort.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"])
            self.input_name = self.session.get_inputs()[0].name
            self.backend = "onnxruntime"
            self._run = lambda x: self.session.run(None, {self.input_name: x})[0].reshape(-1)
        elif pt_file.exists():
            import torch
            model = torch.jit.load(str(pt_file), map_location=device).eval()
            self.backend = "torchscript"

            def run(x):
                with torch.no_grad():
                    return model(torch.from_numpy(x).to(device)).float().cpu().numpy().reshape(-1)
            self._run = run
        else:
            raise FileNotFoundError(f"no model.onnx or model.pt in {self.dir}")

    def describe(self) -> dict:
        return {k: self.meta.get(k) for k in ("name", "version", "created", "trained_on", "stress_test", "sha256")} | \
            {"backend": self.backend}

    def logits(self, clips: list[np.ndarray], batch: int = 8) -> np.ndarray:
        """clips: list of (T, size, size, 3) uint8 -> logits."""
        out = []
        for s in range(0, len(clips), batch):
            x = np.stack(clips[s:s + batch]).astype(np.float32).transpose(0, 4, 1, 2, 3) / 255.0
            out.append(self._run(((x - self.mean) / self.std).astype(np.float32)))
        return np.concatenate(out) if out else np.zeros(0)

    def score(self, path: str | Path, window_s: float | None = None, step_s: float | None = None, progress=None) -> dict:
        t0 = time.time()
        say = progress or (lambda *_: None)
        info = probe_video(path)
        if info["duration_s"] > MAX_SECONDS:
            raise ValueError(f"the video is longer than {MAX_SECONDS // 60} minutes")
        say(0.05, "estimating the empty shop")
        bg = own_background(path, info["frames"])
        say(0.2, "finding the person")
        c = process_clip(path, bg, stride_for(info["fps"]), tube_size=TUBE_SIZE)
        n = len(c["tube"])
        x = person_input(c["tube"], c["mask"], self.grey, self.size, self.gray)
        say(0.5, "scoring")
        spans = eval_spans(n, self.t)                                   # the test-time clip score
        clip_logit = float(np.mean(self.logits([x[s] for s in spans])))
        window_s, step_s = window_plan(info["duration_s"], window_s, step_s)
        L = max(self.t, int(round(window_s * TARGET_FPS)))
        S = max(1, int(round(step_s * TARGET_FPS)))
        win = windows(n, L, S)
        idx = [a + uniform_indices(b - a, self.t) for a, b in win]
        wl = self.logits([x[i] for i in idx])
        fps_cached = info["fps"] / stride_for(info["fps"])
        centres = np.array([(a + b) / 2 / fps_cached for a, b in win])
        probs = sigmoid(wl)
        thr = float(sigmoid(self.meta.get("threshold", 0.0)))
        say(1.0, "done")
        return {
            "clip_logit": clip_logit, "clip_score": float(sigmoid(clip_logit)), "threshold": thr,
            "needs_review": bool(sigmoid(clip_logit) >= thr),
            "windows": [{"start_s": round(a / fps_cached, 2), "end_s": round(b / fps_cached, 2),
                         "centre_s": round(float(m), 2), "score": round(float(p), 4)}
                        for (a, b), m, p in zip(win, centres, probs)],
            "window_s": round(window_s, 2), "step_s": round(step_s, 2),
            "events": events_from(centres, probs, info["duration_s"], high=thr, low=max(0.0, thr - 0.1)),
            "person_found": float(c["has_person"].mean()),
            "video": info, "model": self.describe(), "seconds": round(time.time() - t0, 1),
        }

    def thumbnails(self, path: str | Path, out_dir: str | Path, every_s: float = 2.0, width: int = 240) -> list[dict]:
        """JPEG stills every `every_s` seconds for the job page (browsers cannot play every codec)."""
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        info = probe_video(path)
        cap = cv2.VideoCapture(str(path))
        step = max(1, int(round(info["fps"] * every_s)))
        res, i = [], 0
        while cap.grab():
            if i % step == 0:
                ok, f = cap.retrieve()
                if ok:
                    h = int(round(f.shape[0] * width / f.shape[1]))
                    name = f"t{i:06d}.jpg"
                    cv2.imwrite(str(out_dir / name), cv2.resize(f, (width, h), interpolation=cv2.INTER_AREA),
                                [cv2.IMWRITE_JPEG_QUALITY, 80])
                    res.append({"file": name, "time_s": round(i / info["fps"], 2)})
            i += 1
        cap.release()
        return res


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
