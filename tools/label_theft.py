"""Mark the theft moment in every shoplifting clip (one OpenCV window, keyboard driven).

    python tools/label_theft.py --videos "E:\\Cellula Technologies\\P3\\Shop DataSet" --labeller MO

It plays every codec of the dataset (browsers cannot play the MPEG-4 Part 2 clips), opens the
first clip without a label, and writes data/theft_times.csv after every decision, so you can stop
at any time and start again later. Rules for what counts as start and end: docs/theft_labelling.md.

Keys
    space            play / pause                  w / s       faster / slower (0.25x - 2x)
    d  or  ->        +1 s                          a  or  <-   -1 s
    x  or  .         +1 frame                      z  or  ,    -1 frame
    1  or  [         mark START here               2  or  ]    mark END here (adds the event)
    r  or  backspace remove the last event (or the pending start)
    t  or  enter     save as THEFT (needs >= 1 event) and go to the next clip
    n                save as NO THEFT VISIBLE and go on      u   save as UNCLEAR and go on
    b                previous clip                 k           next clip without saving
    j                next clip without a label     h           show / hide this help
    q  or  esc       quit (everything decided is already saved)
    mouse            click or drag on the timeline to jump there
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from shoplift_core.labeling import clips_to_label, load, make_label, progress, save  # noqa: E402

WINDOW = "theft moments  (h = help)"
SPEEDS = [0.25, 0.5, 1.0, 2.0]
PANEL = 96
RED, ORANGE, WHITE, GREY, GREEN = (40, 40, 230), (0, 150, 255), (245, 245, 245), (140, 140, 140), (90, 200, 90)
HELP = [l for l in __doc__.split("Keys")[1].strip("\n").splitlines() if l.strip()]

# key codes of cv2.waitKeyEx: letters as ASCII; arrows differ between Windows and Linux
LEFT, RIGHT = {2424832, 65361}, {2555904, 65363}
ENTER, BACKSPACE, ESC = {13, 10}, {8, 127}, {27}


def load_clip(path: Path) -> tuple[list[bytes], float]:
    """Every frame of a clip, JPEG-encoded in memory (exact frame stepping, little RAM), and its fps."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes())
    cap.release()
    if not frames:
        raise IOError(f"no frames in {path}")
    return frames, float(fps)


class Labeler:
    """State and drawing of the labelling window; run() adds the window and the keyboard."""

    def __init__(self, videos: Path, labels_path: Path, todo: pd.DataFrame, labeller: str = "", scale: float = 1.25):
        self.videos, self.labels_path, self.todo = Path(videos), Path(labels_path), todo.reset_index(drop=True)
        self.labeller, self.scale = labeller, scale
        self.labels = load(self.labels_path)
        self.help = False
        self.message = ""
        self.quit = False
        first = self.next_unlabelled(-1)
        self.open(first if first is not None else 0)

    # ---------------------------------------------------------------- clips
    def next_unlabelled(self, after: int):
        for i in range(after + 1, len(self.todo)):
            if self.todo.at[i, "rel_path"] not in self.labels:
                return i
        return None

    def open(self, i: int):
        self.i = max(0, min(i, len(self.todo) - 1))
        self.rel = self.todo.at[self.i, "rel_path"]
        self.frames, self.fps = load_clip(self.videos / self.rel)
        self.n = len(self.frames)
        self.pos, self.playing, self.speed = 0, False, 1.0
        old = self.labels.get(self.rel)
        self.events = list(old["events"]) if old else []
        self.pending = None
        self.message = f"already labelled: {old['status']}" if old else ""

    @property
    def t(self) -> float:
        return self.pos / self.fps

    @property
    def duration(self) -> float:
        return self.n / self.fps

    # ---------------------------------------------------------------- actions
    def seek(self, frame: int):
        self.pos = int(max(0, min(self.n - 1, frame)))

    def mark_start(self):
        self.pending = self.t
        self.message = f"start at {self.t:.2f} s: now go to the end and press 2"

    def mark_end(self):
        if self.pending is None:
            self.message = "press 1 at the start first"
            return
        a, b = sorted((self.pending, self.t))
        if b - a < 0.2:
            self.message = "too short: the end must be at least 0.2 s after the start"
            return
        self.events.append((a, b))
        self.events.sort()
        self.pending = None
        self.message = f"event {a:.2f}-{b:.2f} s added ({len(self.events)} in this clip)"

    def remove_last(self):
        if self.pending is not None:
            self.pending = None
            self.message = "pending start removed"
        elif self.events:
            a, b = self.events.pop()
            self.message = f"removed {a:.2f}-{b:.2f} s"

    def decide(self, status: str) -> bool:
        if status == "theft" and not self.events:
            self.message = "no event yet: mark START (1) and END (2) first, or press n / u"
            return False
        self.labels[self.rel] = make_label(status, self.events if status == "theft" else (), self.labeller)
        save(self.labels_path, self.labels)
        nxt = self.next_unlabelled(self.i)
        if nxt is None:
            nxt = min(self.i + 1, len(self.todo) - 1)
            if all(r in self.labels for r in self.todo["rel_path"]):
                self.message = "every clip is labelled: thank you!"
        self.open(nxt)
        return True

    def handle(self, key: int):
        """One key press (cv2.waitKeyEx code)."""
        if key == -1:
            return
        c = chr(key).lower() if 0 <= key < 256 else ""
        step = max(1, int(round(self.fps)))
        if c == " ":
            self.playing = not self.playing
        elif c == "d" or key in RIGHT:
            self.seek(self.pos + step)
        elif c == "a" or key in LEFT:
            self.seek(self.pos - step)
        elif c in ("x", "."):
            self.playing = False
            self.seek(self.pos + 1)
        elif c in ("z", ","):
            self.playing = False
            self.seek(self.pos - 1)
        elif c == "w":
            self.speed = SPEEDS[min(len(SPEEDS) - 1, SPEEDS.index(self.speed) + 1)]
        elif c == "s":
            self.speed = SPEEDS[max(0, SPEEDS.index(self.speed) - 1)]
        elif c in ("1", "["):
            self.mark_start()
        elif c in ("2", "]"):
            self.mark_end()
        elif c == "r" or key in BACKSPACE:
            self.remove_last()
        elif c == "t" or key in ENTER:
            self.decide("theft")
        elif c == "n":
            self.decide("no_theft_visible")
        elif c == "u":
            self.decide("unclear")
        elif c == "b":
            self.open(self.i - 1)
        elif c == "k":
            self.open(self.i + 1)
        elif c == "j":
            nxt = self.next_unlabelled(self.i)
            if nxt is None:
                self.message = "no clip after this one is without a label"
            else:
                self.open(nxt)
        elif c == "h":
            self.help = not self.help
        elif c == "q" or key in ESC:
            self.quit = True

    def tick(self):
        """Advance one frame while playing; stop at the end."""
        if self.playing:
            if self.pos >= self.n - 1:
                self.playing = False
            else:
                self.pos += 1

    def delay_ms(self) -> int:
        return max(1, int(1000 / (self.fps * self.speed)))

    # ---------------------------------------------------------------- drawing
    def bar_geometry(self, width: int):
        return 12, width - 12, 10, 34                                 # x0, x1, y0, y1 inside the panel

    def click(self, x: int, y: int, width: int, frame_h: int):
        x0, x1, y0, y1 = self.bar_geometry(width)
        if frame_h + y0 - 6 <= y <= frame_h + y1 + 6:
            self.seek(round((x - x0) / max(1, x1 - x0) * (self.n - 1)))

    def render(self) -> np.ndarray:
        f = cv2.imdecode(np.frombuffer(self.frames[self.pos], np.uint8), cv2.IMREAD_COLOR)
        if self.scale != 1:
            f = cv2.resize(f, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_LINEAR)
        h, w = f.shape[:2]
        panel = np.full((PANEL, w, 3), 32, np.uint8)
        x0, x1, y0, y1 = self.bar_geometry(w)
        cv2.rectangle(panel, (x0, y0), (x1, y1), (70, 70, 70), -1)
        X = lambda s: int(x0 + (x1 - x0) * s / max(self.duration, 1e-6))
        for a, b in self.events:
            cv2.rectangle(panel, (X(a), y0), (max(X(b), X(a) + 2), y1), RED, -1)
        if self.pending is not None:
            a, b = sorted((self.pending, self.t))
            cv2.rectangle(panel, (X(a), y0), (max(X(b), X(a) + 2), y1), ORANGE, -1)
        for s in range(int(self.duration) + 1):
            cv2.line(panel, (X(s), y1), (X(s), y1 + (6 if s % 5 == 0 else 3)), GREY, 1)
        cx = X(self.t)
        cv2.line(panel, (cx, y0 - 4), (cx, y1 + 4), WHITE, 2)
        old = self.labels.get(self.rel)
        state = "PLAY" if self.playing else "pause"
        line1 = (f"clip {self.i + 1}/{len(self.todo)} ({self.todo.at[self.i, 'split']}, {self.todo.at[self.i, 'session']})  "
                 f"{Path(self.rel).name}   {self.t:5.2f} / {self.duration:5.2f} s   {self.speed:g}x {state}")
        p = progress(self.labels, self.todo)
        line2 = (f"events: " + (", ".join(f"{a:.2f}-{b:.2f}" for a, b in self.events) or "none")
                 + f"   | saved: {old['status'] if old else '-'}   | done {p['labelled']}/{p['clips']}")
        cv2.putText(panel, line1, (x0, y1 + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA)
        cv2.putText(panel, line2, (x0, y1 + 46), cv2.FONT_HERSHEY_SIMPLEX, 0.5, GREEN if old else GREY, 1, cv2.LINE_AA)
        if self.message:
            (tw, th), _ = cv2.getTextSize(self.message, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            cv2.rectangle(f, (6, 8), (18 + tw, 18 + th), (0, 0, 0), -1)
            cv2.putText(f, self.message, (12, 12 + th), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 230, 255), 1, cv2.LINE_AA)
        if self.help:
            box = f.copy()
            cv2.rectangle(box, (8, 40), (w - 8, 48 + 21 * len(HELP)), (0, 0, 0), -1)
            f = cv2.addWeighted(box, 0.75, f, 0.25, 0)
            for k, l in enumerate(HELP):
                cv2.putText(f, l.strip(), (16, 62 + 21 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA)
        return np.vstack([f, panel])

    # ---------------------------------------------------------------- window
    def run(self):
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        drag = {"on": False}

        def on_mouse(ev, x, y, flags, _):
            if ev == cv2.EVENT_LBUTTONDOWN:
                drag["on"] = True
            if ev == cv2.EVENT_LBUTTONUP:
                drag["on"] = False
            if ev == cv2.EVENT_LBUTTONDOWN or (ev == cv2.EVENT_MOUSEMOVE and drag["on"]):
                img_h = int(round(576 * self.scale))
                self.click(x, y, int(round(704 * self.scale)), img_h)

        cv2.setMouseCallback(WINDOW, on_mouse)
        while not self.quit:
            cv2.imshow(WINDOW, self.render())
            key = cv2.waitKeyEx(self.delay_ms() if self.playing else 30)
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            self.handle(key)
            self.tick()
        cv2.destroyAllWindows()
        p = progress(self.labels, self.todo)
        print(f"saved {self.labels_path}: {p['labelled']}/{p['clips']} clips labelled "
              f"({p['theft']} theft, {p['no_theft_visible']} no theft visible, {p['unclear']} unclear)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--videos", default=str(REPO.parent / "Shop DataSet"),
                    help="folder that holds 'shop lifters/' (default: ../Shop DataSet next to the repository)")
    ap.add_argument("--labels", default=str(REPO / "data" / "theft_times.csv"))
    ap.add_argument("--labeller", default="")
    ap.add_argument("--scale", type=float, default=1.25, help="window size (1.0 = 704 x 576)")
    ap.add_argument("--dev-only", action="store_true", help="skip the 44 stress-test clips")
    a = ap.parse_args(argv)
    videos = Path(a.videos)
    if not (videos / "shop lifters").is_dir():
        sys.exit(f"'shop lifters' not found in {videos}: pass --videos with the dataset folder")
    todo = clips_to_label(pd.read_csv(REPO / "data" / "clips.csv"))
    if a.dev_only:
        todo = todo[todo["split"] == "dev"]
    Labeler(videos, Path(a.labels), todo, a.labeller, a.scale).run()


if __name__ == "__main__":
    main()
