"""Theft-moment labels: when, inside each shoplifting clip, the theft happens.

Why. Every clip-level model learned *when, where and who* instead of theft (Phase 6), because in
this dataset the clip label is tied to the time of day and the actors. Inside one shoplifting
clip the person, the time and the place stay the same, so "the theft moment vs. the rest of the
same clip" leaves a model nothing to learn but the action itself.

data/theft_times.csv, one row per event (a clip with two thefts has two rows):
    rel_path      clip path as in data/clips.csv
    status        theft | no_theft_visible | unclear
    event         1, 2, ... for status theft; 0 otherwise
    start_s       seconds from the clip start (status theft only)
    end_s
    labeller, labelled_at, note
The labelling window is tools/label_theft.py; the rules are in docs/theft_labelling.md.
"""

from __future__ import annotations

import csv
import datetime as dt
import os
from pathlib import Path

import pandas as pd

STATUSES = ("theft", "no_theft_visible", "unclear")
COLUMNS = ["rel_path", "status", "event", "start_s", "end_s", "labeller", "labelled_at", "note"]
MIN_EVENT_S = 0.2


def clips_to_label(clips: pd.DataFrame) -> pd.DataFrame:
    """The shoplifting clips, development first, then the stress test; in clock order inside each."""
    s = clips[clips["label"] == 1].copy()
    s["duration_s"] = s["frames_decoded"] / s["fps"]
    s["order"] = (s["split"] != "dev").astype(int)
    s = s.sort_values(["order", "start_s", "rel_path"]).reset_index(drop=True)
    return s[["rel_path", "session", "split", "start_s", "duration_s", "fps", "frames_decoded"]]


def load(path: str | Path) -> dict:
    """{rel_path: {"status": ..., "events": [(start, end), ...], "labeller", "labelled_at", "note"}}"""
    path = Path(path)
    out = {}
    if not path.exists():
        return out
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            d = out.setdefault(r["rel_path"], {"status": r["status"], "events": [], "labeller": r.get("labeller", ""),
                                               "labelled_at": r.get("labelled_at", ""), "note": r.get("note", "")})
            if r["status"] == "theft" and r.get("start_s") not in (None, ""):
                d["events"].append((float(r["start_s"]), float(r["end_s"])))
    for d in out.values():
        d["events"].sort()
    return out


def save(path: str | Path, labels: dict) -> None:
    """Write every clip's label, atomically (a crash never leaves half a file)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for rel in sorted(labels):
            d = labels[rel]
            if d["status"] == "theft":
                for k, (a, b) in enumerate(sorted(d["events"]), 1):
                    w.writerow([rel, "theft", k, f"{a:.2f}", f"{b:.2f}", d.get("labeller", ""), d.get("labelled_at", ""),
                                d.get("note", "")])
            else:
                w.writerow([rel, d["status"], 0, "", "", d.get("labeller", ""), d.get("labelled_at", ""), d.get("note", "")])
    os.replace(tmp, path)


def make_label(status: str, events=(), labeller: str = "", note: str = "") -> dict:
    if status not in STATUSES:
        raise ValueError(f"status must be one of {STATUSES}")
    events = sorted((round(float(a), 2), round(float(b), 2)) for a, b in events)
    if status == "theft" and not events:
        raise ValueError("status 'theft' needs at least one event")
    if status != "theft":
        events = []
    return {"status": status, "events": events, "labeller": labeller, "note": note,
            "labelled_at": dt.datetime.now().isoformat(timespec="seconds")}


def validate(labels: dict, clips: pd.DataFrame) -> list[str]:
    """Problems that would break training: unknown clips, normal clips, bad or overlapping events."""
    info = clips.set_index("rel_path")
    problems = []
    for rel, d in labels.items():
        if rel not in info.index:
            problems.append(f"{rel}: not in clips.csv")
            continue
        if info.at[rel, "label"] != 1:
            problems.append(f"{rel}: not a shoplifting clip")
        if d["status"] not in STATUSES:
            problems.append(f"{rel}: unknown status {d['status']!r}")
        dur = info.at[rel, "frames_decoded"] / info.at[rel, "fps"]
        prev_end = -1.0
        for a, b in d["events"]:
            if not (0 <= a < b <= dur + 0.05):
                problems.append(f"{rel}: event {a:.2f}-{b:.2f} s outside 0-{dur:.2f} s or reversed")
            elif b - a < MIN_EVENT_S:
                problems.append(f"{rel}: event {a:.2f}-{b:.2f} s shorter than {MIN_EVENT_S} s")
            if a < prev_end:
                problems.append(f"{rel}: events overlap")
            prev_end = max(prev_end, b)
        if d["status"] == "theft" and not d["events"]:
            problems.append(f"{rel}: status theft without an event")
    return problems


def progress(labels: dict, todo: pd.DataFrame) -> dict:
    done = todo["rel_path"].isin(list(labels))
    st = pd.Series([labels[r]["status"] for r in todo["rel_path"][done]], dtype=object)
    return {"clips": len(todo), "labelled": int(done.sum()),
            "development_left": int((~done & (todo["split"] == "dev")).sum()),
            "stress_left": int((~done & (todo["split"] != "dev")).sum()),
            **{s: int((st == s).sum()) for s in STATUSES}}


def to_frame(labels: dict) -> pd.DataFrame:
    """One row per event (status theft) or per clip (other statuses), for analysis."""
    rows = []
    for rel, d in labels.items():
        if d["status"] == "theft":
            rows += [{"rel_path": rel, "status": "theft", "event": k, "start_s": a, "end_s": b, "length_s": b - a}
                     for k, (a, b) in enumerate(d["events"], 1)]
        else:
            rows.append({"rel_path": rel, "status": d["status"], "event": 0, "start_s": None, "end_s": None,
                         "length_s": None})
    return pd.DataFrame(rows)
