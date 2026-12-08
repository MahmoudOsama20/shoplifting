"""Recording sessions, class time blocks and the locked stress test.

Session: consecutive clips of one class, with less than `gap_s` seconds of clock
time between one clip's end and the next one's start, cut into pieces of at most
`max_len_s` seconds. Neighbouring clips share actor, outfit, light and take, so a
session is the unit that never straddles train and test. The length cap matters:
the camera recorded almost without pause, so without it a whole time block could
become one session and leave too few groups for 5 folds.

Time block: a maximal run of one class along the day. Every block except the
first and last sits between two blocks of the other class, which is what makes
a held-out block a test that punishes time-of-day and shop-state shortcuts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .audit import parse_clock, seconds_to_clock

SESSION_GAP_S = 180
SESSION_MAX_LEN_S = 600
DEFAULT_STRESS_WINDOWS = (("shoplifting", "10:30:00", "12:00:00"), ("normal", "12:00:00", "13:25:00"))


def assign_sessions(clips: pd.DataFrame, gap_s: float = SESSION_GAP_S,
                    max_len_s: float = SESSION_MAX_LEN_S) -> pd.DataFrame:
    """Add 'session' and 'block' columns. Clips without a clock time get their own 'U…' session.

    A new session starts when the class changes, when the clock jumps more than
    `gap_s` seconds, or when the session would run longer than `max_len_s`.
    """
    df = clips.copy()
    placed = df[df["start_s"].notna()].sort_values(["start_s", "rel_path"])
    sessions, blocks = [], []
    n_session = n_block = 0
    prev_label = prev_end = session_start = None
    for label, start, end in zip(placed["label"], placed["start_s"], placed["end_s"]):
        if label != prev_label:
            n_block += 1
        if (label != prev_label or start - prev_end > gap_s or end - session_start > max_len_s):
            n_session += 1
            session_start = start
        sessions.append(f"S{n_session:02d}")
        blocks.append(f"B{n_block}")
        prev_label, prev_end = label, max(end, prev_end) if label == prev_label else end
    df.loc[placed.index, "session"] = sessions
    df.loc[placed.index, "block"] = blocks
    unplaced = df.index[df["start_s"].isna()]
    df.loc[unplaced, "session"] = [f"U{n:03d}" for n in range(1, len(unplaced) + 1)]
    df.loc[unplaced, "block"] = ""
    return df


def session_table(clips: pd.DataFrame) -> pd.DataFrame:
    """One row per session: class, clock span, clip count and file-name families."""
    rows = []
    for session, g in clips.groupby("session", sort=False):
        g = g.sort_values("start_s")
        rows.append({
            "session": session,
            "label_name": g["label_name"].iloc[0],
            "block": g["block"].iloc[0],
            "start": seconds_to_clock(g["start_s"].min()),
            "end": seconds_to_clock(g["end_s"].max()),
            "n_clips": len(g),
            "families": ", ".join(sorted(g["family"].unique())),
            "example_clip": g["rel_path"].iloc[len(g) // 2],
        })
    out = pd.DataFrame(rows)
    order = out["session"].str[1:].astype(int) + np.where(out["session"].str.startswith("U"), 10_000, 0)
    return out.iloc[np.argsort(order.to_numpy())].reset_index(drop=True)


def block_table(clips: pd.DataFrame) -> pd.DataFrame:
    """One row per time block, in clock order."""
    placed = clips[clips["block"] != ""]
    rows = []
    for block, g in placed.groupby("block", sort=False):
        rows.append({
            "block": block,
            "label_name": g["label_name"].iloc[0],
            "start_s": g["start_s"].min(),
            "end_s": g["end_s"].max(),
            "n_clips": len(g),
            "n_sessions": g["session"].nunique(),
        })
    out = pd.DataFrame(rows).sort_values("start_s").reset_index(drop=True)
    out["start"] = out["start_s"].map(seconds_to_clock)
    out["end"] = out["end_s"].map(seconds_to_clock)
    out["between_other_class"] = [0 < i < len(out) - 1 for i in range(len(out))]
    return out


def select_stress_blocks(blocks: pd.DataFrame, windows=DEFAULT_STRESS_WINDOWS) -> list[str]:
    """Blocks of the given class whose clock span overlaps each window. Whole blocks only."""
    chosen = []
    for label_name, start, end in windows:
        a, b = parse_clock(start), parse_clock(end)
        hit = blocks[(blocks["label_name"] == label_name) & (blocks["start_s"] < b) & (blocks["end_s"] > a)]
        chosen += hit["block"].tolist()
    return sorted(set(chosen), key=lambda s: int(s[1:]))


def find_overlaps(clips: pd.DataFrame, tolerance_s: float = 1.0) -> pd.DataFrame:
    """Pairs of clips whose clock spans overlap: the same moment filmed twice."""
    placed = clips[clips["start_s"].notna()].sort_values("start_s")
    rows = []
    recs = placed[["rel_path", "start_s", "end_s"]].to_dict("records")
    for i, a in enumerate(recs):
        for b in recs[i + 1:]:
            if b["start_s"] >= a["end_s"] - tolerance_s:
                break
            rows.append({"clip_a": a["rel_path"], "clip_b": b["rel_path"],
                         "overlap_s": round(min(a["end_s"], b["end_s"]) - b["start_s"], 1)})
    return pd.DataFrame(rows, columns=["clip_a", "clip_b", "overlap_s"])


def suspicious_times(clips: pd.DataFrame, max_jump_s: float = 900) -> list[str]:
    """Clips whose clock time is far from both file-number neighbours of the same family
    (K - 1 and K + 1) while those two neighbours are close to each other.

    Consecutive file numbers were recorded one after the other, so such a clip is
    most likely an OCR misreading. Look at its clock crops before trusting it.
    """
    out = []
    placed = clips[clips["start_s"].notna()]
    for _, g in placed.groupby(["label", "family"]):
        g = g.sort_values("number")
        num, t, rel = g["number"].to_numpy(), g["start_s"].to_numpy(), g["rel_path"].to_numpy()
        for i in range(1, len(g) - 1):
            if num[i - 1] != num[i] - 1 or num[i + 1] != num[i] + 1:
                continue
            if (abs(t[i + 1] - t[i - 1]) <= max_jump_s and abs(t[i] - t[i - 1]) > max_jump_s
                    and abs(t[i + 1] - t[i]) > max_jump_s):
                out.append(str(rel[i]))
    return sorted(out)
