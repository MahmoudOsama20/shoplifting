"""Figures for the data audit: timeline, clip lengths, motion maps and contact sheets."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

# Categorical slots 1 and 2 of the project palette; neutral inks for text, grid and axes.
CLASS_COLORS = {"normal": "#257de0", "shoplifting": "#f47230"}
INK, QUIET, GRID, AXIS, BAND = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#efefef"
# Single-hue sequential ramp (blue, light to dark) for magnitudes.
SEQUENTIAL = ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]


def _style(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=QUIET, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_timeline(clips: pd.DataFrame, stress_blocks: list[str], path: str | Path | None = None):
    """Each clip as a bar on its class's lane, along the clock; held-out blocks shaded."""
    import matplotlib.pyplot as plt

    placed = clips[clips["start_s"].notna()]
    lanes = {"normal": 1, "shoplifting": 0}
    fig, ax = plt.subplots(figsize=(14, 3.0))
    pad = 180 / 3600
    for block, g in placed[placed["block"].isin(stress_blocks)].groupby("block"):
        a, b = g["start_s"].min() / 3600, g["end_s"].max() / 3600
        ax.axvspan(a - pad, b + pad, color=BAND, zorder=0, linewidth=0)
        ax.text((a + b) / 2, 1.62, f"stress test ({block})", ha="center", va="bottom", fontsize=9, color=QUIET)
    for name, lane in lanes.items():
        g = placed[placed["label_name"] == name]
        ax.broken_barh(list(zip(g["start_s"] / 3600, (g["end_s"] - g["start_s"]).clip(lower=8) / 3600)),
                       (lane - 0.3, 0.6), facecolors=CLASS_COLORS[name], linewidth=0)
    ax.set_yticks([0, 1], ["shoplifting", "normal"])
    hours = np.arange(int(placed["start_s"].min() // 3600), int(placed["end_s"].max() // 3600) + 2)
    ax.set_xticks(hours, [f"{h:02d}:00" for h in hours])
    ax.set_xlim(hours[0], hours[-1])
    ax.set_ylim(-0.6, 1.9)
    ax.set_xlabel("Clock time on 23 Feb 2024 (burned-in timestamp)", color=QUIET)
    ax.set_title("The two classes were filmed in separate time blocks", loc="left", fontsize=12, color=INK)
    _style(ax)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig


def plot_lengths(clips: pd.DataFrame, path: str | Path | None = None):
    """Frames per clip, one step line per class (25 fps: 250 frames = 10 s)."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 3.2))
    lo = int(clips["frames_decoded"].min() // 25 * 25)
    bins = np.arange(lo, clips["frames_decoded"].max() + 50, 25)
    for name, color in CLASS_COLORS.items():
        v = clips.loc[clips["label_name"] == name, "frames_decoded"]
        counts, edges = np.histogram(v, bins=bins)
        ax.stairs(counts, edges, color=color, linewidth=2, label=f"{name} (median {int(v.median())})")
        peak = int(np.argmax(counts))
        ax.text((edges[peak] + edges[peak + 1]) / 2, counts[peak] + 0.5, name, color=QUIET,
                ha="center", va="bottom", fontsize=9)
    ax.set_xlabel("Frames per clip", color=QUIET)
    ax.set_ylabel("Clips", color=QUIET)
    ax.set_title("Clip lengths by class", loc="left", fontsize=12, color=INK)
    ax.legend(frameon=False, labelcolor=QUIET)
    _style(ax)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig


def plot_motion_maps(clips: pd.DataFrame, motion: np.ndarray, backdrop: np.ndarray | None = None,
                     path: str | Path | None = None):
    """Where movement happens in each class: mean motion map over the empty shop.

    motion: (n, 36 * 44) rows aligned with `clips`; backdrop: optional grey image of the shop.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize

    from .data.audit import BG_SIZE

    w, h = BG_SIZE
    cmap = LinearSegmentedColormap.from_list("sequential_blue", SEQUENTIAL)
    maps = {name: np.nanmean(motion[(clips["label_name"] == name).to_numpy()], axis=0).reshape(h, w)
            for name in CLASS_COLORS}
    vmax = max(float(m.max()) for m in maps.values()) or 1.0
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, (name, m) in zip(axes, maps.items()):
        if backdrop is not None:
            ax.imshow(backdrop, cmap="gray", vmin=0, vmax=255, extent=(0, w, h, 0))
        big = cv2.resize(m / vmax, (w * 8, h * 8), interpolation=cv2.INTER_CUBIC).clip(0, 1)
        rgba = cmap(big)
        rgba[..., 3] = big ** 0.6 * 0.9
        ax.imshow(rgba, extent=(0, w, h, 0))
        n = int((clips["label_name"] == name).sum())
        ax.set_title(f"{name} ({n} clips)", loc="left", fontsize=11, color=INK)
        ax.axis("off")
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0, vmax), cmap=cmap), ax=list(axes),
                       fraction=0.025, pad=0.02)
    bar.set_label("share of sampled frames with movement", color=QUIET)
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=QUIET, length=0)
    fig.suptitle("Where movement happens in each class", x=0.02, ha="left", fontsize=12, color=INK)
    if path:
        fig.savefig(path, dpi=110, bbox_inches="tight")
    return fig


def _person_frame(path: Path, n: int = 9) -> np.ndarray:
    """The frame of a clip that differs most from the clip's own median: usually the person."""
    from .data.video import read_clip

    frames = read_clip(path, num_frames=n, size=(352, 288))
    median = np.median(frames.astype(np.float32), axis=0)
    diff = np.abs(frames.astype(np.float32) - median).sum(axis=(1, 2, 3))
    return frames[int(diff.argmax())]


def shop_backdrop(paths: list[str | Path], size=(352, 288)) -> np.ndarray:
    """Grey picture of the empty shop for figure backgrounds.

    Median frame of each clip, then the median across clips filmed at different
    times, so a person who stood still in one clip disappears too.
    """
    from .data.video import read_clip

    medians = [np.median(read_clip(p, num_frames=9, size=size), axis=0) for p in paths]
    return cv2.cvtColor(np.median(np.stack(medians), axis=0).astype(np.uint8), cv2.COLOR_RGB2GRAY)


def session_sheet(sessions: pd.DataFrame, root: str | Path, path: str | Path | None = None,
                  cols: int = 5, tile_size: tuple[int, int] = (264, 216)) -> np.ndarray:
    """One labelled frame per session (the frame where the person stands out most)."""
    tiles = []
    for _, s in sessions.iterrows():
        frame = cv2.resize(_person_frame(Path(root) / s["example_clip"]), tile_size, interpolation=cv2.INTER_AREA)
        band = np.full((26, frame.shape[1], 3), 255, np.uint8)
        n = int(s["n_clips"])
        text = f"{s['session']} {s['label_name']} {s['start'][:5]}-{s['end'][:5]} ({n} clip{'s' if n != 1 else ''})"
        cv2.putText(band, text, (4, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (25, 25, 25), 1, cv2.LINE_AA)
        tiles.append(np.vstack([frame, band]))
    blank = np.full_like(tiles[0], 255)
    while len(tiles) % cols:
        tiles.append(blank)
    rows = [np.hstack([np.pad(t, ((4, 4), (4, 4), (0, 0)), constant_values=255) for t in tiles[i:i + cols]])
            for i in range(0, len(tiles), cols)]
    sheet = np.vstack(rows)
    if path:
        cv2.imwrite(str(path), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
    return sheet


def clock_check_sheet(clips: pd.DataFrame, root: str | Path, path: str | Path | None = None,
                      extra: list[str] | None = None) -> np.ndarray | None:
    """Clock crops (first and last frame) of every clip whose clock reading needs a look.

    That is every clip read from one frame only or not at all, plus the clips in `extra`.
    """
    from .data.audit import clock_crop

    extra = set(extra or [])
    bad = clips[clips["clock_source"].isin(["none", "conflict", "start", "end"]) | clips["rel_path"].isin(extra)]
    if bad.empty:
        return None
    rows = []
    for _, r in bad.iterrows():
        tag = r["clock_source"] if r["rel_path"] not in extra else f"{r['clock_source']}, suspicious time"
        cap = cv2.VideoCapture(str(Path(root) / r["rel_path"]))
        ok, first = cap.read()
        if not ok:
            cap.release()
            continue
        last = first
        while True:
            ok, f = cap.read()
            if not ok:
                break
            last = f
        cap.release()
        crops = [cv2.resize(clock_crop(x), None, fx=2, fy=2) for x in (first, last)]
        label = np.full((crops[0].shape[0], 560, 3), 255, np.uint8)
        cv2.putText(label, f"{r['rel_path']} [{tag}] {r['clock_start']}", (4, crops[0].shape[0] // 2 + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (25, 25, 25), 1, cv2.LINE_AA)
        gap = np.full((crops[0].shape[0], 10, 3), 255, np.uint8)
        rows.append(np.hstack([label, crops[0], gap, crops[1]]))
    if not rows:
        return None
    sheet = np.vstack(rows)
    if path:
        cv2.imwrite(str(path), sheet)
    return sheet


def tube_sheet(cache, rel_paths, path: str | Path | None = None, per_clip: int = 8) -> np.ndarray:
    """One row per clip: `per_clip` tube frames with the moving pixels outlined in green."""
    rows = []
    for rel in rel_paths:
        n = cache.n_frames(rel)
        idx = np.linspace(0, n - 1, per_clip).astype(int)
        tiles = []
        for f, m in zip(cache.frames(rel, idx), cache.masks(rel, idx)):
            f = f.copy()
            contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(f, contours, -1, (0, 220, 0), 1)
            tiles.append(np.pad(f, ((2, 2), (2, 2), (0, 0)), constant_values=255))
        label = np.full((tiles[0].shape[0], 230, 3), 255, np.uint8)
        name = rel.split("/")[-1]
        cls = "shoplifting" if rel.startswith("shop lifters") else "normal"
        cv2.putText(label, name[:28], (4, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (25, 25, 25), 1, cv2.LINE_AA)
        cv2.putText(label, cls, (4, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (102, 102, 102), 1, cv2.LINE_AA)
        rows.append(np.hstack([label] + tiles))
    sheet = np.vstack(rows)
    if path:
        cv2.imwrite(str(path), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return sheet


def augmentation_sheet(cache, rel_paths, path: str | Path | None = None, t: int = 8, seed: int = 0) -> np.ndarray:
    """Per clip three rows: tube frames, the same with an other-class background, then augmented."""
    from .data.augment import ClipAugment, background_swap
    from .data.sampling import train_indices

    rng = np.random.default_rng(seed)
    aug = ClipAugment(size=(128, 128))
    idx_table = cache.index.set_index("rel_path")
    rows = []
    for rel in rel_paths:
        idx = train_indices(cache.n_frames(rel), t, rng)
        frames = cache.frames(rel, idx)
        other = cache.index.loc[cache.index["label"] != idx_table.at[rel, "label"], "session"].unique()
        donor = cache.background(other[int(rng.integers(len(other)))])
        swapped = background_swap(frames, cache.masks(rel, idx), donor, cache.boxes(rel, idx))
        for row in (frames, swapped, aug(swapped, rng)):
            rows.append(np.hstack([np.pad(f, ((2, 2), (2, 2), (0, 0)), constant_values=255) for f in row]))
        rows.append(np.full((10, rows[-1].shape[1], 3), 255, np.uint8))
    sheet = np.vstack(rows)
    if path:
        cv2.imwrite(str(path), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return sheet


def background_sheet(cache, path: str | Path | None = None, cols: int = 6) -> np.ndarray:
    """The empty shop of every session, labelled, in clock order: how the layout changes."""
    sessions = cache.index.drop_duplicates("session").sort_values("bg_row")
    tiles = []
    for _, r in sessions.iterrows():
        img = cv2.resize(np.asarray(cache.backgrounds[int(r["bg_row"])]), (220, 180), interpolation=cv2.INTER_AREA)
        band = np.full((22, 220, 3), 255, np.uint8)
        cv2.putText(band, f"{r['session']} {r['label_name']} {r['block']}", (4, 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (25, 25, 25), 1, cv2.LINE_AA)
        tiles.append(np.pad(np.vstack([img, band]), ((3, 3), (3, 3), (0, 0)), constant_values=255))
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 255))
    sheet = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    if path:
        cv2.imwrite(str(path), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return sheet


MODEL_COLORS = {"r2plus1d": "#257de0", "cnn_rnn": "#f47230", "transformer": "#00b894"}
MODEL_NAMES = {"r2plus1d": "R(2+1)D 3D CNN", "cnn_rnn": "CNN + BiGRU", "transformer": "Video transformer"}


def plot_fold_auc(results: pd.DataFrame, baselines: dict, path: str | Path | None = None):
    """Test-fold ROC-AUC of every run (dots) and the mean (bar), one row per model and view;
    shortcut baselines on the same grouped folds as dashed reference lines."""
    import matplotlib.pyplot as plt

    rows = results.groupby(["model", "view"], sort=False)
    labels = [f"{MODEL_NAMES.get(m, m)} · {v}" for (m, v), _ in rows]
    fig, ax = plt.subplots(figsize=(9, 0.7 * len(labels) + 1.6))
    for i, ((m, v), g) in enumerate(rows):
        color = MODEL_COLORS.get(m, "#666666")
        y = len(labels) - 1 - i
        ax.plot([g["roc_auc"].mean()] * 2, [y - 0.28, y + 0.28], color=color, linewidth=3)
        jitter = (np.arange(len(g)) - (len(g) - 1) / 2) * 0.06
        ax.scatter(g["roc_auc"], y + jitter, s=26, color=color, alpha=0.75 if v == "tube" else 0.35,
                   edgecolors="white", linewidths=0.8, zorder=3)
        ax.text(1.005, y, f"{g['roc_auc'].mean():.3f}", va="center", fontsize=9, color=INK)
    for name, value in baselines.items():
        ax.axvline(value, color=QUIET, linestyle=(0, (3, 3)), linewidth=1)
        ax.text(value, len(labels) - 0.4, name, rotation=90, va="top", ha="right", fontsize=8, color=QUIET)
    ax.axvline(0.5, color=AXIS, linewidth=1)
    ax.set_yticks(range(len(labels)), labels[::-1])
    ax.set_xlim(min(0.3, float(results["roc_auc"].min()) - 0.05), 1.0)
    ax.set_xlabel("ROC-AUC on the test fold", color=QUIET)
    ax.set_title("Track A models next to the shortcut baselines", loc="left", fontsize=12, color=INK)
    _style(ax)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig


def plot_histories(histories: dict, path: str | Path | None = None, metric: str = "val_auc"):
    """Validation ROC-AUC (or `metric`, e.g. train_loss) over epochs: one panel per model, one line per fold."""
    import matplotlib.pyplot as plt

    models = list(histories)
    fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 3.2), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], models):
        for h in histories[m]:
            if metric not in h:
                continue
            h = h.dropna(subset=[metric])
            ax.plot(h["epoch"], h[metric], color=MODEL_COLORS.get(m.split(" ")[0], "#666666"), alpha=0.6, linewidth=1.5)
        ax.set_title(m, loc="left", fontsize=10, color=INK)
        ax.set_xlabel("epoch", color=QUIET)
        _style(ax)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
    axes[0][0].set_ylabel({"val_auc": "validation ROC-AUC", "train_loss": "training loss"}.get(metric, metric), color=QUIET)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig


def plot_recordings(table: pd.DataFrame, path: str | Path | None = None):
    """Leave-one-recording-out: share of each held-out recording's clips classified right,
    one row per recording, one marker per model and view; 0.5 dashed."""
    import matplotlib.pyplot as plt

    recs = list(dict.fromkeys(table["recording"]))
    keys = list(dict.fromkeys(zip(table["model"], table["view"])))
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(recs) + 1.6))
    palette = ["#2f6db5", "#c0582c", "#3a8a4f", "#8a5ab0", "#9a8a2a"]
    for j, (m, v) in enumerate(keys):
        g = table[(table["model"] == m) & (table["view"] == v)].set_index("recording")
        ys = [len(recs) - 1 - recs.index(r) + (j - (len(keys) - 1) / 2) * 0.18 for r in g.index]
        ax.errorbar(g["correct_mean"], ys, xerr=g["correct_std"].fillna(0), fmt="o", color=palette[j % len(palette)],
                    markersize=6, capsize=2, linewidth=1, label=f"{MODEL_NAMES.get(m, m)} · {v}")
    names = []
    for r in recs:
        row = table[table["recording"] == r].iloc[0]
        names.append(f"{r} · {'shoplifting' if row['label'] == 1 else 'normal'} · {int(row['clips'])} clips")
    ax.axvline(0.5, color=QUIET, linestyle=(0, (3, 3)), linewidth=1)
    ax.set_yticks(range(len(recs)), names[::-1])
    ax.set_xlim(-0.02, 1.02)
    ax.set_xlabel("share of the held-out recording's clips classified right (logit > 0), mean ± std over seeds", color=QUIET)
    ax.set_title("Leave one recording out: each recording never seen in training", loc="left", fontsize=12, color=INK)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    _style(ax)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig
