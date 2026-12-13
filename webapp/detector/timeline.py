"""The score timeline as inline SVG (no JavaScript library needed)."""

from __future__ import annotations

from html import escape


def timeline_svg(result: dict, width: int = 860, height: int = 170) -> str:
    wins = result.get("windows") or []
    dur = max([w["end_s"] for w in wins] + [result.get("video", {}).get("duration_s", 0) or 0, 1e-6])
    thr = float(result.get("threshold", 0.5))
    left, right, top, bottom = 44, 12, 12, 30
    pw, ph = width - left - right, height - top - bottom
    X = lambda t: left + pw * float(t) / dur
    Y = lambda p: top + ph * (1 - float(p))
    parts = [f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" '
             f'aria-label="model score over time" xmlns="http://www.w3.org/2000/svg">']
    for e in result.get("events", []):
        parts.append(f'<rect x="{X(e["start_s"]):.1f}" y="{top}" width="{max(2, X(e["end_s"]) - X(e["start_s"])):.1f}" '
                     f'height="{ph}" fill="#f2b8a8" opacity="0.55"><title>flagged {e["start_s"]:.1f}-{e["end_s"]:.1f} s</title></rect>')
    for p in (0, 0.5, 1):
        parts.append(f'<line x1="{left}" x2="{left + pw}" y1="{Y(p):.1f}" y2="{Y(p):.1f}" stroke="#e4e4e4"/>'
                     f'<text x="{left - 8}" y="{Y(p) + 4:.1f}" font-size="11" text-anchor="end" fill="#777">{p:g}</text>')
    parts.append(f'<line x1="{left}" x2="{left + pw}" y1="{Y(thr):.1f}" y2="{Y(thr):.1f}" stroke="#b04a2e" '
                 f'stroke-dasharray="4 4"/><text x="{left + pw}" y="{Y(thr) - 4:.1f}" font-size="11" '
                 f'text-anchor="end" fill="#b04a2e">review threshold</text>')
    step = 5 if dur <= 60 else 15 if dur <= 240 else 60
    t = 0
    while t <= dur + 1e-6:
        parts.append(f'<line x1="{X(t):.1f}" x2="{X(t):.1f}" y1="{top + ph}" y2="{top + ph + 4}" stroke="#999"/>'
                     f'<text x="{X(t):.1f}" y="{top + ph + 17}" font-size="11" text-anchor="middle" fill="#777">{t}s</text>')
        t += step
    if wins:
        pts = " ".join(f"{X(w['centre_s']):.1f},{Y(w['score']):.1f}" for w in wins)
        parts.append(f'<polyline points="{pts}" fill="none" stroke="#2f6db5" stroke-width="2"/>')
        for w in wins:
            parts.append(f'<circle cx="{X(w["centre_s"]):.1f}" cy="{Y(w["score"]):.1f}" r="3" fill="#2f6db5">'
                         f'<title>{escape(f"{w["start_s"]:.1f}-{w["end_s"]:.1f} s: {w["score"]:.2f}")}</title></circle>')
    parts.append("</svg>")
    return "".join(parts)
