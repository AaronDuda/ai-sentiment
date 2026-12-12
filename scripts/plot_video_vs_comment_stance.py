#!/usr/bin/env python3
"""Stance of videos vs the comments under them, as 100%-stacked bars.

Rows (each bar = 100% of the opinion-bearing items in it):

* Videos                       stance mix of videos that take a stance on AI
* All comments                 stance mix of comments that take a stance
* Comments on supportive / critical / mixed / no-stance videos
                               the same comments, split by their video's stance

Segments run Critical (yellow) | Mixed or undecided (light blue) | Supportive (green). The title states the headline numbers; the supportive and
critical shares for videos and for all comments carry 95% channel-bootstrap intervals.

Video labels: in ``output_classified`` they come from the title and description only;
in the transcript build (``AI_SENTIMENT_OUT=output_classified_transcript``) they use the
transcript, which is the better reading of what a video says.

Usage
-----
    uv run python scripts/plot_video_vs_comment_stance.py --png
    $env:AI_SENTIMENT_OUT = "output_classified_transcript"; uv run python scripts/plot_video_vs_comment_stance.py --png

Writes ``<data folder>/plots/video_vs_comment_stance.svg`` (+ ``.png`` with --png) and ``.csv``.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / os.environ.get("AI_SENTIMENT_OUT", "output_classified")
COMMENTS = DATA / "masters" / "comments_classified.jsonl"
POSTS = DATA / "masters" / "posts_classified.jsonl"
PLOTS = DATA / "plots"

# project stance colours (Okabe-Ito, colour-blind-safe): critical yellow, mixed light blue,
# supportive green -- same as the data funnel
STANCES = [("NO", "Critical", "#E69F00"), ("MIX", "Mixed or undecided", "#56B4E9"),
           ("YES", "Supportive", "#009E73")]
LABEL_INK = {"NO": "#0f172a", "MIX": "#0f172a", "YES": "#ffffff"}   # readable on each fill
GROUP = {"NO": "NO", "YES": "YES", "DEPENDS": "MIX", "UNSURE": "MIX"}
OPINION = set(GROUP)
INK, MUTED, FAINT = "#0f172a", "#64748b", "#94a3b8"
FONT = "'Segoe UI','Helvetica Neue',Arial,sans-serif"


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def esc(s) -> str:
    return html.escape(str(s), quote=True)


def text(x, y, s, size=14, fill=INK, anchor="start", weight="normal"):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}">{esc(s)}</text>')


def boot_share(items, key, reps, rng):
    """95% channel-bootstrap interval for the share of ``key`` among (channel, stance) items."""
    chans: dict[str, list[int]] = {}
    for ch, st in items:
        c = chans.setdefault(ch, [0, 0])
        c[0] += 1
        c[1] += st == key
    M = np.array(list(chans.values()), dtype=float)
    nc = len(M)
    vals = np.empty(reps)
    for b in range(reps):
        t = np.bincount(rng.integers(0, nc, nc), minlength=nc) @ M
        vals[b] = t[1] / t[0]
    return np.percentile(vals, [2.5, 97.5])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--png", action="store_true", help="also write a PNG (headless Edge, see svg_to_png.py)")
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=133)
    args = ap.parse_args()

    print(f"Reading {DATA.name} ...")
    video_stance, video_channel = {}, {}
    for p in read_jsonl(POSTS):
        if p.get("platform") == "youtube":
            video_stance[p["record_id"]] = (p.get("jev_category") or {}).get("category")
            video_channel[p["record_id"]] = p.get("author_id") or p["record_id"]
    videos = [(video_channel[v], s) for v, s in video_stance.items() if s in OPINION]

    comments, by_video_stance = [], {k: [] for k in ("YES", "NO", "MIX", "NONE")}
    for c in read_jsonl(COMMENTS):
        if c.get("platform") != "youtube":
            continue
        st = (c.get("jev_category") or {}).get("category")
        if st not in OPINION:
            continue
        vid = c.get("post_record_id")
        vs = video_stance.get(vid)
        if vs is None:
            continue   # parent video not in this build
        item = (video_channel.get(vid, vid), st)
        comments.append(item)
        group = "YES" if vs == "YES" else "NO" if vs == "NO" else "MIX" if vs in ("DEPENDS", "UNSURE") else "NONE"
        by_video_stance[group].append(item)

    rows = [("Videos", "that take a stance on AI", videos),
            ("All comments", "that take a stance on AI", comments),
            None,
            ("On supportive videos", "video rated YES", by_video_stance["YES"]),
            ("On critical videos", "video rated NO", by_video_stance["NO"]),
            ("On mixed videos", "video rated DEPENDS or UNSURE", by_video_stance["MIX"]),
            ("On no-stance videos", "video takes no AI stance", by_video_stance["NONE"])]

    def mix(items):
        c = Counter(GROUP[s] for _, s in items)
        n = sum(c.values())
        return {s: c[s] / n for s, _, _ in STANCES} if n else None, n

    rng = np.random.default_rng(args.seed)
    v_mix, v_n = mix(videos)
    c_mix, c_n = mix(comments)
    v_yes_ci, c_yes_ci = boot_share(videos, "YES", args.reps, rng), boot_share(comments, "YES", args.reps, rng)
    v_no_ci, c_no_ci = boot_share(videos, "NO", args.reps, rng), boot_share(comments, "NO", args.reps, rng)

    # ---------------------------------------------------------------- SVG
    W, LEFT, BAR_X, BAR_W, ROW_H, BAR_H = 1400, 60, 400, 900, 66, 40
    TOP = 200
    n_rows = len(rows)
    H = TOP + n_rows * ROW_H + 110
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
         f'font-family="{FONT}">', f'<rect width="{W}" height="{H}" fill="#ffffff"/>']
    title = (f"{v_mix['YES']:.0%} of videos with a stance are supportive of AI, "
             f"but only {c_mix['YES']:.0%} of the comments are")
    o.append(text(LEFT, 60, title, 29, INK, weight="700"))
    o.append(text(LEFT, 94, f"Critical: {v_mix['NO']:.0%} of videos ({v_no_ci[0]:.0%}\u2013{v_no_ci[1]:.0%}) vs "
                            f"{c_mix['NO']:.0%} of comments ({c_no_ci[0]:.0%}\u2013{c_no_ci[1]:.0%}). "
                            f"Supportive: {v_mix['YES']:.0%} ({v_yes_ci[0]:.0%}\u2013{v_yes_ci[1]:.0%}) vs "
                            f"{c_mix['YES']:.0%} ({c_yes_ci[0]:.0%}\u2013{c_yes_ci[1]:.0%}). "
                            f"95% channel-bootstrap intervals.", 15, MUTED))
    lx = BAR_X
    for _, label, color in STANCES:
        o.append(f'<rect x="{lx}" y="132" width="16" height="16" rx="3" fill="{color}"/>')
        o.append(text(lx + 24, 146, label, 15, "#334155"))
        lx += 44 + len(label) * 8.5
    ticks = (0, 0.25, 0.5, 0.75, 1.0)
    for t in ticks:
        o.append(text(BAR_X + t * BAR_W, TOP - 20, f"{t:.0%}", 12, FAINT, "middle"))

    csv_rows = []
    y = TOP
    for row in rows:
        if row is None:
            o.append(text(LEFT, y + 30, "Comments, split by the stance of the video they were posted under:",
                          15, MUTED, weight="700"))
            y += ROW_H
            continue
        label, sub, items = row
        m, n = mix(items)
        for t in ticks:   # gridlines only behind bar rows, so they never cross the section heading
            x = BAR_X + t * BAR_W
            o.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{y - 8}" y2="{y + BAR_H + 8}" '
                     f'stroke="#eef1f5" stroke-width="1.5"/>')
        o.append(text(LEFT, y + 18, label, 17, INK, weight="700"))
        o.append(text(LEFT, y + 38, f"{sub} \u00b7 n = {n:,}", 12.5, MUTED))
        if m:
            x = BAR_X
            for s, _, color in STANCES:
                w = m[s] * BAR_W
                o.append(f'<rect x="{x:.1f}" y="{y}" width="{max(w, 0):.1f}" height="{BAR_H}" fill="{color}"/>')
                if m[s] >= 0.06:
                    o.append(text(x + w / 2, y + BAR_H / 2 + 6, f"{m[s]:.0%}", 15, LABEL_INK[s], "middle", "700"))
                x += w
            csv_rows.append({"row": label, "n": n, **{f"share_{s}": round(m[s], 4) for s, _, _ in STANCES}})
        y += ROW_H
    o.append(text(LEFT, H - 46, f"Bars use only items that take a stance (NOT_APPLICABLE left out). Stance from Jev; "
                                f"bot flags not applied. Data: {DATA.name}.", 12.5, MUTED))
    o.append(text(LEFT, H - 26, "Video labels " + ("use the transcript." if "transcript" in DATA.name
                                                  else "come from the title and description only."), 12.5, MUTED))
    o.append("</svg>")

    PLOTS.mkdir(parents=True, exist_ok=True)
    svg = PLOTS / "video_vs_comment_stance.svg"
    svg.write_text("\n".join(o), encoding="utf-8")
    with svg.with_suffix(".csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(csv_rows[0]))
        w.writeheader()
        w.writerows(csv_rows)
    for r in csv_rows:
        print(f"  {r['row']:<22} n={r['n']:>7,}  " +
              "  ".join(f"{lab} {r['share_' + s]:.0%}" for s, lab, _ in STANCES))
    print(f"wrote {svg}")
    if args.png:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from svg_to_png import convert, find_edge
        edge = find_edge()
        if not edge:
            print("Edge not found; PNG skipped (run scripts/svg_to_png.py on another machine)")
        else:
            print(f"wrote {convert(edge, svg, 2.0)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
