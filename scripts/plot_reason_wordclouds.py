#!/usr/bin/env python3
"""Side-by-side word clouds of the reasons in critical (NO) and supportive (YES) comments.

Uses the free-form reason phrases from ``extract_reasons.py --mode phrases`` (merged into
``reasons_phrases/comments_with_reason_phrases.jsonl``), counted once per comment.

Modes
-----
* ``distinctive`` (default): each side shows phrases at least ``--ratio`` times as common
  on that side as on the other, after adjusting for how many comments each side has.
  Shared phrases ("AI concerns") drop out, so the clouds show what sets the sides apart.
* ``frequent``: each side's most common phrases, shared or not.

Word size is the number of comments on that side citing the phrase. Standard library
only; the layout is a simple spiral placement written straight to SVG. Honours
``AI_SENTIMENT_OUT``.

Usage
-----
    uv run python scripts/plot_reason_wordclouds.py
    uv run python scripts/plot_reason_wordclouds.py --mode frequent --words 50
    uv run python scripts/plot_reason_wordclouds.py --min-count 25 --ratio 3

Writes ``<data folder>/plots/reason_wordclouds_<mode>.svg`` and a matching ``.csv``.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import os
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / os.environ.get("AI_SENTIMENT_OUT", "output_classified")
SRC = DATA / "reasons_phrases" / "comments_with_reason_phrases.jsonl"
PLOTS = DATA / "plots"
# --source codebook
MASTER = DATA / "masters" / "comments_classified.jsonl"
ASSIGN = DATA / "reason_codebook" / "assignments_v1.jsonl"
CODEBOOK = DATA / "reason_codebook" / "reason_codebook_v1.json"
NOT_REASONS = {"other", "general_sentiment", "promotion_or_spam", "off_topic_or_unclear"}

SIDES = {"NO": ("Critical comments", ["#7f1d1d", "#b42318", "#d9482b", "#e8775b"]),
         "YES": ("Supportive comments", ["#14532d", "#1f7a4d", "#2b9a6a", "#5bb98c"])}
INK, MUTED = "#0f172a", "#64748b"
FONT = "'Segoe UI','Helvetica Neue',Arial,sans-serif"
W, H = 1400, 760
PANEL_W, PANEL_H, PANEL_TOP = 640, 560, 150
CHAR_W, LINE_H = 0.54, 1.05        # rough Segoe UI metrics, as a share of font size
MIN_FS, MAX_FS = 13, 50


def load(platform: str):
    counts = {"NO": Counter(), "YES": Counter()}
    n = Counter()
    with SRC.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("platform") != platform:
                continue
            stance = (r.get("jev_category") or {}).get("category")
            if stance not in counts:
                continue
            phrases = {" ".join(p.lower().split()) for p in (r.get("reason_phrases") or [])
                       if isinstance(p, str) and p.strip() and p.strip().lower() not in ("error", "unclear")}
            if not phrases:
                continue
            n[stance] += 1
            counts[stance].update(phrases)
    return counts, n


def load_codebook(platform: str):
    """Codebook categories per stance, counted once per comment. 'Other' and the special
    codes (no stated reason, promotion, off-topic) are not reasons and are left out."""
    book = json.loads(CODEBOOK.read_text(encoding="utf-8"))
    names = {c["id"]: c["name"] for c in book["categories"]}
    assigned = {}
    with ASSIGN.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                assigned[r["record_id"]] = {x["code"] for x in r["reasons"]} - NOT_REASONS
    counts = {"NO": Counter(), "YES": Counter()}
    n = Counter()
    with MASTER.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("platform") != platform:
                continue
            stance = (r.get("jev_category") or {}).get("category")
            codes = assigned.get(r["record_id"])
            if stance not in counts or not codes:
                continue
            n[stance] += 1
            counts[stance].update(names[c] for c in codes if c in names)
    return counts, n


def pick(counts, n, mode, words, min_count, ratio):
    """Per side: list of (phrase, count, rate ratio vs other side)."""
    out = {}
    for side, other in (("NO", "YES"), ("YES", "NO")):
        rows = []
        for p, c in counts[side].items():
            if c < min_count:
                continue
            # rate per comment on each side, add-one smoothed so rare phrases do not explode
            r_side = (c + 1) / (n[side] + 1)
            r_other = (counts[other].get(p, 0) + 1) / (n[other] + 1)
            rr = r_side / r_other
            if mode == "distinctive" and rr < ratio:
                continue
            rows.append((p, c, rr))
        rows.sort(key=lambda t: -t[1])
        out[side] = rows[:words]
    return out


def layout(items, cx, cy):
    """Archimedean-spiral placement. items: (phrase, font_size, colour). Returns placed list."""
    placed, boxes = [], []
    x0, x1 = cx - PANEL_W / 2 + 10, cx + PANEL_W / 2 - 10
    y0, y1 = PANEL_TOP + 10, PANEL_TOP + PANEL_H - 10
    for phrase, fs, color in items:
        w, h = len(phrase) * fs * CHAR_W + 6, fs * LINE_H
        t = 0.0
        while t < 400:
            x = cx + 2.2 * t * math.cos(t) * 1.35 - w / 2   # wider than tall, like the panel
            y = cy + 2.2 * t * math.sin(t) - h / 2
            t += 0.12
            if x < x0 or x + w > x1 or y < y0 or y + h > y1:
                continue
            if any(x < bx + bw and x + w > bx and y < by + bh and y + h > by for bx, by, bw, bh in boxes):
                continue
            boxes.append((x, y, w, h))
            placed.append((phrase, fs, color, x + w / 2, y + h * 0.78))
            break
    return placed


def render(chosen, n, mode, ratio, source="phrases") -> str:
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
         f'font-family="{FONT}">', f'<rect width="{W}" height="{H}" fill="#ffffff"/>']
    if source == "codebook" and mode == "distinctive":
        title = "Codebook reasons that set critical and supportive comments apart"
        sub = (f"Categories at least {ratio:g}x as common on one side as the other (per comment). "
               f"Word size = comments citing the category, scaled within each side.")
    elif source == "codebook":
        title = "Codebook reasons in critical and supportive comments"
        sub = ("Word size = number of comments citing the category, scaled within each side. "
               "'Other' and non-reason codes left out.")
    elif mode == "distinctive":
        title = "The reasons that set critical and supportive comments apart"
        sub = (f"Phrases at least {ratio:g}x as common on one side as the other (per comment). "
               f"Word size = number of comments citing the phrase.")
    else:
        title = "The most common reasons in critical and supportive comments"
        sub = "Word size = number of comments citing the phrase."
    o.append(f'<text x="60" y="60" font-size="30" font-weight="700" fill="{INK}">{html.escape(title)}</text>')
    o.append(f'<text x="60" y="92" font-size="16" fill="{MUTED}">{html.escape(sub)}</text>')
    o.append(f'<line x1="{W / 2}" x2="{W / 2}" y1="{PANEL_TOP}" y2="{PANEL_TOP + PANEL_H}" stroke="#e5e7eb" '
             f'stroke-width="2"/>')
    missing = {}
    for k, side in enumerate(("NO", "YES")):
        label, palette = SIDES[side]
        cx = W / 4 + k * W / 2
        o.append(f'<text x="{cx}" y="{PANEL_TOP - 14}" font-size="20" font-weight="700" fill="{palette[2]}" '
                 f'text-anchor="middle">{html.escape(label)} '
                 f'<tspan font-size="14" font-weight="400" fill="{MUTED}">({n[side]:,} with a stated reason)</tspan>'
                 f'</text>')
        rows = chosen[side]
        if not rows:
            continue
        top = max(c for _, c, _ in rows)
        low = min(c for _, c, _ in rows)
        items = []
        for i, (p, c, _) in enumerate(rows):
            f = (math.sqrt(c) - math.sqrt(low)) / max(math.sqrt(top) - math.sqrt(low), 1e-9)
            fs = MIN_FS + f * (MAX_FS - MIN_FS)
            fs = min(fs, (PANEL_W - 40) / (len(p) * CHAR_W))   # long names must fit the panel
            items.append((p, fs, palette[min(int(i / max(len(rows), 1) * 4), 3)]))
        placed = layout(items, cx, PANEL_TOP + PANEL_H / 2)
        shrink = 1.0
        while len(placed) < len(items) and shrink > 0.5:   # shrink everything until all items fit
            shrink *= 0.92
            placed = layout([(p, fs * shrink, col) for p, fs, col in items], cx, PANEL_TOP + PANEL_H / 2)
        missing[side] = len(items) - len(placed)
        for p, fs, color, x, y in placed:
            o.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{fs:.1f}" fill="{color}" text-anchor="middle" '
                     f'font-weight="{600 if fs > 26 else 400}">{html.escape(p)}</text>')
    what = ("Reason categories LLM-assigned from codebook v1 (up to 3 per comment)" if source == "codebook"
            else "Reason phrases LLM-extracted from each comment (up to 3)")
    o.append(f'<text x="60" y="{H - 22}" font-size="12" fill="{MUTED}">{what}; stance from Jev; counted once '
             f'per comment. Data: {html.escape(DATA.name)}.</text>')
    o.append("</svg>")
    return "\n".join(o), missing


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["phrases", "codebook"], default="phrases",
                    help="phrases = free-form reason phrases (default); codebook = the 23 codebook "
                         "categories, without 'Other' and non-reason codes")
    ap.add_argument("--mode", choices=["distinctive", "frequent"], default=None,
                    help="default: distinctive for phrases, frequent for codebook")
    ap.add_argument("--words", type=int, default=45, help="items per side (default 45)")
    ap.add_argument("--min-count", type=int, default=None,
                    help="ignore items cited fewer times on a side (default 15 phrases, 1 codebook)")
    ap.add_argument("--ratio", type=float, default=2.0, help="distinctive mode: minimum rate ratio")
    ap.add_argument("--platform", default="youtube")
    args = ap.parse_args()
    codebook = args.source == "codebook"
    args.mode = args.mode or ("frequent" if codebook else "distinctive")
    if args.min_count is None:
        args.min_count = 1 if codebook else 15

    if codebook:
        for p in (MASTER, ASSIGN, CODEBOOK):
            if not p.is_file():
                print(f"missing {p}; run scripts/assign_reasons.py first")
                return 2
        counts, n = load_codebook(args.platform)
    else:
        if not SRC.is_file():
            print(f"missing {SRC}; run merge_reasons.py comments --mode phrases first")
            return 2
        counts, n = load(args.platform)
    chosen = pick(counts, n, args.mode, args.words, args.min_count, args.ratio)
    svg, missing = render(chosen, n, args.mode, args.ratio, args.source)
    PLOTS.mkdir(parents=True, exist_ok=True)
    stem = f"reason_wordclouds_codebook_{args.mode}" if codebook else f"reason_wordclouds_{args.mode}"
    out = PLOTS / f"{stem}.svg"
    out.write_text(svg, encoding="utf-8")
    with out.with_suffix(".csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["side", "category" if codebook else "phrase", "comments", "rate_ratio_vs_other_side"])
        for side in ("NO", "YES"):
            for p, c, rr in chosen[side]:
                w.writerow([side, p, c, round(rr, 2)])
    for side in ("NO", "YES"):
        top = ", ".join(f"{p} ({c})" for p, c, _ in chosen[side][:10])
        print(f"{SIDES[side][0]} ({n[side]:,} comments): {top}")
        if missing.get(side):
            print(f"  note: {missing[side]} phrase(s) did not fit; lower --words")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
