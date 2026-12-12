#!/usr/bin/env python3
"""Small multiples: what critical and supportive comments argue about, year by year.

One panel per reason (the most-cited codebook categories). In each panel two lines:

* Critical  = share of NO comments with a stated reason that cite this reason
* Supportive = share of YES comments with a stated reason that cite this reason

Shaded bands are 95% intervals from a channel-level cluster bootstrap (comments under
one channel are not independent). Hollow dots: fewer than ``--min-n`` reasoned comments
for that stance and year. All panels share one y-axis so heights compare across reasons.

Data: ``reason_codebook/assignments_v1.jsonl`` joined to the comment and post masters.
Honours ``AI_SENTIMENT_OUT`` (e.g. the transcript build).

Usage
-----
    uv run python scripts/plot_reasons_by_stance.py
    uv run python scripts/plot_reasons_by_stance.py --top 8 --year-start 2021 --by video
    uv run python scripts/plot_reasons_by_stance.py --reasons jobs_and_work,energy_and_environment

Outputs in ``<data folder>/plots/``: ``reasons_by_stance.svg`` and ``reasons_by_stance.csv``.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import html
import json
import math
import os
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / os.environ.get("AI_SENTIMENT_OUT", "output_classified")
COMMENTS = DATA / "masters" / "comments_classified.jsonl"
POSTS = DATA / "masters" / "posts_classified.jsonl"
ASSIGN = DATA / "reason_codebook" / "assignments_v1.jsonl"
CODEBOOK = DATA / "reason_codebook" / "reason_codebook_v1.json"
PLOTS = DATA / "plots"

HIDDEN = {"general_sentiment", "promotion_or_spam", "off_topic_or_unclear", "other"}
SIDES = [("NO", "Critical", "#d9482b"), ("YES", "Supportive", "#2b9a6a")]
INK, MUTED, FAINT, GRID = "#0f172a", "#64748b", "#94a3b8", "#e8ecf1"
FONT = "'Segoe UI','Helvetica Neue',Arial,sans-serif"


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def esc(s) -> str:
    return html.escape(str(s), quote=True)


def text(x, y, s, size=13, fill=INK, anchor="start", weight="normal"):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}">{esc(s)}</text>')


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def load(by: str, years: range):
    book = json.loads(CODEBOOK.read_text(encoding="utf-8"))
    names = {c["id"]: c["name"] for c in book["categories"]}
    assigned = {r["record_id"]: {x["code"] for x in r["reasons"]} for r in read_jsonl(ASSIGN)}
    posts = {}
    for p in read_jsonl(POSTS):
        if p.get("platform") == "youtube":
            posts[p["record_id"]] = (p.get("author_id") or p["record_id"], (p.get("published_at") or "")[:4])
    rows = {(s, y): [] for s, _, _ in SIDES for y in years}   # -> list of (channel, codes)
    for c in read_jsonl(COMMENTS):
        if c.get("platform") != "youtube":
            continue
        stance = (c.get("jev_category") or {}).get("category")
        if stance not in ("YES", "NO"):
            continue
        codes = assigned.get(c["record_id"])
        if not codes:
            continue
        real = codes - HIDDEN
        if not real:
            continue
        channel, vyear = posts.get(c.get("post_record_id"), (f"orphan:{c.get('post_record_id')}", ""))
        year = (c.get("published_at") or "")[:4] if by == "comment" else vyear
        if not year.isdigit() or int(year) not in years:
            continue
        rows[(stance, int(year))].append((channel, real))
    return names, rows


def stats(rows, codes, reps, rng):
    """share and 95% channel-bootstrap interval for each code, for one stance-year."""
    n = len(rows)
    if n == 0:
        return None
    chans: dict[str, int] = {}
    M = []
    for ch, real in rows:
        j = chans.setdefault(ch, len(chans))
        if j == len(M):
            M.append(np.zeros(len(codes) + 1))
        M[j][0] += 1
        for k, code in enumerate(codes):
            if code in real:
                M[j][k + 1] += 1
    M = np.array(M)
    share = M[:, 1:].sum(0) / M[:, 0].sum()
    nc = len(M)
    boots = np.empty((reps, len(codes)))
    for b in range(reps):
        t = np.bincount(rng.integers(0, nc, nc), minlength=nc) @ M
        boots[b] = t[1:] / t[0]
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    return {"n": n, "channels": nc, "share": share, "lo": lo, "hi": hi}


# --------------------------------------------------------------------------- #
# SVG
# --------------------------------------------------------------------------- #
def render(panels, names, years, results, args) -> str:
    cols = 3
    nrows = math.ceil(len(panels) / cols)
    W = 1400
    PW, PH = 380, 190          # plot area per panel
    GX, GY = 70, 92            # gaps
    LEFT, TOP = 90, 170
    H = TOP + nrows * (PH + GY) + 40
    ymax_raw = max(float(np.nanmax(r["hi"])) for r in results.values() if r) if results else 0.1
    step = 0.05 if ymax_raw > 0.2 else 0.02
    ymax = math.ceil(ymax_raw / step) * step
    yticks = [ymax * f for f in (0, 0.5, 1)]
    xs = lambda i: i * PW / max(len(years) - 1, 1)

    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
         f'font-family="{FONT}">', f'<rect width="{W}" height="{H}" fill="#ffffff"/>']
    o.append(text(60, 60, "What critical and supportive commenters argue about, year by year", 28, INK,
                  weight="700"))
    dated = "comment" if args.by == "comment" else "video publish"
    o.append(text(60, 90, f"Share of YouTube comments with a stated reason that cite each reason, among "
                          f"critical (NO) and supportive (YES) comments, by {dated} year", 15, MUTED))
    lx = 60
    for _, label, color in SIDES:
        o.append(f'<line x1="{lx}" x2="{lx + 28}" y1="118" y2="118" stroke="{color}" stroke-width="4" '
                 f'stroke-linecap="round"/>')
        o.append(text(lx + 36, 123, label, 15, color, weight="700"))
        lx += 150
    o.append(text(lx, 123, f"Bands: 95% channel-bootstrap intervals. Hollow dots: fewer than {args.min_n} "
                           f"reasoned comments that year.", 13, MUTED))

    for i, code in enumerate(panels):
        r, c = divmod(i, cols)
        px, py = LEFT + c * (PW + GX), TOP + r * (PH + GY)
        o.append(text(px, py - 18, names[code], 16, INK, weight="700"))
        for t in yticks:
            y = py + PH - t / ymax * PH
            o.append(f'<line x1="{px}" x2="{px + PW}" y1="{y:.1f}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>')
            o.append(text(px - 8, y + 4, f"{t * 100:.0f}%", 11, FAINT, "end"))
        for k, yr in enumerate(years):
            o.append(text(px + xs(k), py + PH + 18, str(yr), 11, FAINT, "middle"))
        ci = list(panels).index(code)
        for stance, _, color in SIDES:
            pts = []
            for k, yr in enumerate(years):
                st = results.get((stance, yr))
                if not st:
                    continue
                pts.append((px + xs(k), st["share"][ci], st["lo"][ci], st["hi"][ci], st["n"]))
            if not pts:
                continue
            Y = lambda v: py + PH - v / ymax * PH
            band = ([f"{x:.1f},{Y(hi):.1f}" for x, _, _, hi, _ in pts]
                    + [f"{x:.1f},{Y(lo):.1f}" for x, _, lo, _, _ in reversed(pts)])
            o.append(f'<polygon points="{" ".join(band)}" fill="{color}" opacity="0.13"/>')
            o.append(f'<polyline points="{" ".join(f"{x:.1f},{Y(v):.1f}" for x, v, *_ in pts)}" fill="none" '
                     f'stroke="{color}" stroke-width="3" stroke-linejoin="round" stroke-linecap="round"/>')
            for x, v, _, _, n in pts:
                small = n < args.min_n
                o.append(f'<circle cx="{x:.1f}" cy="{Y(v):.1f}" r="4.5" fill="{"#ffffff" if small else color}" '
                         f'stroke="{color}" stroke-width="2"/>')
    note = (f"Reasons LLM-assigned from codebook v1 (up to 3 per comment, so shares do not sum to 100%); "
            f"stance from Jev; bot flags not applied. Data: {DATA.name}.")
    o.append(text(60, H - 18, note, 12, MUTED))
    o.append("</svg>")
    return "\n".join(o)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--top", type=int, default=6, help="number of reasons (panels), default 6")
    ap.add_argument("--reasons", default="", help="comma-separated codebook ids instead of --top")
    ap.add_argument("--year-start", type=int, default=2020)
    ap.add_argument("--year-end", type=int, default=2026)
    ap.add_argument("--by", choices=["comment", "video"], default="comment")
    ap.add_argument("--min-n", type=int, default=50)
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=133)
    args = ap.parse_args()

    years = range(args.year_start, args.year_end + 1)
    print(f"Reading {DATA.name} ...")
    names, rows = load(args.by, years)
    codes = [c for c in names if c not in HIDDEN]
    if args.reasons:
        panels = [c.strip() for c in args.reasons.split(",") if c.strip()]
        bad = [c for c in panels if c not in codes]
        if bad:
            print(f"unknown reason ids: {bad}. Options: {', '.join(codes)}")
            return 2
    else:
        # most-cited overall, averaging the two sides so neither dominates the choice
        tot = {s: sum(len(rows[(s, y)]) for y in years) for s, _, _ in SIDES}
        score = {}
        for c in codes:
            per_side = []
            for s, _, _ in SIDES:
                hits = sum(1 for y in years for _, real in rows[(s, y)] if c in real)
                per_side.append(hits / max(tot[s], 1))
            score[c] = sum(per_side) / len(per_side)
        panels = sorted(codes, key=lambda c: -score[c])[: args.top]

    rng = np.random.default_rng(args.seed)
    results = {}
    for s, _, _ in SIDES:
        for y in years:
            results[(s, y)] = stats(rows[(s, y)], panels, args.reps, rng)

    PLOTS.mkdir(parents=True, exist_ok=True)
    svg = PLOTS / "reasons_by_stance.svg"
    svg.write_text(render(panels, names, list(years), results, args), encoding="utf-8")
    out = PLOTS / "reasons_by_stance.csv"
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["reason", "stance", "year", "n_reasoned", "n_channels", "share", "lo95", "hi95"])
        for k, code in enumerate(panels):
            for s, _, _ in SIDES:
                for y in years:
                    st = results[(s, y)]
                    if st:
                        w.writerow([code, s, y, st["n"], st["channels"], round(float(st["share"][k]), 4),
                                    round(float(st["lo"][k]), 4), round(float(st["hi"][k]), 4)])

    print(f"\n{'reason':<34}" + "".join(f"{y:>9}" for y in years))
    for k, code in enumerate(panels):
        for s, label, _ in SIDES:
            cells = "".join(f"{results[(s, y)]['share'][k] * 100:>8.1f}%" if results[(s, y)] else f"{'-':>9}"
                            for y in years)
            print(f"{(names[code] + ' ' + label[:4])[:33]:<34}{cells}")
    print("n reasoned: " + "  ".join(f"{s} {y}: {results[(s, y)]['n'] if results[(s, y)] else 0}"
                                     for s, _, _ in SIDES for y in years))
    print(f"\nwrote {svg}\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
