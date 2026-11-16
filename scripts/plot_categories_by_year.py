#!/usr/bin/env python3
"""Stacked bar charts of Jev AI-opinion categories by year, per platform.

Reads the classified records written by ``classify_jev.py`` (each carrying
``jev_category.category``, ``platform`` and ``published_at``), bins every comment
by the **year it was published** (from ``published_at``), and renders a stacked
bar chart -- one bar per year from ``--year-start`` to ``--year-end`` (default
2013..2026), each bar split by the five categories::

    YES  NO  DEPENDS  UNSURE  NOT_APPLICABLE

Three panels are drawn side by side in one image: **all platforms**, **Hacker
News only**, and **YouTube only**. Per-year/per-category tallies are printed to
stdout. Records with an unparseable or out-of-range ``published_at`` are counted
in the stdout "skipped" line but left off the chart.

Usage
-----
    # default: all + hackernews + youtube panels, 2013..2026, raw counts
    python scripts/plot_categories_by_year.py

    # percentage composition per year (each bar sums to 100%)
    python scripts/plot_categories_by_year.py --normalize

    # drop NOT_APPLICABLE to focus on opinion-bearing comments
    python scripts/plot_categories_by_year.py --exclude-na

    # custom year range
    python scripts/plot_categories_by_year.py --year-start 2015 --year-end 2026

Low-sample years (fewer than ``--min-sample`` plotted comments, default 50) are
faded and labelled ``n=<count>`` so a bar built on a handful of comments is not
mistaken for a real trend. Pass ``--min-sample 0`` to disable the fading.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")  # headless: render to a file without a display server
import matplotlib.pyplot as plt

# Category order (bottom-to-top in each stacked bar) + fixed colours, matching
# scripts/plot_categories.py so the two views read consistently.
CATEGORY_ORDER = ["YES", "NO", "DEPENDS", "UNSURE", "NOT_APPLICABLE", "UNKNOWN"]
CATEGORY_COLORS = {
    "YES": "#2ca02c",
    "NO": "#d62728",
    "DEPENDS": "#ff7f0e",
    "UNSURE": "#7f9fb6",
    "NOT_APPLICABLE": "#cccccc",
    "UNKNOWN": "#555555",
}

PANEL_TITLES = {
    "all": "All platforms",
    "hackernews": "Hacker News",
    "youtube": "YouTube",
}
PANEL_ORDER = ["all", "hackernews", "youtube"]


def _parse_year(value: Optional[str]) -> Optional[int]:
    """Extract the 4-digit year from an ISO ``published_at`` string.

    Returns ``None`` when the value is missing or not an ISO date starting with
    a year. Cheap and tolerant: the leading ``YYYY`` is all we need for binning,
    so we avoid full datetime parsing (and its timezone edge cases) here.
    """
    if not value or len(value) < 4:
        return None
    head = value[:4]
    if not head.isdigit():
        return None
    return int(head)


def tally_by_year_platform(
    input_path: Path, years: range
) -> tuple[dict[str, dict[int, dict[str, int]]], int]:
    """Count categories per (platform, year).

    Returns ``(data, skipped)`` where ``data[platform][year][category] = count``
    with ``platform`` including the synthetic ``"all"`` bucket, and ``skipped``
    is the number of records whose year was missing or outside ``years``.
    """
    # data[platform][year][category] -> count
    data: dict[str, dict[int, dict[str, int]]] = defaultdict(
        lambda: {y: defaultdict(int) for y in years}
    )
    year_set = set(years)
    skipped = 0

    with input_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                skipped += 1
                continue
            year = _parse_year(rec.get("published_at"))
            if year is None or year not in year_set:
                skipped += 1
                continue
            cat = (rec.get("jev_category") or {}).get("category")
            cat = cat if cat in CATEGORY_COLORS else "UNKNOWN"
            data["all"][year][cat] += 1
            platform = rec.get("platform")
            if platform:
                if platform not in data:
                    data[platform] = {y: defaultdict(int) for y in years}
                data[platform][year][cat] += 1
    return data, skipped


#: Alpha applied to a year's bar when its plotted sample is below --min-sample.
#: Low-sample years are faded (not hidden) and annotated so they read as
#: "indicative only" rather than being silently dropped or mistaken for signal.
LOW_SAMPLE_ALPHA = 0.28


def _draw_stacked(ax, year_counts: dict[int, dict[str, int]], years: range,
                  title: str, exclude_na: bool, normalize: bool,
                  min_sample: int) -> int:
    """Draw one stacked bar chart (years on x, categories stacked). Returns total.

    Years whose *plotted* sample (the sum of the categories actually shown --
    opinion-only when ``exclude_na`` is set) is below ``min_sample`` are rendered
    faded and marked with a small ``n=<count>`` label above the bar, so a bar
    built on a handful of comments is visibly flagged as unreliable rather than
    read as a real trend.
    """
    cats = [c for c in CATEGORY_ORDER
            if not (exclude_na and c == "NOT_APPLICABLE")]
    x = list(years)
    xlabels = [str(y) for y in years]

    # Per-category series across years (raw counts), plus each year's plotted n.
    raw = {c: [year_counts[y].get(c, 0) for y in years] for c in cats}
    totals_per_year = [sum(raw[c][i] for c in cats) for i in range(len(x))]
    grand_total = sum(totals_per_year)
    low = [0 < totals_per_year[i] < min_sample for i in range(len(x))]

    series = {c: list(raw[c]) for c in cats}
    if normalize:
        for c in cats:
            series[c] = [
                (raw[c][i] / totals_per_year[i] * 100.0) if totals_per_year[i] else 0.0
                for i in range(len(x))
            ]

    # Draw bar-by-bar (per year) so each bar can carry its own alpha; grouping
    # by category keeps a single legend entry per category via label-once.
    labelled: set[str] = set()
    bottoms = [0.0] * len(x)
    any_drawn = False
    for c in cats:
        vals = series[c]
        if sum(vals) <= 0:
            continue
        for i, xi in enumerate(x):
            if vals[i] <= 0:
                bottoms[i] += vals[i]
                continue
            ax.bar(
                xi, vals[i], bottom=bottoms[i], color=CATEGORY_COLORS[c],
                width=0.8, edgecolor="white", linewidth=0.3,
                alpha=LOW_SAMPLE_ALPHA if low[i] else 1.0,
                label=c if c not in labelled else None,
            )
            labelled.add(c)
            bottoms[i] += vals[i]
        any_drawn = True

    # Annotate low-sample bars with their n just above the bar top.
    top = 100.0 if normalize else (max(totals_per_year) if grand_total else 1)
    for i, xi in enumerate(x):
        if low[i]:
            ax.text(xi, bottoms[i] + top * 0.01, f"n={totals_per_year[i]:,}",
                    ha="center", va="bottom", fontsize=6, color="#444444",
                    rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("share of comments (%)" if normalize else "comments")
    ax.set_title(f"{title}\n{grand_total:,} comments")
    if normalize and any_drawn:
        ax.set_ylim(0, 105)  # headroom for the n= labels
    ax.margins(x=0.01)
    return grand_total


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--input",
                   default="output_classified/masters/comments_classified.jsonl",
                   help="Classified JSONL (default: output_classified/masters/comments_classified.jsonl).")
    p.add_argument("--output",
                   default="output_classified/plots/categories_by_year.png",
                   help="PNG path (default: output_classified/plots/categories_by_year.png).")
    p.add_argument("--year-start", type=int, default=2013, help="First year (default 2013).")
    p.add_argument("--year-end", type=int, default=2026, help="Last year (default 2026).")
    p.add_argument("--exclude-na", action="store_true",
                   help="Drop NOT_APPLICABLE to focus on opinion-bearing comments.")
    p.add_argument("--normalize", action="store_true",
                   help="Show each year as a 100%% composition instead of raw counts.")
    p.add_argument("--min-sample", type=int, default=50,
                   help="Years with fewer than this many plotted comments are faded "
                        "and labelled 'n=' as unreliable (default 50; 0 disables).")
    p.add_argument("--combined-only", action="store_true",
                   help="Render only the all-platforms panel.")
    p.add_argument("--title", default="AI-opinion categories by year (Jev classification)",
                   help="Figure suptitle.")
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    repo_root = Path(__file__).resolve().parents[1]
    input_path = (Path(args.input) if Path(args.input).is_absolute()
                  else repo_root / args.input)
    output_path = (Path(args.output) if Path(args.output).is_absolute()
                   else repo_root / args.output)

    if not input_path.is_file():
        print(f"ERROR: classified file not found: {input_path}", file=sys.stderr)
        print("Run scripts/classify_jev.py first to produce it.", file=sys.stderr)
        return 2
    if args.year_end < args.year_start:
        print("ERROR: --year-end must be >= --year-start", file=sys.stderr)
        return 2

    years = range(args.year_start, args.year_end + 1)
    data, skipped = tally_by_year_platform(input_path, years)

    grand_total = sum(
        data["all"][y].get(c, 0) for y in years for c in CATEGORY_ORDER
    )
    if grand_total == 0:
        print(f"No records with a year in {args.year_start}..{args.year_end} "
              f"found in {input_path}.", file=sys.stderr)
        return 1

    if args.combined_only:
        panels = ["all"]
    else:
        panels = [p for p in PANEL_ORDER if p == "all" or p in data]
        panels.extend(sorted(k for k in data if k != "all" and k not in PANEL_ORDER))

    # Print per-panel, per-year tallies.
    if skipped:
        print(f"(skipped {skipped:,} records with missing/out-of-range year)")
    for key in panels:
        name = PANEL_TITLES.get(key, key.title())
        print(f"\n{name}:")
        header = "  year  " + "".join(f"{c[:6]:>8}" for c in CATEGORY_ORDER) + "   total"
        print(header)
        for y in years:
            row = data[key][y]
            total = sum(row.get(c, 0) for c in CATEGORY_ORDER)
            if total == 0:
                continue
            cells = "".join(f"{row.get(c, 0):>8,}" for c in CATEGORY_ORDER)
            print(f"  {y}  {cells}   {total:>6,}")

    # Figure: one stacked-bar panel per group, in a row.
    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(7 * n, 6), squeeze=False)
    axes = axes[0]
    for ax, key in zip(axes, panels):
        _draw_stacked(ax, data[key], years, PANEL_TITLES.get(key, key.title()),
                      args.exclude_na, args.normalize, args.min_sample)

    subtitle_bits = []
    if args.normalize:
        subtitle_bits.append("normalized")
    if args.exclude_na:
        subtitle_bits.append("excluding NOT_APPLICABLE")
    sub = f" ({', '.join(subtitle_bits)})" if subtitle_bits else ""
    fig.suptitle(f"{args.title}{sub}  -  {grand_total:,} comments", fontsize=13)

    # Shared legend (bottom), categories only.
    cats = [c for c in CATEGORY_ORDER
            if not (args.exclude_na and c == "NOT_APPLICABLE")]
    handles = [plt.Rectangle((0, 0), 1, 1, color=CATEGORY_COLORS[c]) for c in cats]
    fig.legend(handles, cats, loc="lower center", ncol=len(cats),
               frameon=False, bbox_to_anchor=(0.5, -0.03))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"\nChart written to: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
