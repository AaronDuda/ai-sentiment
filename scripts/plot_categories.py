#!/usr/bin/env python3
"""Pie charts of the five Jev AI-opinion categories in the classified output.

Reads the classified records written by ``classify_jev.py`` (each carrying a
``jev_category.category`` and a ``platform`` field) and renders, side by side in
one image, a pie over the five labels::

    YES  NO  DEPENDS  UNSURE  NOT_APPLICABLE

for **all platforms combined**, **Hacker News only**, and **YouTube only**. Any
record missing a category -- or carrying an unexpected value -- is bucketed
under ``UNKNOWN`` so a chart never silently drops data. Per-platform tallies are
also printed to stdout.

Usage
-----
    # default: all + hackernews + youtube panels in one PNG
    python scripts/plot_categories.py

    # just the single combined pie
    python scripts/plot_categories.py --combined-only

    # exclude NOT_APPLICABLE to focus on opinion-bearing comments
    python scripts/plot_categories.py --exclude-na
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")  # headless: render to a file without a display server
import matplotlib.pyplot as plt

# Canonical category order + a fixed colour per label so the chart is stable
# across runs (YES greenish, NO reddish, DEPENDS amber, UNSURE grey-blue,
# NOT_APPLICABLE light grey, UNKNOWN dark grey).
CATEGORY_ORDER = ["YES", "NO", "DEPENDS", "UNSURE", "NOT_APPLICABLE", "UNKNOWN"]
CATEGORY_COLORS = {
    "YES": "#2ca02c",
    "NO": "#d62728",
    "DEPENDS": "#ff7f0e",
    "UNSURE": "#7f9fb6",
    "NOT_APPLICABLE": "#cccccc",
    "UNKNOWN": "#555555",
}


def count_categories_by_platform(input_path: Path) -> dict[str, Counter]:
    """Tally ``jev_category.category`` overall and per platform.

    Returns a dict keyed by ``"all"`` plus each platform value seen (e.g.
    ``"hackernews"``, ``"youtube"``), each mapping to a :class:`Counter` over
    the category labels. A record with no/odd category lands in ``UNKNOWN``; a
    record with no platform still counts toward ``"all"``.
    """
    by_platform: dict[str, Counter] = {"all": Counter()}
    with input_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                by_platform["all"]["UNKNOWN"] += 1
                continue
            cat = (rec.get("jev_category") or {}).get("category")
            cat = cat if cat in CATEGORY_COLORS else "UNKNOWN"
            by_platform["all"][cat] += 1
            platform = rec.get("platform")
            if platform:
                by_platform.setdefault(platform, Counter())[cat] += 1
    return by_platform


# Pretty panel titles for the platforms we expect; anything else falls back to
# a title-cased version of the raw platform value.
PANEL_TITLES = {
    "all": "All platforms",
    "hackernews": "Hacker News",
    "youtube": "YouTube",
}

# Order panels are drawn in: combined first, then the platforms we care about.
PANEL_ORDER = ["all", "hackernews", "youtube"]


def _draw_pie(ax, counts: Counter, title: str, exclude_na: bool) -> int:
    """Draw one category pie onto ``ax``. Returns the total plotted.

    Renders nothing but a centered "no data" note when the slice is empty, so a
    platform absent from the data still gets a labelled (blank) panel instead of
    crashing the whole figure.
    """
    labels, values, colors = [], [], []
    for cat in CATEGORY_ORDER:
        if exclude_na and cat == "NOT_APPLICABLE":
            continue
        n = counts.get(cat, 0)
        if n > 0:
            labels.append(cat)
            values.append(n)
            colors.append(CATEGORY_COLORS[cat])

    total = sum(values)
    if total == 0:
        ax.text(0.5, 0.5, "no data", ha="center", va="center", fontsize=11)
        ax.set_title(f"{title}\n(0 comments)")
        ax.axis("off")
        return 0

    def _autopct(pct: float) -> str:
        return f"{pct:.1f}%\n({int(round(pct / 100.0 * total)):,})"

    ax.pie(
        values,
        labels=labels,
        colors=colors,
        autopct=_autopct,
        startangle=90,
        counterclock=False,
        pctdistance=0.72,
        textprops={"fontsize": 8},
        wedgeprops={"edgecolor": "white", "linewidth": 1},
    )
    ax.axis("equal")
    ax.set_title(f"{title}\n{total:,} comments")
    return total


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--input",
        default="output_classified/masters/comments_classified.jsonl",
        help="Classified JSONL (default: output_classified/masters/comments_classified.jsonl).",
    )
    p.add_argument(
        "--output",
        default="output_classified/plots/category_pie.png",
        help="PNG path for the chart (default: output_classified/plots/category_pie.png).",
    )
    p.add_argument(
        "--exclude-na",
        action="store_true",
        help="Exclude NOT_APPLICABLE so the chart focuses on opinion-bearing comments.",
    )
    p.add_argument(
        "--combined-only",
        action="store_true",
        help="Render only the single all-platforms pie (skip the per-platform panels).",
    )
    p.add_argument(
        "--title",
        default="AI-opinion categories (Jev classification)",
        help="Chart suptitle.",
    )
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    repo_root = Path(__file__).resolve().parents[1]
    input_path = (
        Path(args.input) if Path(args.input).is_absolute() else repo_root / args.input
    )
    output_path = (
        Path(args.output) if Path(args.output).is_absolute() else repo_root / args.output
    )

    if not input_path.is_file():
        print(f"ERROR: classified file not found: {input_path}", file=sys.stderr)
        print("Run scripts/classify_jev.py first to produce it.", file=sys.stderr)
        return 2

    by_platform = count_categories_by_platform(input_path)
    grand_total = sum(by_platform["all"].values())
    if grand_total == 0:
        print(f"No records found in {input_path}; nothing to plot.", file=sys.stderr)
        return 1

    # Which panels to draw: always "all"; add the known platforms that appear in
    # the data (plus any unexpected platform values, so nothing is hidden).
    if args.combined_only:
        panels = ["all"]
    else:
        panels = [p for p in PANEL_ORDER if p == "all" or p in by_platform]
        extras = sorted(
            k for k in by_platform if k != "all" and k not in PANEL_ORDER
        )
        panels.extend(extras)

    # Print the tallies so the numbers are visible without opening the image.
    for key in panels:
        counts = by_platform.get(key, Counter())
        total = sum(counts.values())
        name = PANEL_TITLES.get(key, key.title())
        print(f"\n{name}: {total:,} comments")
        for cat in CATEGORY_ORDER:
            if counts.get(cat, 0):
                pct = 100.0 * counts[cat] / total if total else 0.0
                print(f"  {cat:<15} {counts[cat]:>8,}  ({pct:5.1f}%)")

    # Lay panels out in a single row (combined + per platform).
    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 6))
    if n == 1:
        axes = [axes]
    for ax, key in zip(axes, panels):
        _draw_pie(
            ax,
            by_platform.get(key, Counter()),
            PANEL_TITLES.get(key, key.title()),
            args.exclude_na,
        )

    subtitle = " (excluding NOT_APPLICABLE)" if args.exclude_na else ""
    fig.suptitle(
        f"{args.title}{subtitle}  -  {grand_total:,} comments classified",
        fontsize=13,
    )
    # Shared legend so each small pie stays uncluttered.
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=CATEGORY_COLORS[c])
        for c in CATEGORY_ORDER
        if not (args.exclude_na and c == "NOT_APPLICABLE")
    ]
    legend_labels = [
        c for c in CATEGORY_ORDER
        if not (args.exclude_na and c == "NOT_APPLICABLE")
    ]
    fig.legend(handles, legend_labels, loc="lower center", ncol=len(legend_labels),
               frameon=False, bbox_to_anchor=(0.5, -0.02))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"\nChart written to: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
