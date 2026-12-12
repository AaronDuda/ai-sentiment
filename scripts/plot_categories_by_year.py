#!/usr/bin/env python3
"""Create a presentation-ready chart of YouTube AI-opinion comments by year.

Reads the classified records written by ``classify_jev.py`` (each carrying
``jev_category.category``, ``platform`` and ``published_at``), bins every comment
by the **year it was published** (from ``published_at``), and renders a stacked
bar chart -- one bar per year from ``--year-start`` to ``--year-end`` (default
2013..2026), each bar split by the five categories::

    YES  NO  DEPENDS  UNSURE  NOT_APPLICABLE

The default output is a 16:9 presentation slide focused on opinion-bearing
YouTube comments. The main chart shows the yearly volume and category mix; a
right-hand panel summarizes the latest year. ``NOT_APPLICABLE`` is excluded by
default so the trend is not visually dominated by comments with no AI opinion.

Usage
-----
    # default: presentation-ready YouTube opinion chart
    python scripts/plot_categories_by_year.py

    # percentage composition per year (each bar sums to 100%)
    python scripts/plot_categories_by_year.py --normalize

    # include comments without an AI opinion
    python scripts/plot_categories_by_year.py --include-na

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

# Category order (bottom-to-top) and fixed colors for presentation output.
CATEGORY_ORDER = ["NO", "YES", "DEPENDS", "UNSURE", "NOT_APPLICABLE", "UNKNOWN"]
# Project stance colours (Okabe-Ito): supportive green, critical yellow, mixed/undecided
# light blue (DEPENDS) with a paler blue for UNSURE so the two stay distinguishable.
CATEGORY_COLORS = {
    "YES": "#009E73",
    "NO": "#E69F00",
    "DEPENDS": "#56B4E9",
    "UNSURE": "#A9D8F2",
    "NOT_APPLICABLE": "#D9E2E4",
    "UNKNOWN": "#71838B",
}

PANEL_TITLES = {
    "all": "All platforms",
    "hackernews": "Hacker News",
    "youtube": "YouTube",
}
PANEL_ORDER = ["all", "hackernews", "youtube"]

matplotlib.rcParams["font.family"] = "DejaVu Sans"
matplotlib.rcParams["axes.titleweight"] = "bold"
matplotlib.rcParams["axes.labelcolor"] = "#48616B"

OPINION_CATEGORIES = ["NO", "YES", "DEPENDS", "UNSURE"]
PRESENTATION_BG = "#F7F9F9"
INK = "#142D3B"
MUTED = "#526B76"
TEAL = "#007A71"
DEEP = "#123541"
CRIT_LINE = "#8A5A00"   # dark amber: the critical-share line must stand out over yellow bars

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

    if normalize and any_drawn:
        ax.set_ylim(0, 105)  # headroom for the n= labels
    ax.margins(x=0.01)
    return grand_total


def _draw_presentation(data: dict[str, dict[int, dict[str, int]]], years: range,
                       output_path: Path, include_na: bool, normalize: bool,
                       skipped: int, unit: str = "comments") -> None:
    """Render the clean 16:9 slide used for the data-science presentation.

    ``unit`` ("comments" or "videos") is the noun used in every label."""
    youtube = data["youtube"]
    cats = CATEGORY_ORDER if include_na else OPINION_CATEGORIES
    x = list(years)
    counts = {c: [youtube[y].get(c, 0) for y in years] for c in cats}
    totals = [sum(counts[c][i] for c in cats) for i in range(len(x))]
    latest_i = len(x) - 1
    latest_year = x[latest_i]
    latest_total = totals[latest_i]
    plotted_total = sum(youtube[y].get(c, 0) for y in years for c in CATEGORY_ORDER)
    opinion_total = sum(youtube[y].get(c, 0) for y in years for c in OPINION_CATEGORIES)
    first_nonzero = next((i for i, value in enumerate(totals) if value), 0)
    first_total = totals[first_nonzero]
    growth = latest_total / first_total if first_total else 0
    critical_shares = [
        (youtube[y].get("NO", 0) / totals[i] * 100.0) if totals[i] else 0.0
        for i, y in enumerate(years)
    ]
    first_critical_share = critical_shares[first_nonzero] if critical_shares else 0.0
    latest_critical_share = critical_shares[-1] if critical_shares else 0.0

    fig = plt.figure(figsize=(16, 9), facecolor=PRESENTATION_BG)
    ax = fig.add_axes([0.065, 0.18, 0.56, 0.58], facecolor=PRESENTATION_BG)
    card = fig.add_axes([0.685, 0.18, 0.27, 0.58])
    card.patch.set_facecolor(DEEP)
    card.patch.set_alpha(1.0)
    card.set_xlim(0, 1)
    card.set_ylim(0, 1)
    card.axis("off")
    card.add_patch(plt.Rectangle((0, 0), 1, 1, transform=card.transAxes,
                                 facecolor=DEEP, edgecolor="none", zorder=0))

    # Header: one conclusion, one short methodological line.
    fig.text(0.065, 0.935, f"YOUTUBE {unit.upper()} ABOUT AI", color=TEAL,
             fontsize=14, fontweight="bold")
    if normalize and first_total:
        headline = (f"Critical share rose from {first_critical_share:.0f}% to "
                    f"{latest_critical_share:.0f}% of AI-opinion {unit}")
    else:
        headline = "AI-opinion categories across publication years"
    fig.text(0.065, 0.865, headline, color=INK, fontsize=27,
             fontweight="bold")
    fig.text(0.065, 0.825,
             f"Jev classification by publication year · {plotted_total:,} unique YouTube {unit} shown",
             color=MUTED, fontsize=12)

    # Main chart: opinion-bearing comments only by default.
    ax.set_title(f"AI-opinion {unit} by year", loc="left", color=INK,
                 fontsize=16, pad=18, fontweight="bold")
    bottoms = [0.0] * len(x)
    for cat in cats:
        raw = counts[cat]
        if normalize:
            values = [(raw[i] / totals[i] * 100.0) if totals[i] else 0.0
                      for i in range(len(x))]
        else:
            values = raw
        ax.bar(x, values, bottom=bottoms, width=0.68,
               color=CATEGORY_COLORS[cat], edgecolor=PRESENTATION_BG,
               linewidth=1.0, label=cat)
        bottoms = [bottoms[i] + values[i] for i in range(len(x))]

    for i, total in enumerate(totals):
        if total:
            label = f"{total / 1000:.1f}k" if total >= 1000 else f"{total:,}"
            y = 100.8 if normalize else total + max(totals) * 0.025
            ax.text(x[i], y, label, ha="center", va="bottom", fontsize=9,
                    color=INK, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([str(y) for y in x], color=MUTED, fontsize=10)
    ax.tick_params(axis="y", colors=MUTED, labelsize=10, length=0)
    ax.grid(axis="y", color="#D6E1E3", linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#B8C8CC")
    ax.set_ylabel(f"{unit} (%)" if normalize else unit, color=MUTED,
                  fontsize=10)
    ax.set_ylim(0, 108 if normalize else max(totals) * 1.16)
    ax.margins(x=0.03)

    if normalize and any(totals):
        share_ax = ax.twinx()
        share_ax.plot(x, critical_shares, color=CRIT_LINE, linewidth=2.6,
                      marker="o", markersize=5, markerfacecolor=CRIT_LINE,
                      markeredgecolor=PRESENTATION_BG, markeredgewidth=1.2,
                      zorder=5)
        share_ax.set_ylim(0, 100)
        share_ax.set_yticks([0, 25, 50, 75, 100])
        share_ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"],
                                 color=CRIT_LINE, fontsize=9)
        share_ax.tick_params(axis="y", length=0, colors=CRIT_LINE)
        share_ax.spines["top"].set_visible(False)
        share_ax.spines["left"].set_visible(False)
        share_ax.spines["bottom"].set_visible(False)
        share_ax.spines["right"].set_color("#E6C37A")
        share_ax.grid(False)
        share_ax.text(x[first_nonzero], critical_shares[first_nonzero] + 4,
                      f"{first_critical_share:.0f}%", color=CRIT_LINE,
                      ha="center", fontsize=9, fontweight="bold")
        share_ax.text(x[-1], critical_shares[-1] + 4,
                      f"{latest_critical_share:.0f}%", color=CRIT_LINE,
                      ha="center", fontsize=9, fontweight="bold")

    # Directly label the latest-year composition in the dark card.
    card.text(0.08, 0.91, f"{latest_year} SNAPSHOT", color="#A7DBD4",
              fontsize=12, fontweight="bold")
    card.text(0.08, 0.76, f"{latest_total:,}", color="white",
              fontsize=36, fontweight="bold")
    card.text(0.08, 0.69, f"AI-opinion {unit}", color="white", fontsize=16)
    card.text(0.08, 0.63, "category mix", color="#B6C9CE", fontsize=13)

    card_total = sum(youtube[latest_year].get(c, 0) for c in OPINION_CATEGORIES)
    card_x, card_y, card_w, card_h = 0.08, 0.52, 0.84, 0.055
    card_left = card_x
    for cat in OPINION_CATEGORIES:
        value = youtube[latest_year].get(cat, 0)
        width = card_w * value / card_total if card_total else 0
        card.add_patch(plt.Rectangle((card_left, card_y), width, card_h,
                                     color=CATEGORY_COLORS[cat], transform=card.transAxes,
                                     clip_on=False))
        card_left += width

    labels = [("Critical", "NO"), ("Supportive", "YES"), ("Depends / Unsure", "OTHER")]
    other = youtube[latest_year].get("DEPENDS", 0) + youtube[latest_year].get("UNSURE", 0)
    values = {"NO": youtube[latest_year].get("NO", 0),
              "YES": youtube[latest_year].get("YES", 0), "OTHER": other}
    colors = {"NO": CATEGORY_COLORS["NO"], "YES": CATEGORY_COLORS["YES"],
              "OTHER": CATEGORY_COLORS["DEPENDS"]}
    for i, (label, key) in enumerate(labels):
        y = 0.40 - i * 0.105
        value = values[key]
        card.text(0.08, y, label, color="white", fontsize=13, fontweight="bold")
        card.text(0.92, y, f"{value:,}  ({100 * value / card_total:.1f}%)" if card_total else "0",
                  color=colors[key], fontsize=13, fontweight="bold", ha="right")

    card.text(0.08, 0.075, "NOT_APPLICABLE excluded", color="#B6C9CE", fontsize=10)
    card.text(0.08, 0.035, f"Percentages are within opinion-bearing {unit}", color="#B6C9CE", fontsize=9)

    legend_labels = ["Critical", "Supportive", "Depends", "Unsure"]
    handles = [plt.Rectangle((0, 0), 1, 1, color=CATEGORY_COLORS[c])
               for c in OPINION_CATEGORIES]
    ax.legend(handles, legend_labels, loc="upper left", bbox_to_anchor=(0, -0.13),
              ncol=4, frameon=False, fontsize=10, handlelength=1.2,
              columnspacing=1.5)
    footer = f"Source: classified YouTube {unit} · publication year · NOT_APPLICABLE excluded"
    fig.text(0.065, 0.055, footer, color=MUTED, fontsize=9.5)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, facecolor=PRESENTATION_BG)
    plt.close(fig)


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
    p.add_argument("--year-start", type=int, default=2020, help="First year (default 2020).")
    p.add_argument("--year-end", type=int, default=2026, help="Last year (default 2026).")
    p.add_argument("--exclude-na", action="store_true", default=True,
                   help="Drop NOT_APPLICABLE to focus on opinion-bearing comments (default).")
    p.add_argument("--include-na", dest="exclude_na", action="store_false",
                   help="Include NOT_APPLICABLE comments in the chart.")
    p.add_argument("--normalize", action="store_true",
                   help="Show each year as a 100%% composition instead of raw counts.")
    p.add_argument("--min-sample", type=int, default=50,
                   help="Years with fewer than this many plotted comments are faded "
                        "and labelled 'n=' as unreliable (default 50; 0 disables).")
    p.add_argument("--combined-only", action="store_true",
                   help="Render only the all-platforms panel.")
    p.add_argument("--title", default="AI-opinion categories by year (Jev classification)",
                   help="Figure suptitle.")
    p.add_argument("--unit", choices=["auto", "comments", "videos"], default="auto",
                   help="noun used in the labels; auto = 'videos' when the input file name starts "
                        "with 'posts', else 'comments'")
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

    panels = ["youtube"]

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

    unit = args.unit if args.unit != "auto" else (
        "videos" if input_path.name.startswith("posts") else "comments")
    _draw_presentation(data, years, output_path, include_na=not args.exclude_na,
                       normalize=args.normalize, skipped=skipped, unit=unit)
    print(f"\nChart written to: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
