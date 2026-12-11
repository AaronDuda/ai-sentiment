#!/usr/bin/env python3
"""Create a presentation-ready funnel showing the impact of transcript context.

The chart is based on the deduplicated classified comment master and the comment
transcript sidecar.  It never treats transcript-covered comments as a new pool:
the transcript count is explicitly shown as a subset of the unique master.

Usage::

    python3 scripts/plot_transcript_funnel.py

Outputs ``output_classified/plots/transcript_funnel_comments.png`` and ``.svg``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DEFAULT_SIDEcar = REPO / "output_classified" / "transcript_context" / "comments_transcript_classified.jsonl"
DEFAULT_MASTER = REPO / "output_classified" / "masters" / "comments_classified.jsonl"
DEFAULT_OUT = REPO / "output_classified" / "plots"
REFERENCE_RAW = 297_193  # raw baseline shown in the original presentation funnel
CATEGORIES = {"YES", "NO", "DEPENDS", "UNSURE", "NOT_APPLICABLE"}
OPINION = CATEGORIES - {"NOT_APPLICABLE"}


def load_rows(path: Path) -> list[tuple[str, str]]:
    """Load one old/new category pair per unique transcript-covered record."""
    rows: dict[str, tuple[str, str]] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            old = (record.get("jev_title_only") or {}).get("category")
            new = (record.get("jev_with_transcript") or {}).get("category")
            if old not in CATEGORIES or new not in CATEGORIES:
                continue
            record_id = record.get("record_id") or str(len(rows))
            rows[record_id] = (old, new)
    return list(rows.values())


def count_unique_master(path: Path, platform: str = "youtube") -> int:
    """Count unique records for the chart's platform."""
    seen: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("platform") != platform:
                continue
            record_id = record.get("record_id")
            if record_id:
                seen.add(record_id)
    return len(seen)


def summarize(rows: list[tuple[str, str]]) -> dict[str, int]:
    """Return auditable transcript-impact counts from old/new labels."""
    flows = Counter(rows)
    covered = len(rows)
    new_counts = Counter(new for _, new in rows)
    old_counts = Counter(old for old, _ in rows)
    changed = sum(count for (old, new), count in flows.items() if old != new)
    return {
        "covered": covered,
        "title_only_ai_related": sum(old_counts[c] for c in OPINION),
        "with_transcript_ai_related": sum(new_counts[c] for c in OPINION),
        "newly_ai_related": sum(count for (old, new), count in flows.items()
                                if old == "NOT_APPLICABLE" and new in OPINION),
        "lost_ai_related": sum(count for (old, new), count in flows.items()
                               if old in OPINION and new == "NOT_APPLICABLE"),
        "added_positive": sum(count for (old, new), count in flows.items()
                              if old != "YES" and new == "YES"),
        "added_negative": sum(count for (old, new), count in flows.items()
                              if old != "NO" and new == "NO"),
        "changed": changed,
        "yes": new_counts["YES"],
        "no": new_counts["NO"],
        "depends": new_counts["DEPENDS"],
        "unsure": new_counts["UNSURE"],
    }


def pct(value: int, denominator: int) -> str:
    return f"{100 * value / denominator:.1f}%" if denominator else "n/a"


def render(summary: dict[str, int], unique_master: int, raw_total: int,
           png_path: Path, svg_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    fig = plt.figure(figsize=(16, 9), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1600)
    ax.set_ylim(900, 0)
    ax.axis("off")

    ink, muted, teal = "#142d3b", "#4c6370", "#007a71"
    deep, peach, mint, pale = "#123541", "#ffb38c", "#88d4c5", "#e8eeef"

    def text(x, y, value, size=18, color=ink, weight="normal", ha="left"):
        ax.text(x, y, value, fontsize=size, color=color, fontweight=weight,
                ha=ha, va="baseline")

    covered = summary["covered"]
    ai_related = summary["with_transcript_ai_related"]
    clear_stance = summary["yes"] + summary["no"]
    final_sample = clear_stance
    text(65, 65, "YOUTUBE COMMENTS ABOUT AI", 14, teal, "bold")
    text(65, 140, f"{pct(final_sample, raw_total)} of raw records made the final sample",
         30, ink, "bold")
    text(65, 280, "Comments remaining at each step", 18, ink, "bold")

    rows = [
        ("Raw records collected", raw_total, raw_total),
        ("Unique comments", unique_master, raw_total),
        ("Expressed an opinion on AI", ai_related, raw_total),
        ("Selected for analysis", final_sample, raw_total),
    ]
    for index, (label, value, denominator) in enumerate(rows):
        y = 335 + index * 87
        final = index == len(rows) - 1
        color = teal if final else ink
        text(65, y, label, 17, color, "bold" if final else "normal")
        text(860, y, f"{value:,}", 19, color, "bold", "right")
        ax.add_patch(Rectangle((65, y + 15), 795, 16, color=pale, lw=0))
        ax.add_patch(Rectangle((65, y + 15), 795 * value / unique_master,
                               16, color=teal if final else "#52727d", lw=0))

    ax.add_patch(Rectangle((925, 250), 610, 510, color=deep, lw=0))
    text(965, 305, "WITHIN THE FINAL SAMPLE", 14, "#a7dbd4", "bold")
    text(965, 388, f"{final_sample:,}", 44, "white", "bold")
    text(965, 432, "comments selected for analysis", 19, "white")

    # Mirror the reference image: a clear, high-contrast bar. The bar shows
    # only comments with a clear YES/NO stance; DEPENDS and UNSURE stay visible
    # as an explicit set-aside line below it.
    bar_total = clear_stance
    bar_x, bar_y, bar_w, bar_h = 965, 490, 530, 34
    critical_w = bar_w * summary["no"] / bar_total if bar_total else 0
    ax.add_patch(Rectangle((bar_x, bar_y), critical_w, bar_h, color=peach, lw=0))
    ax.add_patch(Rectangle((bar_x + critical_w, bar_y), bar_w - critical_w, bar_h,
                           color=mint, lw=0))

    text(965, 575, "Critical", 16, "white", "bold")
    text(1495, 575, f"{summary['no']:,}  ({pct(summary['no'], bar_total)})", 16, peach, "bold", "right")
    text(965, 622, "Supportive", 16, "white", "bold")
    text(1495, 622, f"{summary['yes']:,}  ({pct(summary['yes'], bar_total)})", 16, mint, "bold", "right")
    text(965, 676, f"Set aside: {summary['depends'] + summary['unsure']:,} Depends / Unsure", 12, "#b6c9ce")
    text(965, 704, f"{summary['changed']:,} labels changed · YES +{summary['added_positive']:,} · NO +{summary['added_negative']:,}", 11, "#a7dbd4", "bold")

    text(65, 830, f"Set aside: {summary['depends'] + summary['unsure']:,} Depends / Unsure · {summary['newly_ai_related']:,} additional AI-related comments.", 10, muted)
    text(65, 853, "Labels are Jev outputs, not ground truth.", 10, muted)

    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(svg_path, format="svg", facecolor="white")
    fig.savefig(png_path, dpi=160, facecolor="white")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_SIDEcar)
    parser.add_argument("--master", type=Path, default=DEFAULT_MASTER)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--raw", type=int, default=REFERENCE_RAW,
                        help="raw baseline used for the presentation percentage")
    args = parser.parse_args()
    for path in (args.input, args.master):
        if not path.is_file():
            print(f"input not found: {path}", file=sys.stderr)
            return 2
    rows = load_rows(args.input)
    if not rows:
        print("no valid old/new transcript classifications found", file=sys.stderr)
        return 1
    summary = summarize(rows)
    unique_master = count_unique_master(args.master, platform="youtube")
    if summary["covered"] > unique_master:
        print("transcript-covered rows exceed the deduplicated master; refusing to plot", file=sys.stderr)
        return 1
    png = args.out_dir / "transcript_funnel_comments.png"
    svg = args.out_dir / "transcript_funnel_comments.svg"
    if args.raw <= 0:
        parser.error("--raw must be positive")
    render(summary, unique_master, args.raw, png, svg)
    print(f"raw baseline: {args.raw:,}")
    print(f"unique master: {unique_master:,}")
    print(f"transcript-covered comments: {summary['covered']:,}")
    print(f"AI-related after transcript: {summary['with_transcript_ai_related']:,}")
    print(f"moved into YES: {summary['added_positive']:,}; moved into NO: {summary['added_negative']:,}")
    print(f"final sample: {summary['yes'] + summary['no']:,} = {pct(summary['yes'] + summary['no'], args.raw)} of raw")
    print(f"wrote {png}\nwrote {svg}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
