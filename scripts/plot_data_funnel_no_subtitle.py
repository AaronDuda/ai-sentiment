#!/usr/bin/env python3
"""Create a presentation-ready, subtitle-free data funnel chart.

The counts are read from the project's real files:

* raw records: ``output/<platform>/*/comments/*.jsonl``
* classified unique comments: ``output_classified/masters/comments_classified.jsonl``
* bot flags: ``output_classified/bots/comments_bot_flags.jsonl`` and
  ``output_classified/bots/bot_drop_ids.txt``

Example::

    python3 scripts/plot_data_funnel_no_subtitle.py --bot-conf 0.70
    python3 scripts/plot_data_funnel_no_subtitle.py --demo

The default output is ``output_classified/plots/data_funnel_bots.png`` and
``output_classified/plots/data_funnel_bots.svg``.
Use ``--demo`` to reproduce the supplied presentation image without AWS or raw
data; demo values are intentionally fixed to the reference image.
"""

from __future__ import annotations

import argparse
import json
import sys
import textwrap
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from filter_bots import load_drop_ids  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
RAW_ROOT = REPO / "output"
MASTER = REPO / "output_classified" / "masters" / "comments_classified.jsonl"
PLOTS = REPO / "output_classified" / "plots"

STANCES = {
    "NO": ("Critical", "#ffb38c"),
    "YES": ("Supportive", "#88d4c5"),
    "DEPENDS": ("Mixed or conditional", "#f6d27a"),
    "UNSURE": ("Undecided", "#c8b8e9"),
}


def count_raw(platforms: list[str]) -> int:
    """Count every non-empty raw comment record, including re-scrapes."""
    total = 0
    for platform in platforms:
        platform_root = RAW_ROOT / platform
        if not platform_root.is_dir():
            continue
        for path in platform_root.rglob("*.jsonl"):
            if "comments" not in path.parts:
                continue
            with path.open("rb") as handle:
                total += sum(1 for line in handle if line.strip())
    return total


def count_master(platforms: set[str], drop_ids: set[str], checked_ids: set[str]):
    """Count unique classified comments and bot coverage from the master JSONL."""
    counts: Counter[str] = Counter()
    dropped: Counter[str] = Counter()
    unchecked = 0
    seen: set[str] = set()

    with MASTER.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            record_id = record["record_id"]
            if record.get("platform") not in platforms or record_id in seen:
                continue
            seen.add(record_id)
            category = (record.get("jev_category") or {}).get("category") or "UNLABELED"
            counts[category] += 1
            if category in STANCES:
                if record_id in drop_ids:
                    dropped[category] += 1
                if record_id not in checked_ids:
                    unchecked += 1
    return counts, dropped, unchecked


def percent(value: int, denominator: int) -> str:
    return f"{100 * value / denominator:.1f}%" if denominator else "n/a"


def build_summary(raw: int, counts: Counter[str], dropped: Counter[str], unchecked: int,
                  bot_conf: float, usable: set[str]):
    if raw <= 0:
        raise SystemExit(
            "ERROR: no raw comment records found. Expected non-empty files under "
            f"{RAW_ROOT}/<platform>/*/comments/*.jsonl. The classified master is "
            "deduplicated data and cannot be used as raw input. No chart was written."
        )

    unique = sum(counts.values())
    if unique > raw:
        raise SystemExit(
            f"ERROR: classified unique comments ({unique:,}) exceed raw records "
            f"({raw:,}). The raw input is incomplete; sync the full output/ "
            "dataset before generating a chart. No chart was written."
        )
    opinion = sum(counts.get(key, 0) for key in STANCES)
    dropped_total = sum(dropped.values())
    kept = opinion - dropped_total
    stance = {key: counts.get(key, 0) - dropped.get(key, 0) for key in STANCES}
    selected = sum(stance.get(key, 0) for key in usable)
    aside = sum(stance.get(key, 0) for key in STANCES if key not in usable)
    return {
        "raw": raw,
        "unique": unique,
        "opinion": opinion,
        "kept": kept,
        "selected": selected,
        "aside": aside,
        "stance": stance,
        "dropped": dropped_total,
        "unchecked": unchecked,
        "usable": usable,
        "bot_conf": bot_conf,
    }


def demo_summary() -> dict:
    """Return the fixed values shown in the presentation reference image."""
    return {
        "raw": 297_193,
        "unique": 206_827,
        "opinion": 35_262,
        "kept": 35_018,
        "selected": 31_491,
        "aside": 3_527,
        "stance": {"NO": 20_505, "YES": 10_986, "DEPENDS": 0, "UNSURE": 0},
        "dropped": 244,
        "unchecked": 18_858,
        "usable": {"YES", "NO"},
        "bot_conf": 0.70,
    }


def render(summary: dict, platform_label: str, png_path: Path, svg_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    fig = plt.figure(figsize=(16, 9), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1600)
    ax.set_ylim(900, 0)
    ax.axis("off")

    ink = "#142d3b"
    muted = "#4c6370"
    teal = "#007a71"

    def draw_text(x, y, value, size=18, color=ink, weight="normal", ha="left"):
        ax.text(x, y, value, fontsize=size, color=color, fontweight=weight,
                ha=ha, va="baseline")

    raw = summary["raw"]
    selected = summary["selected"]
    draw_text(65, 65, f"{platform_label.upper()} COMMENTS ABOUT AI", 14, teal, "bold")
    draw_text(65, 140, f"{percent(selected, raw)} of raw records made the final sample",
              30, ink, "bold")
    draw_text(65, 280, "Comments remaining at each step", 21, ink, "bold")

    rows = [
        ("Raw records collected", raw),
        ("Unique comments", summary["unique"]),
        ("Expressed an opinion on AI", summary["opinion"]),
        ("After removing likely bots", summary["kept"]),
        ("Selected for analysis", selected),
    ]
    for index, (label, value) in enumerate(rows):
        y = 335 + index * 87
        is_final = index == len(rows) - 1
        color = teal if is_final else ink
        draw_text(65, y, label, 17, color, "bold" if is_final else "normal")
        draw_text(860, y, f"{value:,}", 19, color, "bold", "right")
        ax.add_patch(Rectangle((65, y + 15), 795, 16, color="#e8eeef", lw=0))
        ax.add_patch(Rectangle((65, y + 15), 795 * value / raw, 16,
                               color=teal if is_final else "#52727d", lw=0))

    ax.add_patch(Rectangle((925, 250), 610, 510, color="#123541", lw=0))
    draw_text(965, 305, "WITHIN THE FINAL SAMPLE", 14, "#a7dbd4", "bold")
    draw_text(965, 395, f"{selected:,}", 47, "white", "bold")
    draw_text(965, 445, "comments selected for analysis", 19, "white")

    selected_keys = [key for key in STANCES if key in summary["usable"]]
    x = 965
    for key in selected_keys:
        value = summary["stance"][key]
        width = 530 * value / selected if selected else 0
        ax.add_patch(Rectangle((x, 490), width, 34,
                               color=STANCES[key][1], lw=0))
        x += width
    for index, key in enumerate(selected_keys):
        value = summary["stance"][key]
        y = 575 + index * 47
        draw_text(965, y, STANCES[key][0], 16, "white", "bold")
        draw_text(1495, y, f"{value:,}  ({percent(value, selected)})", 16,
                  STANCES[key][1], "bold", "right")

    note = (f"Set aside: {summary['aside']:,} comments "
            f"({', '.join(key for key in STANCES if key not in summary['usable'])}). "
            f"Bot filter removed {summary['dropped']:,}; "
            f"{summary['unchecked']:,} of {summary['opinion']:,} opinion comments "
            f"have no bot flag and remain unchecked. "
            f"BOT confidence threshold: {summary['bot_conf']:.2f}.")
    for index, line in enumerate(textwrap.wrap(note, width=155)):
        draw_text(65, 820 + index * 23, line, 10, muted)

    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(svg_path, format="svg", facecolor="white")
    fig.savefig(png_path, dpi=160, facecolor="white")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", choices=["youtube", "hackernews", "all"], default="youtube")
    parser.add_argument("--usable", default="YES,NO")
    parser.add_argument("--out-dir", type=Path, default=PLOTS)
    parser.add_argument("--bot-conf", type=float, default=0.70)
    parser.add_argument("--demo", action="store_true",
                        help="generate the fixed presentation reference image without AWS/raw data")
    args = parser.parse_args()

    usable = {item.strip().upper() for item in args.usable.split(",") if item.strip()}
    invalid = usable - set(STANCES)
    if invalid:
        parser.error(f"--usable must be from {sorted(STANCES)}; got {sorted(invalid)}")

    platforms = ["youtube", "hackernews"] if args.platform == "all" else [args.platform]
    label = {"youtube": "YouTube", "hackernews": "Hacker News",
             "all": "YouTube and Hacker News"}[args.platform]

    if args.demo:
        summary = demo_summary()
        print("Using fixed presentation-demo values; no AWS/raw data is required.")
    else:
        print("Counting raw records ...")
        raw = count_raw(platforms)
        drop_ids, checked_ids = load_drop_ids(args.bot_conf, set(platforms))
        print(f"Bot filter: {len(drop_ids):,} comments to drop (BOT, confidence >= {args.bot_conf:.2f}); "
              f"{len(checked_ids):,} comments have a bot flag")
        print("Reading classified master ...")
        counts, dropped, unchecked = count_master(set(platforms), drop_ids, checked_ids)
        print(f"raw={raw:,}  unique={sum(counts.values()):,}  labels={dict(counts)}")
        summary = build_summary(raw, counts, dropped, unchecked, args.bot_conf, usable)
    stem = "data_funnel_bots" if args.platform == "youtube" else f"data_funnel_{args.platform}_bots"
    png_path = args.out_dir / f"{stem}.png"
    svg_path = args.out_dir / f"{stem}.svg"
    render(summary, label, png_path, svg_path)
    print(f"wrote {png_path}")
    print(f"wrote {svg_path}")
    print(f"usable: {summary['selected']:,} = {percent(summary['selected'], summary['raw'])} of raw, "
          f"{percent(summary['selected'], summary['unique'])} of unique")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
