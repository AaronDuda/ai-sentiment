#!/usr/bin/env python3
"""Per-category view of how confident the Jev classifier is.

Reads a classified master (default: comments) and, for each ``jev_category``
label, reports:

* count and share of all rows
* confidence: mean, std, min, quartiles, max
* share of rows below confidence 0.5 / 0.7 / 0.9
* top probability (max over ``probabilities``) and the margin between the top
  two probabilities (a small margin means the model was torn between options)
* the most common runner-up category

Outputs, in ``--out-dir`` (default ``output_classified/confidence``):

* ``confidence_summary.csv``      one row per (group, category)
* ``confidence_hist.png``         confidence histogram per category
* ``confidence_runner_up.png``    heatmap of label vs runner-up (row-normalised)
* ``low_confidence_sample.csv``   random rows at or below ``--low`` confidence
                                  per category, for hand-labelling / validation

Usage
-----
    python scripts/jev_confidence_report.py
    python scripts/jev_confidence_report.py --by-platform
    python scripts/jev_confidence_report.py --input output_classified/masters/posts_classified.jsonl
    python scripts/jev_confidence_report.py --low 0.6 --sample 50
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = REPO_ROOT / "output_classified" / "masters" / "comments_classified.jsonl"
DEFAULT_OUT = REPO_ROOT / "output_classified" / "confidence"
CATEGORY_ORDER = ["YES", "NO", "DEPENDS", "UNSURE", "NOT_APPLICABLE"]
THRESHOLDS = (0.5, 0.7, 0.9)


def load(path: Path) -> pd.DataFrame:
    rows = []
    skipped = 0
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                skipped += 1
                continue
            jev = rec.get("jev_category")
            if not isinstance(jev, dict) or jev.get("category") is None \
                    or jev.get("confidence") is None:
                skipped += 1
                continue
            probs = jev.get("probabilities") or {}
            ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
            top_p = ranked[0][1] if ranked else None
            second_name, second_p = ranked[1] if len(ranked) > 1 else (None, None)
            # Runner-up = best-scoring category other than the chosen label.
            others = [(k, v) for k, v in ranked if k != jev["category"]]
            runner_up = others[0][0] if others else None
            rows.append({
                "record_id": rec.get("record_id"),
                "platform": rec.get("platform"),
                "category": jev["category"],
                "confidence": float(jev["confidence"]),
                "top_prob": top_p,
                "margin": (top_p - second_p) if second_p is not None else None,
                "runner_up": runner_up,
                "body": (rec.get("body") or "")[:300],
            })
    if skipped:
        print(f"skipped {skipped:,} rows without a usable jev_category", file=sys.stderr)
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    total = df.groupby(group_cols[:-1]).size() if len(group_cols) > 1 else len(df)
    out = []
    for key, g in df.groupby(group_cols):
        key = key if isinstance(key, tuple) else (key,)
        c = g["confidence"]
        row = dict(zip(group_cols, key))
        denom = total.loc[key[:-1] if len(key) > 1 else slice(None)] if len(group_cols) > 1 else total
        row.update({
            "n": len(g),
            "share": len(g) / denom if denom else float("nan"),
            "conf_mean": c.mean(),
            "conf_std": c.std(),
            "conf_min": c.min(),
            "conf_p25": c.quantile(0.25),
            "conf_median": c.median(),
            "conf_p75": c.quantile(0.75),
            "conf_max": c.max(),
            "top_prob_mean": g["top_prob"].mean(),
            "margin_mean": g["margin"].mean(),
            "top_runner_up": g["runner_up"].mode().iat[0] if g["runner_up"].notna().any() else None,
        })
        for t in THRESHOLDS:
            row[f"below_{t}"] = (c < t).mean()
        out.append(row)
    res = pd.DataFrame(out)
    if "category" in res:
        res["_o"] = res["category"].map(
            {c: i for i, c in enumerate(CATEGORY_ORDER)}).fillna(len(CATEGORY_ORDER))
        res = res.sort_values([*group_cols[:-1], "_o"]).drop(columns="_o")
    return res


def plot_hist(df: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cats = [c for c in CATEGORY_ORDER if c in set(df["category"])]
    cats += sorted(set(df["category"]) - set(cats))
    fig, axes = plt.subplots(1, len(cats), figsize=(3.2 * len(cats), 3.4),
                             sharey=False, squeeze=False)
    for ax, cat in zip(axes[0], cats):
        c = df.loc[df["category"] == cat, "confidence"]
        ax.hist(c, bins=20, range=(0, 1), color="#4C72B0")
        ax.axvline(c.median(), color="red", lw=1)
        ax.set_title(f"{cat}\nn={len(c):,}, median={c.median():.2f}", fontsize=9)
        ax.set_xlabel("confidence")
    axes[0][0].set_ylabel("rows")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_runner_up(df: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tab = pd.crosstab(df["category"], df["runner_up"], normalize="index")
    rows = [c for c in CATEGORY_ORDER if c in tab.index]
    cols = [c for c in CATEGORY_ORDER if c in tab.columns]
    tab = tab.loc[rows, cols]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    im = ax.imshow(tab.values, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right")
    ax.set_yticks(range(len(rows)), rows)
    ax.set_xlabel("runner-up category")
    ax.set_ylabel("chosen category")
    for i in range(len(rows)):
        for j in range(len(cols)):
            v = tab.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    color="white" if v > 0.5 else "black", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--by-platform", action="store_true",
                    help="also summarise per platform")
    ap.add_argument("--low", type=float, default=0.6,
                    help="confidence cutoff for the low-confidence sample (default 0.6)")
    ap.add_argument("--sample", type=int, default=30,
                    help="rows per category in the low-confidence sample (default 30; 0 = skip)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()

    if not args.input.exists():
        print(f"input not found: {args.input}", file=sys.stderr)
        return 1
    df = load(args.input)
    if df.empty:
        print("no classified rows found", file=sys.stderr)
        return 1
    args.out_dir.mkdir(parents=True, exist_ok=True)

    overall = summarise(df, ["category"])
    overall.insert(0, "group", "all")
    frames = [overall]
    if args.by_platform:
        for plat, g in df.groupby("platform"):
            s = summarise(g, ["category"])
            s.insert(0, "group", plat)
            frames.append(s)
    summary = pd.concat(frames, ignore_index=True)
    summary.to_csv(args.out_dir / "confidence_summary.csv", index=False)

    show = ["group", "category", "n", "share", "conf_mean", "conf_median",
            "conf_p25", "conf_p75", "below_0.5", "below_0.7", "below_0.9",
            "margin_mean", "top_runner_up"]
    with pd.option_context("display.width", 200, "display.max_columns", None,
                           "display.float_format", "{:.2f}".format):
        print(f"\n{len(df):,} classified rows from {args.input.name}\n")
        print(summary[show].to_string(index=False))

    if not args.no_plots:
        plot_hist(df, args.out_dir / "confidence_hist.png")
        plot_runner_up(df, args.out_dir / "confidence_runner_up.png")

    if args.sample > 0:
        low = df[df["confidence"] <= args.low]
        parts = [g.sample(min(args.sample, len(g)), random_state=args.seed)
                 for _, g in low.groupby("category")]
        if parts:
            sample = pd.concat(parts)[["record_id", "platform", "category",
                                       "confidence", "runner_up", "body"]]
            sample.to_csv(args.out_dir / "low_confidence_sample.csv", index=False)

    print(f"\nwrote outputs to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
