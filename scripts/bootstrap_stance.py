#!/usr/bin/env python3
"""Cluster bootstrap for the stance shares (YES / NO / DEPENDS / UNSURE).

Comments under one channel (or video) are not independent, so we resample whole
clusters, not single comments. A plain comment-level bootstrap is computed
alongside it to show how much narrower the naive interval is.

This measures sampling variability *within our collection process*. It does not
measure how far the sample is from the YouTube-wide population.

Usage:
    uv run python scripts/bootstrap_stance.py
    uv run python scripts/bootstrap_stance.py --cluster video --drop-bots --reps 5000
Writes output_classified/bootstrap/stance_bootstrap.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MASTERS = ROOT / "output_classified" / "masters"
BOT_FLAGS = ROOT / "output_classified" / "bots" / "comments_bot_flags.jsonl"
OUT_DIR = ROOT / "output_classified" / "bootstrap"

CATS = ["YES", "NO", "DEPENDS", "UNSURE", "NOT_APPLICABLE"]
CAT_IDX = {c: i for i, c in enumerate(CATS)}


def load_post_clusters(kind: str) -> dict[str, str]:
    """post record_id -> cluster id (channel/submitter, or the post itself)."""
    out: dict[str, str] = {}
    with open(MASTERS / "posts_classified.jsonl", encoding="utf-8") as fh:
        for line in fh:
            p = json.loads(line)
            if kind == "video":
                out[p["record_id"]] = p["record_id"]
            else:
                out[p["record_id"]] = f"{p['platform']}:{p.get('author_id') or p['record_id']}"
    return out


def load_bot_ids() -> set[str]:
    bots: set[str] = set()
    with open(BOT_FLAGS, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if (r.get("bot") or {}).get("label") == "BOT":
                bots.add(r["record_id"])
    return bots


def load_comments(cluster_kind: str, drop_bots: bool) -> pd.DataFrame:
    clusters = load_post_clusters(cluster_kind)
    bots = load_bot_ids() if drop_bots else set()
    rows = []
    with open(MASTERS / "comments_classified.jsonl", encoding="utf-8") as fh:
        for line in fh:
            c = json.loads(line)
            if c["record_id"] in bots:
                continue
            cat = (c.get("jev_category") or {}).get("category")
            if cat not in CAT_IDX:
                continue
            pid = c.get("post_record_id")
            rows.append((
                c["platform"],
                clusters.get(pid, f"orphan:{pid}"),
                (c.get("published_at") or "")[:4],
                CAT_IDX[cat],
            ))
    return pd.DataFrame(rows, columns=["platform", "cluster", "year", "cat"])


def stats_from_counts(counts: np.ndarray) -> dict[str, float]:
    """counts: [..., 5] category totals -> shares among opinionated comments."""
    yes, no, dep, uns, na = (counts[..., i] for i in range(5))
    op = yes + no + dep + uns
    with np.errstate(divide="ignore", invalid="ignore"):
        return {
            "share_NO": no / op,
            "share_YES": yes / op,
            "share_DEPENDS": dep / op,
            "share_UNSURE": uns / op,
            "no_to_yes": no / yes,
            "opinionated_rate": op / (op + na),
        }


def bootstrap_group(df: pd.DataFrame, reps: int, rng: np.random.Generator) -> list[dict]:
    """Cluster bootstrap and naive comment-level bootstrap for one subset."""
    ids, inv = np.unique(df["cluster"].to_numpy(), return_inverse=True)
    n_clusters = len(ids)
    per_cluster = np.zeros((n_clusters, 5))
    np.add.at(per_cluster, (inv, df["cat"].to_numpy()), 1)
    total = per_cluster.sum(axis=0)
    point = stats_from_counts(total)

    # Cluster bootstrap: resample clusters with replacement.
    cl = np.empty((reps, 5))
    for b in range(reps):
        w = np.bincount(rng.integers(0, n_clusters, n_clusters), minlength=n_clusters)
        cl[b] = w @ per_cluster
    cl_stats = stats_from_counts(cl)

    # Naive bootstrap: every comment independent (multinomial with observed shares).
    n = int(total.sum())
    nv = rng.multinomial(n, total / total.sum(), size=reps).astype(float)
    nv_stats = stats_from_counts(nv)

    out = []
    for name, est in point.items():
        lo, hi = np.nanpercentile(cl_stats[name], [2.5, 97.5])
        nlo, nhi = np.nanpercentile(nv_stats[name], [2.5, 97.5])
        out.append({
            "stat": name,
            "estimate": est,
            "cluster_lo": lo, "cluster_hi": hi,
            "naive_lo": nlo, "naive_hi": nhi,
            "ci_width_ratio": (hi - lo) / (nhi - nlo) if nhi > nlo else np.nan,
            "n_comments": n,
            "n_opinionated": int(total[:4].sum()),
            "n_clusters": n_clusters,
        })
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cluster", choices=["channel", "video"], default="channel")
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--drop-bots", action="store_true", help="exclude comments flagged BOT")
    ap.add_argument("--min-opinionated", type=int, default=200,
                    help="skip year groups with fewer opinionated comments")
    ap.add_argument("--seed", type=int, default=133)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    df = load_comments(args.cluster, args.drop_bots)
    print(f"{len(df):,} comments, cluster = {args.cluster}, drop_bots = {args.drop_bots}")

    results = []
    groups: list[tuple[str, str, pd.DataFrame]] = []
    for plat, sub in [("all", df)] + list(df.groupby("platform")):
        groups.append((plat, "all", sub))
        for yr, ysub in sub.groupby("year"):
            if yr and (ysub["cat"] < 4).sum() >= args.min_opinionated:
                groups.append((plat, yr, ysub))

    for plat, yr, sub in groups:
        for row in bootstrap_group(sub, args.reps, rng):
            results.append({"platform": plat, "year": yr, **row})

    res = pd.DataFrame(results)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = f"{args.cluster}{'_nobots' if args.drop_bots else ''}"
    out_path = OUT_DIR / f"stance_bootstrap_{suffix}.csv"
    res.to_csv(out_path, index=False)

    show = res[res["stat"].isin(["share_NO", "share_YES", "no_to_yes"])]
    pd.set_option("display.width", 200, "display.max_rows", 200)
    print(show[show["year"] == "all"][
        ["platform", "stat", "estimate", "cluster_lo", "cluster_hi", "naive_lo", "naive_hi",
         "ci_width_ratio", "n_opinionated", "n_clusters"]].round(3).to_string(index=False))
    print(f"\nWrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
