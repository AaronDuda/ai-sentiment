#!/usr/bin/env python3
"""Count how many videos and comments cite each reason-phrase cluster, split by stance.

``cluster_phrases.py`` groups reason phrases into ~20 clusters shared by videos and
comments, but only reports how many distinct *phrases* each cluster has. This maps
every record's phrases to clusters and counts *records*:

* share = records citing the cluster / records with at least one clustered phrase
  (a record citing two phrases from one cluster counts once)
* the stance split (Jev label) of the records citing it

Reads ``reasons_phrases/{posts,comments}_with_reason_phrases.jsonl`` (from
``merge_reasons.py --mode phrases``), ``phrase_to_cluster.json`` and
``phrase_cluster_labels.json``. Honours ``AI_SENTIMENT_OUT`` like the pipeline.

Usage
-----
    uv run python scripts/phrase_cluster_counts.py
    $env:AI_SENTIMENT_OUT = "output_classified_transcript"; uv run python scripts/phrase_cluster_counts.py

Writes ``reasons_phrases/phrase_cluster_counts.csv`` (one row per cluster and kind).
"""

from __future__ import annotations

import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PHRASES = REPO / os.environ.get("AI_SENTIMENT_OUT", "output_classified") / "reasons_phrases"
STANCES = ["NO", "YES", "DEPENDS", "UNSURE"]
KINDS = {"posts": "videos", "comments": "comments"}


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def count(path: Path, cluster_of: dict[str, int]):
    per = {}            # cluster -> Counter(stance)
    n_records = 0       # records with >= 1 clustered phrase
    stance_tot = Counter()
    for r in read_jsonl(path):
        stance = (r.get("jev_category") or {}).get("category")
        if stance not in STANCES:
            continue
        cl = {cluster_of[p.strip()] for p in (r.get("reason_phrases") or [])
              if isinstance(p, str) and p.strip() in cluster_of}
        if not cl:
            continue
        n_records += 1
        stance_tot[stance] += 1
        for c in cl:
            per.setdefault(c, Counter())[stance] += 1
    return per, n_records, stance_tot


def main() -> int:
    map_path, labels_path = PHRASES / "phrase_to_cluster.json", PHRASES / "phrase_cluster_labels.json"
    for p in (map_path, labels_path):
        if not p.is_file():
            print(f"missing {p}. Run cluster_phrases.py first.", file=sys.stderr)
            return 2
    cluster_of = {k: int(v) for k, v in json.loads(map_path.read_text(encoding="utf-8")).items()}
    labels = {int(k): v for k, v in json.loads(labels_path.read_text(encoding="utf-8")).items()}

    results = {}
    for kind, noun in KINDS.items():
        path = PHRASES / f"{kind}_with_reason_phrases.jsonl"
        if not path.is_file():
            print(f"(skipping {noun}: {path.name} not found; run merge_reasons.py {kind} --mode phrases)")
            continue
        results[kind] = count(path, cluster_of)

    if not results:
        return 1
    rows = []
    for kind, (per, n, stance_tot) in results.items():
        for c, st in per.items():
            tot = sum(st.values())
            rows.append({"kind": KINDS[kind], "cluster_id": c, "label": labels.get(c, str(c)),
                         "records": tot, "share": round(tot / n, 4),
                         **{f"n_{s}": st[s] for s in STANCES},
                         **{f"pct_{s}": round(st[s] / tot, 4) for s in STANCES},
                         "base_records": n})
    rows.sort(key=lambda r: (r["kind"], -r["records"]))

    out = PHRASES / "phrase_cluster_counts.csv"
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # side-by-side table: share of videos vs share of comments citing each cluster
    share = {(r["kind"], r["cluster_id"]): r for r in rows}
    order = sorted({r["cluster_id"] for r in rows},
                   key=lambda c: -max(share.get((k, c), {"share": 0})["share"] for k in KINDS.values()))
    print(f"\nData: {PHRASES.parent.name}")
    for kind, (_, n, st) in results.items():
        print(f"  {KINDS[kind]}: {n:,} with a clustered reason  (stance {dict(st)})")
    head = f"\n{'cluster':<36}"
    for k in KINDS.values():
        head += f"{k + ' %':>11}{'NO/YES':>9}"
    print(head)
    for c in order:
        line = f"{labels.get(c, str(c))[:35]:<36}"
        for k in KINDS.values():
            r = share.get((k, c))
            if r:
                ratio = f"{r['n_NO'] / r['n_YES']:.1f}" if r["n_YES"] else "-"
                line += f"{r['share'] * 100:>10.1f}%{ratio:>9}"
            else:
                line += f"{'':>11}{'':>9}"
        print(line)
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
