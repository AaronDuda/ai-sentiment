#!/usr/bin/env python3
"""Work out how much of the raw collection in output/ the classified master was built from.

The raw folder keeps growing after a pipeline run, so "all raw lines" overstates what was
processed. Every master record keeps the ``collected_at`` of the copy that was processed,
so the latest ``collected_at`` in the master is the snapshot time. This counts:

* raw comment lines, all and up to the snapshot time
* unique comment ids in each, and how they line up with the master
* raw lines that belong to master comments (any time / up to the snapshot)

If the snapshot is right, unique ids up to the snapshot should match the master's
comment count, and raw lines up to the snapshot should match the raw total recorded when
the master was built (297,193 for YouTube in the downloaded funnel).

Usage:  uv run python scripts/raw_snapshot_check.py [--platform youtube]
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OUT_RAW = REPO / "output"
MASTER = REPO / "output_classified" / "masters" / "comments_classified.jsonl"
RID = re.compile(rb'"record_id"\s*:\s*"([^"]+)"')
COL = re.compile(rb'"collected_at"\s*:\s*"([^"]+)"')


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform", default="youtube")
    args = ap.parse_args()

    master_ids, master_max, master_col = set(), "", Counter()
    with MASTER.open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("platform") != args.platform:
                continue
            master_ids.add(r["record_id"])
            c = r.get("collected_at") or ""
            master_max = max(master_max, c)
            master_col[c[:10]] += 1
    print(f"master {args.platform} comments: {len(master_ids):,}; latest collected_at {master_max}")

    files = sorted(p for p in (OUT_RAW / args.platform).rglob("*.jsonl") if "comments" in p.parts)
    days = sorted({p.parts[len((OUT_RAW / args.platform).parts)] for p in files})
    print(f"raw comment files: {len(files):,}; day folders {days[0] if days else '-'} .. {days[-1] if days else '-'}")

    total = upto = 0
    ids_all, ids_upto = set(), set()
    in_master_all = in_master_upto = 0
    no_ts = 0
    by_day_after = Counter()
    for p in files:
        with p.open("rb") as fh:
            for line in fh:
                if not line.strip():
                    continue
                m = RID.search(line)
                if not m:
                    continue
                rid = m.group(1).decode("utf-8", "replace")
                cm = COL.search(line)
                ts = cm.group(1).decode() if cm else ""
                total += 1
                ids_all.add(rid)
                in_m = rid in master_ids
                in_master_all += in_m
                if not ts:
                    no_ts += 1
                if ts and ts <= master_max:
                    upto += 1
                    ids_upto.add(rid)
                    in_master_upto += in_m
                elif ts:
                    by_day_after[ts[:10]] += 1

    print(f"\nraw lines, all:                 {total:,}   unique ids {len(ids_all):,}")
    print(f"raw lines up to snapshot:        {upto:,}   unique ids {len(ids_upto):,}")
    print(f"raw lines without collected_at:  {no_ts:,}")
    print(f"raw lines of master comments:    all {in_master_all:,} / up to snapshot {in_master_upto:,}")
    print(f"master ids found in raw up to snapshot: {len(master_ids & ids_upto):,} of {len(master_ids):,}")
    print(f"ids up to snapshot not in master:       {len(ids_upto - master_ids):,}")
    print(f"master ids never in raw:                {len(master_ids - ids_all):,}")
    if by_day_after:
        first = sorted(by_day_after.items())[:5]
        print(f"lines collected after the snapshot: {sum(by_day_after.values()):,} "
              f"(first days: {first})")
    print("\nDownloaded funnel recorded 297,193 raw YouTube records for this master.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
