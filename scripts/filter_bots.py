#!/usr/bin/env python3
"""Choose which comments to drop as likely bots, from Jev's bot flags.

A comment is dropped when Jev labels it BOT with confidence >= ``--min-conf``
(default 0.9). Comments Jev calls HUMAN or UNSURE, and comments with no bot flag yet,
are kept.

Writes ``output_classified/bots/bot_drop_ids.txt`` (one record_id per line) and prints how
many comments each cutoff would drop, by stance, so you can pick the cutoff with the numbers
in front of you. Other scripts import ``load_drop_ids`` so they all use the same rule.

Usage
-----
    python scripts/filter_bots.py                # table + write the ids at 0.9
    python scripts/filter_bots.py --min-conf 0.7
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
BOT_FLAGS = REPO / "output_classified" / "bots" / "comments_bot_flags.jsonl"
DROP_IDS = REPO / "output_classified" / "bots" / "bot_drop_ids.txt"


def read_flags(path: Path = BOT_FLAGS):
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_drop_ids(min_conf: float, platforms=None, path: Path = BOT_FLAGS):
    """Return (drop_ids, checked_ids): comments to drop, and every comment that has a bot flag."""
    drop, checked = set(), set()
    for r in read_flags(path):
        if platforms and r.get("platform") not in platforms:
            continue
        checked.add(r["record_id"])
        b = r.get("bot") or {}
        if b.get("label") == "BOT" and (b.get("confidence") or 0) >= min_conf:
            drop.add(r["record_id"])
    return drop, checked


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--min-conf", type=float, default=0.9)
    ap.add_argument("--platform", default="youtube")
    ap.add_argument("--out", type=Path, default=DROP_IDS)
    args = ap.parse_args()

    rows = [r for r in read_flags() if r.get("platform") == args.platform]
    print(f"{len(rows):,} {args.platform} comments have a bot flag")
    labels = Counter(r["bot"]["label"] for r in rows)
    print("labels:", dict(labels))
    print("\nComments dropped if the cutoff is (label BOT and confidence >= cutoff):")
    print(f"{'cutoff':>8}{'dropped':>9}{'of flagged':>12}   by stance")
    for cut in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        d = [r for r in rows if r["bot"]["label"] == "BOT" and r["bot"]["confidence"] >= cut]
        st = Counter(r.get("ai_category") for r in d)
        print(f"{cut:>8.2f}{len(d):>9,}{len(d) / len(rows):>12.1%}   "
              f"{ {k: st[k] for k in ('YES', 'NO', 'DEPENDS', 'UNSURE')} }")
    drop, _ = load_drop_ids(args.min_conf, {args.platform})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(sorted(drop)) + "\n", encoding="utf-8")
    print(f"\nWrote {len(drop):,} ids (cutoff {args.min_conf}) to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
