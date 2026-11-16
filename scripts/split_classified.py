#!/usr/bin/env python3
"""Split the big classified JSONL files into <10 MB line-aligned chunks.

A downstream processing step can't handle the large
``comments_classified.jsonl`` (~200 MB) / ``posts_classified.jsonl`` (~20 MB),
so this writes each out as a series of smaller parts under a size cap, splitting
**only on line boundaries** so every JSON record stays intact (never split
mid-object).

Output layout (created fresh each run)::

    <out-dir>/
      comments/
        comments_part_0001.jsonl
        comments_part_0002.jsonl
        ...
      posts/
        posts_part_0001.jsonl
        ...

Each part is filled with whole lines until adding the next line would exceed the
cap, then a new part is started. A single line larger than the cap can't be
split (that would break the JSON record), so it is written to its own part and a
warning is printed.

Usage
-----
    python scripts/split_classified.py                 # defaults: 10 MB cap
    python scripts/split_classified.py --max-mb 9      # smaller cap
    python scripts/split_classified.py --input-dir output_classified \
        --out-dir output_classified/split
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Optional


def split_file(src: Path, out_subdir: Path, prefix: str, max_bytes: int) -> dict:
    """Split ``src`` into ``<prefix>_part_NNNN.jsonl`` chunks under ``max_bytes``.

    Splits on newline boundaries so no record is broken. Returns stats.
    """
    out_subdir.mkdir(parents=True, exist_ok=True)

    parts = 0
    lines_total = 0
    oversize_lines = 0
    cur_lines: list[str] = []
    cur_bytes = 0

    def _flush() -> None:
        nonlocal parts, cur_lines, cur_bytes
        if not cur_lines:
            return
        parts += 1
        part_path = out_subdir / f"{prefix}_part_{parts:04d}.jsonl"
        with part_path.open("w", encoding="utf-8", newline="") as out:
            out.writelines(cur_lines)
        cur_lines = []
        cur_bytes = 0

    with src.open("r", encoding="utf-8", newline="") as fh:
        for raw in fh:
            # Normalize to end with exactly one newline so parts are clean JSONL.
            line = raw if raw.endswith("\n") else raw + "\n"
            if not line.strip():
                continue  # skip blank lines
            lines_total += 1
            line_bytes = len(line.encode("utf-8"))

            if line_bytes > max_bytes:
                # A single record bigger than the cap: flush current, then write
                # this line to its own part (can't split a JSON record).
                _flush()
                cur_lines = [line]
                cur_bytes = line_bytes
                oversize_lines += 1
                _flush()
                continue

            if cur_bytes + line_bytes > max_bytes and cur_lines:
                _flush()
            cur_lines.append(line)
            cur_bytes += line_bytes

    _flush()
    return {
        "parts": parts,
        "lines": lines_total,
        "oversize_lines": oversize_lines,
    }


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--input-dir", default="output_classified/masters",
                   help="Dir containing the *_classified.jsonl files "
                        "(default: output_classified/masters).")
    p.add_argument("--out-dir", default="output_classified/split",
                   help="Output root; comments/ and posts/ are created under it "
                        "(default: output_classified/split).")
    p.add_argument("--max-mb", type=float, default=10.0,
                   help="Max size per part in MB (default 10). A small safety "
                        "margin is applied so parts stay strictly under it.")
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    repo_root = Path(__file__).resolve().parents[1]
    in_dir = (Path(args.input_dir) if Path(args.input_dir).is_absolute()
              else repo_root / args.input_dir)
    out_dir = (Path(args.out_dir) if Path(args.out_dir).is_absolute()
               else repo_root / args.out_dir)

    # Apply a small margin so a part never touches the exact cap.
    max_bytes = int(args.max_mb * 1024 * 1024 * 0.98)

    sources = [
        (in_dir / "comments_classified.jsonl", "comments", "comments"),
        (in_dir / "posts_classified.jsonl", "posts", "posts"),
    ]
    present = [(s, sub, pre) for (s, sub, pre) in sources if s.is_file()]
    if not present:
        print(f"ERROR: no classified files found in {in_dir}.", file=sys.stderr)
        return 2

    # Start clean so stale parts from a previous run don't linger.
    for _, sub, _ in present:
        target = out_dir / sub
        if target.exists():
            shutil.rmtree(target)

    print(f"Splitting into parts < {args.max_mb} MB under {out_dir}\n")
    for src, sub, prefix in present:
        stats = split_file(src, out_dir / sub, prefix, max_bytes)
        print(f"{src.name}: {stats['lines']:,} records -> "
              f"{stats['parts']} part(s) in {out_dir / sub}")
        if stats["oversize_lines"]:
            print(f"  WARNING: {stats['oversize_lines']} record(s) exceeded the "
                  f"cap on their own and were written as single-record parts.")

    print("\nDone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
