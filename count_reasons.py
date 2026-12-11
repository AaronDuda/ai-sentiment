"""
Count, for each reason category, how many records (tuples) carry that reason.

A record may have several reasons; it is counted once for each DISTINCT reason
it contains. Runs once for posts and once for comments, writing a CSV per kind
(category,count) sorted by count descending, plus a short summary footer.

Reads:
  output_classified/{posts,comments}_with_reasons.jsonl
Writes:
  output_classified/{posts,comments}_reason_counts.csv
"""

import csv
import json
from collections import Counter
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / os.environ.get("AI_SENTIMENT_OUT", "output_classified")
WORDS_DIR = OUT_DIR / "reasons_words"

SOURCES = {
    "posts": WORDS_DIR / "posts_with_reasons.jsonl",
    "comments": WORDS_DIR / "comments_with_reasons.jsonl",
}
OUTPUTS = {
    "posts": WORDS_DIR / "posts_reason_counts.csv",
    "comments": WORDS_DIR / "comments_reason_counts.csv",
}


def iter_jsonl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def count_kind(kind):
    src = SOURCES[kind]
    out = OUTPUTS[kind]

    counts = Counter()
    records = 0
    for rec in iter_jsonl(src):
        records += 1
        # distinct reasons per record so a record is counted at most once per category
        for reason in set(rec.get("reasons") or []):
            counts[reason] += 1

    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["category", "record_count"])
        for category, count in counts.most_common():
            w.writerow([category, count])

    print(f"[{kind}] records={records} distinct_categories={len(counts)} "
          f"-> {out.name}")
    return records, counts


def main():
    for kind in ("posts", "comments"):
        count_kind(kind)


if __name__ == "__main__":
    main()
