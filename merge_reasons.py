"""
Merge generated reasons back into the FULL original records.

Reads:
  - output_classified/{posts,comments}_classified.jsonl  (full originals)
  - output_classified/{posts,comments}.reasons.jsonl      (record_id -> reasons)

Writes (depends on --mode):
  words   -> output_classified/{kind}_with_reasons.jsonl        (field: reasons)
  phrases -> output_classified/{kind}_with_reason_phrases.jsonl (field: reason_phrases)

Output = every original record EXCEPT NOT_APPLICABLE, with a new top-level
attribute inserted. Originals are never modified. Fails loudly if any non-NA
record lacks an entry so we never silently ship partial data.

Usage:
    python merge_reasons.py posts
    python merge_reasons.py comments --mode phrases
"""

import argparse
import json
import sys
from pathlib import Path
import os

import ftfy

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / os.environ.get("AI_SENTIMENT_OUT", "output_classified")
MASTERS_DIR = OUT_DIR / "masters"
WORDS_DIR = OUT_DIR / "reasons_words"
PHRASES_DIR = OUT_DIR / "reasons_phrases"

MASTERS = {
    "posts": MASTERS_DIR / "posts_classified.jsonl",
    "comments": MASTERS_DIR / "comments_classified.jsonl",
}
# Per (kind, mode): sidecar produced by extract_reasons.py, final output file,
# and the top-level attribute name written into each record.
SIDECARS = {
    ("posts", "words"): WORDS_DIR / "posts.reasons.jsonl",
    ("comments", "words"): WORDS_DIR / "comments.reasons.jsonl",
    ("posts", "phrases"): PHRASES_DIR / "posts.reason_phrases.jsonl",
    ("comments", "phrases"): PHRASES_DIR / "comments.reason_phrases.jsonl",
}
OUTPUTS = {
    ("posts", "words"): WORDS_DIR / "posts_with_reasons.jsonl",
    ("comments", "words"): WORDS_DIR / "comments_with_reasons.jsonl",
    ("posts", "phrases"): PHRASES_DIR / "posts_with_reason_phrases.jsonl",
    ("comments", "phrases"): PHRASES_DIR / "comments_with_reason_phrases.jsonl",
}
ATTR_NAME = {"words": "reasons", "phrases": "reason_phrases"}


def iter_jsonl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def category_of(rec):
    return (rec.get("jev_category") or {}).get("category")


# Human-readable text fields to mojibake-normalize in the final output.
# `raw_platform_data` is intentionally left untouched (raw source provenance).
CLEAN_FIELDS = ("title", "body")


def clean_record_text(rec):
    """Apply ftfy mojibake repair to the readable text fields, in place."""
    for field in CLEAN_FIELDS:
        v = rec.get(field)
        if isinstance(v, str) and v:
            rec[field] = ftfy.fix_text(v)
    return rec


def load_reasons(path):
    """record_id -> reasons. If a record_id appears multiple times (e.g. an
    error entry later superseded by a successful retry), a non-error entry
    always wins over an ['error'] entry."""
    reasons = {}
    for rec in iter_jsonl(path):
        rid = rec["record_id"]
        val = rec["reasons"]
        prev = reasons.get(rid)
        if prev is not None and prev != ["error"] and val == ["error"]:
            continue  # don't let a stale error overwrite a good result
        reasons[rid] = val
    return reasons


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["posts", "comments"])
    ap.add_argument("--mode", choices=["words", "phrases"], default="words")
    args = ap.parse_args()

    master = MASTERS[args.kind]
    sidecar = SIDECARS[(args.kind, args.mode)]
    out_path = OUTPUTS[(args.kind, args.mode)]
    attr = ATTR_NAME[args.mode]

    if not sidecar.exists():
        sys.exit(f"Sidecar not found: {sidecar}. Run extract_reasons.py --mode {args.mode} first.")

    reasons = load_reasons(sidecar)
    print(f"[{args.kind}/{args.mode}] loaded {len(reasons)} entries")

    kept = 0
    dropped_na = 0
    missing = []
    with open(out_path, "w", encoding="utf-8") as out:
        for rec in iter_jsonl(master):
            if category_of(rec) == "NOT_APPLICABLE":
                dropped_na += 1
                continue
            rid = rec["record_id"]
            if rid not in reasons:
                missing.append(rid)
                continue
            # Normalize mojibake in readable text fields, then insert reasons
            # as a top-level attribute. Full record otherwise intact.
            clean_record_text(rec)
            rec[attr] = reasons[rid]
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            kept += 1

    mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[{args.kind}/{args.mode}] wrote {kept} records -> {out_path.name} ({mb:.2f} MB)")
    print(f"[{args.kind}/{args.mode}] dropped NOT_APPLICABLE: {dropped_na}")
    if missing:
        print(f"[{args.kind}/{args.mode}] WARNING: {len(missing)} non-NA records had NO "
              f"entry (first 5: {missing[:5]}). Re-run extract_reasons.py to fill gaps.")
        sys.exit(1)
    else:
        print(f"[{args.kind}/{args.mode}] all non-NA records have entries. OK.")


if __name__ == "__main__":
    main()
