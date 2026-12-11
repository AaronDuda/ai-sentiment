#!/usr/bin/env python3
"""Build a parallel data folder whose masters carry the WITH-TRANSCRIPT Jev labels,
so the whole reason pipeline can be re-run on them without touching output_classified/.

What it writes (default ``output_classified_transcript/``)::

    masters/posts_classified.jsonl      videos that have a with-transcript label
    masters/comments_classified.jsonl   comments that have one, on those videos
    reason_codebook/reason_codebook_v1.json (+ .md)   copied, so categories stay comparable
    reasons_words/reason_embeddings.json             copied cache (only new words get embedded)
    reasons_phrases/phrase_embeddings.json           copied cache (only new phrases get embedded)
    reasons_words/{posts,comments}.reasons.jsonl         seeded, see below
    reasons_phrases/{posts,comments}.reason_phrases.jsonl seeded
    reason_codebook/assignments_v1.jsonl                  seeded
    transcript_build.json               counts and sources for this build

In the new masters, ``jev_category`` is the with-transcript label and the original is
kept as ``jev_category_title_only``. Only items that have a with-transcript label are
included, so results compare cleanly with the old pipeline on the same items.

Seeding: reason extraction and codebook assignment see Jev's stance, so a record
whose stance changed must be redone. For records whose stance did NOT change (and
that are opinionated), the earlier reason rows are copied over; the pipeline scripts
skip record_ids already present, so you only pay for the changed ones.

Then run the pipeline against the new folder::

    $env:AI_SENTIMENT_OUT = "output_classified_transcript"
    uv run python build_llm_input.py
    ...  (see the printed steps)
    Remove-Item Env:AI_SENTIMENT_OUT

Usage
-----
    uv run python scripts/build_transcript_masters.py
    uv run python scripts/build_transcript_masters.py --out output_classified_transcript --force
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "output_classified"
SIDE_DIR = SRC / "transcript_context"
LABELS = {"YES", "NO", "DEPENDS", "UNSURE", "NOT_APPLICABLE"}

STEPS = """
Next, run the pipeline against the new folder (PowerShell, from the repo root):

    $env:AI_SENTIMENT_OUT = "{out}"
    uv run python build_llm_input.py
    uv run python extract_reasons.py comments --mode words
    uv run python extract_reasons.py comments --mode phrases
    uv run python extract_reasons.py posts --mode words
    uv run python extract_reasons.py posts --mode phrases
    uv run python merge_reasons.py comments --mode words
    uv run python merge_reasons.py comments --mode phrases
    uv run python merge_reasons.py posts --mode words
    uv run python merge_reasons.py posts --mode phrases
    uv run python count_reasons.py
    uv run python embed_reasons.py
    uv run python merge_reason_categories.py
    uv run python embed_phrases.py
    uv run python cluster_phrases.py
    uv run python scripts/assign_reasons.py --dry-run
    uv run python scripts/assign_reasons.py
    uv run python scripts/plot_reason_race.py
    Remove-Item Env:AI_SENTIMENT_OUT
"""


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def load_sidecar(path: Path) -> dict[str, tuple[dict, dict]]:
    """record_id -> (old label block, new label block); later rows win."""
    out = {}
    for r in read_jsonl(path):
        o, n = r.get("jev_title_only") or {}, r.get("jev_with_transcript") or {}
        if r.get("record_id") and o.get("category") in LABELS and n.get("category") in LABELS:
            out[r["record_id"]] = (o, n)
    return out


def write_master(src: Path, dst: Path, labels: dict, keep) -> int:
    n = 0
    with dst.open("w", encoding="utf-8") as fh:
        for rec in read_jsonl(src):
            rid = rec.get("record_id")
            if rid not in labels or not keep(rec):
                continue
            old, new = labels[rid]
            rec["jev_category_title_only"] = old
            rec["jev_category"] = new
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    return n


def seed(src: Path, dst: Path, ids: set[str]) -> int:
    """Copy rows whose record_id is in ``ids`` (raw lines, format untouched)."""
    if not src.is_file():
        return 0
    n = 0
    with src.open(encoding="utf-8") as fin, dst.open("w", encoding="utf-8") as fout:
        for line in fin:
            s = line.strip()
            if not s:
                continue
            try:
                rid = json.loads(s).get("record_id")
            except json.JSONDecodeError:
                continue
            if rid in ids:
                fout.write(s + "\n")
                n += 1
    return n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="output_classified_transcript",
                    help="folder to create, relative to the repo root")
    ap.add_argument("--posts-sidecar", type=Path, default=SIDE_DIR / "posts_transcript_classified.jsonl")
    ap.add_argument("--comments-sidecar", type=Path,
                    default=SIDE_DIR / "comments_transcript_classified.jsonl")
    ap.add_argument("--no-seed", action="store_true",
                    help="do not copy earlier reason rows; redo every record")
    ap.add_argument("--force", action="store_true", help="replace an existing build")
    args = ap.parse_args()

    out = (REPO / args.out).resolve()
    if out == SRC.resolve() or SRC.resolve() in out.parents:
        print(f"refusing to write into {SRC}: pick a separate folder", file=sys.stderr)
        return 2
    for p in (args.posts_sidecar, args.comments_sidecar):
        if not p.is_file():
            print(f"missing {p}\nRun the transcript classifiers first "
                  "(classify_posts_transcript_jev.py, classify_comments_transcript_jev.py).",
                  file=sys.stderr)
            return 2
    if (out / "masters").exists() and not args.force:
        print(f"{out / 'masters'} already exists. Use --force to rebuild (this resets the seeded "
              f"reason files; pipeline outputs in that folder become stale).", file=sys.stderr)
        return 1

    print("Reading transcript labels ...")
    post_labels = load_sidecar(args.posts_sidecar)
    com_labels = load_sidecar(args.comments_sidecar)

    for sub in ("masters", "reasons_words", "reasons_phrases", "reason_codebook"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    print("Writing masters ...")
    n_posts = write_master(SRC / "masters" / "posts_classified.jsonl",
                           out / "masters" / "posts_classified.jsonl", post_labels,
                           keep=lambda r: r.get("platform") == "youtube")
    dropped = Counter()

    def keep_comment(r):
        ok = r.get("post_record_id") in post_labels
        if not ok:
            dropped["no video label"] += 1
        return ok

    n_com = write_master(SRC / "masters" / "comments_classified.jsonl",
                         out / "masters" / "comments_classified.jsonl", com_labels, keep=keep_comment)

    print("Copying codebook and embedding caches ...")
    for name in ("reason_codebook_v1.json", "reason_codebook_v1.md"):
        if (SRC / "reason_codebook" / name).is_file():
            shutil.copy2(SRC / "reason_codebook" / name, out / "reason_codebook" / name)
    for sub, name in (("reasons_words", "reason_embeddings.json"),
                      ("reasons_phrases", "phrase_embeddings.json")):
        if (SRC / sub / name).is_file():
            shutil.copy2(SRC / sub / name, out / sub / name)

    def unchanged_opinion(labels):
        return {rid for rid, (o, n) in labels.items()
                if o["category"] == n["category"] and n["category"] != "NOT_APPLICABLE"}

    seeds = {}
    if not args.no_seed:
        print("Seeding reason rows for records whose stance did not change ...")
        pu, cu = unchanged_opinion(post_labels), unchanged_opinion(com_labels)
        for kind, ids in (("posts", pu), ("comments", cu)):
            seeds[f"{kind}_words"] = seed(SRC / "reasons_words" / f"{kind}.reasons.jsonl",
                                          out / "reasons_words" / f"{kind}.reasons.jsonl", ids)
            seeds[f"{kind}_phrases"] = seed(SRC / "reasons_phrases" / f"{kind}.reason_phrases.jsonl",
                                            out / "reasons_phrases" / f"{kind}.reason_phrases.jsonl", ids)
        seeds["assignments"] = seed(SRC / "reason_codebook" / "assignments_v1.jsonl",
                                    out / "reason_codebook" / "assignments_v1.jsonl", cu)
    else:
        for p in (out / "reasons_words" / "posts.reasons.jsonl",
                  out / "reasons_words" / "comments.reasons.jsonl",
                  out / "reasons_phrases" / "posts.reason_phrases.jsonl",
                  out / "reasons_phrases" / "comments.reason_phrases.jsonl",
                  out / "reason_codebook" / "assignments_v1.jsonl"):
            p.unlink(missing_ok=True)

    def changes(labels):
        c = Counter("same" if o["category"] == n["category"] else "changed" for o, n in labels.values())
        return dict(c)

    summary = {
        "built_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "posts_sidecar": str(args.posts_sidecar), "comments_sidecar": str(args.comments_sidecar),
        "posts_written": n_posts, "comments_written": n_com,
        "comments_dropped_no_video_label": dropped["no video label"],
        "posts_label_changes": changes(post_labels), "comments_label_changes": changes(com_labels),
        "seeded_rows": seeds,
    }
    (out / "transcript_build.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nWrote {out}")
    print(f"  videos   {n_posts:,}   label changes {summary['posts_label_changes']}")
    print(f"  comments {n_com:,}   label changes {summary['comments_label_changes']}")
    if dropped["no video label"]:
        print(f"  skipped {dropped['no video label']:,} labeled comments whose video has no "
              f"with-transcript label yet (re-run classify_posts_transcript_jev.py, then rebuild)")
    if seeds:
        print("  seeded (reused, not re-billed): " + ", ".join(f"{k} {v:,}" for k, v in seeds.items()))
    print(STEPS.format(out=args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
