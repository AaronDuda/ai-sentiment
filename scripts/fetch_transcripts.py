#!/usr/bin/env python3
"""Fetch YouTube video transcripts to use as context for comment classification.

Uses the unofficial ``youtube-transcript-api`` package (``pip install
youtube-transcript-api``). It needs no API key and uses no Data-API quota; it
reads manual captions first and falls back to auto-generated ones.

Run this from your home machine. YouTube blocks most cloud/datacenter IPs
(including AWS Lambda) for this endpoint, the same way Reddit was blocked.

Which videos
------------
By default only YouTube videos that have at least one *opinion-bearing*
comment (jev_category != NOT_APPLICABLE), since those are the ones whose
context matters for reason extraction and bot checks. ``--all-youtube`` takes
every YouTube post in the posts master instead.

Output (sidecar, resumable)
---------------------------
``output_classified/transcripts/youtube_transcripts.jsonl``, one line per video::

    {"record_id", "video_id", "status", "language_code", "is_generated",
     "snippet_count", "char_count", "text", "fetched_at"}

``status`` is ``ok`` or one of ``no_transcript``, ``disabled``, ``unavailable``,
``blocked``, ``error``. ``text`` is the full transcript joined into one string
(empty unless ok). Videos already in the file are skipped on re-run, except
``blocked`` / ``error`` rows, which are retried. ``blocked`` stops the run, since
continuing only extends the block.

Usage
-----
    python scripts/fetch_transcripts.py --limit 5        # try a few
    python scripts/fetch_transcripts.py                  # all opinion videos
    python scripts/fetch_transcripts.py --all-youtube
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import random
import sys
import time
from pathlib import Path

OPINION_EXCLUDE = "NOT_APPLICABLE"
RETRY_STATUSES = {"blocked", "error"}


def read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def resolve(repo_root: Path, value: str) -> Path:
    return Path(value) if os.path.isabs(value) else repo_root / value


def select_videos(posts_path: Path, comments_path: Path, all_youtube: bool):
    """Return ``{record_id: video_id}`` for the videos to fetch."""
    posts = {}
    for rec in read_jsonl(posts_path):
        if rec.get("platform") == "youtube" and rec.get("native_id"):
            posts[rec["record_id"]] = rec["native_id"]
    if all_youtube:
        return posts

    wanted: set[str] = set()
    for rec in read_jsonl(comments_path):
        if rec.get("platform") != "youtube":
            continue
        cat = (rec.get("jev_category") or {}).get("category")
        if cat and cat != OPINION_EXCLUDE:
            wanted.add(rec.get("post_record_id"))
    return {rid: vid for rid, vid in posts.items() if rid in wanted}


def load_existing(out_path: Path) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    if out_path.is_file():
        for rec in read_jsonl(out_path):
            if rec.get("record_id"):
                rows[rec["record_id"]] = rec
    return rows


def fetch_one(api, video_id: str, languages: list[str]) -> dict:
    """Fetch one transcript and return the fields to store (never raises
    except for the block case, which is reported via status='blocked')."""
    from youtube_transcript_api import (
        CouldNotRetrieveTranscript,
        IpBlocked,
        NoTranscriptFound,
        RequestBlocked,
        TranscriptsDisabled,
        VideoUnavailable,
    )

    base = {"language_code": None, "is_generated": None, "snippet_count": 0,
            "char_count": 0, "text": ""}
    try:
        fetched = api.fetch(video_id, languages=languages)
    except (IpBlocked, RequestBlocked):
        return {**base, "status": "blocked"}
    except TranscriptsDisabled:
        return {**base, "status": "disabled"}
    except NoTranscriptFound:
        return {**base, "status": "no_transcript"}
    except VideoUnavailable:
        return {**base, "status": "unavailable"}
    except CouldNotRetrieveTranscript as exc:
        return {**base, "status": "error", "error": str(exc)[:200]}
    except Exception as exc:  # network etc.
        return {**base, "status": "error", "error": f"{type(exc).__name__}: {exc}"[:200]}

    text = " ".join(s.text.replace("\n", " ").strip() for s in fetched)
    return {
        "status": "ok",
        "language_code": fetched.language_code,
        "is_generated": fetched.is_generated,
        "snippet_count": len(fetched),
        "char_count": len(text),
        "text": text,
    }


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--posts", default="output_classified/masters/posts_classified.jsonl")
    p.add_argument("--comments", default="output_classified/masters/comments_classified.jsonl")
    p.add_argument("--output", default="output_classified/transcripts/youtube_transcripts.jsonl")
    p.add_argument("--all-youtube", action="store_true",
                   help="Fetch every YouTube post, not just those with opinion comments.")
    p.add_argument("--languages", default="en,en-US,en-GB",
                   help="Preferred language codes, comma-separated, in priority order.")
    p.add_argument("--limit", type=int, default=0, help="Fetch at most N videos (0 = all).")
    p.add_argument("--delay", type=float, default=8.0,
                   help="Base seconds between requests; jittered +-50%% (default 8.0). "
                        "Lower values get the IP blocked sooner.")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    repo_root = Path(__file__).resolve().parents[1]
    posts_path = resolve(repo_root, args.posts)
    comments_path = resolve(repo_root, args.comments)
    out_path = resolve(repo_root, args.output)

    for path in (posts_path, comments_path):
        if not path.is_file():
            print(f"ERROR: file not found: {path}", file=sys.stderr)
            return 2

    videos = select_videos(posts_path, comments_path, args.all_youtube)
    existing = load_existing(out_path)
    todo = [(rid, vid) for rid, vid in sorted(videos.items())
            if rid not in existing or existing[rid].get("status") in RETRY_STATUSES]
    if args.limit > 0:
        todo = todo[: args.limit]
    print(f"videos selected={len(videos):,}  already done="
          f"{sum(1 for r in videos if r in existing and existing[r].get('status') not in RETRY_STATUSES):,}"
          f"  to fetch={len(todo):,}")
    if args.dry_run or not todo:
        return 0

    try:
        from youtube_transcript_api import YouTubeTranscriptApi
    except ImportError:
        print("ERROR: pip install youtube-transcript-api", file=sys.stderr)
        return 2

    api = YouTubeTranscriptApi()
    languages = [x.strip() for x in args.languages.split(",") if x.strip()]
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Retried rows are appended again; load_existing keeps the last row per id.
    counts: dict[str, int] = {}
    blocked = False
    with out_path.open("a", encoding="utf-8") as fh:
        for i, (rid, vid) in enumerate(todo, 1):
            result = fetch_one(api, vid, languages)
            if result["status"] == "blocked":
                print(f"\nBlocked by YouTube at video {i}/{len(todo)}. Stopping. "
                      f"Wait a while or switch network, then re-run to resume.",
                      file=sys.stderr)
                blocked = True
                break
            row = {
                "record_id": rid,
                "video_id": vid,
                **result,
                "fetched_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            counts[result["status"]] = counts.get(result["status"], 0) + 1
            if i % 25 == 0:
                print(f"  {i}/{len(todo)}  {counts}")
            time.sleep(args.delay * random.uniform(0.5, 1.5))

    print(f"\nDone this run: {counts}")
    print(f"Output: {out_path}")
    return 1 if blocked else 0


if __name__ == "__main__":
    raise SystemExit(main())
