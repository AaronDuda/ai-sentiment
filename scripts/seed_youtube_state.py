#!/usr/bin/env python3
"""Seed the collector's YouTube discovery registry from data you already have.

The adaptive collector keeps two small JSON files in the collector bucket::

    _manifest/youtube_seen.json       ids of every video already collected
    _manifest/youtube_channels.json   channels to crawl (with how productive they were)

Without seeding, the first adaptive run would treat every existing video as new
and collect it again. This script builds both files from the raw collection under
``output/youtube/*/posts`` (and, if present, ``output_classified/masters/
posts_classified.jsonl``), writes them to ``state_seed/``, and can upload them.

Existing registries are never overwritten unless ``--force`` is given, because a
live registry holds ids this local copy may not.

Usage
-----
    python scripts/seed_youtube_state.py                       # build files only
    python scripts/seed_youtube_state.py --upload \
        --bucket <collector-bucket> --region us-east-2         # build + upload

Upload uses the AWS CLI (``aws s3 cp``), so it works with ``aws login`` / SSO
sessions as well as access keys. The identity needs s3:PutObject on ``_manifest/*``
(your admin sign-in does; the read-only ``data-publisher`` user does not).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
from pathlib import Path


def read_jsonl(path: str):
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def collect(repo: Path):
    """Return ``(video_ids, channel_video_counts, videos_by_year, comments_by_year)``.

    Years matter because the collector caps videos per publish year; without the
    existing counts it would think every year is empty and re-fill years you
    already have.
    """
    seen: set[str] = set()
    per_channel: dict[str, set[str]] = {}
    video_year: dict[str, str] = {}

    def add(video_id, channel_id, published_at):
        if not video_id:
            return
        vid = str(video_id)
        seen.add(vid)
        if channel_id:
            per_channel.setdefault(str(channel_id), set()).add(vid)
        year = (published_at or "")[:4]
        if year.isdigit():
            video_year[vid] = year

    for path in glob.glob(str(repo / "output" / "youtube" / "*" / "posts" / "*.jsonl")):
        for rec in read_jsonl(path):
            add(rec.get("native_id"), rec.get("author_id"), rec.get("published_at"))

    masters = repo / "output_classified" / "masters" / "posts_classified.jsonl"
    if masters.is_file():
        for rec in read_jsonl(str(masters)):
            if rec.get("platform") == "youtube":
                add(rec.get("native_id"), rec.get("author_id"), rec.get("published_at"))

    videos_by_year: dict[str, int] = {}
    for year in video_year.values():
        videos_by_year[year] = videos_by_year.get(year, 0) + 1

    # Comment years come from the deduplicated classified master (one row per
    # comment); the raw partitions contain heavy duplicates.
    comments_by_year: dict[str, int] = {}
    cmaster = repo / "output_classified" / "masters" / "comments_classified.jsonl"
    if cmaster.is_file():
        for rec in read_jsonl(str(cmaster)):
            if rec.get("platform") == "youtube":
                year = (rec.get("published_at") or "")[:4]
                if year.isdigit():
                    comments_by_year[year] = comments_by_year.get(year, 0) + 1

    return (seen, {c: len(v) for c, v in per_channel.items()},
            dict(sorted(videos_by_year.items())), dict(sorted(comments_by_year.items())))


def s3_exists(uri: str, region: str) -> bool:
    bucket, _, key = uri[len("s3://"):].partition("/")
    res = subprocess.run(
        ["aws", "s3api", "head-object", "--bucket", bucket, "--key", key,
         "--region", region],
        capture_output=True, text=True,
    )
    return res.returncode == 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="state_seed", help="Local folder for the files.")
    p.add_argument("--upload", action="store_true")
    p.add_argument("--bucket", help="Collector bucket name (required with --upload).")
    p.add_argument("--region", default="us-east-2", help="Bucket region (default us-east-2).")
    p.add_argument("--force", action="store_true",
                   help="Overwrite registries that already exist in S3.")
    args = p.parse_args(argv)

    repo = Path(__file__).resolve().parents[1]
    seen, channels, videos_by_year, comments_by_year = collect(repo)
    if not seen:
        print("No local YouTube posts found; nothing to seed.", file=sys.stderr)
        return 2

    out = Path(args.out) if os.path.isabs(args.out) else repo / args.out
    out.mkdir(parents=True, exist_ok=True)
    seen_path = out / "youtube_seen.json"
    chan_path = out / "youtube_channels.json"

    seen_path.write_text(json.dumps(
        {"version": 1, "count": len(seen), "ids": sorted(seen)},
        separators=(",", ":")), encoding="utf-8")
    chan_path.write_text(json.dumps(
        {"version": 1, "channels": {
            cid: {"hits": n, "rel": 0, "scanned": 0, "cursor": None, "done": False}
            for cid, n in sorted(channels.items())
        }}, separators=(",", ":")), encoding="utf-8")

    search_path = out / "youtube_search_state.json"
    search_path.write_text(json.dumps(
        {"version": 2, "searches": {}, "queries": {},
         "years": videos_by_year, "comment_years": comments_by_year},
        separators=(",", ":")), encoding="utf-8")

    print(f"videos seen:  {len(seen):,}  -> {seen_path}")
    print(f"channels:     {len(channels):,}  -> {chan_path}")
    print(f"videos by publish year:  {videos_by_year}")
    print(f"comments by comment year: {comments_by_year}")

    if not args.upload:
        print("\nBuilt only. Add --upload --bucket <name> to push them to S3.")
        return 0
    if not args.bucket:
        print("ERROR: --upload needs --bucket", file=sys.stderr)
        return 2

    for local, key in ((seen_path, "_manifest/youtube_seen.json"),
                       (chan_path, "_manifest/youtube_channels.json"),
                       (search_path, "_manifest/youtube_search_state.json")):
        uri = f"s3://{args.bucket}/{key}"
        if s3_exists(uri, args.region) and not args.force:
            print(f"SKIP {uri} already exists (use --force to overwrite).")
            continue
        res = subprocess.run(["aws", "s3", "cp", str(local), uri,
                              "--region", args.region], capture_output=True, text=True)
        if res.returncode != 0:
            print(f"FAILED {uri}: {res.stderr.strip()[:300]}", file=sys.stderr)
            return 1
        print(f"uploaded {uri}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
