#!/usr/bin/env python3
"""Re-classify YouTube POSTS (videos) with Jev, this time with the transcript.

``classify_posts_jev.py`` judges a video from its title and a trimmed
description only. This script asks the same question but also sends an excerpt
of the video's transcript (from ``fetch_transcripts.py``), so the stance comes
from what the video actually says and not from a possibly clickbait title.

It never touches the masters. Results go to a sidecar next to them::

    output_classified/transcript_context/posts_transcript_classified.jsonl

one line per video::

    {"record_id", "video_id", "title", "published_at",
     "transcript": {"language_code", "is_generated", "chars_total", "chars_sent"},
     "jev_title_only":      {category, confidence, probabilities, model},  # from the master
     "jev_with_transcript": {category, confidence, probabilities, model},  # new
     "changed": bool}

Which videos: YouTube posts that have a transcript with ``status == "ok"``.
Hacker News posts and videos without a transcript are left out, so this is a
comparison on the transcript-covered subset only.

Resumable: finished ``record_id`` values are skipped on re-run. Cost is tiny
(Jev bills input tokens only, ~$0.042 / 1M); a transcript excerpt of 8,000
chars is ~2,000 tokens, about $0.0001 per video.

Usage
-----
    python scripts/classify_posts_transcript_jev.py --dry-run        # count + cost, no API calls
    python scripts/classify_posts_transcript_jev.py --limit 20       # try a few
    python scripts/classify_posts_transcript_jev.py                  # all covered videos
    python scripts/classify_posts_transcript_jev.py --report         # only print the old-vs-new comparison
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Optional

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from classify_posts_jev import (  # noqa: E402
    CATEGORY_CRITERIA,
    JEV_ENDPOINT,
    JEV_MODEL,
    MAX_BODY_CHARS,
    MAX_TITLE_CHARS,
    load_dotenv_key,
)

CATEGORIES = ["YES", "NO", "DEPENDS", "UNSURE", "NOT_APPLICABLE"]
DEFAULT_MAX_TRANSCRIPT_CHARS = 8000
HEAD_SHARE = 0.7  # keep the opening and the ending: the setup and the conclusion

QUESTION_INSTRUCTIONS = (
    "Decide whether this POST (a YouTube video) frames or expresses a stance on "
    "artificial intelligence or AI data centers, and if so which stance. 'AI data "
    "centers' covers the compute infrastructure behind AI and its energy/water/land "
    "footprint. The 'video_transcript' is what is actually said in the video "
    "(auto-generated captions may contain errors; long transcripts are shortened to "
    "the opening and the ending). Use it as the main evidence of the video's stance. "
    "The title and description are secondary and may be clickbait or promotional. "
    "Judge the stance the video itself takes; neutral news or explanation with no "
    "angle is NOT_APPLICABLE."
)


# --------------------------------------------------------------------------- #
# io
# --------------------------------------------------------------------------- #
def read_jsonl(path: Path):
    if not path.is_file():
        return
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


def excerpt(text: str, limit: int) -> str:
    """Whole text if it fits; otherwise the opening and the ending joined by a marker."""
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    head = int(limit * HEAD_SHARE)
    tail = limit - head
    return f"{text[:head]} [...] {text[-tail:]}"


def build_state(post: dict, transcript_text: str, max_chars: int) -> dict:
    state: dict[str, str] = {}
    title = (post.get("title") or "").strip()[:MAX_TITLE_CHARS]
    body = (post.get("body") or "").strip()[:MAX_BODY_CHARS]
    if title:
        state["post_title"] = title
    if body:
        state["post_description"] = body
    state["video_transcript"] = excerpt(transcript_text, max_chars)
    return state


# --------------------------------------------------------------------------- #
# Jev
# --------------------------------------------------------------------------- #
def classify_one(session: requests.Session, api_key: str, state: dict, *,
                 timeout: float, max_retries: int) -> dict:
    payload = {
        "model": JEV_MODEL,
        "state": state,
        "questions": {
            "ai_opinion": {
                "type": "choice",
                "instructions": QUESTION_INSTRUCTIONS,
                "criteria": CATEGORY_CRITERIA,
            }
        },
    }
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    backoff, last_err = 1.0, None
    for attempt in range(max_retries + 1):
        try:
            resp = session.post(JEV_ENDPOINT, headers=headers, json=payload, timeout=timeout)
            if resp.status_code == 200:
                data = resp.json()
                ans = data.get("answers", {}).get("ai_opinion", {})
                return {
                    "category": ans.get("choice"),
                    "confidence": ans.get("confidence"),
                    "probabilities": ans.get("probabilities"),
                    "input_tokens": (data.get("usage") or {}).get("input_tokens"),
                }
            if resp.status_code in (429, 500, 502, 503, 504):
                last_err = f"HTTP {resp.status_code}: {resp.text[:200]}"
            else:
                raise RuntimeError(f"Jev request failed HTTP {resp.status_code}: {resp.text[:300]}")
        except requests.RequestException as exc:
            last_err = f"network error: {exc}"
        if attempt < max_retries:
            time.sleep(backoff)
            backoff = min(backoff * 2, 30.0)
    raise RuntimeError(f"Jev request exhausted retries ({last_err})")


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #
def print_report(out_path: Path) -> None:
    rows = list(read_jsonl(out_path))
    if not rows:
        print("no results yet")
        return
    n = len(rows)
    old = [r["jev_title_only"]["category"] for r in rows]
    new = [r["jev_with_transcript"]["category"] for r in rows]
    same = sum(a == b for a, b in zip(old, new))
    print(f"\n=== Title-only vs with-transcript, {n} videos ===")
    print(f"Same label: {same}/{n} = {same / n:.0%}   changed: {n - same} ({(n - same) / n:.0%})")

    def mean_conf(key):
        vals = [r[key].get("confidence") for r in rows if r[key].get("confidence") is not None]
        return sum(vals) / len(vals) if vals else float("nan")

    print(f"Mean confidence: title-only {mean_conf('jev_title_only'):.2f}   "
          f"with transcript {mean_conf('jev_with_transcript'):.2f}")

    op_old = [c != "NOT_APPLICABLE" for c in old]
    op_new = [c != "NOT_APPLICABLE" for c in new]
    print(f"Has a stance (not NOT_APPLICABLE): title-only {sum(op_old)}/{n}   "
          f"with transcript {sum(op_new)}/{n}")

    cm = Counter(zip(old, new))
    print("\nTransitions (rows = title-only, columns = with transcript):")
    print(" " * 16 + "".join(f"{c[:8]:>10}" for c in CATEGORIES) + f"{'total':>8}")
    for o in CATEGORIES:
        tot = sum(cm[(o, c)] for c in CATEGORIES)
        print(f"{o:<16}" + "".join(f"{cm[(o, c)]:>10}" for c in CATEGORIES) + f"{tot:>8}")
    print(f"{'total':<16}" + "".join(f"{sum(cm[(o, c)] for o in CATEGORIES):>10}" for c in CATEGORIES))


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--posts", default="output_classified/masters/posts_classified.jsonl",
                   help="Posts master (already classified title-only).")
    p.add_argument("--transcripts",
                   default="output_classified/transcripts/youtube_transcripts.jsonl")
    p.add_argument("--output",
                   default="output_classified/transcript_context/posts_transcript_classified.jsonl")
    p.add_argument("--max-transcript-chars", type=int, default=DEFAULT_MAX_TRANSCRIPT_CHARS,
                   help=f"Transcript excerpt size sent to Jev (default {DEFAULT_MAX_TRANSCRIPT_CHARS}).")
    p.add_argument("--limit", type=int, default=0, help="Classify at most N videos (0 = all).")
    p.add_argument("--dry-run", action="store_true", help="Count and estimate cost only.")
    p.add_argument("--report", action="store_true",
                   help="Only print the old-vs-new comparison from the output file.")
    p.add_argument("--timeout", type=float, default=30.0)
    p.add_argument("--max-retries", type=int, default=5)
    p.add_argument("--progress-every", type=int, default=50)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    repo_root = Path(__file__).resolve().parents[1]
    posts_path = resolve(repo_root, args.posts)
    tr_path = resolve(repo_root, args.transcripts)
    out_path = resolve(repo_root, args.output)

    if args.report:
        print_report(out_path)
        return 0

    for path in (posts_path, tr_path):
        if not path.is_file():
            print(f"ERROR: file not found: {path}", file=sys.stderr)
            return 2

    transcripts: dict[str, dict] = {}
    for rec in read_jsonl(tr_path):  # later rows win, matching fetch_transcripts.py
        if rec.get("record_id"):
            transcripts[rec["record_id"]] = rec
    usable = {rid: t for rid, t in transcripts.items()
              if t.get("status") == "ok" and (t.get("text") or "").strip()}

    posts = {}
    for rec in read_jsonl(posts_path):
        if rec.get("platform") == "youtube" and rec.get("record_id") in usable \
                and isinstance(rec.get("jev_category"), dict):
            posts[rec["record_id"]] = rec

    done = {r["record_id"] for r in read_jsonl(out_path)}
    todo = [posts[rid] for rid in sorted(posts) if rid not in done]
    if args.limit > 0:
        todo = todo[: args.limit]

    est_tokens = sum(90 + (min(len(p.get("title") or ""), MAX_TITLE_CHARS)
                           + min(len(p.get("body") or ""), MAX_BODY_CHARS)
                           + min(len(usable[p["record_id"]]["text"]), args.max_transcript_chars)) // 4
                     for p in todo)
    print(f"transcripts ok={len(usable):,}  matching classified YouTube posts={len(posts):,}  "
          f"already done={len(done):,}  to classify={len(todo):,}")
    print(f"est. input tokens ~{est_tokens:,} -> ~${est_tokens / 1_000_000 * 0.042:,.4f}")
    if args.dry_run or not todo:
        if not todo and not args.dry_run:
            print_report(out_path)
        return 0

    load_dotenv_key(repo_root)
    api_key = os.environ.get("TYPESAFE_API_KEY", "").strip()
    if not api_key:
        print("ERROR: TYPESAFE_API_KEY not set (env or .env).", file=sys.stderr)
        return 2

    out_path.parent.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    processed, spent, t0 = 0, 0, time.time()
    with out_path.open("a", encoding="utf-8") as fh:
        for post in todo:
            rid = post["record_id"]
            tr = usable[rid]
            state = build_state(post, tr["text"], args.max_transcript_chars)
            try:
                res = classify_one(session, api_key, state,
                                   timeout=args.timeout, max_retries=args.max_retries)
            except RuntimeError as exc:
                print(f"\nStopping: {exc}\nClassified {processed:,} this run; re-run to resume.",
                      file=sys.stderr)
                break
            new = {"category": res["category"], "confidence": res["confidence"],
                   "probabilities": res["probabilities"], "model": JEV_MODEL}
            old = post["jev_category"]
            row = {
                "record_id": rid,
                "video_id": tr.get("video_id") or post.get("native_id"),
                "title": post.get("title"),
                "published_at": post.get("published_at"),
                "transcript": {
                    "language_code": tr.get("language_code"),
                    "is_generated": tr.get("is_generated"),
                    "chars_total": len(tr["text"]),
                    "chars_sent": len(state["video_transcript"]),
                },
                "jev_title_only": old,
                "jev_with_transcript": new,
                "changed": old.get("category") != new["category"],
                "classified_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            processed += 1
            spent += int(res["input_tokens"] or 0)
            if args.progress_every and processed % args.progress_every == 0:
                print(f"  {processed:,}/{len(todo):,}  tokens={spent:,}  "
                      f"${spent / 1_000_000 * 0.042:.4f}")

    print(f"\nClassified {processed:,} video(s) in {time.time() - t0:,.0f}s, "
          f"{spent:,} input tokens (~${spent / 1_000_000 * 0.042:.4f}).")
    print(f"Output: {out_path}")
    print_report(out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
