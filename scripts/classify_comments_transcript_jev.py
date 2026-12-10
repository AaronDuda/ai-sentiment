#!/usr/bin/env python3
"""Re-classify YouTube COMMENTS with Jev, adding an excerpt of the video's transcript.

``classify_jev.py`` judges each comment with its video's title, channel and a
200-char description slice as context. This script asks the same question with the
same criteria and the same context fields, plus an excerpt of the transcript (from
``fetch_transcripts.py``), so terse replies like "this is terrifying" can be read
against what the video actually says. The question still judges the COMMENT
author's stance, not the video's.

It never touches the masters. Results go to a sidecar::

    output_classified/transcript_context/comments_transcript_classified.jsonl

one line per comment::

    {"record_id", "post_record_id", "published_at",
     "transcript": {"chars_total", "chars_sent"},
     "jev_title_only":      {category, confidence, probabilities, model},  # from the master
     "jev_with_transcript": {category, confidence, probabilities, model},  # new
     "changed": bool, "classified_at"}

``jev_title_only`` is the master label (title, channel and description context), named
to match the posts sidecar so ``plot_transcript_flow.py`` reads both.

Which comments: YouTube comments in the master whose video has a transcript with
``status == "ok"``, in every category (NOT_APPLICABLE included, since context matters
most for short replies). ``--opinion-only`` limits it to comments that already have a
stance. Resumable: finished ``record_id`` values are skipped on re-run.

Cost: Jev bills input tokens only (~$0.042 / 1M). A 2,000-char excerpt adds ~500
tokens, so ~750 tokens per comment, about $3 per 100k comments.

Usage
-----
    uv run python scripts/classify_comments_transcript_jev.py --dry-run     # count + cost, no API calls
    uv run python scripts/classify_comments_transcript_jev.py --limit 50    # try a few
    uv run python scripts/classify_comments_transcript_jev.py               # all covered comments
    uv run python scripts/classify_comments_transcript_jev.py --report      # old-vs-new comparison
    uv run python scripts/plot_transcript_flow.py --unit comments \\
        --input output_classified/transcript_context/comments_transcript_classified.jsonl
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import sys
import threading
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from classify_jev import (  # noqa: E402
    CATEGORY_CRITERIA,
    JEV_ENDPOINT,
    JEV_MODEL,
    MAX_BODY_CHARS,
    MAX_DESC_CHARS,
    MAX_TITLE_CHARS,
    load_dotenv_key,
)
from classify_posts_transcript_jev import excerpt, read_jsonl, resolve  # noqa: E402

CATEGORIES = ["YES", "NO", "DEPENDS", "UNSURE", "NOT_APPLICABLE"]
DEFAULT_MAX_TRANSCRIPT_CHARS = 2000
PRICE_PER_M = 0.042

#: Same wording as classify_jev.py, plus one sentence about the transcript field.
QUESTION_INSTRUCTIONS = (
    "Decide whether the COMMENT expresses the comment author's own opinion "
    "about artificial intelligence or AI data centers, and if so, the stance. "
    "'AI data centers' covers the compute infrastructure behind AI and its "
    "energy/water/land footprint. The 'discussion_*' fields describe the video "
    "the comment was posted under and are CONTEXT ONLY -- use them to interpret "
    "a short or ambiguous comment, but judge the stance of the COMMENT author, "
    "not the video's or channel's stance. 'discussion_transcript_excerpt' is what "
    "is said in the video (auto-generated captions may contain errors; long "
    "transcripts are shortened to the opening and the ending)."
)


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def load_inputs(posts_path, comments_path, tr_path, max_chars, opinion_only):
    transcripts = {}
    for rec in read_jsonl(tr_path):  # later rows win, matching fetch_transcripts.py
        if rec.get("record_id"):
            transcripts[rec["record_id"]] = rec
    usable = {rid: t["text"] for rid, t in transcripts.items()
              if t.get("status") == "ok" and (t.get("text") or "").strip()}

    context = {}
    for p in read_jsonl(posts_path):
        rid = p.get("record_id")
        if p.get("platform") != "youtube" or rid not in usable:
            continue
        text = usable[rid]
        context[rid] = {
            "title": (p.get("title") or "")[:MAX_TITLE_CHARS].strip(),
            "channel": (p.get("author_name") or "").strip(),
            "description": (p.get("body") or "")[:MAX_DESC_CHARS].strip(),
            "excerpt": excerpt(text, max_chars),
            "chars_total": len(text),
        }

    comments = []
    for c in read_jsonl(comments_path):
        if c.get("platform") != "youtube" or c.get("post_record_id") not in context:
            continue
        old = c.get("jev_category")
        if not isinstance(old, dict) or old.get("category") not in CATEGORIES:
            continue
        if opinion_only and old["category"] == "NOT_APPLICABLE":
            continue
        comments.append({
            "record_id": c["record_id"],
            "post_record_id": c["post_record_id"],
            "published_at": c.get("published_at"),
            "body": (c.get("body") or "").strip()[:MAX_BODY_CHARS],
            "old": old,
        })
    comments.sort(key=lambda r: r["record_id"])
    return context, comments, len(usable)


def build_state(comment: dict, ctx: dict) -> dict:
    """Same keys as classify_jev.build_state, plus the transcript excerpt."""
    state = {"comment": comment["body"]}
    if ctx["title"]:
        state["discussion_title"] = ctx["title"]
    if ctx["channel"]:
        state["discussion_channel"] = ctx["channel"]
    if ctx["description"]:
        state["discussion_description_excerpt"] = ctx["description"]
    state["discussion_transcript_excerpt"] = ctx["excerpt"]
    return state


def est_tokens(comment: dict, ctx: dict) -> int:
    chars = (len(comment["body"]) + len(ctx["title"]) + len(ctx["channel"])
             + len(ctx["description"]) + len(ctx["excerpt"]))
    return 90 + chars // 4


# --------------------------------------------------------------------------- #
# Jev
# --------------------------------------------------------------------------- #
def classify_one(session, api_key, state, *, timeout, max_retries) -> dict:
    payload = {
        "model": JEV_MODEL,
        "state": state,
        "questions": {"ai_opinion": {"type": "choice", "instructions": QUESTION_INSTRUCTIONS,
                                     "criteria": CATEGORY_CRITERIA}},
    }
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    backoff, last_err = 1.0, None
    for attempt in range(max_retries + 1):
        try:
            resp = session.post(JEV_ENDPOINT, headers=headers, json=payload, timeout=timeout)
            if resp.status_code == 200:
                data = resp.json()
                ans = data.get("answers", {}).get("ai_opinion", {})
                return {"category": ans.get("choice"), "confidence": ans.get("confidence"),
                        "probabilities": ans.get("probabilities"),
                        "input_tokens": (data.get("usage") or {}).get("input_tokens")}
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
    rows = {r["record_id"]: r for r in read_jsonl(out_path)}.values()
    rows = [r for r in rows if r.get("jev_with_transcript", {}).get("category") in CATEGORIES]
    if not rows:
        print("no results yet")
        return
    n = len(rows)
    old = [r["jev_title_only"]["category"] for r in rows]
    new = [r["jev_with_transcript"]["category"] for r in rows]
    same = sum(a == b for a, b in zip(old, new))
    print(f"\n=== Without vs with transcript, {n:,} comments ===")
    print(f"Same label: {same:,}/{n:,} = {same / n:.0%}   changed: {n - same:,} ({(n - same) / n:.0%})")
    print(f"Has a stance: without {sum(c != 'NOT_APPLICABLE' for c in old):,}   "
          f"with {sum(c != 'NOT_APPLICABLE' for c in new):,}")
    cm = Counter(zip(old, new))
    print("\nTransitions (rows = without transcript, columns = with):")
    print(" " * 16 + "".join(f"{c[:8]:>10}" for c in CATEGORIES) + f"{'total':>9}")
    for o in CATEGORIES:
        print(f"{o:<16}" + "".join(f"{cm[(o, c)]:>10,}" for c in CATEGORIES)
              + f"{sum(cm[(o, c)] for c in CATEGORIES):>9,}")


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--comments", default="output_classified/masters/comments_classified.jsonl")
    p.add_argument("--posts", default="output_classified/masters/posts_classified.jsonl")
    p.add_argument("--transcripts", default="output_classified/transcripts/youtube_transcripts.jsonl")
    p.add_argument("--output",
                   default="output_classified/transcript_context/comments_transcript_classified.jsonl")
    p.add_argument("--max-transcript-chars", type=int, default=DEFAULT_MAX_TRANSCRIPT_CHARS)
    p.add_argument("--opinion-only", action="store_true",
                   help="Only comments that already have a stance (skips NOT_APPLICABLE).")
    p.add_argument("--limit", type=int, default=0, help="Classify at most N comments (0 = all).")
    p.add_argument("--dry-run", action="store_true", help="Count and estimate cost only.")
    p.add_argument("--report", action="store_true", help="Only print the old-vs-new comparison.")
    p.add_argument("--workers", type=int, default=16, help="Concurrent requests; lower on 429s.")
    p.add_argument("--timeout", type=float, default=30.0)
    p.add_argument("--max-retries", type=int, default=5)
    p.add_argument("--progress-every", type=int, default=500)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    repo_root = Path(__file__).resolve().parents[1]
    paths = {k: resolve(repo_root, getattr(args, k)) for k in ("comments", "posts", "transcripts", "output")}
    out_path = paths["output"]

    if args.report:
        print_report(out_path)
        return 0
    for k in ("comments", "posts", "transcripts"):
        if not paths[k].is_file():
            print(f"ERROR: file not found: {paths[k]}", file=sys.stderr)
            return 2

    print("Loading transcripts, posts and comments ...")
    context, comments, n_ok = load_inputs(paths["posts"], paths["comments"], paths["transcripts"],
                                          args.max_transcript_chars, args.opinion_only)
    done = {r["record_id"] for r in read_jsonl(out_path) if r.get("record_id")}
    todo = [c for c in comments if c["record_id"] not in done]
    if args.limit > 0:
        todo = todo[: args.limit]

    est = sum(est_tokens(c, context[c["post_record_id"]]) for c in todo)
    print(f"transcripts ok={n_ok:,}  videos with context={len(context):,}  "
          f"covered comments={len(comments):,}  already done={len(done):,}  to classify={len(todo):,}")
    print(f"est. input tokens ~{est:,} -> ~${est / 1e6 * PRICE_PER_M:,.2f} at ${PRICE_PER_M}/1M (output free)")
    if args.dry_run or not todo:
        if not todo and not args.dry_run:
            print_report(out_path)
        return 0

    load_dotenv_key(repo_root)
    api_key = os.environ.get("TYPESAFE_API_KEY", "").strip()
    if not api_key:
        print("ERROR: TYPESAFE_API_KEY not set (env or .env).", file=sys.stderr)
        return 2

    local = threading.local()

    def session() -> requests.Session:
        s = getattr(local, "s", None)
        if s is None:
            s = local.s = requests.Session()
        return s

    def work(c):
        state = build_state(c, context[c["post_record_id"]])
        res = classify_one(session(), api_key, state, timeout=args.timeout, max_retries=args.max_retries)
        return c, res, len(state["discussion_transcript_excerpt"])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    processed, spent, t0, error = 0, 0, time.time(), None
    workers = max(1, args.workers)
    it = iter(todo)
    with out_path.open("a", encoding="utf-8") as fh, ThreadPoolExecutor(workers) as ex:
        pending = set()
        for c in it:  # fill the window
            pending.add(ex.submit(work, c))
            if len(pending) >= workers * 2:
                break
        while pending:
            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
            for fut in finished:
                try:
                    c, res, sent = fut.result()
                except RuntimeError as exc:
                    error = error or exc
                    continue
                new = {"category": res["category"], "confidence": res["confidence"],
                       "probabilities": res["probabilities"], "model": JEV_MODEL}
                ctx = context[c["post_record_id"]]
                row = {
                    "record_id": c["record_id"],
                    "post_record_id": c["post_record_id"],
                    "published_at": c["published_at"],
                    "transcript": {"chars_total": ctx["chars_total"], "chars_sent": sent},
                    "jev_title_only": c["old"],
                    "jev_with_transcript": new,
                    "changed": c["old"].get("category") != new["category"],
                    "classified_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
                }
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                processed += 1
                spent += int(res["input_tokens"] or 0)
                if args.progress_every and processed % args.progress_every == 0:
                    fh.flush()
                    rate = processed / max(time.time() - t0, 1e-9)
                    print(f"  {processed:,}/{len(todo):,}  {rate:.1f}/s  tokens={spent:,}  "
                          f"${spent / 1e6 * PRICE_PER_M:.2f}")
            if error is None:  # keep the window full; stop submitting after a failure
                for c in it:
                    pending.add(ex.submit(work, c))
                    if len(pending) >= workers * 2:
                        break
        fh.flush()

    print(f"\nClassified {processed:,} comment(s) in {time.time() - t0:,.0f}s, "
          f"{spent:,} input tokens (~${spent / 1e6 * PRICE_PER_M:.2f}).")
    if error:
        print(f"Stopped early: {error}\nRe-run to resume.", file=sys.stderr)
    print(f"Output: {out_path}")
    print_report(out_path)
    return 1 if error else 0


if __name__ == "__main__":
    raise SystemExit(main())
