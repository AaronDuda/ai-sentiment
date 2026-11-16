#!/usr/bin/env python3
"""Ask Jev (TypeSafe AI) which AI-opinion comments are likely written by bots.

Scope
-----
Only comments that already carry an AI opinion are examined, i.e. a
``jev_category.category`` of YES / NO / DEPENDS / UNSURE (everything except
NOT_APPLICABLE). The master file is read, never modified.

What Jev sees
-------------
Text alone is a weak bot signal, so each question's ``state`` also carries cheap,
deterministic behavioural context computed over the whole master file:

* ``comment``                   the comment body (bounded)
* ``author_comment_count``      how many comments this author_id has in the corpus
* ``author_distinct_posts``     how many different posts this author commented on
* ``identical_body_count``      how many comments share this exact (normalized) body
* ``discussion_title``          parent post title, context only

Jev answers one ``choice`` question with a calibrated confidence and a
probability over every option::

    BOT      likely automated / scripted / spam / templated / LLM-generated
    HUMAN    reads like a genuine individual person
    UNSURE   not enough signal to tell

Output (sidecar, resumable)
---------------------------
``output_classified/bots/comments_bot_flags.jsonl``: one line per comment::

    {"record_id", "platform", "author_id", "published_at", "ai_category",
     "bot": {"label", "confidence", "probabilities", "model"}, "signals": {...}}

The record_ids already in that file are skipped on re-run, so an interrupted run
resumes without re-paying Jev. Join to the masters on ``record_id``.

Caveat: this is a probabilistic judgement, not ground truth. Validate against a
hand-labeled sample before filtering data on it.

Auth: ``TYPESAFE_API_KEY`` from the environment or the repo-root ``.env``.

Usage
-----
    # count + cost estimate, no API calls
    python scripts/classify_bots_jev.py --dry-run

    # small sample first
    python scripts/classify_bots_jev.py --limit 200

    # full run (resumable)
    python scripts/classify_bots_jev.py --workers 4
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

import requests

JEV_ENDPOINT = "https://api.typesafe.ai/v1/systemone"
JEV_MODEL = "jev-1.13.0"
PRICE_PER_M_TOKENS = 0.042

MAX_BODY_CHARS = 2000
MAX_TITLE_CHARS = 200

OPINION_CATEGORIES = {"YES", "NO", "DEPENDS", "UNSURE"}

BOT_CRITERIA = {
    "BOT": (
        "The comment is likely produced by an automated account: spam or scam "
        "promotion, templated or copy-pasted text, generic praise that could "
        "be posted under any video, engagement-farming, link or contact "
        "solicitation, or text with the tone of AI-generated boilerplate. "
        "Behavioural signals strengthen this: a very high author_comment_count, "
        "an author posting on many distinct posts, or a high identical_body_count."
    ),
    "HUMAN": (
        "The comment reads like a genuine individual person: specific, "
        "personal, idiosyncratic, conversational, or responsive to the "
        "discussion topic, with normal behavioural signals (few comments by "
        "the author, unique body)."
    ),
    "UNSURE": (
        "There is not enough signal in the text or behaviour to tell whether "
        "the author is a bot or a person (e.g. a very short, generic comment "
        "with no behavioural evidence either way)."
    ),
}

QUESTION_INSTRUCTIONS = (
    "Decide whether the COMMENT was most likely written by an automated bot "
    "account rather than a human. Base the judgement on the writing itself and "
    "on the behavioural fields (author_comment_count, author_distinct_posts, "
    "identical_body_count). A strong or emotional opinion about AI is NOT "
    "evidence of a bot, and neither is poor grammar. 'discussion_title' is "
    "context only."
)

_WS = re.compile(r"\s+")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def load_dotenv_key(repo_root: Path) -> None:
    """Fill ``TYPESAFE_API_KEY`` from the repo ``.env`` if not already set."""
    if os.environ.get("TYPESAFE_API_KEY"):
        return
    env_path = repo_root / ".env"
    if not env_path.is_file():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def norm_body(body: str) -> str:
    """Normalize a body for exact-duplicate counting (case + whitespace)."""
    return _WS.sub(" ", (body or "").strip().lower())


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


def category_of(rec: dict) -> Optional[str]:
    block = rec.get("jev_category")
    return block.get("category") if isinstance(block, dict) else None


# --------------------------------------------------------------------------- #
# Load + signals
# --------------------------------------------------------------------------- #

def load_comments(master: Path):
    """Scan the master once; return (candidates, author_stats, dup_counts).

    Behavioural stats are computed over *all* comments (not only opinionated
    ones) so an author's real activity level is not understated.
    """
    candidates: list[dict] = []
    author_n: Counter = Counter()
    author_posts: dict[str, set] = defaultdict(set)
    body_n: Counter = Counter()
    total = 0

    for rec in read_jsonl(master):
        total += 1
        aid = rec.get("author_id")
        if aid:
            author_n[aid] += 1
            author_posts[aid].add(rec.get("post_record_id"))
        nb = norm_body(rec.get("body") or "")
        if nb:
            body_n[nb] += 1
        if category_of(rec) in OPINION_CATEGORIES:
            candidates.append(rec)

    author_stats = {
        a: {"comments": n, "distinct_posts": len(author_posts[a])}
        for a, n in author_n.items()
    }
    return candidates, author_stats, body_n, total


def load_post_titles(posts_path: Path) -> dict[str, str]:
    titles: dict[str, str] = {}
    if posts_path.is_file():
        for rec in read_jsonl(posts_path):
            rid = rec.get("record_id")
            title = (rec.get("title") or "").strip()
            if rid and title:
                titles[rid] = title[:MAX_TITLE_CHARS]
    return titles


def build_signals(rec: dict, author_stats: dict, body_n: Counter) -> dict:
    aid = rec.get("author_id")
    stats = author_stats.get(aid, {}) if aid else {}
    return {
        "author_comment_count": stats.get("comments", 1),
        "author_distinct_posts": stats.get("distinct_posts", 1),
        "identical_body_count": body_n.get(norm_body(rec.get("body") or ""), 1),
    }


def build_state(rec: dict, signals: dict, titles: dict[str, str]) -> dict:
    state: dict = {
        "comment": (rec.get("body") or "").strip()[:MAX_BODY_CHARS],
        "author_comment_count": signals["author_comment_count"],
        "author_distinct_posts": signals["author_distinct_posts"],
        "identical_body_count": signals["identical_body_count"],
    }
    title = titles.get(rec.get("post_record_id", ""))
    if title:
        state["discussion_title"] = title
    return state


# --------------------------------------------------------------------------- #
# Jev call
# --------------------------------------------------------------------------- #

def ask_jev(session, api_key, state, *, timeout, max_retries) -> dict:
    payload = {
        "model": JEV_MODEL,
        "state": state,
        "questions": {
            "likely_bot": {
                "type": "choice",
                "instructions": QUESTION_INSTRUCTIONS,
                "criteria": BOT_CRITERIA,
            }
        },
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    backoff = 1.0
    last_err = None
    for attempt in range(max_retries + 1):
        try:
            resp = session.post(JEV_ENDPOINT, headers=headers, json=payload,
                                timeout=timeout)
            if resp.status_code == 200:
                data = resp.json()
                ans = data.get("answers", {}).get("likely_bot", {})
                return {
                    "label": ans.get("choice"),
                    "confidence": ans.get("confidence"),
                    "probabilities": ans.get("probabilities"),
                    "input_tokens": (data.get("usage") or {}).get("input_tokens"),
                }
            if resp.status_code in (429, 500, 502, 503, 504):
                last_err = f"HTTP {resp.status_code}: {resp.text[:200]}"
            else:
                raise RuntimeError(
                    f"Jev request failed HTTP {resp.status_code}: {resp.text[:300]}")
        except requests.RequestException as exc:
            last_err = f"network error: {exc}"
        if attempt < max_retries:
            time.sleep(backoff)
            backoff = min(backoff * 2, 30.0)
    raise RuntimeError(f"Jev request exhausted retries ({last_err})")


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--master",
                   default="output_classified/masters/comments_classified.jsonl")
    p.add_argument("--posts",
                   default="output_classified/masters/posts_classified.jsonl",
                   help="Posts master, used only for parent titles.")
    p.add_argument("--output-dir", default="output_classified/bots")
    p.add_argument("--limit", type=int, default=0,
                   help="Classify at most N comments this run (0 = all).")
    p.add_argument("--workers", type=int, default=4,
                   help="Parallel requests (default: 4).")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--timeout", type=float, default=30.0)
    p.add_argument("--max-retries", type=int, default=5)
    p.add_argument("--progress-every", type=int, default=200)
    return p.parse_args(argv)


def resolve(repo_root: Path, value: str) -> Path:
    return Path(value) if os.path.isabs(value) else repo_root / value


def main(argv=None) -> int:
    args = parse_args(argv)
    repo_root = Path(__file__).resolve().parents[1]
    master = resolve(repo_root, args.master)
    posts = resolve(repo_root, args.posts)
    out_dir = resolve(repo_root, args.output_dir)

    if not master.is_file():
        print(f"ERROR: master file not found: {master}", file=sys.stderr)
        return 2

    print(f"[1/3] Reading {master.name} ...")
    candidates, author_stats, body_n, total = load_comments(master)
    print(f"      total comments={total:,}  AI-opinion candidates="
          f"{len(candidates):,}")
    if not candidates:
        print("No opinion-bearing comments found; nothing to do.")
        return 0

    candidates.sort(key=lambda r: r.get("record_id", ""))

    est_tokens = sum(
        170 + min(len(r.get("body") or ""), MAX_BODY_CHARS) // 4 for r in candidates
    )
    print(f"      est. input tokens ~{est_tokens:,} -> "
          f"~${est_tokens / 1e6 * PRICE_PER_M_TOKENS:,.2f}")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "comments_bot_flags.jsonl"

    if args.dry_run:
        print("[dry-run] No API calls made.")
        return 0

    load_dotenv_key(repo_root)
    api_key = os.environ.get("TYPESAFE_API_KEY", "").strip()
    if not api_key:
        print("ERROR: TYPESAFE_API_KEY not set (env or .env).", file=sys.stderr)
        return 2

    done: set[str] = set()
    if out_path.is_file():
        for rec in read_jsonl(out_path):
            if rec.get("record_id"):
                done.add(rec["record_id"])
        print(f"      resuming: {len(done):,} already flagged; skipping them.")

    titles = load_post_titles(posts)
    todo = [r for r in candidates if r.get("record_id") not in done]
    if args.limit > 0:
        todo = todo[: args.limit]
    print(f"[2/3] Asking Jev about {len(todo):,} comment(s) "
          f"({args.workers} worker(s)) ...")

    session = requests.Session()
    counts: Counter = Counter()
    spent_tokens = 0
    processed = 0
    failed: Optional[str] = None
    t0 = time.time()

    def work(rec: dict):
        signals = build_signals(rec, author_stats, body_n)
        state = build_state(rec, signals, titles)
        res = ask_jev(session, api_key, state,
                      timeout=args.timeout, max_retries=args.max_retries)
        return rec, signals, res

    with out_path.open("a", encoding="utf-8") as out_fh, \
         ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        # Submit in bounded batches so an early failure doesn't queue the world.
        batch_size = max(1, args.workers) * 8
        for start in range(0, len(todo), batch_size):
            batch = todo[start:start + batch_size]
            futures = [pool.submit(work, r) for r in batch]
            for fut in as_completed(futures):
                try:
                    rec, signals, res = fut.result()
                except RuntimeError as exc:
                    failed = str(exc)
                    continue
                row = {
                    "record_id": rec["record_id"],
                    "platform": rec.get("platform"),
                    "author_id": rec.get("author_id"),
                    "published_at": rec.get("published_at"),
                    "ai_category": category_of(rec),
                    "bot": {
                        "label": res["label"],
                        "confidence": res["confidence"],
                        "probabilities": res["probabilities"],
                        "model": JEV_MODEL,
                    },
                    "signals": signals,
                }
                out_fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                out_fh.flush()
                processed += 1
                counts[res["label"] or "UNKNOWN"] += 1
                if res["input_tokens"]:
                    spent_tokens += int(res["input_tokens"])
                if args.progress_every and processed % args.progress_every == 0:
                    rate = processed / max(time.time() - t0, 1e-6)
                    print(f"      {processed:,}/{len(todo):,} ({rate:.1f}/s) "
                          f"${spent_tokens / 1e6 * PRICE_PER_M_TOKENS:.4f}")
            if failed:
                print(f"\nStopping: {failed}\nRe-run to resume.", file=sys.stderr)
                break

    print(f"[3/3] Done. Flagged {processed:,} comment(s) in "
          f"{time.time() - t0:,.0f}s.")
    for label in ("BOT", "HUMAN", "UNSURE", "UNKNOWN"):
        if counts[label]:
            print(f"  {label:<8} {counts[label]:,}")
    if spent_tokens:
        print(f"Input tokens: {spent_tokens:,} "
              f"(~${spent_tokens / 1e6 * PRICE_PER_M_TOKENS:.4f})")
    print(f"Output: {out_path}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
