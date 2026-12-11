"""
Prepare minimized, LLM-ready input from the classified master files.

Steps performed (all deterministic, no LLM calls):
  1. Drop NOT_APPLICABLE records.
  2. Strip bulky / irrelevant fields (raw_platform_data, gate, analysis,
     engagement, probabilities, timestamps, etc.) from the LLM payload.
  3. Join each comment to its parent post so the subagent knows what the
     comment was reacting to (post title + short body snippet).
  4. Write one minimized JSONL per type. The number of on-disk files is
     irrelevant to token spend -- the orchestration harness slices batches
     in memory at dispatch time -- so we keep everything together.

The original master files are never modified. The minimized records carry
only `record_id` + category + text; the full originals remain the source of
truth for the later merge-back of the `reasons` attribute.
"""

import json
from pathlib import Path
import os

import ftfy

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / os.environ.get("AI_SENTIMENT_OUT", "output_classified")
MASTERS_DIR = OUT_DIR / "masters"
LLM_INPUT_DIR = OUT_DIR / "llm_input"
LLM_INPUT_DIR.mkdir(parents=True, exist_ok=True)

POSTS_IN = MASTERS_DIR / "posts_classified.jsonl"
COMMENTS_IN = MASTERS_DIR / "comments_classified.jsonl"
POSTS_OUT = LLM_INPUT_DIR / "posts_llm_input.jsonl"
COMMENTS_OUT = LLM_INPUT_DIR / "comments_llm_input.jsonl"

# Truncation budgets (chars). Sized from the length distribution:
# comment body p90=602, post body p90=2284, title max=100.
COMMENT_BODY_MAX = 800
POST_BODY_MAX = 1500          # for a post's own LLM record
POST_CONTEXT_BODY_MAX = 300   # for post snippet attached to a comment


def clean(text):
    """Repair mojibake (UTF-8 mis-decoded as cp1252/latin-1) using ftfy.
    Leaves valid UTF-8 (emoji, CJK, correct accents) untouched."""
    if not text:
        return text
    return ftfy.fix_text(text)


def trunc(text, limit):
    if not text:
        return ""
    text = clean(text).strip()
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + " \u2026"


def category_of(rec):
    return (rec.get("jev_category") or {}).get("category")


def iter_jsonl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def build_post_context_index():
    """record_id -> {title, body_snippet} for ALL posts (NA posts can still be
    the parent of a non-NA comment, so index every post)."""
    idx = {}
    for rec in iter_jsonl(POSTS_IN):
        idx[rec["record_id"]] = {
            "title": trunc(rec.get("title"), 100),
            "body_snippet": trunc(rec.get("body"), POST_CONTEXT_BODY_MAX),
        }
    return idx


def build_posts():
    kept = 0
    with open(POSTS_OUT, "w", encoding="utf-8") as out:
        for rec in iter_jsonl(POSTS_IN):
            if category_of(rec) == "NOT_APPLICABLE":
                continue
            mini = {
                "record_id": rec["record_id"],
                "platform": rec.get("platform"),
                "category": category_of(rec),
                "title": trunc(rec.get("title"), 100),
                "body": trunc(rec.get("body"), POST_BODY_MAX),
            }
            out.write(json.dumps(mini, ensure_ascii=False) + "\n")
            kept += 1
    return kept


def build_comments(post_idx):
    kept = 0
    missing_ctx = 0
    with open(COMMENTS_OUT, "w", encoding="utf-8") as out:
        for rec in iter_jsonl(COMMENTS_IN):
            if category_of(rec) == "NOT_APPLICABLE":
                continue
            ctx = post_idx.get(rec.get("post_record_id"))
            if ctx is None:
                missing_ctx += 1
                ctx = {"title": "", "body_snippet": ""}
            mini = {
                "record_id": rec["record_id"],
                "platform": rec.get("platform"),
                "category": category_of(rec),
                "body": trunc(rec.get("body"), COMMENT_BODY_MAX),
                "post": ctx,
            }
            out.write(json.dumps(mini, ensure_ascii=False) + "\n")
            kept += 1
    return kept, missing_ctx


def main():
    print("Indexing parent-post context ...")
    post_idx = build_post_context_index()
    print(f"  indexed {len(post_idx)} posts")

    print("Building minimized posts ...")
    n_posts = build_posts()
    print(f"  wrote {n_posts} -> {POSTS_OUT.name}")

    print("Building minimized comments (with joined post context) ...")
    n_comments, missing = build_comments(post_idx)
    print(f"  wrote {n_comments} -> {COMMENTS_OUT.name}")
    if missing:
        print(f"  WARNING: {missing} comments had no parent post in index")

    for p in (POSTS_OUT, COMMENTS_OUT):
        mb = p.stat().st_size / (1024 * 1024)
        print(f"  {p.name}: {mb:.2f} MB")


if __name__ == "__main__":
    main()
