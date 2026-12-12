#!/usr/bin/env python3
"""Assign reason categories (from the codebook) to opinion-bearing comments.

For each YouTube comment that Jev labeled YES / NO / DEPENDS / UNSURE, a Bedrock
model picks 1 to 3 categories from ``reason_codebook_v1.json`` and, for each, the
direction toward AI (pro / con / mixed). It also writes a short free-text phrase
that states the author's actual point, kept for quoting in the report.

Special codes (``general_sentiment``, ``promotion_or_spam``, ``off_topic_or_unclear``)
stand alone, and ``other`` is for a real reason that fits no category (with the
phrase saying what it is). Watch the ``other`` rate: above about 10% means the
codebook is missing a category.

Output (resumable sidecar, one line per comment)::

    {"record_id", "reasons": [{"code", "direction"}], "phrase", "model", "codebook": "v1"}

Rows that fail to parse are not written, so a re-run retries them.

Usage
-----
    python scripts/assign_reasons.py --dry-run                 # counts and cost, no API calls
    python scripts/assign_reasons.py --sample 50 --test        # random 50 -> assignments_test.jsonl + review .md
    python scripts/assign_reasons.py                           # everything (resumable)
    python scripts/assign_reasons.py --model amazon.nova-micro-v1:0   # cheaper, weaker

    # videos: title + description + transcript excerpt -> assignments_posts_v1.jsonl
    python scripts/assign_reasons.py --kind posts --dry-run
    python scripts/assign_reasons.py --kind posts --sample 20 --test   # review file first
    python scripts/assign_reasons.py --kind posts

The model defaults to Nova Lite (``amazon.nova-lite-v1:0``), which the Bedrock keys
in ``.env`` can use. Credentials and region come from ``.env`` as in extract_reasons.py.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import os

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

OUT_ROOT = REPO / os.environ.get("AI_SENTIMENT_OUT", "output_classified")
MASTER = OUT_ROOT / "masters" / "comments_classified.jsonl"
POSTS = OUT_ROOT / "masters" / "posts_classified.jsonl"
BOOK_DIR = OUT_ROOT / "reason_codebook"
CODEBOOK = BOOK_DIR / "reason_codebook_v1.json"
OUT_MAIN = BOOK_DIR / "assignments_v1.jsonl"
OUT_TEST = BOOK_DIR / "assignments_test.jsonl"
REVIEW_MD = BOOK_DIR / "assignments_test_review.md"
# --kind posts (videos): separate files so comment assignments are never mixed in
OUT_POSTS = BOOK_DIR / "assignments_posts_v1.jsonl"
OUT_POSTS_TEST = BOOK_DIR / "assignments_posts_test.jsonl"
REVIEW_POSTS_MD = BOOK_DIR / "assignments_posts_test_review.md"
# transcripts are always read from the main folder (they are not copied into other builds)
TRANSCRIPTS = REPO / "output_classified" / "transcripts" / "youtube_transcripts.jsonl"
POST_DESC_CHARS = 300

DEFAULT_MODEL = "amazon.nova-lite-v1:0"
PRICES = {  # USD per 1M tokens (in, out), approximate
    "amazon.nova-lite-v1:0": (0.06, 0.24),
    "amazon.nova-micro-v1:0": (0.035, 0.14),
}
STANCE_OK = {"YES", "NO", "DEPENDS", "UNSURE"}
MAX_CHARS = 700
DIRECTIONS = {"pro", "con", "mixed"}

SYSTEM = ("You are a careful qualitative coder of YouTube comments about artificial intelligence. "
          "You only output valid JSON.")
SYSTEM_POSTS = ("You are a careful qualitative coder of YouTube videos about artificial intelligence. "
                "You only output valid JSON.")


def excerpt(text: str, limit: int) -> str:
    """Whole text if it fits, else 70% from the opening and 30% from the ending
    (same rule as the transcript classifiers)."""
    text = " ".join((text or "").split())
    if len(text) <= limit:
        return text
    head = int(limit * 0.7)
    return f"{text[:head]} [...] {text[-(limit - head):]}"


# --------------------------------------------------------------------------- #
def read_jsonl(path: Path):
    if not path.is_file():
        return
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def clean(text: str) -> str:
    try:
        import ftfy
        text = ftfy.fix_text(text)
    except ImportError:
        pass
    return " ".join(text.split())


def render_codebook(book: dict) -> str:
    lines = ["REASON CATEGORIES (id | name: definition. PRO = how it sounds when favourable to AI; "
             "CON = unfavourable):"]
    for c in book["categories"]:
        lines.append(f"- {c['id']} | {c['name']}: {c['definition']} PRO: {c['pro']} CON: {c['con']}")
    lines.append("")
    lines.append("SPECIAL CODES (use alone, no direction):")
    for c in book["special_codes"]:
        lines.append(f"- {c['id']} | {c['name']}: {c['definition']}")
    lines.append("- other | Other: a real reason that fits none of the categories above. "
                 "Say what it is in the phrase.")
    return "\n".join(lines)


def build_prompt_posts(book: dict, items: list[dict]) -> str:
    """Same codebook and JSON format as build_prompt, worded for videos."""
    rules = "\n".join(f"- {r.replace('comments', 'videos').replace('comment', 'video')}"
                      for r in book["assignment_rules"])
    lines = [f'{i}. [Jev stance: {it["stance"]}] {it["text"]}' for i, it in enumerate(items, 1)]
    return f"""{render_codebook(book)}

RULES:
{rules}
- Each numbered item is one YouTube video: its TITLE, a short DESCRIPTION and, when available, an \
excerpt of its TRANSCRIPT (auto-generated captions may contain errors; long transcripts are shortened \
to the opening and the ending).
- Code the reasons the VIDEO itself puts forward about AI, mainly from the transcript. The title and \
description can be clickbait or promotional.
- Judge every video on its own text only. Never carry a reason over from another video.
- Never invent a reason. If the video takes a stance but gives no specific reason, use general_sentiment \
alone, or off_topic_or_unclear when it is not about AI.
- "direction" is pro, con or mixed and says whether THIS reason makes the video favourable (pro) or \
unfavourable (con) toward AI. Praising a benefit or dismissing a fear about AI is pro. Expressing a fear \
or complaining about a flaw is con. Being replaced, harmed or controlled by AI is con. Jev's stance is \
only context; code what the video actually says.
- A video that mainly advertises a specific product, course, token or service is promotion_or_spam.
- "quote" is the first 4 to 6 words of the video's text (its title), copied exactly. It lets us check the \
answer belongs to that video.
- "phrase" is 3 to 10 words taken from THIS video's text that state its main point.
- Use only the ids listed above.

For each numbered video output one entry keyed by its number. Output ONLY one JSON object, no prose:
{{"1": {{"quote": "<first words of video 1>", "reasons": [{{"code": "<id>", "direction": "<pro|con|mixed>"}}], \
"phrase": "<words from video 1>"}}, "2": {{...}}}}

VIDEOS:
{chr(10).join(lines)}"""


def build_prompt(book: dict, items: list[dict]) -> str:
    rules = "\n".join(f"- {r}" for r in book["assignment_rules"])
    lines = []
    for i, it in enumerate(items, 1):
        title = f' | video: "{it["title"]}"' if it["title"] else ""
        lines.append(f'{i}. [Jev stance: {it["stance"]}{title}] {it["text"]}')
    return f"""{render_codebook(book)}

RULES:
{rules}
- Judge every comment on its own text only. Never carry a reason over from another comment.
- Never invent a reason. If the comment gives no specific reason (a bare like or dislike, a greeting, \
a joke, a one-word reply such as "I agree" or "Never"), use general_sentiment alone, or \
off_topic_or_unclear when it is not about AI.
- "direction" is pro, con or mixed and says whether THIS reason makes the author favourable (pro) or \
unfavourable (con) toward AI. Praising a benefit or dismissing a fear about AI is pro. Expressing a fear \
or complaining about a flaw is con. Being replaced, harmed or controlled by AI is con. Jev's stance is \
only context; code what the author actually says.
- A comment that names a specific commercial product, tool or service and recommends it is \
promotion_or_spam, even if it sounds enthusiastic about AI.
- Praise, thanks or jokes aimed at the video or its creator that say nothing about AI are off_topic_or_unclear.
- "quote" is the first 4 to 6 words of the comment, copied exactly. It lets us check the answer \
belongs to that comment.
- "phrase" is 3 to 10 words taken from THIS comment that state its specific point.
- Use only the ids listed above.

For each numbered comment output one entry keyed by its number. Output ONLY one JSON object, no prose:
{{"1": {{"quote": "<first words of comment 1>", "reasons": [{{"code": "<id>", "direction": "<pro|con|mixed>"}}], \
"phrase": "<words from comment 1>"}}, "2": {{...}}}}

COMMENTS:
{chr(10).join(lines)}"""


def parse_objects(text: str) -> dict:
    """Merge every JSON object in the text. Models sometimes emit one object per
    comment, or add prose after the JSON, so a single json.loads is not enough.
    Entries that look like {"reasons": ...} are keyed by their position."""
    dec = json.JSONDecoder()
    merged: dict = {}
    loose = 0
    i = 0
    while True:
        i = text.find("{", i)
        if i == -1:
            break
        try:
            obj, end = dec.raw_decode(text, i)
        except json.JSONDecodeError:
            i += 1
            continue
        i = end
        if not isinstance(obj, dict):
            continue
        if "reasons" in obj:  # a bare entry with no numeric key
            loose += 1
            merged.setdefault(str(loose), obj)
        else:
            merged.update(obj)
    return merged


def _squash(s: str) -> str:
    return re.sub(r"[\W_]+", "", str(s).lower())


def aligned(quote: str, text: str) -> bool:
    """True when the echoed opening words really come from this comment."""
    q, t = _squash(quote)[:10], _squash(text)
    return len(q) >= 3 and q in t[:150]


def phrase_from(phrase: str, text: str) -> bool:
    """True when the phrase shares at least one 4+ letter word with the comment."""
    words = [w for w in re.findall(r"\w+", phrase.lower()) if len(w) >= 4]
    if not words:
        return True
    t = text.lower()
    return any(w in t for w in words)


def normalise(entry, valid: set[str], special: set[str]):
    """Return (reasons, phrase) or None when the entry is unusable."""
    if not isinstance(entry, dict):
        return None
    raw = entry.get("reasons")
    if not isinstance(raw, list):
        return None
    out, seen = [], set()
    for r in raw:
        if isinstance(r, str):
            r = {"code": r}
        if not isinstance(r, dict):
            continue
        code = str(r.get("code", "")).strip().lower()
        if code not in valid:
            code = "other"
        direction = str(r.get("direction", "")).strip().lower()
        if direction not in DIRECTIONS:
            direction = None
        if code in special:
            return [{"code": code, "direction": None}], str(entry.get("phrase", ""))[:120].strip()
        if code in seen:
            continue
        seen.add(code)
        out.append({"code": code, "direction": direction})
        if len(out) == 3:
            break
    if not out:
        return None
    return out, str(entry.get("phrase", ""))[:120].strip()


class Runner:
    def __init__(self, env, model, book, workers, kind="comments"):
        from extract_reasons import make_client
        self.env, self.model, self.book, self.workers = env, model, book, workers
        self.kind = kind
        self.system = SYSTEM_POSTS if kind == "posts" else SYSTEM
        self.prompt = build_prompt_posts if kind == "posts" else build_prompt
        self._make = make_client
        self._local = threading.local()
        self.lock = threading.Lock()
        self.valid = {c["id"] for c in book["categories"]} | {c["id"] for c in book["special_codes"]} | {"other"}
        self.special = {c["id"] for c in book["special_codes"]}
        self.stats = Counter()
        self.last_error = ""

    def client(self):
        if not hasattr(self._local, "c"):
            self._local.c = self._make(self.env)
        return self._local.c

    def ask(self, items):
        """One model call for ``items``. Returns {id: (reasons, phrase)} for the entries that
        parse AND whose echoed quote matches the comment (so a shifted answer is dropped)."""
        prompt = self.prompt(self.book, items)
        for attempt in range(5):
            try:
                resp = self.client().converse(
                    modelId=self.model, system=[{"text": self.system}],
                    messages=[{"role": "user", "content": [{"text": prompt}]}],
                    inferenceConfig={"maxTokens": 2500,
                                     "temperature": 0.0 if attempt == 0 else 0.3, "topP": 0.9})
                text = resp["output"]["message"]["content"][0]["text"]
                usage = resp.get("usage", {})
                data = parse_objects(text)
                if not data:
                    raise ValueError("no JSON object in model output")
                results = {}
                for i, it in enumerate(items, 1):
                    entry = data.get(str(i))
                    parsed = normalise(entry, self.valid, self.special)
                    if not parsed:
                        continue
                    if aligned(entry.get("quote", ""), it["text"]):
                        reasons, phrase = parsed
                        if phrase and not phrase_from(phrase, it["text"]):
                            phrase = ""  # phrase belongs to another comment
                            with self.lock:
                                self.stats["phrase_dropped"] += 1
                        results[it["id"]] = (reasons, phrase)
                    else:
                        with self.lock:
                            self.stats["misaligned"] += 1
                with self.lock:
                    self.stats["in"] += usage.get("inputTokens", 0)
                    self.stats["out"] += usage.get("outputTokens", 0)
                return results
            except Exception as exc:
                msg = str(exc)
                throttled = "Throttl" in msg or "TooManyRequests" in msg
                if attempt == 4:
                    with self.lock:
                        self.stats["failed_calls"] += 1
                        self.last_error = f"{type(exc).__name__}: {msg[:300]}"
                    return {}
                time.sleep((5 * 2 ** attempt if throttled else 1 + attempt) + random.random())
        return {}

    def do_batch(self, batch):
        results, pending = {}, []
        for it in batch:
            # emoji-only, punctuation-only, or one or two words: too short to hold a reason
            if len(re.sub(r"[\W_]+", "", it["text"])) < 3 or len(it["text"].split()) < 3:
                results[it["id"]] = ([{"code": "general_sentiment", "direction": None}], "")
                with self.lock:
                    self.stats["rule_assigned"] += 1
            else:
                pending.append(it)
        for _ in range(2):  # whole batch, once more for what failed validation
            if not pending:
                break
            results.update(self.ask(pending))
            pending = [p for p in pending if p["id"] not in results]
        for it in pending:  # last resort: one comment per call
            with self.lock:
                self.stats["single_fallback"] += 1
            results.update(self.ask([it]))
        return results


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--platform", default="youtube")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--batch-size", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--sample", type=int, default=0, help="random subset of N comments")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="stop after N comments (in file order)")
    ap.add_argument("--test", action="store_true",
                    help="write to assignments_test.jsonl and a review .md instead of the main file")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--kind", choices=["comments", "posts"], default="comments",
                    help="posts = code videos (title, description, transcript excerpt) into "
                         "assignments_posts_v1.jsonl")
    ap.add_argument("--transcript-chars", type=int, default=1500,
                    help="--kind posts: transcript excerpt size per video (0 = title and description only)")
    args = ap.parse_args()

    book = json.loads(CODEBOOK.read_text(encoding="utf-8"))
    posts_kind = args.kind == "posts"
    if posts_kind:
        out_path = OUT_POSTS_TEST if args.test else OUT_POSTS
        if args.batch_size == 10:
            args.batch_size = 5   # video texts are long; keep each call well under the output limit
    else:
        out_path = OUT_TEST if args.test else OUT_MAIN

    titles = {}
    for p in read_jsonl(POSTS):
        titles[p.get("record_id")] = clean(p.get("title") or "")[:100]

    pool = []
    if posts_kind:
        transcripts = {}
        if args.transcript_chars > 0:
            for t in read_jsonl(TRANSCRIPTS):  # later rows win
                if t.get("record_id"):
                    transcripts[t["record_id"]] = t.get("text") if t.get("status") == "ok" else None
        print("Reading posts master ...")
        with_tr = 0
        for rec in read_jsonl(POSTS):
            if rec.get("platform") != args.platform or not rec.get("record_id"):
                continue
            j = rec.get("jev_category") or {}
            if j.get("category") not in STANCE_OK:
                continue
            title = titles.get(rec["record_id"], "")
            desc = clean(rec.get("body") or "")[:POST_DESC_CHARS]
            tr = transcripts.get(rec["record_id"]) or ""
            text = f"TITLE: {title}" + (f" | DESCRIPTION: {desc}" if desc else "")
            if tr and args.transcript_chars > 0:
                text += f" | TRANSCRIPT: {excerpt(clean(tr), args.transcript_chars)}"
                with_tr += 1
            if not title and not desc and not tr:
                continue
            pool.append({"id": rec["record_id"], "stance": j["category"], "text": text,
                         "title": "", "year": (rec.get("published_at") or "")[:4]})
        print(f"  {with_tr:,} of {len(pool):,} opinion videos get a transcript excerpt")
    else:
        print("Reading comments master ...")
        for rec in read_jsonl(MASTER):
            if rec.get("platform") != args.platform:
                continue
            j = rec.get("jev_category") or {}
            if j.get("category") not in STANCE_OK:
                continue
            body = clean(rec.get("body") or "")
            if not body or not rec.get("record_id"):
                continue
            pool.append({"id": rec["record_id"], "stance": j["category"], "text": body[:MAX_CHARS],
                         "title": titles.get(rec.get("post_record_id"), ""),
                         "year": (rec.get("published_at") or "")[:4]})
    seen = set()
    pool = [p for p in pool if not (p["id"] in seen or seen.add(p["id"]))]
    done = {r["record_id"] for r in read_jsonl(out_path)}
    todo = [p for p in pool if p["id"] not in done]
    if args.sample:
        random.Random(args.seed).shuffle(todo)
        todo = todo[: args.sample]
    elif args.limit:
        todo = todo[: args.limit]

    pin, pout = PRICES.get(args.model, (0.06, 0.24))
    est_in = sum(len(p["text"]) // 4 + 30 for p in todo) + 2600 * (len(todo) // args.batch_size + 1)
    est_out = len(todo) * 55
    unit = "videos" if posts_kind else "comments"
    print(f"{args.platform} opinion {unit}={len(pool):,}  already assigned={len(done):,}  "
          f"to do={len(todo):,}  -> {out_path.name}")
    print(f"est. tokens in~{est_in:,} out~{est_out:,}  cost ~${est_in / 1e6 * pin + est_out / 1e6 * pout:,.2f} "
          f"({args.model})")
    if args.dry_run or not todo:
        return 0

    from extract_reasons import load_env
    env = load_env()
    runner = Runner(env, args.model, book, args.workers, kind=args.kind)
    batches = [todo[i:i + args.batch_size] for i in range(0, len(todo), args.batch_size)]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0, written = time.time(), 0
    by_id = {p["id"]: p for p in todo}
    with out_path.open("a", encoding="utf-8") as fh, ThreadPoolExecutor(args.workers) as ex:
        futs = [ex.submit(runner.do_batch, b) for b in batches]
        for n, fut in enumerate(as_completed(futs), 1):
            for rid, (reasons, phrase) in fut.result().items():
                stance = by_id[rid]["stance"]
                # A reason whose direction opposes Jev's stance is often a coding slip
                # (e.g. dismissing a fear coded as con). Flagged, not changed.
                conflict = any((stance == "YES" and r["direction"] == "con")
                               or (stance == "NO" and r["direction"] == "pro") for r in reasons)
                fh.write(json.dumps({"record_id": rid, "reasons": reasons, "phrase": phrase,
                                     "jev_stance": stance, "direction_conflict": conflict,
                                     "model": args.model, "codebook": book["version"]},
                                    ensure_ascii=False) + "\n")
                written += 1
            fh.flush()
            if n % 20 == 0 or n == len(futs):
                print(f"  {n}/{len(futs)} batches, {written:,} rows, "
                      f"{time.time() - t0:,.0f}s, failed calls={runner.stats['failed_calls']}")

    cost = runner.stats["in"] / 1e6 * pin + runner.stats["out"] / 1e6 * pout
    print(f"\nWrote {written:,} of {len(todo):,} to {out_path.name} "
          f"({runner.stats['in']:,} in / {runner.stats['out']:,} out tokens, ~${cost:.3f}).")
    if written < len(todo):
        print(f"{len(todo) - written:,} not written (parse failures); re-run to retry them.")

    s = runner.stats
    print(f"Quality checks: misaligned answers dropped={s['misaligned']}, "
          f"single-comment retries={s['single_fallback']}, phrases dropped={s['phrase_dropped']}, "
          f"rule-assigned (under 3 words)={s['rule_assigned']}, "
          f"failed calls={s['failed_calls']}")
    if s["failed_calls"]:
        print(f"Last error: {runner.last_error}")
    rows = list(read_jsonl(out_path))
    codes = Counter(r["code"] for row in rows for r in row["reasons"])
    n = len(rows)
    if not n:
        return 1
    print(f"\nCode counts over {n:,} assigned comments (a comment can have several):")
    for code, c in codes.most_common():
        print(f"  {code:<34}{c:>6}  {c / n:>5.0%}")
    print(f"  other rate: {codes['other'] / n:.1%} of comments")
    print(f"  direction conflicts with Jev stance: "
          f"{sum(bool(r.get('direction_conflict')) for r in rows)} of {n} comments")

    if args.test:
        md = ["# Reason assignment test", "",
              f"{n} {unit}, model {args.model}. Check the codes and direction by hand.", ""]
        for row in rows:
            p = by_id.get(row["record_id"])
            if not p:
                continue
            md.append(f"**{row['record_id']}**  Jev: {p['stance']}  ({p['year']})")
            md.append(f"> {p['text'][:500]}")
            md.append("- " + "; ".join(f"`{r['code']}`" + (f" ({r['direction']})" if r["direction"] else "")
                                       for r in row["reasons"]) + f"  \u2014 _{row['phrase']}_"
                      + ("  **[direction conflicts with Jev stance]**" if row.get("direction_conflict") else ""))
            md.append("")
        review = REVIEW_POSTS_MD if posts_kind else REVIEW_MD
        review.write_text("\n".join(md), encoding="utf-8")
        print(f"\nReview file: {review}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
