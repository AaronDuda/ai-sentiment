#!/usr/bin/env python3
"""Dedup collected comments and classify each with Jev (TypeSafe AI).

Pipeline
--------
1. **Dedup.** Read every ``*/comments/*.jsonl`` file under the input directory
   (the layout ``aws s3 sync`` produces: ``<platform>/<day>/comments/<job>.jsonl``)
   and collapse duplicate records by ``record_id``. When the same comment was
   collected more than once (the 4-hourly Lambda re-scrapes popular posts), the
   copy with the most recent ``collected_at`` wins -- the same rule the repo's
   ``storage.dedup_records`` uses, so this stays consistent with the pipeline.

2. **Classify.** For each unique comment, ask Jev one ``choice`` question:
   does the comment express an AI / AI-data-center opinion, and if so which
   stance -- one of::

       YES  NO  DEPENDS  UNSURE  NOT_APPLICABLE

   ``NOT_APPLICABLE`` is the "no AI opinion" outcome; the other four are the
   stance when an opinion *is* present. Jev returns a typed choice with a
   calibrated confidence and a probability over every option -- no prose to
   parse (https://api.typesafe.ai/v1/systemone).

3. **Write.** Emit a new deduped copy of the data where every comment carries a
   ``jev_category`` block ``{category, confidence, probabilities, model}``.

Why it is resumable
-------------------
At 100k-500k comments a single run is long and can hit a transient error or a
rate limit. Each classified record is appended to the output file as it is
decided and its ``record_id`` recorded in a sidecar ``.done`` set, so re-running
the script skips anything already classified and never re-pays Jev for it.

Cost
----
Jev prices input tokens only, at ~$0.042 / 1M (output free). A short comment +
this question is ~120-250 input tokens, so the whole 100k-500k sweep lands in
the ~$0.50-$5 range. ``--limit`` and ``--dry-run`` let you sample first.

Auth
----
Reads ``TYPESAFE_API_KEY`` from the environment (falling back to a ``.env`` file
in the repo root). Never hard-code the key.

Usage
-----
    # sample 200 comments to sanity-check categories + cost, no API calls
    python scripts/classify_jev.py --input output --output output_classified \
        --limit 200 --dry-run

    # full run (resumable; safe to re-run after an interruption)
    python scripts/classify_jev.py --input output --output output_classified
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Iterable, Iterator, Optional

import requests

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

JEV_ENDPOINT = "https://api.typesafe.ai/v1/systemone"
JEV_MODEL = "jev-1.13.0"

#: The five categories the classifier chooses between. NOT_APPLICABLE is the
#: "comment shows no AI opinion" outcome; the rest are stances on AI when an
#: opinion is present.
CATEGORY_CRITERIA = {
    "YES": (
        "The comment expresses a clearly positive/supportive opinion about AI "
        "or AI data centers (optimism, approval, excitement, defending them)."
    ),
    "NO": (
        "The comment expresses a clearly negative/critical opinion about AI or "
        "AI data centers (concern, disapproval, hostility, warning against them)."
    ),
    "DEPENDS": (
        "The comment expresses a mixed or conditional opinion about AI or AI "
        "data centers -- positive in some respects and negative in others, or "
        "contingent on circumstances."
    ),
    "UNSURE": (
        "The comment is about AI or AI data centers and voices an opinion, but "
        "the stance is shows uncertainty about what is right or wrong."
    ),
    "NOT_APPLICABLE": (
        "The comment does not express any opinion about AI or AI data centers "
        "(off-topic, purely factual, a question, a joke with no stance, spam, "
        "or empty)."
    ),
}

QUESTION_INSTRUCTIONS = (
    "Decide whether the COMMENT expresses the comment author's own opinion "
    "about artificial intelligence or AI data centers, and if so, the stance. "
    "'AI data centers' covers the compute infrastructure behind AI and its "
    "energy/water/land footprint. The 'discussion_*' fields describe the video "
    "the comment was posted under and are CONTEXT ONLY -- use them to interpret "
    "a short or ambiguous comment, but judge the stance of the COMMENT author, "
    "not the video's or channel's stance."
)

#: Keep comment bodies bounded so one pathological comment can't blow up a call.
MAX_BODY_CHARS = 4000
#: Max chars of the parent post *title* sent as context. Titles are short and
#: are the highest-signal orientation for a terse reply, so they get the most
#: room.
MAX_TITLE_CHARS = 200
#: Max chars of the parent post *description* sent as a weak secondary hint.
#: Kept deliberately small because descriptions are often promo/SEO noise that
#: adds tokens and can bias the judgment toward the video's framing.
MAX_DESC_CHARS = 200


# --------------------------------------------------------------------------- #
# .env loading (tiny, stdlib-only -- mirrors the jev-samples approach)
# --------------------------------------------------------------------------- #

def load_dotenv_key(repo_root: Path) -> None:
    """Populate ``TYPESAFE_API_KEY`` from a ``.env`` beside the repo if unset.

    The environment always wins; this only fills a gap. Parses ``KEY=VALUE``
    lines, ignoring blanks and ``#`` comments, and strips surrounding quotes.
    """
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


# --------------------------------------------------------------------------- #
# Step 1 -- dedup
# --------------------------------------------------------------------------- #

def iter_comment_files(input_dir: Path) -> Iterator[Path]:
    """Yield every ``*/comments/*.jsonl`` file under ``input_dir``.

    Matches the ``<platform>/<day>/comments/<job>.jsonl`` partition layout the
    collector writes and ``aws s3 sync`` mirrors locally.
    """
    for path in sorted(input_dir.rglob("*.jsonl")):
        # Only comment partitions; skip posts/ and any manifest files.
        if "comments" in path.parts:
            yield path


def _parse_collected_at(value: Optional[str]) -> _dt.datetime:
    """Parse an ISO-8601 ``collected_at`` into a tz-aware datetime.

    Returns the epoch (tz-aware) when the value is missing or unparseable, so a
    record with a bad timestamp never beats one with a good one during dedup.
    """
    if not value:
        return _dt.datetime.fromtimestamp(0, _dt.timezone.utc)
    try:
        # Normalize a trailing 'Z' to +00:00 for fromisoformat.
        return _dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return _dt.datetime.fromtimestamp(0, _dt.timezone.utc)


def dedup_comments(input_dir: Path) -> tuple[list[dict], dict[str, int]]:
    """Load and deduplicate all comment records by ``record_id``.

    Returns ``(records, stats)`` where ``records`` has one dict per unique
    ``record_id`` (most recent ``collected_at`` wins; ties broken by
    last-seen, matching ``storage.dedup_records``) and ``stats`` reports the
    raw/unique/duplicate/malformed counts for the run summary.
    """
    chosen: dict[str, dict] = {}
    chosen_ts: dict[str, _dt.datetime] = {}
    raw = 0
    malformed = 0

    for path in iter_comment_files(input_dir):
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                raw += 1
                try:
                    rec = json.loads(line)
                    rid = rec["record_id"]
                except (json.JSONDecodeError, KeyError, TypeError):
                    malformed += 1
                    continue
                ts = _parse_collected_at(rec.get("collected_at"))
                prev = chosen_ts.get(rid)
                # Keep the newest; on an exact tie, the later-seen record wins.
                if prev is None or ts >= prev:
                    chosen[rid] = rec
                    chosen_ts[rid] = ts

    records = list(chosen.values())
    stats = {
        "raw": raw,
        "unique": len(records),
        "duplicates": raw - len(records) - malformed,
        "malformed": malformed,
    }
    return records, stats


# --------------------------------------------------------------------------- #
# Step 2 -- Jev classification
# --------------------------------------------------------------------------- #

def build_state(record: dict, parent_context: dict[str, dict]) -> dict:
    """Build the Jev ``state`` for one comment.

    The comment body is the thing being judged and is kept whole (bounded).
    Parent-post fields are sent as *separate, clearly-labelled* keys -- the
    discussion title, the channel/author, and a short description slice -- so
    Jev can orient a terse reply ("this is terrifying") against what it replied
    to, while the labelling keeps it from mistaking the video's stance for the
    commenter's. Only non-empty context fields are included, so comments with
    no resolvable parent are judged on their body alone.
    """
    body = (record.get("body") or "").strip()[:MAX_BODY_CHARS]
    state: dict[str, str] = {"comment": body}

    ctx = parent_context.get(record.get("post_record_id", ""))
    if ctx:
        title = (ctx.get("title") or "")[:MAX_TITLE_CHARS].strip()
        channel = (ctx.get("channel") or "").strip()
        desc = (ctx.get("description") or "")[:MAX_DESC_CHARS].strip()
        if title:
            state["discussion_title"] = title
        if channel:
            state["discussion_channel"] = channel
        if desc:
            state["discussion_description_excerpt"] = desc
    return state


def classify_one(
    session: requests.Session,
    api_key: str,
    state: dict,
    *,
    timeout: float,
    max_retries: int,
) -> dict:
    """Call Jev for one comment and return the parsed ``ai_opinion`` answer.

    Returns a dict ``{category, confidence, probabilities, input_tokens}``.
    Retries transient failures (429 / 5xx / network) with exponential backoff;
    raises on exhaustion so the caller can checkpoint and stop cleanly.
    """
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
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    backoff = 1.0
    last_err: Optional[str] = None
    for attempt in range(max_retries + 1):
        try:
            resp = session.post(
                JEV_ENDPOINT, headers=headers, json=payload, timeout=timeout
            )
            if resp.status_code == 200:
                data = resp.json()
                answer = data.get("answers", {}).get("ai_opinion", {})
                usage = data.get("usage", {})
                return {
                    "category": answer.get("choice"),
                    "confidence": answer.get("confidence"),
                    "probabilities": answer.get("probabilities"),
                    "input_tokens": usage.get("input_tokens"),
                }
            # Retry on rate-limit / server errors; fail fast on 4xx auth/shape.
            if resp.status_code in (429, 500, 502, 503, 504):
                last_err = f"HTTP {resp.status_code}: {resp.text[:200]}"
            else:
                raise RuntimeError(
                    f"Jev request failed HTTP {resp.status_code}: {resp.text[:300]}"
                )
        except requests.RequestException as exc:
            last_err = f"network error: {exc}"

        if attempt < max_retries:
            time.sleep(backoff)
            backoff = min(backoff * 2, 30.0)

    raise RuntimeError(f"Jev request exhausted retries ({last_err})")


# --------------------------------------------------------------------------- #
# Resume support
# --------------------------------------------------------------------------- #

def load_done_ids(done_path: Path) -> set[str]:
    """Load the set of already-classified ``record_id`` values, if any."""
    if not done_path.is_file():
        return set()
    with done_path.open("r", encoding="utf-8") as fh:
        return {line.strip() for line in fh if line.strip()}


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #

def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", default="output",
                   help="Directory of collected data (default: output).")
    p.add_argument("--output", default="output_classified",
                   help="Directory for the classified copy (default: output_classified).")
    p.add_argument("--limit", type=int, default=0,
                   help="Classify at most N comments this run (0 = all).")
    p.add_argument("--dry-run", action="store_true",
                   help="Dedup and estimate cost only; make no Jev API calls.")
    p.add_argument("--timeout", type=float, default=30.0,
                   help="Per-request timeout in seconds (default: 30).")
    p.add_argument("--max-retries", type=int, default=5,
                   help="Max retries per comment on transient errors (default: 5).")
    p.add_argument("--workers", type=int, default=16,
                   help="Concurrent API requests (default: 16). Lower if you hit 429s.")
    p.add_argument("--progress-every", type=int, default=200,
                   help="Print a progress line every N classifications (default: 200).")
    return p.parse_args(argv)


def build_parent_context(input_dir: Path) -> dict[str, dict]:
    """Map ``post_record_id`` -> structured context about the parent post.

    Reads the ``posts`` partitions once and keeps the **title** (what the
    discussion is about -- the single most useful signal for judging a terse
    reply), the **author/channel**, and only a *short* slice of the post body.

    Why not the whole body: YouTube video descriptions are frequently SEO/promo
    boilerplate (affiliate links, "free guide", channel funnels) that is noise
    for judging the commenter's opinion and can bias Jev toward the *video's*
    framing rather than the *author's* view. The title carries almost all the
    useful orientation at a fraction of the tokens, so the description is
    trimmed hard and kept only as a weak secondary hint.

    Missing/absent posts just mean a comment is classified on its body alone.
    """
    context: dict[str, dict] = {}
    for path in sorted(input_dir.rglob("*.jsonl")):
        if "posts" not in path.parts:
            continue
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    rid = rec["record_id"]
                except (json.JSONDecodeError, KeyError, TypeError):
                    continue
                if rid in context:
                    continue
                title = (rec.get("title") or "").strip()
                channel = (rec.get("author_name") or "").strip()
                desc = (rec.get("body") or "").strip()
                if title or channel or desc:
                    context[rid] = {
                        "title": title,
                        "channel": channel,
                        "description": desc,
                    }
    return context


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    repo_root = Path(__file__).resolve().parents[1]
    input_dir = (repo_root / args.input) if not os.path.isabs(args.input) else Path(args.input)
    output_dir = (repo_root / args.output) if not os.path.isabs(args.output) else Path(args.output)

    if not input_dir.is_dir():
        print(f"ERROR: input directory not found: {input_dir}", file=sys.stderr)
        return 2

    # --- Step 1: dedup -----------------------------------------------------
    print(f"[1/3] Deduplicating comments under {input_dir} ...")
    records, stats = dedup_comments(input_dir)
    print(
        f"      raw={stats['raw']:,}  unique={stats['unique']:,}  "
        f"duplicates={stats['duplicates']:,}  malformed={stats['malformed']:,}"
    )
    if not records:
        print("No comment records found; nothing to do.")
        return 0

    # Deterministic order so --limit and resume behave predictably.
    records.sort(key=lambda r: r.get("record_id", ""))

    # --- Cost estimate (rough) --------------------------------------------
    # ~1 token per 4 chars of state + a fixed question overhead (~90 tokens).
    def est_tokens(rec: dict) -> int:
        body_len = min(len(rec.get("body") or ""), MAX_BODY_CHARS)
        return 90 + body_len // 4

    total_est_tokens = sum(est_tokens(r) for r in records)
    est_cost = total_est_tokens / 1_000_000 * 0.042
    print(
        f"      est. input tokens ~{total_est_tokens:,} -> ~${est_cost:,.2f} "
        f"at $0.042/1M (output free)"
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "comments_classified.jsonl"
    done_path = output_dir / "comments_classified.done"

    if args.dry_run:
        print("[dry-run] No API calls made. Re-run without --dry-run to classify.")
        return 0

    # --- Auth --------------------------------------------------------------
    load_dotenv_key(repo_root)
    api_key = os.environ.get("TYPESAFE_API_KEY", "").strip()
    if not api_key:
        print(
            "ERROR: TYPESAFE_API_KEY not set (env or .env). "
            "Get a key from the TypeSafe console and set it before running.",
            file=sys.stderr,
        )
        return 2

    # --- Step 2+3: context, resume, classify, stream out ------------------
    print(f"[2/3] Loading parent-post context from {input_dir} ...")
    parent_context = build_parent_context(input_dir)
    print(f"      {len(parent_context):,} posts available for context.")

    done = load_done_ids(done_path)
    if done:
        print(f"      resuming: {len(done):,} comment(s) already classified; skipping them.")

    todo = [r for r in records if r.get("record_id") not in done]
    if args.limit > 0:
        todo = todo[: args.limit]
    print(f"[3/3] Classifying {len(todo):,} comment(s) with Jev ({JEV_MODEL}) ...")

    processed = 0
    spent_tokens = 0
    counts: dict[str, int] = {}
    t0 = time.time()

    workers = max(1, args.workers)
    local = threading.local()

    def get_session() -> requests.Session:
        # One Session per worker thread (connection reuse, no sharing).
        sess = getattr(local, "session", None)
        if sess is None:
            sess = requests.Session()
            adapter = requests.adapters.HTTPAdapter(pool_connections=1, pool_maxsize=1)
            sess.mount("https://", adapter)
            local.session = sess
        return sess

    def work(rec: dict) -> tuple[dict, dict]:
        state = build_state(rec, parent_context)
        result = classify_one(
            get_session(), api_key, state,
            timeout=args.timeout, max_retries=args.max_retries,
        )
        return rec, result

    def completed_results() -> Iterator[tuple[dict, dict]]:
        """Yield finished (record, result) pairs using a bounded in-flight window.

        On the first failure, stop submitting new work, let in-flight requests
        finish (so their results are still saved), then re-raise.
        """
        pending: set = set()
        todo_iter = iter(todo)
        error: Optional[BaseException] = None
        with ThreadPoolExecutor(max_workers=workers) as pool:
            while True:
                while error is None and len(pending) < workers * 2:
                    rec = next(todo_iter, None)
                    if rec is None:
                        break
                    pending.add(pool.submit(work, rec))
                if not pending:
                    break
                done_set, pending = wait(pending, return_when=FIRST_COMPLETED)
                for fut in done_set:
                    try:
                        yield fut.result()
                    except RuntimeError as exc:
                        if error is None:
                            error = exc
        if error is not None:
            raise error

    # Open in append mode so a resumed run adds to prior output.
    with out_path.open("a", encoding="utf-8") as out_fh, \
         done_path.open("a", encoding="utf-8") as done_fh:
        try:
            for rec, result in completed_results():
                rid = rec["record_id"]
                enriched = dict(rec)
                enriched["jev_category"] = {
                    "category": result["category"],
                    "confidence": result["confidence"],
                    "probabilities": result["probabilities"],
                    "model": JEV_MODEL,
                }
                out_fh.write(json.dumps(enriched, ensure_ascii=False) + "\n")
                done_fh.write(rid + "\n")
                # Flush so an interruption loses at most the in-flight lines.
                out_fh.flush()
                done_fh.flush()

                processed += 1
                if result["input_tokens"]:
                    spent_tokens += int(result["input_tokens"])
                cat = result["category"] or "UNKNOWN"
                counts[cat] = counts.get(cat, 0) + 1

                if args.progress_every and processed % args.progress_every == 0:
                    rate = processed / max(time.time() - t0, 1e-6)
                    print(
                        f"      {processed:,}/{len(todo):,}  "
                        f"({rate:.1f}/s)  tokens={spent_tokens:,}  "
                        f"${spent_tokens/1_000_000*0.042:.4f}"
                    )
        except RuntimeError as exc:
            print(f"\nStopping: {exc}", file=sys.stderr)
            print(
                f"Classified {processed:,} this run before the error; "
                f"re-run to resume from here.",
                file=sys.stderr,
            )

    # --- Summary -----------------------------------------------------------
    elapsed = time.time() - t0
    print(f"\nDone. Classified {processed:,} comment(s) this run in {elapsed:,.0f}s.")
    if counts:
        print("Category breakdown (this run):")
        for cat in ("YES", "NO", "DEPENDS", "UNSURE", "NOT_APPLICABLE", "UNKNOWN"):
            if cat in counts:
                print(f"  {cat:<15} {counts[cat]:,}")
    if spent_tokens:
        print(f"Input tokens this run: {spent_tokens:,} "
              f"(~${spent_tokens/1_000_000*0.042:.4f} at $0.042/1M)")
    print(f"Output: {out_path}")
    print(f"Resume state: {done_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
