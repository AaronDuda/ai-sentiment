#!/usr/bin/env python3
"""Dedup collected POSTS and classify each with Jev (TypeSafe AI).

The sibling of ``classify_jev.py`` (which classifies comments). This one judges
the **posts** -- the videos / stories the comments hang off -- against the same
five AI-opinion categories, so you can compare how the *content* frames AI
against how the *audience* reacts in the comments.

Pipeline
--------
1. **Dedup.** Read every ``*/posts/*.jsonl`` file under the input directory
   (the ``aws s3 sync`` layout ``<platform>/<day>/posts/<job>.jsonl``) and
   collapse duplicates by ``record_id`` (newest ``collected_at`` wins -- the
   same rule as the storage layer), since the scheduled Lambda re-collects
   popular posts across runs.

2. **Classify.** For each unique post, ask Jev one ``choice`` question: does the
   post express / frame an opinion about AI or AI data centers, and if so which
   stance -- one of::

       YES  NO  DEPENDS  UNSURE  NOT_APPLICABLE

   ``NOT_APPLICABLE`` means the post takes no AI stance (news-neutral, off-topic,
   a bare link, pure how-to). The state is built from the post **title** (the
   dominant signal -- many HN posts are just a title + external link) plus a
   short slice of the body/description. For YouTube, descriptions are often
   promo/SEO boilerplate, so the body is trimmed hard and treated as a weak hint.

3. **Write.** Emit a deduped copy where every post carries a ``jev_category``
   block ``{category, confidence, probabilities, model}``, mirroring the comment
   classifier's output shape so the plotting scripts can read either.

Resumable, cost, auth: identical to ``classify_jev.py`` -- each classified
``record_id`` is appended immediately and recorded in a ``.done`` sidecar so a
re-run skips finished posts; Jev prices input tokens only (~$0.042/1M, output
free); the key is read from ``TYPESAFE_API_KEY`` (env, falling back to ``.env``).

Usage
-----
    # sample 200 posts to sanity-check categories + cost, no API calls
    python scripts/classify_posts_jev.py --input output --output output_classified \
        --limit 200 --dry-run

    # full run (resumable; safe to re-run after an interruption)
    python scripts/classify_posts_jev.py --input output --output output_classified
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import sys
import time
from pathlib import Path
from typing import Iterator, Optional

import requests

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

JEV_ENDPOINT = "https://api.typesafe.ai/v1/systemone"
JEV_MODEL = "jev-1.13.0"

#: The five categories, phrased for a *post* (the video/story itself), not a
#: comment. NOT_APPLICABLE is the "post takes no AI stance" outcome.
CATEGORY_CRITERIA = {
    "YES": (
        "The post frames AI or AI data centers positively -- promoting, "
        "celebrating, or advocating for them (hype, excitement, a bullish take)."
    ),
    "NO": (
        "The post frames AI or AI data centers negatively -- warning about, "
        "criticizing, or opposing them (harms, risks, a bearish/alarmed take)."
    ),
    "DEPENDS": (
        "The post takes a mixed or conditional stance on AI or AI data centers "
        "-- weighing upsides against downsides, or framing it as it-depends."
    ),
    "UNSURE": (
        "The post is about AI or AI data centers and carries some stance, but "
        "it is genuinely ambivalent, hedged, or too vague to place as positive, "
        "negative, or mixed."
    ),
    "NOT_APPLICABLE": (
        "The post takes no opinion/stance on AI or AI data centers -- neutral "
        "news, a how-to, a bare link or title, or simply off-topic."
    ),
}

QUESTION_INSTRUCTIONS = (
    "Decide whether this POST (a video or discussion-thread title plus its "
    "description/body) frames or expresses a stance on artificial intelligence "
    "or AI data centers, and if so which stance. 'AI data centers' covers the "
    "compute infrastructure behind AI and its energy/water/land footprint. "
    "Judge the stance the post itself takes; a neutral news headline with no "
    "angle is NOT_APPLICABLE."
)

#: Title is the dominant signal for a post (esp. HN link posts), so it gets the
#: most room; the description/body is a weak secondary hint (often promo noise
#: on YouTube), trimmed hard to bound tokens and bias.
MAX_TITLE_CHARS = 300
MAX_BODY_CHARS = 500


# --------------------------------------------------------------------------- #
# .env loading (tiny, stdlib-only)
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

def iter_post_files(input_dir: Path) -> Iterator[Path]:
    """Yield every ``*/posts/*.jsonl`` file under ``input_dir``."""
    for path in sorted(input_dir.rglob("*.jsonl")):
        if "posts" in path.parts:
            yield path


def _parse_collected_at(value: Optional[str]) -> _dt.datetime:
    """Parse an ISO-8601 ``collected_at``; epoch (tz-aware) on missing/bad."""
    if not value:
        return _dt.datetime.fromtimestamp(0, _dt.timezone.utc)
    try:
        return _dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return _dt.datetime.fromtimestamp(0, _dt.timezone.utc)


def dedup_posts(input_dir: Path) -> tuple[list[dict], dict[str, int]]:
    """Load and deduplicate all post records by ``record_id``.

    Most-recent ``collected_at`` wins; ties broken by last-seen, matching
    ``storage.dedup_records``. Returns ``(records, stats)``.
    """
    chosen: dict[str, dict] = {}
    chosen_ts: dict[str, _dt.datetime] = {}
    raw = 0
    malformed = 0

    for path in iter_post_files(input_dir):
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

def build_state(record: dict) -> dict:
    """Build the Jev ``state`` for one post: title (primary) + short body.

    Title and body are sent as separate labelled keys so Jev reads the title as
    the headline framing and the body only as supporting context. Empty fields
    are omitted so a title-only (HN link) post is judged on its title alone.
    """
    title = (record.get("title") or "").strip()[:MAX_TITLE_CHARS]
    body = (record.get("body") or "").strip()[:MAX_BODY_CHARS]
    state: dict[str, str] = {}
    if title:
        state["post_title"] = title
    if body:
        state["post_description"] = body
    # Guarantee a non-empty state even for a degenerate post (no title/body).
    if not state:
        state["post_title"] = ""
    return state


def classify_one(
    session: requests.Session,
    api_key: str,
    state: dict,
    *,
    timeout: float,
    max_retries: int,
) -> dict:
    """Call Jev for one post; return ``{category, confidence, probabilities, input_tokens}``.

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
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--input", default="output",
                   help="Directory of collected data (default: output).")
    p.add_argument("--output", default="output_classified",
                   help="Directory for the classified copy (default: output_classified).")
    p.add_argument("--limit", type=int, default=0,
                   help="Classify at most N posts this run (0 = all).")
    p.add_argument("--dry-run", action="store_true",
                   help="Dedup and estimate cost only; make no Jev API calls.")
    p.add_argument("--timeout", type=float, default=30.0,
                   help="Per-request timeout in seconds (default: 30).")
    p.add_argument("--max-retries", type=int, default=5,
                   help="Max retries per post on transient errors (default: 5).")
    p.add_argument("--progress-every", type=int, default=200,
                   help="Print a progress line every N classifications (default: 200).")
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    repo_root = Path(__file__).resolve().parents[1]
    input_dir = (repo_root / args.input) if not os.path.isabs(args.input) else Path(args.input)
    output_dir = (repo_root / args.output) if not os.path.isabs(args.output) else Path(args.output)

    if not input_dir.is_dir():
        print(f"ERROR: input directory not found: {input_dir}", file=sys.stderr)
        return 2

    # --- Step 1: dedup -----------------------------------------------------
    print(f"[1/2] Deduplicating posts under {input_dir} ...")
    records, stats = dedup_posts(input_dir)
    print(
        f"      raw={stats['raw']:,}  unique={stats['unique']:,}  "
        f"duplicates={stats['duplicates']:,}  malformed={stats['malformed']:,}"
    )
    if not records:
        print("No post records found; nothing to do.")
        return 0

    records.sort(key=lambda r: r.get("record_id", ""))

    # --- Cost estimate (rough) --------------------------------------------
    def est_tokens(rec: dict) -> int:
        title_len = min(len(rec.get("title") or ""), MAX_TITLE_CHARS)
        body_len = min(len(rec.get("body") or ""), MAX_BODY_CHARS)
        return 90 + (title_len + body_len) // 4

    total_est_tokens = sum(est_tokens(r) for r in records)
    est_cost = total_est_tokens / 1_000_000 * 0.042
    print(
        f"      est. input tokens ~{total_est_tokens:,} -> ~${est_cost:,.2f} "
        f"at $0.042/1M (output free)"
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "posts_classified.jsonl"
    done_path = output_dir / "posts_classified.done"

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

    # --- Step 2: resume, classify, stream out ------------------------------
    done = load_done_ids(done_path)
    if done:
        print(f"      resuming: {len(done):,} post(s) already classified; skipping them.")

    todo = [r for r in records if r.get("record_id") not in done]
    if args.limit > 0:
        todo = todo[: args.limit]
    print(f"[2/2] Classifying {len(todo):,} post(s) with Jev ({JEV_MODEL}) ...")

    session = requests.Session()
    processed = 0
    spent_tokens = 0
    counts: dict[str, int] = {}
    t0 = time.time()

    with out_path.open("a", encoding="utf-8") as out_fh, \
         done_path.open("a", encoding="utf-8") as done_fh:
        for rec in todo:
            rid = rec["record_id"]
            state = build_state(rec)
            try:
                result = classify_one(
                    session, api_key, state,
                    timeout=args.timeout, max_retries=args.max_retries,
                )
            except RuntimeError as exc:
                print(f"\nStopping: {exc}", file=sys.stderr)
                print(
                    f"Classified {processed:,} this run before the error; "
                    f"re-run to resume from here.",
                    file=sys.stderr,
                )
                break

            enriched = dict(rec)
            enriched["jev_category"] = {
                "category": result["category"],
                "confidence": result["confidence"],
                "probabilities": result["probabilities"],
                "model": JEV_MODEL,
            }
            out_fh.write(json.dumps(enriched, ensure_ascii=False) + "\n")
            done_fh.write(rid + "\n")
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

    # --- Summary -----------------------------------------------------------
    elapsed = time.time() - t0
    print(f"\nDone. Classified {processed:,} post(s) this run in {elapsed:,.0f}s.")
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
