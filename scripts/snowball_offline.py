#!/usr/bin/env python3
"""Offline Tier-3 snowball: mine new keyword candidates from opinion discourse.

The original design's Tier 3 widens the keyword vocabulary *beyond* the
hand-picked seeds by mining terms the discourse itself uses, then puts those
candidates through a **human-approval gate** so a person can strip any that
introduce directional bias. That human step doesn't fit the autonomous Lambda,
so this script runs the same machinery offline over the already-collected +
classified data, and you feed the approved terms back into the collector's
``KEYWORDS``.

Why mine only opinion-bearing records
-------------------------------------
Candidates are extracted *only* from comments/posts Jev classified as an actual
AI opinion (category in YES / NO / DEPENDS / UNSURE -- i.e. **not**
NOT_APPLICABLE, and not UNKNOWN). Mining the opinion discourse rather than all
collected text means the emergent terms come from how people actually argue
about AI, so expanding the seed set with them steers future collection toward
*more opinionated* content, not just more content. It also keeps off-topic
noise out of the candidate ranking.

The scorer is the project's own :func:`extract_candidates` (a deterministic,
stdlib TF-IDF-lite that rewards terms that are frequent yet not ubiquitous),
excluding the current seed keywords so it only ever proposes *new* terms.

Two-phase, human-in-the-loop workflow
-------------------------------------
1. ``extract`` (default): rank candidates and write a CSV with an ``approve``
   column (plus score / document-frequency / count so you can judge each term),
   and print a preview. You open the CSV and put any non-empty value (e.g. ``y``)
   in the ``approve`` column for terms to keep -- deleting biased or junk terms
   is just leaving ``approve`` blank.
2. ``apply``: read your edited CSV, combine the approved terms with the existing
   seeds, and print the new ``KEYWORDS`` string ready to set on the collector
   Lambda. (It only prints -- it never changes AWS or ``.env`` itself.)

Note on single tokens
----------------------
The underlying extractor tokenizes on word boundaries, so candidates are single
words (``agi``, ``layoffs``, ``nvidia``), not multi-word phrases. Single-word
terms still make perfectly good search queries; just be aware a phrase like
"job loss" surfaces as the separate tokens ``job`` / ``loss``.

Usage
-----
    # 1) extract candidates from opinion-bearing comments (+ posts), top 80
    python scripts/snowball_offline.py extract --top-n 80 --include-posts

    # 2) edit output_classified/snowball_candidates.csv -> mark 'approve'

    # 3) print the new KEYWORDS string (seeds + approved)
    python scripts/snowball_offline.py apply
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Iterable, Iterator, Optional

# Reuse the project's deterministic candidate extractor.
_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))
from ai_sentiment_scraper.sampling.snowball import extract_candidates  # noqa: E402

#: Categories that count as an opinion. Everything else (NOT_APPLICABLE / any
#: UNKNOWN or missing label) is excluded from the mining corpus.
OPINION_CATEGORIES = {"YES", "NO", "DEPENDS", "UNSURE"}

#: URL / web / platform-chrome tokens that flood comment text (links, handles)
#: and are never useful search terms. Dropped from candidates post-extraction.
NOISE_TOKENS = {
    "https", "http", "www", "com", "org", "net", "html", "href", "amp",
    "youtube", "youtu", "watch", "video", "channel", "subscribe", "comment",
    "comments", "facebook", "instagram", "twitter", "reddit", "tiktok",
    "linkedin", "github", "google", "https www",
}

#: A broader English stopword set than the pipeline's minimal one, to keep the
#: *offline review list* focused on substantive emergent terms. This lives here
#: (not in the shared snowball module) so the production extractor's determinism
#: is untouched; it is only a cosmetic filter over the candidate ranking a human
#: reviews. High-frequency function/filler words that survived the base filter.
EXTRA_STOPWORDS = {
    "dont", "don", "doesnt", "isnt", "wasnt", "arent", "cant", "wont", "youre",
    "theyre", "thats", "its", "ive", "im", "id", "ill", "weve", "youve",
    "use", "used", "using", "uses", "good", "bad", "great", "better", "best",
    "time", "times", "world", "something", "anything", "everything", "nothing",
    "someone", "anyone", "everyone", "bit", "take", "takes", "taking", "took",
    "every", "never", "always", "maybe", "probably", "actually", "basically",
    "literally", "pretty", "quite", "real", "really", "sure", "thing", "things",
    "way", "ways", "lot", "lots", "kind", "sort", "stuff", "guy", "guys",
    "people", "person", "someone", "everybody", "nobody", "year", "years",
    "day", "days", "new", "old", "big", "small", "high", "low", "long", "work",
    "working", "works", "worked", "need", "needs", "want", "wants", "wanted",
    "make", "makes", "making", "made", "get", "gets", "getting", "got",
    "think", "thinks", "thought", "know", "knows", "knew", "say", "says",
    "said", "see", "seen", "look", "looks", "looking", "come", "comes",
    "going", "gonna", "wanna", "yeah", "yes", "okay", "right", "well", "much",
    "many", "more", "most", "less", "even", "still", "already", "though",
    "around", "away", "back", "far", "away", "able", "point", "case", "part",
    "mean", "means", "meant", "feel", "feels", "felt", "give", "gives",
}


# --------------------------------------------------------------------------- #
# .env seed keywords
# --------------------------------------------------------------------------- #

#: Fallback seed list = the collector's current 15 keywords. Used only when
#: neither --seeds nor a .env KEYWORDS line is present, so seed exclusion still
#: works offline without querying AWS. Keep in sync with the Lambda's KEYWORDS.
DEFAULT_SEED_KEYWORDS = [
    "artificial intelligence", "AI", "machine learning", "deep learning",
    "neural network", "LLM", "ChatGPT", "OpenAI", "Anthropic", "Nvidia",
    "AI data center", "GPU cluster", "AI energy consumption",
    "data center water usage", "AI regulation",
]


def load_seed_keywords(repo_root: Path, override: Optional[str]) -> list[str]:
    """Resolve the current seed keywords.

    Precedence: explicit ``--seeds`` > a ``KEYWORDS=`` line in ``.env`` >
    :data:`DEFAULT_SEED_KEYWORDS` (the collector's live list). The fallback
    matters because the real keywords live on the Lambda, not in ``.env`` --
    without it the extractor would propose the seed words back as "new" terms.
    """
    raw = override
    if raw is None:
        env_path = repo_root / ".env"
        if env_path.is_file():
            for line in env_path.read_text(encoding="utf-8").splitlines():
                s = line.strip()
                if s.startswith("KEYWORDS") and "=" in s:
                    raw = s.partition("=")[2].strip().strip('"').strip("'")
                    break
    if not raw:
        return list(DEFAULT_SEED_KEYWORDS)
    return [k.strip() for k in raw.split(",") if k.strip()]


# --------------------------------------------------------------------------- #
# Opinion-only corpus loading
# --------------------------------------------------------------------------- #

def _is_opinion(rec: dict) -> bool:
    """True iff the record's Jev category is an opinion (not NOT_APPLICABLE)."""
    cat = (rec.get("jev_category") or {}).get("category")
    return cat in OPINION_CATEGORIES


def _iter_jsonl(path: Path) -> Iterator[dict]:
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def build_opinion_groups(
    comments_path: Optional[Path],
    posts_path: Optional[Path],
    include_posts: bool,
) -> tuple[list, dict]:
    """Build duck-typed ``CollectedPost``-like groups from opinion records.

    ``extract_candidates`` only reads ``group.comments[].body`` and (when
    ``include_post_text``) ``group.post.title`` / ``group.post.body``. Rather
    than reconstruct full pydantic models, we wrap each opinion-bearing comment
    body in a tiny namespace and hang them off lightweight group objects, one
    group per comment (document frequency is per-comment, so one-comment groups
    keep that semantics intact). Opinion posts, when included, are added as
    their own single-"post" groups so their title/body join the corpus.

    Returns ``(groups, stats)``.
    """
    groups: list = []
    stats = {"comments_total": 0, "comments_opinion": 0,
             "posts_total": 0, "posts_opinion": 0}

    if comments_path and comments_path.is_file():
        for rec in _iter_jsonl(comments_path):
            stats["comments_total"] += 1
            if not _is_opinion(rec):
                continue
            body = rec.get("body") or ""
            if not body.strip():
                continue
            stats["comments_opinion"] += 1
            comment = SimpleNamespace(body=body)
            # Minimal post so include_post_text=False never touches it.
            groups.append(SimpleNamespace(
                post=SimpleNamespace(title=None, body=None),
                comments=[comment],
            ))

    if include_posts and posts_path and posts_path.is_file():
        for rec in _iter_jsonl(posts_path):
            stats["posts_total"] += 1
            if not _is_opinion(rec):
                continue
            title = rec.get("title")
            body = rec.get("body")
            if not ((title or "").strip() or (body or "").strip()):
                continue
            stats["posts_opinion"] += 1
            # Represent a post as a group whose post carries the text and whose
            # comment list is empty; include_post_text=True pulls title+body.
            groups.append(SimpleNamespace(
                post=SimpleNamespace(title=title, body=body),
                comments=[],
            ))

    return groups, stats


# --------------------------------------------------------------------------- #
# extract phase
# --------------------------------------------------------------------------- #

def cmd_extract(args: argparse.Namespace, repo_root: Path) -> int:
    out_dir = (Path(args.output_dir) if os.path.isabs(args.output_dir)
               else repo_root / args.output_dir)
    comments_path = out_dir / "masters" / "comments_classified.jsonl"
    posts_path = out_dir / "masters" / "posts_classified.jsonl"
    csv_path = out_dir / "snowball" / "snowball_candidates.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    if not comments_path.is_file() and not posts_path.is_file():
        print(f"ERROR: no classified files in {out_dir / 'masters'}. Run classify_jev.py / "
              f"classify_posts_jev.py first.", file=sys.stderr)
        return 2

    seeds = load_seed_keywords(repo_root, args.seeds)
    print(f"Seed keywords ({len(seeds)}): {', '.join(seeds) or '(none)'}")

    groups, stats = build_opinion_groups(
        comments_path if comments_path.is_file() else None,
        posts_path if posts_path.is_file() else None,
        include_posts=args.include_posts,
    )
    print(
        f"Opinion corpus: comments {stats['comments_opinion']:,}/"
        f"{stats['comments_total']:,}"
        + (f"   posts {stats['posts_opinion']:,}/{stats['posts_total']:,}"
           if args.include_posts else "   (posts excluded)")
    )
    if not groups:
        print("No opinion-bearing records found; nothing to mine.", file=sys.stderr)
        return 1

    # Extract a generous pool, then filter URL/stopword noise and re-cap to
    # top_n so the human reviews top_n *substantive* terms, not web chrome.
    seed_tokens = {t for s in seeds for t in s.lower().split()}
    pool = extract_candidates(
        groups,
        seeds,
        top_n=max(args.top_n * 4, 200),
        include_post_text=args.include_posts,
    )

    def _keep(term: str) -> bool:
        t = term.lower()
        if t in NOISE_TOKENS or t in EXTRA_STOPWORDS or t in seed_tokens:
            return False
        if t.isdigit():  # bare numbers aren't search terms
            return False
        return True

    candidates = [c for c in pool if _keep(c.term)][: args.top_n]
    if not candidates:
        print("No candidate terms survived filtering.", file=sys.stderr)
        return 1

    # Write the review CSV: an 'approve' column you fill in, plus the signal
    # needed to judge each term.
    out_dir.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["approve", "rank", "term", "score",
                    "document_frequency", "total_count"])
        for i, c in enumerate(candidates, 1):
            w.writerow(["", i, c.term, f"{c.score:.2f}",
                        c.document_frequency, c.total_count])

    # Console preview.
    print(f"\nTop {min(args.preview, len(candidates))} candidate terms "
          f"(of {len(candidates)}):")
    print(f"  {'rank':>4}  {'term':<24} {'score':>10} {'doc_freq':>9} {'count':>8}")
    for i, c in enumerate(candidates[: args.preview], 1):
        print(f"  {i:>4}  {c.term:<24} {c.score:>10.1f} "
              f"{c.document_frequency:>9,} {c.total_count:>8,}")

    print(f"\nReview CSV written to: {csv_path}")
    print("Mark terms to keep by putting any value (e.g. 'y') in the 'approve' "
          "column, then run:  python scripts/snowball_offline.py apply")
    return 0


# --------------------------------------------------------------------------- #
# apply phase
# --------------------------------------------------------------------------- #

def cmd_apply(args: argparse.Namespace, repo_root: Path) -> int:
    out_dir = (Path(args.output_dir) if os.path.isabs(args.output_dir)
               else repo_root / args.output_dir)
    csv_path = out_dir / "snowball" / "snowball_candidates.csv"
    if not csv_path.is_file():
        print(f"ERROR: {csv_path} not found. Run the 'extract' phase first.",
              file=sys.stderr)
        return 2

    seeds = load_seed_keywords(repo_root, args.seeds)
    approved: list[str] = []
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            if (row.get("approve") or "").strip():
                term = (row.get("term") or "").strip()
                if term:
                    approved.append(term)

    if not approved:
        print("No terms marked approved in the CSV (fill the 'approve' column). "
              "Nothing to add.", file=sys.stderr)
        return 1

    # De-dup, preserve order: seeds first, then new approved terms not already present.
    seen = {s.lower() for s in seeds}
    merged = list(seeds)
    added = []
    for t in approved:
        if t.lower() not in seen:
            merged.append(t)
            seen.add(t.lower())
            added.append(t)

    print(f"Approved {len(approved)} term(s); {len(added)} new after de-dup "
          f"against {len(seeds)} seed(s).")
    print(f"New terms: {', '.join(added) or '(all were already seeds)'}")
    print("\n--- New KEYWORDS value (seeds + approved) ---")
    print(",".join(merged))
    print("\nApply it to the collector Lambda, e.g.:")
    print('  (update the KEYWORDS env var via update-function-configuration, or '
          'set KEYWORDS in the deploy env and `cdk deploy`)')
    return 0


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--output-dir", default="output_classified",
                   help="Dir with the classified JSONL (default: output_classified).")
    p.add_argument("--seeds", default=None,
                   help="Comma-separated seed keywords (default: read from .env KEYWORDS).")
    sub = p.add_subparsers(dest="command")

    pe = sub.add_parser("extract", help="Mine + rank candidate terms (default).")
    pe.add_argument("--top-n", type=int, default=80,
                    help="Number of candidate terms to rank (default 80).")
    pe.add_argument("--include-posts", action="store_true",
                    help="Also mine opinion POST titles/bodies, not just comments.")
    pe.add_argument("--preview", type=int, default=40,
                    help="How many candidates to print to console (default 40).")

    sub.add_parser("apply", help="Print new KEYWORDS from approved CSV rows.")

    args = p.parse_args(argv)
    if args.command is None:
        # Default to extract with its defaults.
        args.command = "extract"
        args.top_n = 80
        args.include_posts = False
        args.preview = 40
    return args


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    repo_root = Path(__file__).resolve().parents[1]
    if args.command == "apply":
        return cmd_apply(args, repo_root)
    return cmd_extract(args, repo_root)


if __name__ == "__main__":
    raise SystemExit(main())
