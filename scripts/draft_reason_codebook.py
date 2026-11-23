#!/usr/bin/env python3
"""Step 1 of the reason-codebook pipeline: draft the categories from high-confidence comments.

Why high confidence: Jev's clear-cut rows (confidence >= --min-conf) are the ones
whose stance we trust, so the reasons people give in them are the cleanest material
for deciding what the categories should be. Caveat: they are also the easy,
prototypical comments, so subtle reasons may be missing. The assignment step has an
"other" bucket for that, and its rate on lower-confidence rows tells you whether the
codebook needs more categories.

What it does
------------
1. **Sample.** YouTube comments with an opinion stance (YES / NO / DEPENDS / UNSURE),
   Jev confidence >= --min-conf and at least --min-chars characters. Balanced across
   years (round-robin) within each stance, so 2026 does not swamp earlier years.
2. **Propose.** The sample goes to a Bedrock model in batches; each batch returns
   candidate themes (a TOPIC name, a definition, example comments). Topics are named
   neutrally ("Jobs and employment"), not by verdict ("Job loss"), because direction
   (pro or con) is recorded separately at assignment time.
3. **Consolidate.** One more call merges all candidates into a codebook of
   ~25-40 categories, each with a definition and how it sounds when favourable
   (pro) and unfavourable (con) to AI. No example comments are attached, because the
   model's example numbers were unreliable; the assignment step supplies verified ones.

Outputs, in ``output_classified/reason_codebook/``
--------------------------------------------------
* ``sample.jsonl``            the sampled comments
* ``candidate_themes.json``   raw per-batch proposals (for auditing)
* ``codebook_draft.json``     the draft. **Edit this**: merge, rename, delete, redefine.
* ``codebook_draft.md``       the same, readable

The model comes from ``BEDROCK_MODEL_ID`` in ``.env``; override with ``--model``
(a stronger model gives a better draft). Costs cents.

Usage
-----
    python scripts/draft_reason_codebook.py --dry-run     # sample counts and token estimate, no API calls
    python scripts/draft_reason_codebook.py               # full draft
    python scripts/draft_reason_codebook.py --min-conf 0.95 --model <bedrock-model-id>
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

MASTER = REPO / "output_classified" / "masters" / "comments_classified.jsonl"
OUT_DIR = REPO / "output_classified" / "reason_codebook"
BAD_RESPONSE_PATH = OUT_DIR / "last_bad_response.txt"
STANCES = ["YES", "NO", "DEPENDS", "UNSURE"]
DEFAULT_QUOTA = {"YES": 350, "NO": 450, "DEPENDS": 120, "UNSURE": 60}
MAX_CHARS = 600

SYSTEM = ("You are a careful qualitative researcher coding open-ended comments about "
          "artificial intelligence. You only output valid JSON.")

PROPOSE_PROMPT = """Below are {n} YouTube comments about AI. Each has a number, the stance the \
author takes toward AI (YES=positive, NO=negative, DEPENDS=mixed or conditional, \
UNSURE=undecided) and the text.

Identify the distinct TOPICS the authors are reasoning about when they justify their stance.

Rules:
- Name each theme by its TOPIC in neutral words (e.g. "Jobs and employment", "Accuracy and \
hallucination", "Creativity and art", "Energy and environment", "Trust in tech companies"). \
Do NOT name it by verdict ("fear of job loss") because the same topic can be argued either way.
- Give each theme a one-sentence definition of what counts.
- List up to 3 example comment numbers for each theme.
- Propose 8 to 14 themes. Skip comments with no stated reason. Do not invent topics the \
comments do not support.

Output ONLY this JSON, no prose:
{{"themes": [{{"name": "...", "definition": "...", "examples": [1, 5]}}]}}

COMMENTS:
{items}"""

CONSOLIDATE_PROMPT = """You are building a codebook of the REASONS people give for their opinion \
about AI, from candidate themes proposed on separate batches of YouTube comments. Merge \
duplicates and near-duplicates, split anything too broad to be useful, and drop themes that \
are only about sentiment or only about a single event.

Produce {lo} to {hi} categories. Each category is a TOPIC (neutral name), not a verdict, \
because direction (pro or con) is coded separately.

For every category give:
- "id": short snake_case
- "name": 2-4 words, Title Case
- "definition": one sentence saying what counts and what does not
- "pro": how this topic sounds when the author is favourable to AI (one short sentence)
- "con": how it sounds when unfavourable to AI (one short sentence)
- "merged_from": the candidate numbers it absorbs

Every candidate number should land in exactly one category, or in "dropped" if it is not a \
usable reason. Do not add an "other" category.

Output ONLY this JSON, no prose:
{{"categories": [{{"id": "...", "name": "...", "definition": "...", "pro": "...", "con": "...", \
"merged_from": [1, 4]}}], "dropped": [7]}}

CANDIDATES (number, seen in N batches):
{cands}"""


# --------------------------------------------------------------------------- #
def read_jsonl(path: Path):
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


def draw_sample(min_conf, min_chars, quota, seed, platform):
    pools = defaultdict(lambda: defaultdict(list))  # stance -> year -> [rows]
    seen = set()
    for rec in read_jsonl(MASTER):
        if rec.get("platform") != platform:
            continue
        j = rec.get("jev_category") or {}
        cat, conf = j.get("category"), j.get("confidence")
        if cat not in STANCES or conf is None or conf < min_conf:
            continue
        rid = rec.get("record_id")
        body = clean(rec.get("body") or "")
        if not rid or rid in seen or len(body) < min_chars:
            continue
        seen.add(rid)
        year = (rec.get("published_at") or "")[:4] or "unknown"
        pools[cat][year].append({"id": rid, "stance": cat, "confidence": conf, "year": year,
                                 "post_record_id": rec.get("post_record_id"),
                                 "text": body[:MAX_CHARS]})
    rng = random.Random(seed)
    sample, available = [], {}
    for stance in STANCES:
        years = pools[stance]
        available[stance] = {y: len(v) for y, v in sorted(years.items())}
        for v in years.values():
            rng.shuffle(v)
        order = sorted(years)
        taken = 0
        while taken < quota[stance] and any(years[y] for y in order):
            for y in order:  # round-robin across years
                if years[y] and taken < quota[stance]:
                    sample.append(years[y].pop())
                    taken += 1
    rng.shuffle(sample)
    return sample, available


# --------------------------------------------------------------------------- #
def call_json(client, model, prompt, max_tokens, retries=6):
    last = None
    for attempt in range(retries):
        try:
            resp = client.converse(
                modelId=model,
                system=[{"text": SYSTEM}],
                messages=[{"role": "user", "content": [{"text": prompt}]}],
                inferenceConfig={"maxTokens": max_tokens,
                                 "temperature": 0.0 if attempt == 0 else 0.3, "topP": 0.9},
            )
            text = resp["output"]["message"]["content"][0]["text"]
            usage = resp.get("usage", {})
            a, b = text.find("{"), text.rfind("}")
            try:
                parsed = json.loads(text[a:b + 1])
            except json.JSONDecodeError:
                BAD_RESPONSE_PATH.parent.mkdir(parents=True, exist_ok=True)
                BAD_RESPONSE_PATH.write_text(text, encoding="utf-8")  # for debugging
                raise
            return parsed, usage.get("inputTokens", 0), usage.get("outputTokens", 0)
        except Exception as exc:  # throttling, bad JSON, network
            last = f"{type(exc).__name__}: {str(exc)[:160]}"
            time.sleep(min(2 ** attempt, 10))
    raise RuntimeError(f"model call failed after {retries} tries: {last}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--min-conf", type=float, default=0.9, help="Jev confidence floor (default 0.9)")
    ap.add_argument("--min-chars", type=int, default=60, help="skip comments shorter than this")
    ap.add_argument("--platform", default="youtube")
    ap.add_argument("--quota", help="e.g. YES=350,NO=450,DEPENDS=120,UNSURE=60")
    ap.add_argument("--batch-size", type=int, default=50)
    ap.add_argument("--categories", default="25-40", help="target size range, e.g. 25-40")
    ap.add_argument("--model", help="Bedrock model id (default: BEDROCK_MODEL_ID in .env)")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    quota = dict(DEFAULT_QUOTA)
    if args.quota:
        for part in args.quota.split(","):
            k, _, v = part.partition("=")
            if k.strip().upper() not in quota or not v.strip().isdigit():
                print(f"bad --quota entry: {part!r}", file=sys.stderr)
                return 1
            quota[k.strip().upper()] = int(v)
    lo, _, hi = args.categories.partition("-")

    print(f"Reading {MASTER.name} ...")
    sample, available = draw_sample(args.min_conf, args.min_chars, quota, args.seed, args.platform)
    print(f"\nEligible ({args.platform}, confidence >= {args.min_conf}, >= {args.min_chars} chars) "
          f"-> sampled:")
    got = Counter(s["stance"] for s in sample)
    for st in STANCES:
        tot = sum(available[st].values())
        flag = "  (fewer than the quota)" if got[st] < quota[st] else ""
        print(f"  {st:<8} eligible {tot:>6,}  sampled {got[st]:>4}{flag}")
        print(f"           by year: {available[st]}")
    yrs = Counter(s["year"] for s in sample)
    print(f"  sample by year: {dict(sorted(yrs.items()))}")
    est_tok = sum(len(s["text"]) // 4 + 25 for s in sample) + 700 * (len(sample) // args.batch_size + 1)
    print(f"  {len(sample)} comments, ~{est_tok:,} input tokens for the proposal step")
    if not sample:
        print("nothing eligible; lower --min-conf or --min-chars", file=sys.stderr)
        return 1
    if args.dry_run:
        print("\n[dry-run] no API calls made.")
        return 0

    from extract_reasons import load_env, make_client  # repo-root module; reads .env
    env = load_env()
    model = args.model or env["BEDROCK_MODEL_ID"]
    client = make_client(env)
    print(f"\nModel: {model}")

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    with (out / "sample.jsonl").open("w", encoding="utf-8") as fh:
        for s in sample:
            fh.write(json.dumps(s, ensure_ascii=False) + "\n")

    # --- propose, per batch ------------------------------------------------
    cands, in_tok, out_tok = [], 0, 0
    batches = [sample[i:i + args.batch_size] for i in range(0, len(sample), args.batch_size)]
    for bi, batch in enumerate(batches, 1):
        items = "\n".join(f"{i}. [{s['stance']}] {s['text']}" for i, s in enumerate(batch, 1))
        data, a, b = call_json(client, model,
                               PROPOSE_PROMPT.format(n=len(batch), items=items), 3000)
        in_tok += a
        out_tok += b
        for th in data.get("themes", []):
            if not isinstance(th, dict) or not th.get("name"):
                continue
            ex = [batch[i - 1]["id"] for i in th.get("examples", [])
                  if isinstance(i, int) and 1 <= i <= len(batch)]
            cands.append({"name": str(th["name"]).strip(), "definition": str(th.get("definition", "")).strip(),
                          "batch": bi, "example_ids": ex})
        print(f"  batch {bi}/{len(batches)}: {len(cands)} candidate themes so far")
    (out / "candidate_themes.json").write_text(json.dumps(cands, indent=1, ensure_ascii=False),
                                               encoding="utf-8")

    # --- collapse exact-name repeats so the consolidation prompt stays short ---
    def norm(n):
        return re.sub(r"[^a-z0-9 ]", "", n.lower()).strip()
    groups: dict[str, dict] = {}
    for c in cands:
        g = groups.setdefault(norm(c["name"]), {"name": c["name"], "definition": c["definition"],
                                                "batches": set(), "example_ids": []})
        g["batches"].add(c["batch"])
        g["example_ids"] += c["example_ids"]
    glist = sorted(groups.values(), key=lambda g: -len(g["batches"]))
    lines = "\n".join(f"{i}. {g['name']}: {g['definition']} (seen in {len(g['batches'])})"
                      for i, g in enumerate(glist, 1))
    print(f"\nConsolidating {len(glist)} distinct candidate names ...")
    data, a, b = call_json(client, model,
                           CONSOLIDATE_PROMPT.format(lo=lo, hi=hi, cands=lines), 6000)
    in_tok += a
    out_tok += b

    by_id = {s["id"]: s for s in sample}
    cats = []
    for c in data.get("categories", []):
        if not isinstance(c, dict) or not c.get("name"):
            continue
        # No example comments are attached: the model's example numbers proved
        # unreliable (comments landed under unrelated categories). The assignment
        # step produces verified examples per category instead.
        cats.append({"id": str(c.get("id") or norm(c["name"]).replace(" ", "_")),
                     "name": str(c["name"]).strip(), "definition": str(c.get("definition", "")).strip(),
                     "pro": str(c.get("pro", "")).strip(), "con": str(c.get("con", "")).strip(),
                     "absorbed_candidates": [glist[n - 1]["name"] for n in c.get("merged_from", [])
                                             if isinstance(n, int) and 1 <= n <= len(glist)]})
    draft = {
        "version": "draft-1",
        "note": "EDIT ME: merge, rename, delete, redefine. 'other' is added by the assignment step.",
        "source": {"platform": args.platform, "min_confidence": args.min_conf,
                   "sample_size": len(sample), "model": model,
                   "created": time.strftime("%Y-%m-%d %H:%M:%S")},
        "categories": cats,
    }
    (out / "codebook_draft.json").write_text(json.dumps(draft, indent=1, ensure_ascii=False),
                                             encoding="utf-8")
    md = [f"# Reason codebook (draft)\n",
          f"{len(cats)} categories from {len(sample)} comments, Jev confidence >= {args.min_conf}. "
          f"Edit `codebook_draft.json`.\n"]
    for i, c in enumerate(cats, 1):
        md += [f"## {i}. {c['name']}  (`{c['id']}`)", c["definition"], "",
               f"- **Pro AI:** {c['pro']}", f"- **Con AI:** {c['con']}",
               f"- Merged from: {', '.join(c['absorbed_candidates']) or 'n/a'}", ""]
    (out / "codebook_draft.md").write_text("\n".join(md), encoding="utf-8")

    print(f"\n{len(cats)} categories drafted ({len(data.get('dropped', []))} candidates dropped).")
    print(f"Tokens: {in_tok:,} in, {out_tok:,} out (Nova Micro ~${in_tok / 1e6 * 0.035 + out_tok / 1e6 * 0.14:.4f}).")
    print(f"Wrote {out}\\codebook_draft.json and .md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
