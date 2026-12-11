"""
Reasons-extraction harness.

Orchestrates cheap Bedrock (Amazon Nova Micro) workers to attach a `reasons`
array -- single-word drivers of the author's AI opinion -- to each non-NA
post/comment record.

Pipeline:
  minimized input (record_id, category, text[, post context])
    -> batched -> Bedrock Converse (parallel workers, retries)
    -> strict JSON {record_id: [reasons]} per batch
    -> appended incrementally to a resumable sidecar store (*.reasons.jsonl)

The sidecar is keyed by record_id; re-running skips already-done records, so
the job is safely interruptible. Merge-back into full original records is a
separate step (merge_reasons.py).

Usage:
    python extract_reasons.py posts     [--limit N] [--batch-size 20] [--workers 6]
    python extract_reasons.py comments  [--limit N] [--batch-size 20] [--workers 6]

Config is read from .env: AWS_REGION, BEDROCK_MODEL_ID,
BEDROCK_ACCESS_KEY_ID, BEDROCK_SECRET_ACCESS_KEY.
"""

import argparse
import json
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import os

import boto3
from botocore.config import Config as BotoConfig
from botocore.exceptions import ClientError

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / os.environ.get("AI_SENTIMENT_OUT", "output_classified")
LLM_INPUT_DIR = OUT_DIR / "llm_input"
WORDS_DIR = OUT_DIR / "reasons_words"
PHRASES_DIR = OUT_DIR / "reasons_phrases"
WORDS_DIR.mkdir(parents=True, exist_ok=True)
PHRASES_DIR.mkdir(parents=True, exist_ok=True)

INPUTS = {
    "posts": LLM_INPUT_DIR / "posts_llm_input.jsonl",
    "comments": LLM_INPUT_DIR / "comments_llm_input.jsonl",
}
# Sidecar output path per (kind, mode). "words" = single-word reasons (original),
# "phrases" = short descriptive phrases. Kept in separate files so both
# approaches can coexist and be compared.
SIDECARS = {
    ("posts", "words"): WORDS_DIR / "posts.reasons.jsonl",
    ("comments", "words"): WORDS_DIR / "comments.reasons.jsonl",
    ("posts", "phrases"): PHRASES_DIR / "posts.reason_phrases.jsonl",
    ("comments", "phrases"): PHRASES_DIR / "comments.reason_phrases.jsonl",
}

# ---------------------------------------------------------------------------
# Reasons are generated FREE-FORM: the model emits organic single-word reasons
# grounded in the text, with no imposed vocabulary. Consolidating / merging
# near-synonyms into canonical categories is a separate, data-driven step run
# AFTER generation (see analyze_reasons.py / merge step), once the real
# distribution of words is visible. This avoids biasing the output toward our
# assumptions about what reasons "should" exist.
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You label short texts with the REASONS the author holds their opinion "
    "about artificial intelligence. You are precise and terse. You only ever "
    "output valid JSON."
)

_HEADER = """You are given a batch of items. Each item has an id, a classified opinion \
category about AI, and the text (for comments, also the parent post's title/snippet for context).

Categories mean: YES=positive about AI, NO=negative, DEPENDS=conditionally positive, \
UNSURE=talks about AI but author is undecided.
"""

_WORDS = _HEADER + """
For EACH item, output an array of 1-4 single-word REASONS that explain WHY the author holds \
that opinion -- the specific topics or concerns driving their stance.

Rules:
- Each reason is ONE lowercase English word: no spaces, no punctuation, no phrases.
- Pick the most specific word that captures the concern (e.g. "jobs", "privacy", \
"creativity", "accuracy", "regulation", "hype", "safety", "cost", "healthcare"). \
Use the author's own framing where possible.
- Avoid vague filler words that carry no signal: do NOT use "technology", "ai", "future", \
"impact", "human", "thing", or the opinion category itself.
- 1-4 reasons per item, ordered most to least relevant. No duplicate words within an item.
- Infer the underlying concern even if not stated verbatim. "AI replacing designers" -> \
"jobs","automation"; "AI in medicine" -> "healthcare"; "models make things up" -> "accuracy".
- Return ["unclear"] ONLY when the text is empty or pure spam/links with no substantive AI \
content. If there is ANY substantive content, pick real reasons.

Output ONLY a JSON object mapping each id to its array of reason words, e.g.:
{"id1": ["jobs", "automation"], "id2": ["hype"]}
No prose, no code fences, just the JSON object."""

_PHRASES = _HEADER + """
For EACH item, output an array of 1-4 SHORT PHRASES that accurately capture the author's \
position -- the specific reasons or concerns behind their stance on AI.

Rules:
- Each phrase is a concise noun phrase of about 2-6 words that states ONE distinct reason, \
e.g. "fear of job loss", "improves medical diagnosis", "distrust of big tech", \
"concerns about data privacy", "excitement about productivity gains".
- Write phrases in lowercase (except proper nouns). No trailing punctuation.
- Capture the author's actual point, not a generic topic label. Prefer the author's own \
framing. Each phrase should stand on its own as a readable reason.
- 1-4 phrases per item, ordered most to least central. No duplicate or near-duplicate phrases.
- Infer the underlying reason even if not stated verbatim, but stay faithful to the text.
- Return ["unclear"] ONLY when the text is empty or pure spam/links with no substantive AI \
content. If there is ANY substantive content, give real phrases.

Output ONLY a JSON object mapping each id to its array of phrase strings, e.g.:
{"id1": ["fear of job loss", "automation replacing workers"], "id2": ["overhyped marketing"]}
No prose, no code fences, just the JSON object."""

TASK_INSTRUCTIONS = {"words": _WORDS, "phrases": _PHRASES}


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
def load_env():
    env = {}
    env_path = ROOT / ".env"
    with open(env_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip()
    required = ["AWS_REGION", "BEDROCK_MODEL_ID",
                "BEDROCK_ACCESS_KEY_ID", "BEDROCK_SECRET_ACCESS_KEY"]
    missing = [k for k in required if not env.get(k)]
    if missing:
        sys.exit(f"Missing required .env keys: {missing}")
    return env


def make_client(env):
    cfg = BotoConfig(retries={"max_attempts": 2, "mode": "standard"},
                     read_timeout=60, connect_timeout=10)
    session = boto3.Session(
        aws_access_key_id=env["BEDROCK_ACCESS_KEY_ID"],
        aws_secret_access_key=env["BEDROCK_SECRET_ACCESS_KEY"],
        region_name=env["AWS_REGION"],
    )
    return session.client("bedrock-runtime", config=cfg)


# ---------------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------------
def iter_jsonl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_done_ids(sidecar):
    """Return record_ids that completed SUCCESSFULLY. Error-marked records are
    treated as not-done so a re-run retries them."""
    done = set()
    if sidecar.exists():
        for rec in iter_jsonl(sidecar):
            if rec.get("reasons") != ["error"]:
                done.add(rec["record_id"])
    return done


def render_item(rec):
    """Compact per-item text sent to the model."""
    if "post" in rec:  # comment
        p = rec.get("post") or {}
        ctx = p.get("title") or ""
        snip = p.get("body_snippet") or ""
        post_ctx = f"{ctx} {snip}".strip()
        return {
            "id": rec["record_id"],
            "category": rec["category"],
            "post_context": post_ctx[:300],
            "text": rec.get("body") or "",
        }
    # post
    title = rec.get("title") or ""
    body = rec.get("body") or ""
    return {
        "id": rec["record_id"],
        "category": rec["category"],
        "text": (f"{title}\n{body}").strip(),
    }


def build_user_message(batch_items, mode):
    payload = json.dumps(batch_items, ensure_ascii=False)
    return f"{TASK_INSTRUCTIONS[mode]}\n\nITEMS:\n{payload}"


def parse_model_json(text):
    """Model should return a bare JSON object. Be tolerant of code fences."""
    t = text.strip()
    if t.startswith("```"):
        t = t.strip("`")
        nl = t.find("{")
        if nl != -1:
            t = t[nl:]
    start = t.find("{")
    if start == -1:
        raise ValueError("no JSON object in model output")
    end = t.rfind("}")
    if end != -1:
        try:
            return json.loads(t[start:end + 1])
        except json.JSONDecodeError:
            pass
    # Salvage: output was likely truncated. Extract complete "id": [..] pairs.
    salvaged = {}
    for m in re.finditer(r'"([^"]+)"\s*:\s*(\[[^\]]*\])', t[start:]):
        try:
            salvaged[m.group(1)] = json.loads(m.group(2))
        except json.JSONDecodeError:
            continue
    if salvaged:
        return salvaged
    raise ValueError("no JSON object in model output")


def _normalize_word(w):
    """Single lowercase alpha token."""
    w = w.strip().lower().replace(" ", "")
    return "".join(ch for ch in w if ch.isalpha())


def _normalize_phrase(w):
    """Trimmed, lowercased, whitespace-collapsed phrase; strip trailing punct."""
    w = " ".join(w.strip().lower().split())
    return w.strip(" .,;:!?-")


def normalize_reasons(val, mode):
    if not isinstance(val, list):
        return ["unclear"]
    norm = _normalize_word if mode == "words" else _normalize_phrase
    out = []
    for w in val:
        if not isinstance(w, str):
            continue
        w = norm(w)
        if not w:
            continue
        if w not in out:
            out.append(w)
        if len(out) >= 4:
            break
    # Drop sentinels when real reasons are present; keep alone otherwise.
    real = [w for w in out if w not in ("unclear", "error")]
    if real:
        return real[:4]
    return out[:1] or ["unclear"]


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------
class Harness:
    def __init__(self, env, batch_size, workers, temperature=0.0, mode="words"):
        self.env = env
        self.model = env["BEDROCK_MODEL_ID"]
        self.batch_size = batch_size
        self.workers = workers
        self.temperature = temperature
        self.mode = mode
        # Phrases produce longer output than single words; give more headroom.
        self.max_tokens = 3000 if mode == "phrases" else 2000
        self._local = threading.local()
        self._write_lock = threading.Lock()
        self.stats = {"batches": 0, "records": 0, "in_tok": 0, "out_tok": 0,
                      "errors": 0, "throttles": 0, "throttle_giveup": 0}

    def client(self):
        if not hasattr(self._local, "c"):
            self._local.c = make_client(self.env)
        return self._local.c

    def call_batch(self, batch):
        items = [render_item(r) for r in batch]
        user_msg = build_user_message(items, self.mode)
        attempts = 8
        for i in range(attempts):
            try:
                resp = self.client().converse(
                    modelId=self.model,
                    system=[{"text": SYSTEM_PROMPT}],
                    messages=[{"role": "user", "content": [{"text": user_msg}]}],
                    inferenceConfig={"maxTokens": self.max_tokens,
                                     "temperature": self.temperature, "topP": 0.9},
                )
                text = resp["output"]["message"]["content"][0]["text"]
                usage = resp.get("usage", {})
                mapping = parse_model_json(text)
                results = {}
                for rec in batch:
                    rid = rec["record_id"]
                    if rid in mapping:
                        results[rid] = normalize_reasons(mapping.get(rid), self.mode)
                # If some records are missing (e.g. truncated output) and we have
                # retries left, retry to fill them instead of losing the batch.
                missing_now = [r for r in batch if r["record_id"] not in results]
                if missing_now and i < attempts - 1:
                    time.sleep(0.5 + random.uniform(0, 0.5))
                    continue
                for rec in missing_now:  # last attempt: mark leftovers
                    results[rec["record_id"]] = ["error"]
                return results, usage.get("inputTokens", 0), usage.get("outputTokens", 0)
            except ClientError as e:
                code = e.response.get("Error", {}).get("Code", "")
                throttled = code in ("ThrottlingException", "TooManyRequestsException",
                                     "ServiceUnavailableException", "ModelTimeoutException")
                if i == attempts - 1:
                    with self._write_lock:
                        self.stats["throttle_giveup"] += 1 if throttled else 0
                    return ({r["record_id"]: ["error"] for r in batch}, 0, 0)
                # Throttling: long backoff w/ jitter. Other errors: short backoff.
                if throttled:
                    delay = min(5 * (2 ** i), 90) + random.uniform(0, 5)
                    with self._write_lock:
                        self.stats["throttles"] += 1
                else:
                    delay = min(2 ** i, 15) + random.uniform(0, 1)
                time.sleep(delay)
            except (ValueError, KeyError, json.JSONDecodeError):
                if i == attempts - 1:
                    return ({r["record_id"]: ["error"] for r in batch}, 0, 0)
                time.sleep(1 + random.uniform(0, 1))

    def run(self, kind, limit=None):
        src = INPUTS[kind]
        sidecar = SIDECARS[(kind, self.mode)]
        done = load_done_ids(sidecar)
        todo = [r for r in iter_jsonl(src) if r["record_id"] not in done]
        if limit:
            todo = todo[:limit]
        total = len(todo)
        print(f"[{kind}] already done: {len(done)} | to process: {total} "
              f"| batch={self.batch_size} workers={self.workers}")
        if total == 0:
            print("  nothing to do.")
            return

        batches = [todo[i:i + self.batch_size] for i in range(0, total, self.batch_size)]
        t0 = time.time()
        with open(sidecar, "a", encoding="utf-8") as out, \
                ThreadPoolExecutor(max_workers=self.workers) as ex:
            futs = {ex.submit(self.call_batch, b): b for b in batches}
            for fut in as_completed(futs):
                results, intok, outtok = fut.result()
                with self._write_lock:
                    for rid, reasons in results.items():
                        out.write(json.dumps({"record_id": rid, "reasons": reasons},
                                             ensure_ascii=False) + "\n")
                    out.flush()
                    self.stats["batches"] += 1
                    self.stats["records"] += len(results)
                    self.stats["in_tok"] += intok
                    self.stats["out_tok"] += outtok
                    self.stats["errors"] += sum(1 for v in results.values() if v == ["error"])
                    done_n = self.stats["records"]
                    if self.stats["batches"] % 5 == 0 or done_n >= total:
                        rate = done_n / max(time.time() - t0, 1e-6)
                        print(f"  {done_n}/{total} records "
                              f"({rate:.1f}/s) in_tok={self.stats['in_tok']} "
                              f"out_tok={self.stats['out_tok']} errors={self.stats['errors']} "
                              f"throttles={self.stats['throttles']}")

        dt = time.time() - t0
        # Cost estimate for Nova Micro (approx): $0.035 / 1M in, $0.14 / 1M out
        cost = self.stats["in_tok"] / 1e6 * 0.035 + self.stats["out_tok"] / 1e6 * 0.14
        print(f"[{kind}] done in {dt:.1f}s | records={self.stats['records']} "
              f"errors={self.stats['errors']} | tokens in={self.stats['in_tok']} "
              f"out={self.stats['out_tok']} | est. cost ~${cost:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["posts", "comments"])
    ap.add_argument("--mode", choices=["words", "phrases"], default="words",
                    help="'words' = single-word reasons (original); "
                         "'phrases' = short descriptive phrases. Separate "
                         "output files per mode.")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=20)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--temperature", type=float, default=0.0,
                    help="Sampling temperature. Use >0 for retry sweeps so "
                         "deterministic failures get a different draw.")
    args = ap.parse_args()

    env = load_env()
    Harness(env, args.batch_size, args.workers,
            temperature=args.temperature, mode=args.mode).run(args.kind, args.limit)


if __name__ == "__main__":
    main()
