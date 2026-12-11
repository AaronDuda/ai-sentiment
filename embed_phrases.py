"""
Embed every distinct reason PHRASE via Amazon Titan Text Embeddings v2 and
cache the vectors. Run once; clustering reads the cache.

Reads (phrase sidecars produced by extract_reasons.py --mode phrases):
  output_classified/reasons_phrases/{posts,comments}.reason_phrases.jsonl
Writes:
  output_classified/reasons_phrases/phrase_embeddings.json
      { phrase: [float, ...], ... }  (union of post+comment phrases)

Config from .env: AWS_REGION, BEDROCK_ACCESS_KEY_ID, BEDROCK_SECRET_ACCESS_KEY.
"""

import json
import time
from pathlib import Path
import os

import boto3
from botocore.config import Config as BotoConfig
from botocore.exceptions import ClientError

ROOT = Path(__file__).resolve().parent
PHRASES_DIR = ROOT / os.environ.get("AI_SENTIMENT_OUT", "output_classified") / "reasons_phrases"
SIDECARS = [PHRASES_DIR / "posts.reason_phrases.jsonl",
            PHRASES_DIR / "comments.reason_phrases.jsonl"]
CACHE = PHRASES_DIR / "phrase_embeddings.json"
EMBED_MODEL = "amazon.titan-embed-text-v2:0"
EMBED_DIM = 256


def load_env():
    env = {}
    with open(ROOT / ".env", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip()
    return env


def all_phrases():
    phrases = set()
    for path in SIDECARS:
        if not path.exists():
            continue
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                for p in json.loads(line).get("reasons") or []:
                    p = p.strip()
                    if p and p not in ("error", "unclear"):
                        phrases.add(p)
    return sorted(phrases)


def make_client(env):
    cfg = BotoConfig(retries={"max_attempts": 3, "mode": "standard"},
                     read_timeout=30, connect_timeout=10)
    sess = boto3.Session(
        aws_access_key_id=env["BEDROCK_ACCESS_KEY_ID"],
        aws_secret_access_key=env["BEDROCK_SECRET_ACCESS_KEY"],
        region_name=env["AWS_REGION"],
    )
    return sess.client("bedrock-runtime", config=cfg)


def embed_one(client, text):
    body = json.dumps({"inputText": text, "dimensions": EMBED_DIM, "normalize": True})
    for attempt in range(6):
        try:
            resp = client.invoke_model(modelId=EMBED_MODEL, body=body)
            return json.loads(resp["body"].read())["embedding"]
        except ClientError as e:
            code = e.response.get("Error", {}).get("Code", "")
            if code in ("ThrottlingException", "TooManyRequestsException") and attempt < 5:
                time.sleep(min(2 ** attempt, 20))
                continue
            raise


def main():
    env = load_env()
    client = make_client(env)
    phrases = all_phrases()
    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    todo = [p for p in phrases if p not in cache]
    print(f"phrases total={len(phrases)} cached={len(cache)} to-embed={len(todo)}")

    t0 = time.time()
    for i, p in enumerate(todo, 1):
        cache[p] = embed_one(client, p)
        if i % 200 == 0 or i == len(todo):
            CACHE.write_text(json.dumps(cache), encoding="utf-8")
            print(f"  embedded {i}/{len(todo)} ({i / max(time.time() - t0, 1e-6):.1f}/s)")

    CACHE.write_text(json.dumps(cache), encoding="utf-8")
    print(f"done. cache has {len(cache)} vectors -> {CACHE}")


if __name__ == "__main__":
    main()
