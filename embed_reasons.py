"""
Embed every distinct reason label via Amazon Titan Text Embeddings v2 (Bedrock)
and cache the vectors to disk. Run once; clustering then reads the cache so
re-clustering at different thresholds is instant and free.

Reads:
  output_classified/{posts,comments}_reason_counts.csv   (label lists)
Writes:
  output_classified/reason_embeddings.json
      { label: [float, ...], ... }   (union of post+comment labels, cached)

Config from .env: AWS_REGION, BEDROCK_ACCESS_KEY_ID, BEDROCK_SECRET_ACCESS_KEY.
Embedding model is fixed to amazon.titan-embed-text-v2:0.
"""

import csv
import json
import time
from pathlib import Path
import os

import boto3
from botocore.config import Config as BotoConfig
from botocore.exceptions import ClientError

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / os.environ.get("AI_SENTIMENT_OUT", "output_classified")
WORDS_DIR = OUT_DIR / "reasons_words"
COUNT_FILES = [WORDS_DIR / "posts_reason_counts.csv",
               WORDS_DIR / "comments_reason_counts.csv"]
CACHE = WORDS_DIR / "reason_embeddings.json"
EMBED_MODEL = "amazon.titan-embed-text-v2:0"
EMBED_DIM = 256  # v2 supports 256/512/1024; 256 is plenty for short words


def load_env():
    env = {}
    with open(ROOT / ".env", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip()
    return env


def all_labels():
    labels = set()
    for path in COUNT_FILES:
        with open(path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                cat = row["category"].strip()
                if cat:
                    labels.add(cat)
    return sorted(labels)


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
    body = json.dumps({"inputText": text, "dimensions": EMBED_DIM,
                       "normalize": True})
    for attempt in range(6):
        try:
            resp = client.invoke_model(modelId=EMBED_MODEL, body=body)
            payload = json.loads(resp["body"].read())
            return payload["embedding"]
        except ClientError as e:
            code = e.response.get("Error", {}).get("Code", "")
            if code in ("ThrottlingException", "TooManyRequestsException") and attempt < 5:
                time.sleep(min(2 ** attempt, 20))
                continue
            raise


def main():
    env = load_env()
    client = make_client(env)
    labels = all_labels()

    cache = {}
    if CACHE.exists():
        cache = json.loads(CACHE.read_text(encoding="utf-8"))
    todo = [l for l in labels if l not in cache]
    print(f"labels total={len(labels)} cached={len(cache)} to-embed={len(todo)}")

    t0 = time.time()
    for i, label in enumerate(todo, 1):
        cache[label] = embed_one(client, label)
        if i % 200 == 0 or i == len(todo):
            CACHE.write_text(json.dumps(cache), encoding="utf-8")  # checkpoint
            rate = i / max(time.time() - t0, 1e-6)
            print(f"  embedded {i}/{len(todo)} ({rate:.1f}/s)")

    CACHE.write_text(json.dumps(cache), encoding="utf-8")
    print(f"done. cache has {len(cache)} vectors -> {CACHE.name}")


if __name__ == "__main__":
    main()
