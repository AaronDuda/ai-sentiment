"""
Cluster reason PHRASES into a small, fixed number of understandable umbrella
buckets, plus one "other" bucket for niche/outlier phrases.

Design (per the spec: at most 20 real buckets + 1 "other"; shared across posts
and comments; human-editable labels):

  1. Load cached phrase embeddings (embed_phrases.py).
  2. K-means (K=20 by default) over the pooled post+comment phrase vectors.
     Deterministic: fixed seed + k-means++ init, numpy only (scipy/sklearn are
     blocked in this environment).
  3. "other" bucket: any phrase whose cosine similarity to its assigned cluster
     center is below OUTLIER_SIM is reassigned to "other" (niche/weak fit).
  4. Label each real cluster with ONE cheap Nova call over its most-central
     phrases -> a short human-readable title. Labels are written to a separate
     file so a human can edit them without touching membership.

Outputs (output_classified/reasons_phrases/):
  phrase_cluster_labels.json  {cluster_id: "Editable Label"}   <-- edit this
  phrase_umbrellas.json       {label: [member phrases ...]}
  phrase_umbrellas.csv        label,member_count,sample_members
  phrase_to_cluster.json      {phrase: cluster_id}             (for record mapping)

Usage:
    python cluster_phrases.py [--k 20] [--outlier-sim 0.15] [--seed 42]
"""

import argparse
import csv
import json
import time
from pathlib import Path
import os

import numpy as np

ROOT = Path(__file__).resolve().parent
PHRASES_DIR = ROOT / os.environ.get("AI_SENTIMENT_OUT", "output_classified") / "reasons_phrases"
CACHE = PHRASES_DIR / "phrase_embeddings.json"

LABELS_OUT = PHRASES_DIR / "phrase_cluster_labels.json"
UMBRELLAS_JSON = PHRASES_DIR / "phrase_umbrellas.json"
UMBRELLAS_CSV = PHRASES_DIR / "phrase_umbrellas.csv"
PHRASE_MAP = PHRASES_DIR / "phrase_to_cluster.json"

SIDECARS = [PHRASES_DIR / "posts.reason_phrases.jsonl",
            PHRASES_DIR / "comments.reason_phrases.jsonl"]

OTHER_LABEL = "Other / niche"


def sidecar_phrases():
    """Distinct phrases in the phrase sidecars (mirrors embed_phrases.all_phrases)."""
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
    return phrases
EMBED_MODEL = "amazon.titan-embed-text-v2:0"


# --------------------------------------------------------------------------- #
# K-means (numpy only, deterministic)
# --------------------------------------------------------------------------- #
def kmeans(mat, k, seed, iters=100):
    rng = np.random.default_rng(seed)
    n = mat.shape[0]
    # k-means++ initialization
    centers = np.empty((k, mat.shape[1]), dtype=mat.dtype)
    first = rng.integers(n)
    centers[0] = mat[first]
    closest = 1.0 - mat @ centers[0]          # cosine distance (vectors unit-norm)
    for c in range(1, k):
        probs = np.clip(closest, 0, None)
        total = probs.sum()
        if total <= 0:
            idx = rng.integers(n)
        else:
            idx = rng.choice(n, p=probs / total)
        centers[c] = mat[idx]
        d = 1.0 - mat @ centers[c]
        closest = np.minimum(closest, d)

    labels = np.zeros(n, dtype=np.int64)
    for _ in range(iters):
        sims = mat @ centers.T                # cosine similarity (unit vectors)
        new_labels = sims.argmax(axis=1)
        if np.array_equal(new_labels, labels) and _ > 0:
            labels = new_labels
            break
        labels = new_labels
        for c in range(k):
            members = mat[labels == c]
            if len(members) == 0:
                # reseed empty cluster to the worst-fit point (deterministic)
                worst = sims.max(axis=1).argmin()
                centers[c] = mat[worst]
            else:
                v = members.mean(axis=0)
                nrm = np.linalg.norm(v)
                centers[c] = v / nrm if nrm > 0 else v
    return labels, centers


# --------------------------------------------------------------------------- #
# LLM labeling
# --------------------------------------------------------------------------- #
def load_env():
    env = {}
    with open(ROOT / ".env", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                kk, vv = line.split("=", 1)
                env[kk.strip()] = vv.strip()
    return env


def make_client(env):
    import boto3
    from botocore.config import Config as BotoConfig
    cfg = BotoConfig(retries={"max_attempts": 3, "mode": "standard"},
                     read_timeout=30, connect_timeout=10)
    sess = boto3.Session(
        aws_access_key_id=env["BEDROCK_ACCESS_KEY_ID"],
        aws_secret_access_key=env["BEDROCK_SECRET_ACCESS_KEY"],
        region_name=env["AWS_REGION"],
    )
    return sess.client("bedrock-runtime", config=cfg)


def label_cluster(client, model, sample_phrases):
    prompt = (
        "These short phrases are reasons people hold an opinion about AI. "
        "They belong to ONE theme. Give a concise, human-readable category "
        "name of 2-4 words (Title Case) that captures the common theme. "
        "Reply with ONLY the category name, nothing else.\n\nPhrases:\n- "
        + "\n- ".join(sample_phrases)
    )
    resp = client.converse(
        modelId=model,
        messages=[{"role": "user", "content": [{"text": prompt}]}],
        inferenceConfig={"maxTokens": 20, "temperature": 0},
    )
    name = resp["output"]["message"]["content"][0]["text"].strip()
    name = name.splitlines()[0].strip().strip('"').strip()
    return name or "Unnamed"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=20, help="number of real buckets (max)")
    ap.add_argument("--outlier-sim", type=float, default=0.15,
                    help="phrases below this cosine sim to their center -> 'other'")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if not CACHE.exists():
        raise SystemExit(f"Missing {CACHE}. Run embed_phrases.py first.")
    emb = json.loads(CACHE.read_text(encoding="utf-8"))
    # Cluster only phrases present in this folder's sidecars (the cache can hold extra
    # phrases, e.g. when it was copied from a larger build), same rule as embed_phrases.py.
    present = sidecar_phrases()
    missing = [p for p in present if p not in emb]
    if missing:
        raise SystemExit(f"{len(missing)} phrases have no embedding yet. Run embed_phrases.py first.")
    phrases = sorted(present) if present else sorted(emb)
    if present and len(present) < len(emb):
        print(f"using {len(phrases)} of {len(emb)} cached phrases (the rest are not in this folder's sidecars)")
    mat = np.array([emb[p] for p in phrases], dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    mat = mat / norms
    print(f"clustering {len(phrases)} phrases into k={args.k} (+other) ...")

    labels, centers = kmeans(mat, args.k, args.seed)
    sims = (mat * centers[labels]).sum(axis=1)   # each phrase's sim to its center

    # outlier -> other
    cluster_of = {}
    for i, p in enumerate(phrases):
        cluster_of[p] = int(labels[i]) if sims[i] >= args.outlier_sim else -1
    n_other = sum(1 for v in cluster_of.values() if v == -1)
    print(f"  assigned to 'other': {n_other} / {len(phrases)}")

    # members per cluster, ordered by centrality (sim desc)
    members = {c: [] for c in range(args.k)}
    for i, p in enumerate(phrases):
        if cluster_of[p] != -1:
            members[cluster_of[p]].append((sims[i], p))
    for c in members:
        members[c].sort(key=lambda t: -t[0])

    # label each non-empty cluster
    env = load_env()
    model = env["BEDROCK_MODEL_ID"]
    client = make_client(env)
    labels_map = {}
    t0 = time.time()
    for c in range(args.k):
        if not members[c]:
            labels_map[str(c)] = f"(empty cluster {c})"
            continue
        sample = [p for _, p in members[c][:15]]
        labels_map[str(c)] = label_cluster(client, model, sample)
        print(f"  cluster {c} ({len(members[c])}): {labels_map[str(c)]}")
    labels_map["-1"] = OTHER_LABEL
    print(f"labeled in {time.time() - t0:.1f}s")

    # write outputs
    LABELS_OUT.write_text(json.dumps(labels_map, ensure_ascii=False, indent=1),
                          encoding="utf-8")

    umbrellas = {}
    for c in range(args.k):
        if members[c]:
            umbrellas[labels_map[str(c)]] = [p for _, p in members[c]]
    other = sorted(p for p, v in cluster_of.items() if v == -1)
    if other:
        umbrellas[OTHER_LABEL] = other
    UMBRELLAS_JSON.write_text(json.dumps(umbrellas, ensure_ascii=False, indent=1),
                              encoding="utf-8")

    with open(UMBRELLAS_CSV, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cluster_id", "label", "member_count", "sample_members"])
        for c in range(args.k):
            if members[c]:
                mem = [p for _, p in members[c]]
                w.writerow([c, labels_map[str(c)], len(mem), "; ".join(mem[:8])])
        if other:
            w.writerow([-1, OTHER_LABEL, len(other), "; ".join(other[:8])])

    PHRASE_MAP.write_text(json.dumps(cluster_of, ensure_ascii=False),
                          encoding="utf-8")

    print(f"\nwrote:\n  {LABELS_OUT.name} (edit labels here)\n  {UMBRELLAS_JSON.name}"
          f"\n  {UMBRELLAS_CSV.name}\n  {PHRASE_MAP.name}")
    print(f"real buckets: {sum(1 for c in range(args.k) if members[c])}  + other({len(other)})")


if __name__ == "__main__":
    main()
