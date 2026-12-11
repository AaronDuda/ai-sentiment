"""
Semantic clustering of reason labels into umbrella categories, using cached
Titan embeddings. Deterministic; no weighting. We only record which member
words fall under each umbrella.

Method:
  1. Load cached embeddings (embed_reasons.py) for the labels in each kind's
     *_reason_counts.csv.
  2. Normalize vectors; compute cosine similarity.
  3. Single-linkage agglomerative merge: union any pair with cosine similarity
     >= THRESHOLD (union-find, transitive). Higher threshold = tighter/more
     clusters. Tune by inspection.
  4. Each cluster -> an umbrella. Umbrella NAME is chosen by a neutral,
     frequency-free rule: shortest member, ties broken alphabetically.

Outputs (per kind):
  output_classified/{kind}_reason_umbrellas.json  { umbrella: [members...] }
  output_classified/{kind}_reason_umbrellas.csv    umbrella,member_count,members

Usage:
    python merge_reason_categories.py [--threshold 0.62]

Note: single-linkage can "chain" (A~B, B~C pull A and C together even if A and
C are not directly similar). Raise the threshold if clusters drift.
"""

import argparse
import csv
import json
from pathlib import Path
import os

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / os.environ.get("AI_SENTIMENT_OUT", "output_classified")
WORDS_DIR = OUT_DIR / "reasons_words"
CACHE = WORDS_DIR / "reason_embeddings.json"

COUNT_FILES = {
    "posts": WORDS_DIR / "posts_reason_counts.csv",
    "comments": WORDS_DIR / "comments_reason_counts.csv",
}


class UnionFind:
    def __init__(self, items):
        self.parent = {x: x for x in items}

    def find(self, x):
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if rb < ra:          # deterministic: smaller string is parent
                ra, rb = rb, ra
            self.parent[rb] = ra


def load_labels(path):
    labels = []
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cat = row["category"].strip()
            if cat:
                labels.append(cat)
    return labels


def pick_umbrella(members):
    """Frequency-free: shortest word, then alphabetical."""
    return sorted(members, key=lambda w: (len(w), w))[0]


def cluster(labels, embeddings, threshold):
    # keep only labels we have vectors for, in a stable sorted order
    labels = sorted(set(l for l in labels if l in embeddings))
    mat = np.array([embeddings[l] for l in labels], dtype=np.float32)
    # normalize rows (Titan v2 is already normalized, but be safe)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    mat = mat / norms

    sim = mat @ mat.T                      # cosine similarity matrix
    uf = UnionFind(labels)
    n = len(labels)
    # union all pairs above threshold (upper triangle)
    for i in range(n):
        row = sim[i]
        js = np.where(row[i + 1:] >= threshold)[0]
        for off in js:
            uf.union(labels[i], labels[i + 1 + off])

    clusters = {}
    for lab in labels:
        clusters.setdefault(uf.find(lab), set()).add(lab)

    umbrellas = {}
    for members in clusters.values():
        umbrellas[pick_umbrella(members)] = sorted(members)
    return umbrellas


def run(kind, embeddings, threshold):
    labels = load_labels(COUNT_FILES[kind])
    umbrellas = sorted(cluster(labels, embeddings, threshold).items())

    json_path = WORDS_DIR / f"{kind}_reason_umbrellas.json"
    csv_path = WORDS_DIR / f"{kind}_reason_umbrellas.csv"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(dict(umbrellas), f, ensure_ascii=False, indent=1)
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["umbrella", "member_count", "members"])
        for umbrella, members in umbrellas:
            w.writerow([umbrella, len(members), ";".join(members)])

    multi = sum(1 for _, m in umbrellas if len(m) > 1)
    print(f"[{kind}] labels={len(labels)} umbrellas={len(umbrellas)} "
          f"(multi-word={multi}) thr={threshold} -> {json_path.name}, {csv_path.name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=float, default=0.66,
                    help="cosine similarity cutoff for merging (0-1). 0.66 is "
                         "tuned to avoid single-linkage chaining; lower merges "
                         "more aggressively but risks junk 'chain' clusters.")
    args = ap.parse_args()

    if not CACHE.exists():
        raise SystemExit(f"Embedding cache missing: {CACHE}. Run embed_reasons.py first.")
    embeddings = json.loads(CACHE.read_text(encoding="utf-8"))

    for kind in ("posts", "comments"):
        run(kind, embeddings, args.threshold)


if __name__ == "__main__":
    main()
