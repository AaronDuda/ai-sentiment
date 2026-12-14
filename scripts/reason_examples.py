#!/usr/bin/env python3
"""Top videos, strongest comments and main topics for chosen codebook reasons.

Targets (the biggest reasons in the word-cloud figure):
  existential_risk          among critical (NO) comments
  capabilities_and_progress among supportive (YES) comments
  productivity_and_tools    among supportive (YES) comments

For each it writes, to ``<data folder>/reason_examples/``:
  <key>_videos.csv      videos ranked by how many comments cite the reason
  <key>_comments.csv    strongest comments (primary reason, confident, most liked)
  <key>_topics.csv      topic clusters of the free-form reason phrases
  summary.md            all of the above, readable

"Cites" = the reason is among the comment's (up to 3) assigned reasons, the same
counting as the report table. "Primary" = it is the first (most central) reason.
Topics cluster the free-form phrases of primary-reason comments with k-means on the
cached phrase embeddings (needs numpy only). Honours ``AI_SENTIMENT_OUT``.

Usage
-----
    uv run python scripts/reason_examples.py
    uv run python scripts/reason_examples.py --k 10 --top-videos 15 --top-comments 8
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / os.environ.get("AI_SENTIMENT_OUT", "output_classified")

TARGETS = [
    ("existential_risk", "NO", "Existential risk (critical comments)"),
    ("capabilities_and_progress", "YES", "Capabilities and progress (supportive comments)"),
    ("productivity_and_tools", "YES", "Productivity and everyday tools (supportive comments)"),
]


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def clean(text: str, limit: int = 600) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + " ..."


def kmeans(x: np.ndarray, w: np.ndarray, k: int, seed: int = 133, iters: int = 60):
    """Weighted spherical k-means (cosine) with k-means++ style seeding."""
    rng = np.random.default_rng(seed)
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
    centers = [x[rng.choice(len(x), p=w / w.sum())]]
    for _ in range(1, k):
        d = 1 - np.max(x @ np.array(centers).T, axis=1)
        p = np.maximum(d, 0) * w
        centers.append(x[rng.choice(len(x), p=p / p.sum())])
    c = np.array(centers)
    for _ in range(iters):
        lab = np.argmax(x @ c.T, axis=1)
        new = c.copy()
        for j in range(k):
            m = lab == j
            if m.any():
                v = (x[m] * w[m, None]).sum(axis=0)
                new[j] = v / max(np.linalg.norm(v), 1e-9)
        if np.allclose(new, c):
            break
        c = new
    lab = np.argmax(x @ c.T, axis=1)
    return lab, c, x


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--top-videos", type=int, default=12)
    ap.add_argument("--top-comments", type=int, default=8)
    ap.add_argument("--k", type=int, default=10, help="topic clusters per reason")
    ap.add_argument("--min-conf", type=float, default=0.9, help="min Jev confidence for strongest comments")
    ap.add_argument("--min-len", type=int, default=120, help="min characters for strongest comments")
    args = ap.parse_args(argv)

    out = DATA / "reason_examples"
    out.mkdir(parents=True, exist_ok=True)

    # 1. assignments -> which comments cite / primarily cite each target
    cites: dict[str, dict[str, dict]] = {t[0]: {} for t in TARGETS}
    for r in read_jsonl(DATA / "reason_codebook" / "assignments_v1.jsonl"):
        codes = [x["code"] for x in r["reasons"][:3]]
        for key, stance, _ in TARGETS:
            if r.get("jev_stance") == stance and key in codes:
                cites[key][r["record_id"]] = {
                    "primary": codes[0] == key,
                    "direction_ok": not r.get("direction_conflict"),
                    "phrase": r.get("phrase", ""),
                }
    need = set().union(*[set(v) for v in cites.values()])
    print("comments to look up:", len(need))

    # 2. comment text, likes, video (stream the big master once)
    info: dict[str, dict] = {}
    stance_per_video: Counter = Counter()
    for r in read_jsonl(DATA / "masters" / "comments_classified.jsonl"):
        if r.get("platform") != "youtube":
            continue
        jc = r.get("jev_category") or {}
        if jc.get("category") in ("YES", "NO"):
            stance_per_video[r["post_record_id"]] += 1
        if r["record_id"] in need:
            info[r["record_id"]] = {
                "body": r.get("body", ""),
                "likes": (r.get("engagement") or {}).get("likes") or 0,
                "replies": (r.get("engagement") or {}).get("replies") or 0,
                "video": r.get("post_record_id"),
                "date": (r.get("published_at") or "")[:10],
                "conf": jc.get("confidence") or 0.0,
                "depth": r.get("depth") or 0,
            }

    # 3. video metadata
    videos: dict[str, dict] = {}
    for r in read_jsonl(DATA / "masters" / "posts_classified.jsonl"):
        if r.get("platform") != "youtube":
            continue
        eng = r.get("engagement") or {}
        videos[r["record_id"]] = {
            "title": r.get("title") or "", "channel": r.get("author_name") or "",
            "url": r.get("url") or "", "views": eng.get("views") or 0,
            "published": (r.get("published_at") or "")[:10],
            "stance": (r.get("jev_category") or {}).get("category"),
        }

    # 4. phrases for topics
    phrases_of: dict[str, list[str]] = {}
    for r in read_jsonl(DATA / "reasons_phrases" / "comments_with_reason_phrases.jsonl"):
        if r["record_id"] in need:
            phrases_of[r["record_id"]] = [p for p in (r.get("reason_phrases") or []) if p]
    emb = json.load(open(DATA / "reasons_phrases" / "phrase_embeddings.json", encoding="utf-8"))

    md = ["# Reason deep dive: top videos, strongest comments, topics\n"]
    for key, stance, title in TARGETS:
        cset = cites[key]
        md.append(f"\n## {title}\n")
        md.append(f"{len(cset):,} comments cite this reason; "
                  f"{sum(1 for v in cset.values() if v['primary']):,} as their primary reason.\n")

        # videos
        per_video: Counter = Counter()
        likes_video: Counter = Counter()
        for rid in cset:
            i = info.get(rid)
            if i:
                per_video[i["video"]] += 1
                likes_video[i["video"]] += i["likes"]
        rows = []
        for vid, n in per_video.most_common():
            v = videos.get(vid, {})
            rows.append({"video_id": vid.replace("youtube_", ""), "citing_comments": n,
                         "stance_comments_on_video": stance_per_video[vid],
                         "share_of_video_stance_comments": round(n / max(stance_per_video[vid], 1), 3),
                         "title": v.get("title", ""), "channel": v.get("channel", ""),
                         "published": v.get("published", ""), "views": v.get("views", 0),
                         "video_stance": v.get("stance", "")})
        with (out / f"{key}_videos.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
        md.append(f"\n### Videos with the most comments citing it ({len(rows):,} videos in total)\n")
        md.append("| # | Comments | Of stance comments | Video | Channel | Year | Views |")
        md.append("|--:|--:|--:|---|---|--:|--:|")
        for n, r in enumerate(rows[:args.top_videos], 1):
            md.append(f"| {n} | {r['citing_comments']} | {r['share_of_video_stance_comments']:.0%} | "
                      f"{r['title'][:80]} | {r['channel'][:30]} | {r['published'][:4]} | {r['views']:,} |")
        top10 = sum(r["citing_comments"] for r in rows[:10]) / max(len(cset), 1)
        top100 = sum(r["citing_comments"] for r in rows[:100]) / max(len(cset), 1)
        md.append(f"\nTop 10 videos hold {top10:.0%} of these comments; top 100 hold {top100:.0%}.\n")

        # strongest comments
        cand = []
        for rid, v in cset.items():
            i = info.get(rid)
            if not i or not v["primary"] or not v["direction_ok"]:
                continue
            if i["conf"] < args.min_conf or len(i["body"]) < args.min_len:
                continue
            cand.append((i["likes"], i["conf"], rid, i))
        cand.sort(key=lambda t: (-t[0], -t[1]))
        with (out / f"{key}_comments.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["record_id", "likes", "replies", "confidence", "date", "video_title", "comment"])
            for likes, conf, rid, i in cand[:200]:
                w.writerow([rid, likes, i["replies"], conf, i["date"],
                            videos.get(i["video"], {}).get("title", ""), clean(i["body"], 2000)])
        md.append(f"\n### Strongest comments (primary reason, Jev confidence >= {args.min_conf}, "
                  f">= {args.min_len} characters, ranked by likes; {len(cand):,} qualify)\n")
        for likes, conf, rid, i in cand[:args.top_comments]:
            vt = videos.get(i["video"], {}).get("title", "")
            md.append(f"- **{likes:,} likes**, {i['date'][:4]}, on *{vt[:70]}*:  \n  \"{clean(i['body'])}\"")

        # topics
        counts: Counter = Counter()
        owner: dict[str, set] = defaultdict(set)
        for rid, v in cset.items():
            if v["primary"] and v["direction_ok"]:
                for p in phrases_of.get(rid, []):
                    if p in emb:
                        owner[p].add(rid)
        plist = sorted(owner)
        if len(plist) >= args.k:
            x = np.array([emb[p] for p in plist], dtype=np.float32)
            w = np.array([len(owner[p]) for p in plist], dtype=np.float64)
            lab, cent, xn = kmeans(x, w, args.k)
            md.append(f"\n### Topics (k-means on {len(plist):,} distinct phrases from "
                      f"{len(set().union(*owner.values())):,} primary-reason comments)\n")
            topic_rows = []
            order = sorted(range(args.k), key=lambda j: -len(set().union(*[owner[plist[t]] for t in np.where(lab == j)[0]] or [set()])))
            for j in order:
                idx = np.where(lab == j)[0]
                if not len(idx):
                    continue
                comments = set().union(*[owner[plist[t]] for t in idx])
                near = idx[np.argsort(-(xn[idx] @ cent[j]))][:4]
                common = sorted(idx, key=lambda t: -len(owner[plist[t]]))[:6]
                topic_rows.append({"topic": j, "comments": len(comments),
                                   "closest_phrases": " | ".join(plist[t] for t in near),
                                   "most_common_phrases": " | ".join(f"{plist[t]} ({len(owner[plist[t]])})" for t in common)})
            with (out / f"{key}_topics.csv").open("w", newline="", encoding="utf-8") as fh:
                w2 = csv.DictWriter(fh, fieldnames=list(topic_rows[0].keys()))
                w2.writeheader(); w2.writerows(topic_rows)
            md.append("| Comments | Closest phrases | Most common phrases |")
            md.append("|--:|---|---|")
            for t in topic_rows:
                md.append(f"| {t['comments']} | {t['closest_phrases']} | {t['most_common_phrases']} |")

    (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("wrote", out / "summary.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
