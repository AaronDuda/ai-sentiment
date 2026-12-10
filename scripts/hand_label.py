#!/usr/bin/env python3
"""Hand-label a sample of comments in the browser and score Jev against it.

Three steps, one script, standard library only.

1. Draw a sample (once; share ``sample.jsonl`` so teammates label the same rows)::

       python scripts/hand_label.py sample
       python scripts/hand_label.py sample --quota YES=30,NO=30,DEPENDS=30,UNSURE=30,NOT_APPLICABLE=30
       python scripts/hand_label.py sample --max-conf 0.6     # only low-confidence rows

   The sample is stratified by Jev's label, so rare categories (UNSURE,
   DEPENDS) get enough rows to measure. Rows are shuffled so you don't label
   one category in a block.

2. Label them (opens http://127.0.0.1:8765)::

       python scripts/hand_label.py serve --labeler aaron

   Jev's answer is never sent to the browser, so it can't bias you. Keys:
   1 YES, 2 NO, 3 DEPENDS, 4 UNSURE, 5 NOT_APPLICABLE, S skip, Z undo.
   Labels are saved after every click to ``labels_<name>.jsonl`` and you can
   quit and resume at any time.

3. Score Jev::

       python scripts/hand_label.py report

   Accuracy, a confusion matrix, per-category precision, accuracy by
   confidence band, and Cohen's kappa (Jev vs you, and between labelers when
   more than one labels_*.jsonl exists).

Review mode (``serve --mode review``)
--------------------------------------
Jev's label and confidence are shown and you only judge whether it is a
reasonable reading: REASONABLE / BORDERLINE / NOT_REASONABLE (keys 1/2/3).
Saved to ``reviews_<name>.jsonl``; ``report`` then prints how often Jev is
judged reasonable, overall, per Jev label and per confidence band.

Files live in ``output_classified/handlabel/`` (override with ``--dir``).

Transcript check (``sample --sidecar comments|posts``)
------------------------------------------------------
Scores the labels from ``classify_posts_transcript_jev.py`` /
``classify_comments_transcript_jev.py`` against your blind labels: Jev with the
transcript excerpt versus Jev without it, on the same rows. The UI shows the exact
transcript excerpt Jev was sent. About half the sample is drawn from rows whose label
changed (that is where the two versions disagree); the report reweights to the real
mix. Use a separate folder so existing labels are not mixed in::

    python scripts/hand_label.py --dir output_classified/handlabel_transcript_posts sample --sidecar posts
    python scripts/hand_label.py --dir output_classified/handlabel_transcript_posts serve --labeler aaron
    python scripts/hand_label.py --dir output_classified/handlabel_transcript_posts report
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import threading
import webbrowser
from collections import Counter, defaultdict
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = REPO_ROOT / "output_classified" / "masters" / "comments_classified.jsonl"
DEFAULT_POSTS = REPO_ROOT / "output_classified" / "masters" / "posts_classified.jsonl"
DEFAULT_DIR = REPO_ROOT / "output_classified" / "handlabel"

LABELS = ["YES", "NO", "DEPENDS", "UNSURE", "NOT_APPLICABLE"]
DEFAULT_QUOTA = {"YES": 20, "NO": 20, "DEPENDS": 20, "UNSURE": 15, "NOT_APPLICABLE": 25}

# Same definitions Jev was given (scripts/classify_jev.py, CATEGORY_CRITERIA),
# so you judge by the same rules.
GUIDE = {
    "YES": "Clearly positive / supportive of AI or AI data centers (optimism, approval, excitement, defending them).",
    "NO": "Clearly negative / critical of AI or AI data centers (concern, disapproval, hostility, warning against them).",
    "DEPENDS": "Mixed or conditional opinion: positive in some ways and negative in others, or contingent on circumstances.",
    "UNSURE": "About AI, voices an opinion, but shows uncertainty about what is right or wrong.",
    "NOT_APPLICABLE": "No opinion about AI or AI data centers (off-topic, purely factual, a question, a joke with no stance, spam, empty).",
}
QUESTION = ("Does the comment express the AUTHOR'S OWN opinion about artificial "
            "intelligence or AI data centers, and if so, what stance? The video title "
            "is context only. Judge the commenter, not the video.")

# Review mode: Jev's answer is shown and you only judge whether it is reasonable.
REVIEW = ["REASONABLE", "BORDERLINE", "NOT_REASONABLE"]
REVIEW_QUESTION = ("Jev's answer is shown below. Is it a REASONABLE reading of this comment? "
                   "Pick REASONABLE if you can defend it, BORDERLINE if it is arguable either way, "
                   "NOT_REASONABLE if it is clearly wrong. You do not need to agree with it exactly.")

BAND_EDGES = [(0.0, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 1.0001)]

# Transcript check: sidecars written by the *_transcript_jev.py classifiers.
SIDECARS = {
    "posts": REPO_ROOT / "output_classified" / "transcript_context" / "posts_transcript_classified.jsonl",
    "comments": REPO_ROOT / "output_classified" / "transcript_context" / "comments_transcript_classified.jsonl",
}
DEFAULT_TRANSCRIPTS = REPO_ROOT / "output_classified" / "transcripts" / "youtube_transcripts.jsonl"
SIDECAR_SIZE = {"posts": 100, "comments": 150}
POST_QUESTION = ("Does this VIDEO take a stance on artificial intelligence or AI data centers, and "
                 "if so which? Judge mainly from the transcript excerpt (what is actually said); the "
                 "title and description can be clickbait. Neutral news or explanation with no angle "
                 "is NOT_APPLICABLE.")
POST_REVIEW_QUESTION = REVIEW_QUESTION.replace("this comment", "this video")


def rebuild_excerpt(text: str, chars_sent) -> str:
    """Rebuild the transcript excerpt Jev was sent (same rule as the transcript classifiers:
    whole text if it fits, else 70% from the opening and 30% from the ending)."""
    norm = " ".join((text or "").split())
    if not chars_sent:
        return norm[:8000]
    if len(norm) <= chars_sent:
        return norm
    limit = chars_sent - len(" [...] ")
    head = int(limit * 0.7)
    return f"{norm[:head]} [...] {norm[-(limit - head):]}"


# --------------------------------------------------------------------------- io
def read_jsonl(path: Path):
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "", name) or "me"


# ------------------------------------------------------------------------ sample
def cmd_sample_sidecar(args) -> int:
    """Sample from a transcript sidecar, stratified by whether the label changed."""
    kind = args.sidecar
    out_dir: Path = args.dir
    if out_dir.resolve() == DEFAULT_DIR.resolve():
        print(f"--sidecar needs its own folder so existing labels are not mixed in. Add e.g.\n"
              f"  --dir output_classified/handlabel_transcript_{kind}   (before 'sample')",
              file=sys.stderr)
        return 1
    sample_path = out_dir / "sample.jsonl"
    if sample_path.exists() and not args.force:
        print(f"{sample_path} already exists. Labels refer to it, so it is not overwritten. "
              f"Use --force to replace it (existing labels become stale).", file=sys.stderr)
        return 1
    side_path = args.sidecar_file or SIDECARS[kind]
    if not side_path.exists():
        print(f"sidecar not found: {side_path}", file=sys.stderr)
        return 1

    rows = {}
    for r in read_jsonl(side_path):  # later rows win
        o, n = r.get("jev_title_only") or {}, r.get("jev_with_transcript") or {}
        if r.get("record_id") and o.get("category") in LABELS and n.get("category") in LABELS:
            rows[r["record_id"]] = r

    def post_id(r):
        return r["record_id"] if kind == "posts" else r.get("post_record_id")

    wanted_posts = {post_id(r) for r in rows.values()}
    posts = {}
    for p in read_jsonl(args.posts):
        rid = p.get("record_id")
        if rid in wanted_posts:
            url = p.get("url") or (f"https://www.youtube.com/watch?v={p['native_id']}"
                                   if p.get("native_id") else "")
            posts[rid] = {"title": p.get("title") or "", "url": url,
                          "description": (p.get("body") or "").strip(),
                          "published_at": p.get("published_at")}

    bodies = {}
    if kind == "comments":
        for c in read_jsonl(args.input):
            rid = c.get("record_id")
            if rid in rows:
                b = (c.get("body") or "").strip()
                if b:
                    bodies[rid] = b[:4000]
        rows = {k: v for k, v in rows.items() if k in bodies}
    rows = {k: v for k, v in rows.items() if post_id(v) in posts}
    if not rows:
        print("no usable rows in the sidecar", file=sys.stderr)
        return 1

    strata = {"changed": [], "same": []}
    for rid in sorted(rows):
        r = rows[rid]
        changed = r["jev_title_only"]["category"] != r["jev_with_transcript"]["category"]
        strata["changed" if changed else "same"].append(rid)
    size = args.size or SIDECAR_SIZE[kind]
    n_changed = round(size * args.changed_share)
    want = {"changed": min(n_changed, len(strata["changed"])),
            "same": min(size - n_changed, len(strata["same"]))}
    rng = random.Random(args.seed)
    picked = {s: rng.sample(ids, want[s]) for s, ids in strata.items()}

    need = {post_id(rows[i]) for ids in picked.values() for i in ids}
    texts = {}
    for t in read_jsonl(args.transcripts):
        if t.get("record_id") in need and t.get("status") == "ok":
            texts[t["record_id"]] = t.get("text") or ""

    def lab(block):
        return {"category": block["category"], "confidence": block.get("confidence"),
                "probabilities": block.get("probabilities")}

    items, missing_tr = [], 0
    for s, ids in picked.items():
        for rid in ids:
            r = rows[rid]
            pid = post_id(r)
            p = posts[pid]
            tr = rebuild_excerpt(texts.get(pid, ""), (r.get("transcript") or {}).get("chars_sent"))
            missing_tr += not tr
            items.append({
                "id": rid, "kind": kind[:-1], "platform": "youtube",
                "body": bodies.get(rid, ""),
                "description": p["description"][:1500] if kind == "posts" else "",
                "title": p["title"], "url": p["url"],
                "published_at": r.get("published_at") or p["published_at"],
                "post_record_id": pid, "transcript": tr,
                "jev": lab(r["jev_with_transcript"]), "jev_old": lab(r["jev_title_only"]),
                "stratum": s, "stratum_pop": len(strata[s]),
            })
    rng.shuffle(items)

    out_dir.mkdir(parents=True, exist_ok=True)
    with sample_path.open("w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    (out_dir / "sample_meta.json").write_text(json.dumps({
        "created": now_iso(), "seed": args.seed, "platform": "youtube", "max_conf": None,
        "sidecar": kind, "sidecar_file": str(side_path), "size": size,
        "changed_share": args.changed_share,
        "population": {s: len(ids) for s, ids in strata.items()}, "sampled": want,
    }, indent=2), encoding="utf-8")

    print(f"wrote {len(items)} {kind} to {sample_path}")
    for s in ("changed", "same"):
        print(f"  label {s:<8} sampled {want[s]:>4} of {len(strata[s]):,}")
    if missing_tr:
        print(f"note: {missing_tr} row(s) have no transcript text in {args.transcripts}")
    print(f"\nNext: python scripts/hand_label.py --dir {out_dir} serve --labeler <your name>")
    return 0


def cmd_sample(args) -> int:
    if args.sidecar:
        return cmd_sample_sidecar(args)
    out_dir: Path = args.dir
    sample_path = out_dir / "sample.jsonl"
    if sample_path.exists() and not args.force:
        print(f"{sample_path} already exists. Labels refer to it, so it is not "
              f"overwritten. Use --force to replace it (existing labels become stale).",
              file=sys.stderr)
        return 1
    quota = dict(DEFAULT_QUOTA)
    if args.quota:
        for part in args.quota.split(","):
            k, _, v = part.partition("=")
            k = k.strip().upper()
            if k not in LABELS or not v.strip().isdigit():
                print(f"bad --quota entry: {part!r}", file=sys.stderr)
                return 1
            quota[k] = int(v)
    if not args.input.exists():
        print(f"input not found: {args.input}", file=sys.stderr)
        return 1

    titles = {}
    for p in read_jsonl(args.posts):
        titles[p.get("record_id")] = (p.get("title") or "", p.get("url") or "")

    rng = random.Random(args.seed)
    pool: dict[str, list] = {c: [] for c in LABELS}
    seen_n: Counter = Counter()
    seen_ids: set[str] = set()
    for rec in read_jsonl(args.input):
        jev = rec.get("jev_category")
        if not isinstance(jev, dict):
            continue
        cat = jev.get("category")
        conf = jev.get("confidence")
        body = (rec.get("body") or "").strip()
        rid = rec.get("record_id")
        if cat not in quota or conf is None or not body or not rid or rid in seen_ids:
            continue
        if args.platform != "all" and rec.get("platform") != args.platform:
            continue
        if args.max_conf is not None and conf > args.max_conf:
            continue
        seen_ids.add(rid)
        seen_n[cat] += 1
        k = quota[cat]
        item = {
            "id": rid,
            "platform": rec.get("platform"),
            "body": body[:4000],
            "published_at": rec.get("published_at"),
            "post_record_id": rec.get("post_record_id"),
            "jev": {"category": cat, "confidence": conf,
                    "probabilities": jev.get("probabilities")},
        }
        if len(pool[cat]) < k:
            pool[cat].append(item)
        else:
            j = rng.randrange(seen_n[cat])  # reservoir sampling
            if j < k:
                pool[cat][j] = item

    items = []
    for cat in LABELS:
        for it in pool[cat]:
            it["stratum_pop"] = seen_n[cat]
            title, url = titles.get(it["post_record_id"], ("", ""))
            if not url and it["platform"] == "hackernews":
                url = ""
            it["title"], it["url"] = title, url
            items.append(it)
    rng.shuffle(items)

    out_dir.mkdir(parents=True, exist_ok=True)
    with sample_path.open("w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    (out_dir / "sample_meta.json").write_text(json.dumps({
        "created": now_iso(), "seed": args.seed, "platform": args.platform,
        "max_conf": args.max_conf, "quota": quota, "input": str(args.input),
        "population": dict(seen_n),
    }, indent=2), encoding="utf-8")

    print(f"wrote {len(items)} rows to {sample_path}")
    for cat in LABELS:
        print(f"  {cat:<15} sampled {len(pool[cat]):>4} of {seen_n[cat]:,}")
    short = [c for c in LABELS if len(pool[c]) < quota[c]]
    if short:
        print("note: fewer rows available than the quota for: " + ", ".join(short))
    print("\nNext: python scripts/hand_label.py serve --labeler <your name>")
    return 0


# ------------------------------------------------------------------------ server
class State:
    def __init__(self, sample_path: Path, labels_path: Path,
                 choices: list[str] = LABELS, reveal_jev: bool = False):
        self.choices = choices
        self.reveal_jev = reveal_jev
        self.items = list(read_jsonl(sample_path))
        self.by_id = {it["id"]: it for it in self.items}
        self.labels_path = labels_path
        self.lock = threading.Lock()
        self.labels: dict[str, str] = {}
        self.history: list[str] = []
        self.skipped: list[str] = []
        self.pending: str | None = None  # item to show next after an undo
        for rec in read_jsonl(labels_path):
            rid = rec.get("id")
            if rid not in self.by_id:
                continue
            if rec.get("label") in self.choices:
                self.labels[rid] = rec["label"]
                self.history.append(rid)
            elif rec.get("label") is None:
                self.labels.pop(rid, None)
                if rid in self.history:
                    self.history.remove(rid)

    def _append(self, rec: dict) -> None:
        self.labels_path.parent.mkdir(parents=True, exist_ok=True)
        with self.labels_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def progress(self) -> dict:
        counts = Counter(self.labels.values())
        return {"labeled": len(self.labels), "total": len(self.items),
                "counts": {c: counts.get(c, 0) for c in self.choices}}

    def next_item(self) -> dict:
        with self.lock:
            cand = None
            if self.pending and self.pending not in self.labels:
                cand = self.by_id[self.pending]
            self.pending = None
            if cand is None:
                todo = [it for it in self.items if it["id"] not in self.labels]
                fresh = [it for it in todo if it["id"] not in self.skipped]
                if fresh:
                    cand = fresh[0]
                elif todo:
                    self.skipped.clear()  # only skipped rows are left; offer them again
                    cand = todo[0]
            out = {"progress": self.progress(), "done": cand is None}
            if cand is not None:
                out["item"] = {k: cand.get(k) for k in
                               ("id", "platform", "body", "title", "url", "published_at",
                                "kind", "description", "transcript")}
                # Blind labeling omits the Jev result; review mode shows label + confidence.
                if self.reveal_jev:
                    out["item"]["jev"] = {"category": cand["jev"]["category"],
                                          "confidence": cand["jev"]["confidence"]}
            return out

    def label(self, rid: str, label: str, note: str) -> None:
        with self.lock:
            if rid not in self.by_id or label not in self.choices:
                raise ValueError("bad id or label")
            self._append({"id": rid, "label": label, "note": (note or "")[:1000],
                          "labeled_at": now_iso()})
            self.labels[rid] = label
            if rid in self.history:
                self.history.remove(rid)
            self.history.append(rid)

    def skip(self, rid: str) -> None:
        with self.lock:
            if rid in self.by_id and rid not in self.skipped:
                self.skipped.append(rid)

    def undo(self) -> bool:
        with self.lock:
            while self.history:
                rid = self.history.pop()
                if rid in self.labels:
                    self.labels.pop(rid)
                    self._append({"id": rid, "label": None, "labeled_at": now_iso()})
                    self.pending = rid
                    return True
            return False


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Jev hand labeling</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  :root { --bg:#f5f6f8; --card:#fff; --ink:#1d2330; --mute:#6a7385; --line:#dfe3ea; }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--ink);
         font:16px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif; }
  header { background:var(--card); border-bottom:1px solid var(--line); padding:12px 24px; }
  .bar { height:8px; background:var(--line); border-radius:4px; overflow:hidden; margin-top:8px; }
  .bar > div { height:100%; background:#3b82f6; width:0; transition:width .2s; }
  .top { display:flex; justify-content:space-between; font-size:14px; color:var(--mute); }
  main { max-width:1100px; margin:20px auto; padding:0 16px; display:grid;
         grid-template-columns: 1fr 300px; gap:20px; }
  @media (max-width: 860px) { main { grid-template-columns: 1fr; } }
  .card { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:20px; }
  .q { font-size:14px; color:var(--mute); margin:0 0 14px; }
  .meta { font-size:13px; color:var(--mute); margin-bottom:6px; }
  .meta a { color:#2563eb; }
  .title { font-weight:600; margin-bottom:14px; }
  .comment { font-size:19px; white-space:pre-wrap; overflow-wrap:anywhere; background:#fafbfc;
             border-left:4px solid #3b82f6; padding:14px 16px; border-radius:4px;
             max-height:46vh; overflow:auto; }
  .boxlabel { font-size:12px; text-transform:uppercase; letter-spacing:.04em; color:var(--mute);
              margin-bottom:4px; }
  .tr { margin-top:12px; border:1px solid var(--line); border-radius:6px; padding:8px 12px; background:#fcfcfd; }
  .tr summary { cursor:pointer; font-size:14px; color:#334155; font-weight:600; }
  .trtext { white-space:pre-wrap; overflow-wrap:anywhere; font-size:15px; max-height:38vh; overflow:auto;
            margin-top:8px; color:#334155; }
  .btns { display:grid; grid-template-columns:repeat(var(--n,5),1fr); gap:10px; margin-top:18px; }
  .jev { margin-top:16px; padding:12px 14px; border:2px dashed #94a3b8; border-radius:8px;
         background:#f8fafc; font-size:17px; display:none; }
  .jev b { font-size:20px; } .jev span { color:var(--mute); font-size:14px; margin-left:8px; }
  .REASONABLE { border-color:#16a34a; color:#166534; } .BORDERLINE { border-color:#d97706; color:#92400e; }
  .NOT_REASONABLE { border-color:#dc2626; color:#991b1b; }
  @media (max-width: 700px) { .btns { grid-template-columns:repeat(2,1fr); } }
  button { font:inherit; cursor:pointer; border:2px solid; border-radius:8px; padding:12px 6px;
           background:#fff; font-weight:600; }
  button small { display:block; font-weight:400; font-size:12px; opacity:.75; }
  button:hover { filter:brightness(.96); }
  .YES { border-color:#16a34a; color:#166534; } .NO { border-color:#dc2626; color:#991b1b; }
  .DEPENDS { border-color:#d97706; color:#92400e; } .UNSURE { border-color:#7c3aed; color:#5b21b6; }
  .NOT_APPLICABLE { border-color:#64748b; color:#334155; }
  .row { display:flex; gap:10px; margin-top:14px; align-items:center; }
  .row input { flex:1; padding:8px 10px; border:1px solid var(--line); border-radius:6px; font:inherit; }
  .ghost { border-color:var(--line); color:var(--mute); padding:8px 14px; font-weight:500; }
  h3 { margin:0 0 8px; font-size:15px; }
  .g { margin:0 0 12px; font-size:13px; color:#3a4254; }
  .g b { display:block; }
  .counts { font-size:13px; color:var(--mute); }
  .done { text-align:center; padding:40px 10px; }
  kbd { background:#eef0f4; border:1px solid var(--line); border-radius:4px; padding:0 5px; font-size:12px; }
</style></head>
<body>
<header>
  <div class="top"><span id="prog">Loading…</span><span id="counts" class="counts"></span></div>
  <div class="bar"><div id="fill"></div></div>
</header>
<main>
  <section class="card" id="work">
    <p class="q">__QUESTION__</p>
    <div id="body">
      <div class="meta" id="meta"></div>
      <div class="title" id="title"></div>
      <div class="boxlabel" id="boxlabel"></div>
      <div class="comment" id="comment"></div>
      <details class="tr" id="trbox" style="display:none"><summary id="trsum"></summary>
        <div class="trtext" id="tr"></div></details>
      <div class="jev" id="jev"></div>
      <div class="btns" id="btns"></div>
      <div class="row">
        <input id="note" placeholder="Optional note (e.g. sarcasm, unclear). Keys are off while typing here.">
        <button class="ghost" id="skip">Skip <kbd>S</kbd></button>
        <button class="ghost" id="undo">Undo <kbd>Z</kbd></button>
      </div>
    </div>
    <div class="done" id="done" style="display:none">
      <h2>All done</h2>
      <p>Every row in the sample is labeled. Close this and run<br>
      <code>python scripts/hand_label.py report</code></p>
      <button class="ghost" id="undo2">Undo last</button>
    </div>
  </section>
  <aside class="card">
    <h3>Label guide</h3>
    <div id="guide"></div>
    <p class="counts">If a comment is unreadable without the video, use NOT_APPLICABLE only when you
    truly can't tell it has a stance. Use UNSURE for stated uncertainty.</p>
  </aside>
</main>
<script>
const CHOICES = __CHOICES__, GUIDE = __GUIDE__, REVIEW = __REVIEW__;
const KEYS = {};
CHOICES.forEach((c, i) => { KEYS[String(i + 1)] = c; });
let current = null;
const $ = id => document.getElementById(id);

$("btns").style.setProperty("--n", CHOICES.length);
CHOICES.forEach((l, i) => {
  const b = document.createElement("button");
  b.className = l;
  b.innerHTML = l.replace("_"," ") + "<small>press " + (i+1) + "</small>";
  b.onclick = () => choose(l);
  $("btns").appendChild(b);
});
Object.keys(GUIDE).forEach(l => {
  const g = document.createElement("div"); g.className = "g";
  const t = document.createElement("b"); t.textContent = l.replace("_"," ");
  g.appendChild(t); g.appendChild(document.createTextNode(GUIDE[l]));
  $("guide").appendChild(g);
});

async function post(url, data) {
  const r = await fetch(url, {method:"POST", headers:{"Content-Type":"application/json"},
                              body: JSON.stringify(data || {})});
  return r.json();
}
function render(d) {
  const p = d.progress, pct = p.total ? 100 * p.labeled / p.total : 0;
  $("prog").textContent = p.labeled + " of " + p.total + " labeled";
  $("fill").style.width = pct + "%";
  $("counts").textContent = CHOICES.map(l => l.replace("_"," ") + " " + p.counts[l]).join("  ·  ");
  $("body").style.display = d.done ? "none" : "";
  $("done").style.display = d.done ? "" : "none";
  if (d.done) { current = null; return; }
  current = d.item;
  const m = $("meta"); m.textContent = "";
  m.appendChild(document.createTextNode(
    current.platform + (current.published_at ? " · " + current.published_at.slice(0,10) : "") + " · "));
  if (current.url && /^https?:\/\//.test(current.url)) {
    const a = document.createElement("a"); a.href = current.url; a.target = "_blank";
    a.rel = "noopener noreferrer"; a.textContent = "open video"; m.appendChild(a);
  }
  $("title").textContent = current.title ? "Video: " + current.title : "";
  const isPost = current.kind === "post";
  $("boxlabel").textContent = current.kind ? (isPost ? "Video description" : "Comment") : "";
  $("comment").textContent = isPost ? (current.description || "(no description)") : current.body;
  $("comment").scrollTop = 0;
  const tb = $("trbox");
  if (current.transcript) {
    $("tr").textContent = current.transcript;
    $("trsum").textContent = "Transcript excerpt Jev saw (" +
      current.transcript.length.toLocaleString() + " characters)";
    tb.style.display = "block"; tb.open = isPost; $("tr").scrollTop = 0;
  } else { tb.style.display = "none"; }
  const jv = $("jev");
  if (REVIEW && current.jev) {
    jv.textContent = "";
    jv.appendChild(document.createTextNode("Jev says: "));
    const b = document.createElement("b"); b.textContent = current.jev.category.replace("_"," ");
    jv.appendChild(b);
    const s = document.createElement("span");
    s.textContent = "confidence " + current.jev.confidence.toFixed(2);
    jv.appendChild(s);
    jv.style.display = "block";
  } else { jv.style.display = "none"; }
  $("note").value = "";
}
async function load() { render(await (await fetch("/api/next")).json()); }
async function choose(l) { if (!current) return;
  await post("/api/label", {id: current.id, label: l, note: $("note").value}); load(); }
async function skip() { if (!current) return; await post("/api/skip", {id: current.id}); load(); }
async function undo() { await post("/api/undo"); load(); }
$("skip").onclick = skip; $("undo").onclick = undo; $("undo2").onclick = undo;
document.addEventListener("keydown", e => {
  if (["INPUT","TEXTAREA"].includes(e.target.tagName) || e.ctrlKey || e.metaKey || e.altKey) return;
  const k = e.key.toLowerCase();
  if (KEYS[k]) choose(KEYS[k]); else if (k === "s") skip(); else if (k === "z") undo();
});
load();
</script></body></html>
"""


def make_handler(state: State, question: str):
    review = state.reveal_jev
    page = (PAGE.replace("__QUESTION__", question)
                .replace("__CHOICES__", json.dumps(state.choices))
                .replace("__REVIEW__", "true" if review else "false")
                .replace("__GUIDE__", json.dumps(GUIDE))).encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):  # keep the terminal quiet
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code: int = 200) -> None:
            self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8")

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, page, "text/html; charset=utf-8")
            elif self.path == "/api/next":
                self._json(state.next_item())
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            try:
                n = min(int(self.headers.get("Content-Length") or 0), 1_000_000)
                data = json.loads(self.rfile.read(n) or b"{}")
                if self.path == "/api/label":
                    state.label(str(data.get("id")), str(data.get("label")),
                                str(data.get("note") or ""))
                    self._json({"ok": True})
                elif self.path == "/api/skip":
                    state.skip(str(data.get("id")))
                    self._json({"ok": True})
                elif self.path == "/api/undo":
                    self._json({"ok": state.undo()})
                else:
                    self._send(404, b"not found", "text/plain")
            except (ValueError, json.JSONDecodeError) as exc:
                self._json({"ok": False, "error": str(exc)}, 400)

    return Handler


def cmd_serve(args) -> int:
    sample_path = args.dir / "sample.jsonl"
    if not sample_path.exists():
        print(f"no sample at {sample_path}. Run: python scripts/hand_label.py sample",
              file=sys.stderr)
        return 1
    labeler = safe_name(args.labeler)
    review = args.mode == "review"
    state = State(sample_path,
                  args.dir / (f"reviews_{labeler}.jsonl" if review else f"labels_{labeler}.jsonl"),
                  choices=REVIEW if review else LABELS, reveal_jev=review)
    p = state.progress()
    meta_path = args.dir / "sample_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    if meta.get("sidecar") == "posts":
        question = POST_REVIEW_QUESTION if review else POST_QUESTION
    else:
        question = REVIEW_QUESTION if review else QUESTION
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(state, question))
    url = f"http://127.0.0.1:{args.port}"
    print(f"{'Reviewing' if review else 'Labeling'} as '{labeler}': "
          f"{p['labeled']} of {p['total']} done.")
    print(f"Open {url}   (Ctrl+C to stop; progress is saved after every label)")
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped.")
    finally:
        server.server_close()
    return 0


# ------------------------------------------------------------------------ report
def cohen_kappa(pairs: list[tuple[str, str]]) -> float | None:
    n = len(pairs)
    if n == 0:
        return None
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[c] * cb[c] for c in set(ca) | set(cb)) / (n * n)
    return None if pe == 1 else (po - pe) / (1 - pe)


def fmt(x, pct=False) -> str:
    if x is None:
        return "n/a"
    return f"{x:.0%}" if pct else f"{x:.2f}"


def load_labels(path: Path, choices: list[str] = LABELS) -> dict[str, dict]:
    cur: dict[str, dict] = {}
    for rec in read_jsonl(path):
        if rec.get("label") in choices:
            cur[rec["id"]] = rec
        elif rec.get("label") is None:
            cur.pop(rec.get("id"), None)
    return cur


def report_for(name: str, human: dict[str, dict], by_id: dict, meta: dict) -> list[str]:
    rows = [(it, human[i]["label"]) for i, it in by_id.items() if i in human]
    out = [f"=== Labeler: {name}  ({len(rows)} of {len(by_id)} sample rows labeled) ==="]
    if not rows:
        return out + ["no labels yet", ""]
    pairs = [(h, it["jev"]["category"]) for it, h in rows]  # (human, jev)
    n = len(pairs)
    correct = sum(h == j for h, j in pairs)
    out.append(f"Raw agreement with Jev: {correct}/{n} = {correct / n:.1%}")

    if meta.get("max_conf") is None and meta.get("platform") in (None, "all", "youtube", "hackernews"):
        strata = defaultdict(lambda: [0, 0, 0])  # n, correct, population
        for it, h in rows:
            s = strata[it["jev"]["category"]]
            s[0] += 1
            s[1] += h == it["jev"]["category"]
            s[2] = it["stratum_pop"]
        popsum = sum(s[2] for s in strata.values())
        if popsum:
            w = sum(s[2] * s[1] / s[0] for s in strata.values()) / popsum
            out.append(f"Population-weighted accuracy (weights = Jev category sizes): {w:.1%}")
    else:
        out.append("(population-weighted accuracy skipped: sample was restricted by --max-conf)")
    out.append(f"Cohen's kappa, Jev vs {name}: {fmt(cohen_kappa(pairs))}")

    opinion = [(h != "NOT_APPLICABLE", j != "NOT_APPLICABLE") for h, j in pairs]
    out.append("Opinion vs no opinion (NOT_APPLICABLE split): "
               f"{sum(a == b for a, b in opinion) / n:.1%}")
    both = [(h, j) for h, j in pairs if h != "NOT_APPLICABLE" and j != "NOT_APPLICABLE"]
    if both:
        out.append(f"Stance accuracy when both call it an opinion: "
                   f"{sum(h == j for h, j in both) / len(both):.1%}  (n={len(both)})")

    out.append("\nConfusion matrix (rows = you, columns = Jev):")
    w = 15
    out.append(" " * w + "".join(f"{c[:8]:>9}" for c in LABELS) + f"{'total':>8}")
    cm = Counter(pairs)
    for h in LABELS:
        tot = sum(cm[(h, j)] for j in LABELS)
        out.append(f"{h:<{w}}" + "".join(f"{cm[(h, j)]:>9}" for j in LABELS) + f"{tot:>8}")

    out.append("\nPer category:")
    out.append(f"{'':<15}{'Jev said':>9}{'you agree':>10}{'precision':>10}"
               f"{'you said':>9}{'Jev agrees':>11}{'recall*':>8}")
    for c in LABELS:
        jn = sum(1 for _, j in pairs if j == c)
        jc = cm[(c, c)]
        hn = sum(1 for h, _ in pairs if h == c)
        out.append(f"{c:<15}{jn:>9}{jc:>10}{fmt(jc / jn if jn else None, True):>10}"
                   f"{hn:>9}{jc:>11}{fmt(jc / hn if hn else None, True):>8}")
    out.append("  *recall is within the sample, which is stratified by Jev's label, so it is "
               "not a population recall.")

    out.append("\nAgreement by Jev confidence:")
    for lo, hi in BAND_EDGES:
        band = [(h, it["jev"]["category"]) for it, h in rows
                if lo <= (it["jev"]["confidence"] or 0) < hi]
        if band:
            ok = sum(h == j for h, j in band)
            out.append(f"  {lo:.1f}-{min(hi, 1.0):.1f}: {ok}/{len(band)} = {ok / len(band):.0%}")

    notes = [(i, human[i].get("note")) for i in human if human[i].get("note")]
    if notes:
        out.append(f"\n{len(notes)} row(s) have notes; see labels_{name}.jsonl")
    return out + [""]


def review_report_for(name: str, rev: dict[str, dict], by_id: dict, meta: dict) -> list[str]:
    """Report for review mode: how often is Jev's answer judged reasonable?"""
    rows = [(it, rev[i]["label"]) for i, it in by_id.items() if i in rev]
    out = [f"=== Reviewer: {name}  ({len(rows)} of {len(by_id)} sample rows reviewed) ==="]
    if not rows:
        return out + ["no reviews yet", ""]
    n = len(rows)
    c = Counter(r for _, r in rows)
    out.append(f"Reasonable {c['REASONABLE']}  Borderline {c['BORDERLINE']}  "
               f"Not reasonable {c['NOT_REASONABLE']}  (of {n})")
    out.append(f"Strict (REASONABLE only):            {c['REASONABLE'] / n:.1%}")
    out.append(f"Lenient (REASONABLE + BORDERLINE):   {(c['REASONABLE'] + c['BORDERLINE']) / n:.1%}")

    by = defaultdict(list)
    pop = {}
    for it, r in rows:
        k = it["jev"]["category"]
        by[k].append(r)
        pop[k] = it["stratum_pop"]
    if meta.get("sidecar"):
        out.append("(population-weighted figures skipped: transcript samples are stratified by "
                   "changed/unchanged, not by Jev label; use blind labels for weighted accuracy)")
    elif meta.get("max_conf") is None:
        tot = sum(pop.values())
        strict = sum(pop[k] * sum(x == "REASONABLE" for x in v) / len(v) for k, v in by.items()) / tot
        lenient = sum(pop[k] * sum(x != "NOT_REASONABLE" for x in v) / len(v) for k, v in by.items()) / tot
        out.append(f"Population-weighted (weights = Jev category sizes): "
                   f"strict {strict:.1%}, lenient {lenient:.1%}")
    else:
        out.append("(population-weighted figures skipped: sample was restricted by --max-conf)")

    out.append("\nBy the label Jev gave:")
    out.append(f"{'Jev label':<16}{'n':>4}{'reasonable':>12}{'borderline':>12}{'not':>6}{'lenient':>9}")
    for k in LABELS:
        v = by.get(k)
        if not v:
            continue
        cc = Counter(v)
        out.append(f"{k:<16}{len(v):>4}{cc['REASONABLE']:>12}{cc['BORDERLINE']:>12}"
                   f"{cc['NOT_REASONABLE']:>6}{(len(v) - cc['NOT_REASONABLE']) / len(v):>9.0%}")

    out.append("\nBy Jev confidence (lenient = not 'NOT_REASONABLE'):")
    for lo, hi in BAND_EDGES:
        band = [r for it, r in rows if lo <= (it["jev"]["confidence"] or 0) < hi]
        if band:
            ok = sum(r != "NOT_REASONABLE" for r in band)
            st = sum(r == "REASONABLE" for r in band)
            out.append(f"  {lo:.1f}-{min(hi, 1.0):.1f}: n={len(band):>3}  strict {st / len(band):>4.0%}  "
                       f"lenient {ok / len(band):>4.0%}")
    out.append("\nNote: Jev's answer is visible when you review, which anchors you toward agreeing. "
               "Treat these rates as an upper bound next to blind labeling.")
    return out + [""]


def sidecar_report_for(name: str, human: dict[str, dict], by_id: dict, meta: dict,
                       reps: int = 2000) -> list[str]:
    """Transcript check: score Jev without and with the transcript against blind labels."""
    rows = [(it, human[i]["label"]) for i, it in by_id.items() if i in human]
    unit = meta.get("sidecar", "rows")
    out = [f"=== Labeler: {name}  ({len(rows)} of {len(by_id)} sample {unit} labeled) ==="]
    if not rows:
        return out + ["no labels yet", ""]
    pop = meta.get("population", {})
    total_pop = sum(pop.values())
    by_s = {s: [(it, h) for it, h in rows if it.get("stratum") == s] for s in ("changed", "same")}
    out.append(f"Labeled: {len(by_s['changed'])} whose label changed, {len(by_s['same'])} unchanged. "
               f"Population: {pop.get('changed', 0):,} changed, {pop.get('same', 0):,} unchanged.")

    def acc(rs, key):
        return sum(h == it[key]["category"] for it, h in rs) / len(rs) if rs else None

    def weighted(key):
        if not total_pop or any(pop.get(s) and not v for s, v in by_s.items()):
            return None
        return sum(pop.get(s, 0) * acc(v, key) for s, v in by_s.items() if v) / total_pop

    out.append(f"\n{'':<22}{'accuracy':>10}{'weighted*':>11}{'kappa':>8}{'opinion/none':>14}")
    for label, key in (("Without transcript", "jev_old"), ("With transcript", "jev")):
        pairs = [(h, it[key]["category"]) for it, h in rows]
        op = sum((h != "NOT_APPLICABLE") == (j != "NOT_APPLICABLE") for h, j in pairs) / len(pairs)
        out.append(f"{label:<22}{fmt(acc(rows, key), True):>10}{fmt(weighted(key), True):>11}"
                   f"{fmt(cohen_kappa(pairs)):>8}{op:>14.0%}")
    out.append("  *weighted = reweighted to the real changed/unchanged mix (the sample oversamples "
               "changed rows). Unchanged rows score the same for both.")

    ch = by_s["changed"]
    if ch:
        new_right = sum(h == it["jev"]["category"] for it, h in ch)
        old_right = sum(h == it["jev_old"]["category"] for it, h in ch)
        out.append(f"\nWhere the label changed (n={len(ch)}):")
        out.append(f"  with-transcript label right:     {new_right:>4}  ({new_right / len(ch):.0%})")
        out.append(f"  without-transcript label right:  {old_right:>4}  ({old_right / len(ch):.0%})")
        out.append(f"  neither right:                   {len(ch) - new_right - old_right:>4}")
        diffs = [(h == it["jev"]["category"]) - (h == it["jev_old"]["category"]) for it, h in ch]
        share = pop.get("changed", 0) / total_pop if total_pop else 0
        rng = random.Random(0)
        boots = sorted(share * sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(reps))
        est = share * sum(diffs) / len(diffs)
        out.append(f"Overall accuracy gain from the transcript: {est * 100:+.1f} points "
                   f"(95% bootstrap {boots[int(0.025 * reps)] * 100:+.1f} to "
                   f"{boots[int(0.975 * reps) - 1] * 100:+.1f})")

    pairs = [(h, it["jev"]["category"]) for it, h in rows]
    cm = Counter(pairs)
    out.append("\nConfusion matrix, with transcript (rows = you, columns = Jev; sample counts):")
    out.append(" " * 15 + "".join(f"{c[:8]:>9}" for c in LABELS) + f"{'total':>8}")
    for h in LABELS:
        out.append(f"{h:<15}" + "".join(f"{cm[(h, j)]:>9}" for j in LABELS)
                   + f"{sum(cm[(h, j)] for j in LABELS):>8}")
    notes = [i for i in human if human[i].get("note")]
    if notes:
        out.append(f"\n{len(notes)} row(s) have notes; see labels_{name}.jsonl")
    return out + [""]


def cmd_report(args) -> int:
    sample_path = args.dir / "sample.jsonl"
    items = list(read_jsonl(sample_path))
    if not items:
        print(f"no sample at {sample_path}", file=sys.stderr)
        return 1
    by_id = {it["id"]: it for it in items}
    meta_path = args.dir / "sample_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    files = sorted(args.dir.glob("labels_*.jsonl"))
    review_files = sorted(args.dir.glob("reviews_*.jsonl"))
    if not files and not review_files:
        print("no labels_*.jsonl or reviews_*.jsonl files yet", file=sys.stderr)
        return 1
    labelers = {f.stem[len("labels_"):]: load_labels(f) for f in files}

    lines: list[str] = []
    for f in review_files:
        lines += review_report_for(f.stem[len("reviews_"):],
                                   load_labels(f, REVIEW), by_id, meta)
    for name, human in labelers.items():
        if meta.get("sidecar"):
            lines += sidecar_report_for(name, human, by_id, meta)
        else:
            lines += report_for(name, human, by_id, meta)

    names = list(labelers)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = labelers[names[i]], labelers[names[j]]
            common = [k for k in a if k in b]
            pr = [(a[k]["label"], b[k]["label"]) for k in common]
            agree = sum(x == y for x, y in pr)
            lines.append(f"Inter-labeler {names[i]} vs {names[j]}: {len(common)} shared rows, "
                         f"agreement {agree}/{len(common)}"
                         f"{f' = {agree / len(common):.0%}' if common else ''}, "
                         f"kappa {fmt(cohen_kappa(pr))}")
    text = "\n".join(lines)
    print(text)
    (args.dir / "report.txt").write_text(text + "\n", encoding="utf-8")
    print(f"\nsaved to {args.dir / 'report.txt'}")
    return 0


# -------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=DEFAULT_DIR,
                    help="folder for sample and labels (default output_classified/handlabel)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("sample", help="draw a stratified sample")
    s.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    s.add_argument("--posts", type=Path, default=DEFAULT_POSTS)
    s.add_argument("--quota", help="e.g. YES=20,NO=20,DEPENDS=20,UNSURE=15,NOT_APPLICABLE=25")
    s.add_argument("--platform", choices=["all", "youtube", "hackernews"], default="youtube",
                   help="platform to sample from (default youtube)")
    s.add_argument("--max-conf", type=float, default=None,
                   help="only rows with Jev confidence <= this")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--force", action="store_true")
    s.add_argument("--sidecar", choices=["comments", "posts"],
                   help="sample from a transcript sidecar to compare Jev with vs without transcript")
    s.add_argument("--sidecar-file", type=Path, default=None,
                   help="override the sidecar path (default transcript_context/<kind>_transcript_classified.jsonl)")
    s.add_argument("--transcripts", type=Path, default=DEFAULT_TRANSCRIPTS)
    s.add_argument("--size", type=int, default=None,
                   help="sample size for --sidecar (default 100 posts / 150 comments)")
    s.add_argument("--changed-share", type=float, default=0.5,
                   help="share of the --sidecar sample drawn from rows whose label changed")
    s.set_defaults(fn=cmd_sample)

    v = sub.add_parser("serve", help="open the labeling UI")
    v.add_argument("--labeler", default=os.environ.get("USERNAME") or "me")
    v.add_argument("--mode", choices=["label", "review"], default="label",
                   help="label = pick the stance blind (default); "
                        "review = Jev's answer is shown, you judge if it is reasonable")
    v.add_argument("--port", type=int, default=8765)
    v.add_argument("--no-browser", action="store_true")
    v.set_defaults(fn=cmd_serve)

    r = sub.add_parser("report", help="score Jev against your labels")
    r.set_defaults(fn=cmd_report)

    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
