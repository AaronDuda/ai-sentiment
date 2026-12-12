#!/usr/bin/env python3
"""Bar chart race of the reasons people give, 2020 to now.

Each frame is one quarter. A bar is the share of comments (trailing 12 months, by
comment date) whose stated reasons include that category, among comments that gave a
real reason. Bars are split by the Jev stance of the comments citing the reason
(Critical, Supportive, Mixed or undecided), so you can see who argues what.

Data: ``output_classified/reason_codebook/assignments_v1.jsonl`` (works on a partial run;
the footer says how much of the data is coded) joined to the master for date and stance.
Special codes (no stated reason, promotion, off-topic) are not reasons and are left out.

Outputs in ``output_classified/plots/``:
* ``reason_race.html``   self-contained, interactive (play, pause, slider, speed)
* ``reason_race.gif``    for slides (``--gif``)

Usage
-----
    python scripts/plot_reason_race.py
    python scripts/plot_reason_race.py --gif
    python scripts/plot_reason_race.py --top 8 --window-months 6 --min-n 200
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
import os

REPO = Path(__file__).resolve().parent.parent
CLASSIFIED = REPO / os.environ.get("AI_SENTIMENT_OUT", "output_classified")
MASTER = CLASSIFIED / "masters" / "comments_classified.jsonl"
ASSIGN = CLASSIFIED / "reason_codebook" / "assignments_v1.jsonl"
ASSIGN_POSTS = CLASSIFIED / "reason_codebook" / "assignments_posts_v1.jsonl"   # --kind posts
POSTS = CLASSIFIED / "masters" / "posts_classified.jsonl"
CODEBOOK = CLASSIFIED / "reason_codebook" / "reason_codebook_v1.json"
PLOTS = CLASSIFIED / "plots"

SPECIAL = {"general_sentiment", "promotion_or_spam", "off_topic_or_unclear"}
SEGMENTS = [  # (key, label, colour); order is left to right inside a bar
    ("NO", "Critical", "#E69F00"),
    ("MIX", "Mixed or undecided", "#56B4E9"),
    ("YES", "Supportive", "#009E73"),
]

STANCE_KEYS = {"critical": "NO", "supportive": "YES"}   # --stance
STEPS = 16          # interpolated frames per quarter
W, H = 1100, 720
LEFT, BAR_X, BAR_W = 270, 290, 600
TOP_Y, ROW = 168, 44
LOW_N = 300          # below this many coded comments in the window, flag a small sample


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def read_jsonl(path):
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_records(kind="comments"):
    book = json.loads(CODEBOOK.read_text(encoding="utf-8"))
    names = {c["id"]: c["name"] for c in book["categories"]}
    names["other"] = "Other"
    assigned = {}
    src = ASSIGN_POSTS if kind == "posts" else ASSIGN
    if not src.is_file():
        raise SystemExit(f"{src} not found; run scripts/assign_reasons.py"
                         f"{' --kind posts' if kind == 'posts' else ''} first")
    for r in read_jsonl(src):
        assigned[r["record_id"]] = [x["code"] for x in r["reasons"]]
    recs, opinion_by = [], Counter()   # opinion records per stance group (NO / YES / MIX)
    for r in read_jsonl(POSTS if kind == "posts" else MASTER):
        if r.get("platform") != "youtube":
            continue
        stance = (r.get("jev_category") or {}).get("category")
        if stance not in ("YES", "NO", "DEPENDS", "UNSURE"):
            continue
        group = "YES" if stance == "YES" else "NO" if stance == "NO" else "MIX"
        opinion_by[group] += 1
        codes = assigned.get(r["record_id"])
        if codes is None or not r.get("published_at"):
            continue
        d = dt.date.fromisoformat(r["published_at"][:10])
        recs.append((d, group, codes))
    return recs, names, opinion_by


def quarter_end(year, q):
    m = q * 3
    nxt = dt.date(year + (m // 12), (m % 12) + 1, 1)
    return nxt - dt.timedelta(days=1)


def keyframes(recs, names, window_months, min_n, last_date):
    cats = [c for c in names if c not in SPECIAL]
    first_year = min(d.year for d, _, _ in recs)
    quarters = []
    y, q = first_year, 0
    while True:
        qe = quarter_end(y, q + 1)
        quarters.append((y, q + 1, qe))
        if qe >= last_date:
            break
        q += 1
        if q == 4:
            y, q = y + 1, 0
    win = dt.timedelta(days=int(round(window_months * 30.44)))
    frames = []
    for (yy, qq, qe) in quarters:
        lo = qe - win
        n_coded = 0
        denom = 0
        cnt = {c: Counter() for c in cats}
        for d, stance, codes in recs:
            if not (lo < d <= qe):
                continue
            n_coded += 1
            real = [c for c in codes if c not in SPECIAL]
            if not real:
                continue
            denom += 1
            for c in set(real):
                if c in cnt:
                    cnt[c][stance] += 1
        if n_coded < min_n or denom == 0:
            continue
        frames.append({"label": f"Q{qq} {yy}", "partial": qe > last_date, "n": n_coded, "denom": denom,
                       "val": [sum(cnt[c].values()) / denom for c in cats],
                       "seg": [[cnt[c][k] / max(sum(cnt[c].values()), 1) for k, _, _ in SEGMENTS] for c in cats]})
    return cats, frames


def ranks(vals):
    order = sorted(range(len(vals)), key=lambda i: (-vals[i], i))
    r = [0] * len(vals)
    for pos, i in enumerate(order):
        r[i] = pos
    return r


def smooth(t):
    return t * t * (3 - 2 * t)


def interpolate(frames, steps, follow=0.6):
    """Sub-frames between quarters. A bar's row is the rank of its CURRENT interpolated
    value, so two bars swap when their values actually cross; each bar's drawn position
    then eases toward that row (``follow`` per frame), which keeps swaps short so labels
    overlap for only a frame or two."""
    out = []
    pos = [float(r) for r in ranks(frames[0]["val"])]
    for i in range(len(frames) - 1):
        a, b = frames[i], frames[i + 1]
        for s in range(steps):
            t = s / steps
            near = a if t < 0.5 else b
            val = [x + (y - x) * t for x, y in zip(a["val"], b["val"])]
            target = ranks(val)
            pos = [p + (tg - p) * follow if abs(tg - p) > 0.01 else float(tg) for p, tg in zip(pos, target)]
            out.append({
                "label": near["label"], "partial": near["partial"], "n": near["n"],
                "val": [round(v, 5) for v in val],
                "pos": [round(p, 4) for p in pos],
                "seg": [[round(p_ + (q - p_) * t, 4) for p_, q in zip(sa, sb)] for sa, sb in zip(a["seg"], b["seg"])],
            })
    last = frames[-1]
    out.append({"label": last["label"], "partial": last["partial"], "n": last["n"],
                "val": [round(x, 5) for x in last["val"]], "pos": [round(p, 4) for p in pos],
                "seg": [[round(x, 4) for x in s] for s in last["seg"]]})
    # let the final frame settle onto exact rows
    rl = ranks(last["val"])
    for _ in range(8):
        pos = [p + (tg - p) * follow if abs(tg - p) > 0.01 else float(tg) for p, tg in zip(pos, rl)]
        out.append({**out[-1], "pos": [round(p, 4) for p in pos]})
    return out


# --------------------------------------------------------------------------- #
# HTML
# --------------------------------------------------------------------------- #
HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>__TITLE__</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  body{margin:0;background:#fff;color:#0f172a;font-family:'Segoe UI','Helvetica Neue',Arial,sans-serif}
  .wrap{max-width:1100px;margin:0 auto;padding:8px 8px 28px}
  svg{width:100%;height:auto;display:block}
  .controls{display:flex;gap:12px;align-items:center;padding:6px 48px 0}
  button,select{font:inherit;font-size:14px;border:1px solid #cbd5e1;background:#f8fafc;border-radius:8px;
    padding:6px 14px;cursor:pointer;color:#0f172a}
  button:hover{background:#eef2f7}
  input[type=range]{flex:1;accent-color:#1d4e89}
  .name{font-size:16px;fill:#0f172a;text-anchor:end}
  .val{font-size:16px;font-weight:700;fill:#0f172a}
</style></head><body><div class="wrap">
<svg id="chart" viewBox="0 0 __W__ __H__" xmlns="http://www.w3.org/2000/svg" font-family="'Segoe UI','Helvetica Neue',Arial,sans-serif">
  <rect width="__W__" height="__H__" fill="#fff"/>
  <text x="48" y="58" font-size="30" font-weight="700" fill="#0f172a">__TITLE__</text>
  <text x="48" y="88" font-size="16" fill="#475569" id="subtitle"></text>
  <g id="legend"></g>
  <g id="grid"></g>
  <g id="bars"></g>
  <text id="period" x="__PX__" y="600" font-size="86" font-weight="800" fill="#e2e8f0" text-anchor="end"></text>
  <text id="nline" x="__PX__" y="634" font-size="15" text-anchor="end" fill="#64748b"></text>
  <text x="48" y="__FY__" font-size="12" fill="#64748b" id="foot1"></text>
  <text x="48" y="__FY2__" font-size="12" fill="#64748b" id="foot2"></text>
</svg>
<div class="controls">
  <button id="play">Pause</button><button id="restart">Restart</button>
  <input id="slider" type="range" min="0" value="0">
  <select id="speed"><option value="0.5">0.5x</option><option value="1" selected>1x</option><option value="2">2x</option></select>
</div></div>
<script>
const D = __DATA__;
const NS = "http://www.w3.org/2000/svg";
const el = (n, a={}, p) => { const e = document.createElementNS(NS, n); for (const k in a) e.setAttribute(k, a[k]); if (p) p.appendChild(e); return e; };
const W=__W__, LEFT=__LEFT__, BAR_X=__BAR_X__, BAR_W=__BAR_W__, TOP_Y=__TOP_Y__, ROW=__ROW__, SHOW=D.top, MAXV=D.axis_max;
document.getElementById('subtitle').textContent =
  'Share of ' + D.who + ' that cite each reason, trailing ' + D.window_months + ' months';
const legend = document.getElementById('legend'); let lx = 48;
if (D.segments.length > 1) {   // single-stance races need no colour legend
  D.segments.forEach(s => { el('rect',{x:lx,y:106,width:14,height:14,rx:3,fill:s.color},legend);
    const t = el('text',{x:lx+22,y:118,'font-size':14,fill:'#334155'},legend); t.textContent = s.label; lx += 40 + s.label.length*7.6; });
  const lt = el('text',{x:lx+8,y:118,'font-size':13,fill:'#64748b'},legend);
  lt.textContent = '(bar colours show the stance of the ' + D.unit + ' citing the reason)';
}
const grid = document.getElementById('grid');
for (let g=0; g<=MAXV+1e-9; g+=D.grid_step) { const x = BAR_X + g/MAXV*BAR_W;
  el('line',{x1:x,x2:x,y1:TOP_Y-10,y2:TOP_Y+SHOW*ROW,stroke:'#eef2f6','stroke-width':1.5},grid);
  const t = el('text',{x:x,y:TOP_Y-16,'font-size':12,fill:'#94a3b8','text-anchor':'middle'},grid); t.textContent = Math.round(g*100)+'%'; }
const bars = document.getElementById('bars'), B = [];
D.cats.forEach((c,i) => {
  const g = el('g',{},bars);
  const cp = el('clipPath',{id:'cp'+i},g); const cr = el('rect',{x:BAR_X,y:0,height:ROW-12,rx:7},cp);
  const segs = D.segments.map(s => el('rect',{y:0,height:ROW-12,fill:s.color,'clip-path':'url(#cp'+i+')'},g));
  const nm = el('text',{class:'name',x:LEFT,y:(ROW-12)/2+5},g); nm.textContent = c;
  const vt = el('text',{class:'val',y:(ROW-12)/2+5},g);
  B.push({g,cr,segs,vt});
});
const period = document.getElementById('period'), nline = document.getElementById('nline');
document.getElementById('foot1').textContent = D.foot1;
document.getElementById('foot2').textContent = D.foot2;
function draw(i) {
  const f = D.frames[i];
  B.forEach((b,k) => {
    const p = f.pos[k], y = TOP_Y + p*ROW;
    const op = p <= SHOW-0.8 ? 1 : Math.max(0, 1 - (p-(SHOW-0.8))/0.8);
    b.g.setAttribute('transform','translate(0,'+y+')'); b.g.setAttribute('opacity', op);
    const w = Math.max(f.val[k]/MAXV*BAR_W, 0); b.cr.setAttribute('width', w);
    let x = BAR_X; f.seg[k].forEach((fr,j) => { const sw = w*fr; b.segs[j].setAttribute('x',x); b.segs[j].setAttribute('width',Math.max(sw,0)); x += sw; });
    b.vt.setAttribute('x', BAR_X + w + 10); b.vt.textContent = (f.val[k]*100).toFixed(1)+'%';
  });
  period.textContent = f.label + (f.partial ? '*' : '');
  const low = f.n < D.low_n;
  nline.textContent = f.n.toLocaleString() + ' ' + D.unit + ' coded in window' + (low ? ' (small sample, treat with caution)' : '');
  nline.setAttribute('fill', low ? '#c2410c' : '#64748b');
  slider.value = i;
}
const slider = document.getElementById('slider'); slider.max = D.frames.length-1;
let idx = 0, playing = true, last = 0, speed = 1;
function tick(ts) {
  if (playing) { const dt = ts - last; if (dt >= 1000/(D.fps*speed)) { last = ts; idx = Math.min(idx+1, D.frames.length-1); draw(idx);
    if (idx >= D.frames.length-1) { playing = false; playBtn.textContent = 'Replay'; } } }
  requestAnimationFrame(tick);
}
const playBtn = document.getElementById('play');
playBtn.onclick = () => { if (idx >= D.frames.length-1) { idx = 0; } playing = !playing; playBtn.textContent = playing ? 'Pause' : 'Play'; };
document.getElementById('restart').onclick = () => { idx = 0; draw(0); playing = true; playBtn.textContent = 'Pause'; };
slider.oninput = () => { idx = +slider.value; playing = false; playBtn.textContent = 'Play'; draw(idx); };
document.getElementById('speed').onchange = e => speed = +e.target.value;
draw(0); requestAnimationFrame(tick);
</script></body></html>
"""


def build_payload(cats, names, frames, args, coded_total, opinion_total, last_date):
    vmax = max(max(f["val"]) for f in frames)
    step = 0.05 if vmax > 0.12 else 0.02
    axis_max = math.ceil(vmax * 1.12 / step) * step
    partial_note = " *Latest quarter is partial." if frames[-1]["partial"] else ""
    posts = getattr(args, "kind", "comments") == "posts"
    unit = "videos" if posts else "comments"
    date_word = "video publish" if posts else "comment"
    stance = getattr(args, "stance", "all")
    if stance == "all":
        title, who = "Why people feel the way they do about AI", f"opinionated YouTube {unit}"
        segments = [{"label": l, "color": c} for _, l, c in SEGMENTS]
    else:
        key = STANCE_KEYS[stance]
        _, label, color = next(s for s in SEGMENTS if s[0] == key)
        title = (f"What critical {unit} say is wrong with AI" if stance == "critical"
                 else f"What supportive {unit} say is good about AI")
        who = f"{stance} ({key}) YouTube {unit}"
        segments = [{"label": label, "color": color}]
    return {
        "unit": unit,
        "title": title,
        "who": who,
        "stance": stance,
        "cats": [names[c] for c in cats],
        "segments": segments,
        "frames": interpolate(frames, STEPS),
        "top": args.top, "axis_max": axis_max, "grid_step": step,
        "window_months": args.window_months, "low_n": LOW_N, "fps": 24,
        "foot1": (f"Reason coding is in progress: {coded_total:,} of {opinion_total:,} "
                  f"{'opinion' if stance == 'all' else stance} {unit} coded "
                  f"({100 * coded_total / opinion_total:.0f}%), and coverage varies by period. Bars use {unit} "
                  f"that gave a stated reason."),
        "foot2": (f"Dates are {date_word} dates. Reasons assigned by an LLM from the codebook; stance from Jev. "
                  f"Bot flags are not applied.{partial_note}"),
    }


def write_html(payload, path):
    import html as _html
    page = (HTML.replace("__TITLE__", _html.escape(payload["title"]))
            .replace("__DATA__", json.dumps(payload, separators=(",", ":")))
            .replace("__W__", str(W)).replace("__H__", str(H)).replace("__LEFT__", str(LEFT))
            .replace("__BAR_X__", str(BAR_X)).replace("__BAR_W__", str(BAR_W))
            .replace("__TOP_Y__", str(TOP_Y)).replace("__ROW__", str(ROW))
            .replace("__PX__", str(W - 48)).replace("__FY__", str(H - 40)).replace("__FY2__", str(H - 22)))
    path.write_text(page, encoding="utf-8")


# --------------------------------------------------------------------------- #
# GIF
# --------------------------------------------------------------------------- #
def write_gif(payload, path, every=2, fps=12):
    import io
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, Rectangle
    from PIL import Image

    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    pt = lambda px: px * 0.72
    seg_colors = [s["color"] for s in payload["segments"]]
    frames = payload["frames"][::every]
    if payload["frames"][-1] is not frames[-1]:
        frames.append(payload["frames"][-1])
    show, vmax, step = payload["top"], payload["axis_max"], payload["grid_step"]
    imgs = []
    for k, f in enumerate(frames):
        fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, W)
        ax.set_ylim(H, 0)
        ax.axis("off")
        ax.text(48, 58, payload["title"], fontsize=pt(30), fontweight="bold",
                color="#0f172a", va="baseline")
        ax.text(48, 88, f"Share of {payload['who']} that cite each reason, trailing "
                f"{payload['window_months']} months", fontsize=pt(16), color="#475569", va="baseline")
        if len(payload["segments"]) > 1:
            lx = 48
            for s in payload["segments"]:
                ax.add_patch(FancyBboxPatch((lx, 106), 14, 14, boxstyle="round,pad=0,rounding_size=3",
                                            facecolor=s["color"], lw=0))
                ax.text(lx + 22, 118, s["label"], fontsize=pt(14), color="#334155", va="baseline")
                lx += 40 + len(s["label"]) * 7.6
            ax.text(lx + 8, 118, f"(bar colours show the stance of the {payload['unit']} citing the reason)",
                    fontsize=pt(13), color="#64748b", va="baseline")
        g = 0.0
        while g <= vmax + 1e-9:
            x = BAR_X + g / vmax * BAR_W
            ax.plot([x, x], [TOP_Y - 10, TOP_Y + show * ROW], color="#eef2f6", lw=1.5, zorder=0)
            ax.text(x, TOP_Y - 16, f"{round(g * 100)}%", fontsize=pt(12), color="#94a3b8", ha="center",
                    va="baseline")
            g += step
        for i, name in enumerate(payload["cats"]):
            p = f["pos"][i]
            op = 1.0 if p <= show - 0.8 else max(0.0, 1 - (p - (show - 0.8)) / 0.8)
            if op <= 0:
                continue
            y = TOP_Y + p * ROW
            w = max(f["val"][i] / vmax * BAR_W, 0.5)
            clip = FancyBboxPatch((BAR_X, y), w, ROW - 12, boxstyle="round,pad=0,rounding_size=7",
                                  facecolor="none", edgecolor="none")
            ax.add_patch(clip)
            x = BAR_X
            for j, fr in enumerate(f["seg"][i]):
                sw = w * fr
                r = Rectangle((x, y), sw, ROW - 12, facecolor=seg_colors[j], lw=0, alpha=op)
                ax.add_patch(r)
                r.set_clip_path(clip)
                x += sw
            ax.text(LEFT, y + (ROW - 12) / 2 + 5, name, fontsize=pt(16), color="#0f172a", ha="right",
                    va="baseline", alpha=op)
            ax.text(BAR_X + w + 10, y + (ROW - 12) / 2 + 5, f"{f['val'][i] * 100:.1f}%", fontsize=pt(16),
                    fontweight="bold", color="#0f172a", ha="left", va="baseline", alpha=op)
        ax.text(W - 48, 600, f["label"] + ("*" if f["partial"] else ""), fontsize=pt(86), fontweight="bold",
                color="#e2e8f0", ha="right", va="baseline", zorder=0)
        low = f["n"] < payload["low_n"]
        ax.text(W - 48, 634, f"{f['n']:,} {payload['unit']} coded in window" + (" (small sample, treat with caution)" if low else ""),
                fontsize=pt(15), color="#c2410c" if low else "#64748b", ha="right", va="baseline")
        ax.text(48, H - 40, payload["foot1"], fontsize=pt(12), color="#64748b", va="baseline")
        ax.text(48, H - 22, payload["foot2"], fontsize=pt(12), color="#64748b", va="baseline")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=100, facecolor="white")
        plt.close(fig)
        buf.seek(0)
        imgs.append(Image.open(buf).convert("RGB").quantize(colors=128, method=Image.Quantize.MEDIANCUT))
        if (k + 1) % 50 == 0:
            print(f"  rendered {k + 1}/{len(frames)} frames")
    dur = [int(1000 / fps)] * len(imgs)
    dur[-1] = 2500  # hold on the final frame
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=dur, loop=0, optimize=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--top", type=int, default=10, help="bars shown (default 10)")
    ap.add_argument("--window-months", type=int, default=12)
    ap.add_argument("--min-n", type=int, default=120,
                    help="first frame is the first quarter whose window has this many coded comments")
    ap.add_argument("--gif", action="store_true", help="also write reason_race.gif")
    ap.add_argument("--out-dir", type=Path, default=PLOTS)
    ap.add_argument("--kind", choices=["comments", "posts"], default="comments",
                    help="posts = videos, from assignments_posts_v1.jsonl (writes reason_race_posts.*)")
    ap.add_argument("--stance", choices=["all", "critical", "supportive"], default="all",
                    help="critical / supportive = only NO / YES records, one colour; "
                         "writes reason_race[_posts]_<stance>.*")
    args = ap.parse_args()

    print("Reading data ...")
    recs, names, opinion_by = load_records(args.kind)
    if args.stance == "all":
        opinion_total = sum(opinion_by.values())
    else:
        key = STANCE_KEYS[args.stance]
        recs = [r for r in recs if r[1] == key]
        opinion_total = opinion_by[key]
    if not recs:
        print(f"no coded {args.kind} found; run scripts/assign_reasons.py --kind {args.kind} first")
        return 1
    last_date = max(d for d, _, _ in recs)
    cats, frames = keyframes(recs, names, args.window_months, args.min_n, last_date)
    if len(frames) < 2:
        print("not enough coded data for a race; lower --min-n")
        return 1
    if args.stance != "all":   # one stance: every bar is a single colour
        for f in frames:
            f["seg"] = [[1.0] for _ in f["seg"]]
    # order bars by overall frequency so category indexes are stable
    payload = build_payload(cats, names, frames, args, len(recs), opinion_total, last_date)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = "reason_race_posts" if args.kind == "posts" else "reason_race"
    if args.stance != "all":
        stem += f"_{args.stance}"
    html_path = args.out_dir / f"{stem}.html"
    write_html(payload, html_path)
    print(f"{len(frames)} quarters ({frames[0]['label']} to {frames[-1]['label']}), "
          f"{len(payload['frames'])} animation frames, {len(recs):,} coded "
          f"{'videos' if args.kind == 'posts' else 'comments'}")
    print(f"wrote {html_path}")
    if args.gif:
        gif_path = args.out_dir / f"{stem}.gif"
        print("Rendering GIF ...")
        write_gif(payload, gif_path)
        print(f"wrote {gif_path} ({gif_path.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

