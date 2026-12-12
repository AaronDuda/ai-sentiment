#!/usr/bin/env python3
"""Bump chart: how the reasons people give about AI rank at key moments in AI history.

Each column is one event. For the N months starting at the event month, every reason
is scored as the share of opinionated YouTube comments (with a stated reason) that
cite it. Lines show each reason's rank among the most-cited reasons, so a reader can
follow one story across moments. One reason is highlighted; the rest are grey.

Event labels mark timing only. A shift in a column is not evidence that the event
caused it. ``--by video`` dates comments by their video's publish date instead of the
comment date, which shows whether a shift comes from new videos or from new comments
on older videos.

Also writes a diagnostics CSV per moment: the highlighted reason's share with a
channel-level cluster-bootstrap 95% interval, its rank interval, and how much of it
comes from the top 5 videos (a high value means a few videos drive the result).

Data: ``reason_codebook/assignments_v1.jsonl`` joined to the comment and post masters.

Usage
-----
    uv run python scripts/plot_reason_bump.py
    uv run python scripts/plot_reason_bump.py --highlight energy_and_environment
    uv run python scripts/plot_reason_bump.py --by video --top 6 --months 3

Outputs in ``output_classified/plots/``:
    reason_bump_<highlight>[_video].svg
    reason_bump_<highlight>[_video]_diagnostics.csv
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import html
import json
from collections import Counter
from pathlib import Path
import os

import numpy as np

REPO = Path(__file__).resolve().parent.parent
CLASSIFIED = REPO / os.environ.get("AI_SENTIMENT_OUT", "output_classified")
COMMENTS = CLASSIFIED / "masters" / "comments_classified.jsonl"
POSTS = CLASSIFIED / "masters" / "posts_classified.jsonl"
ASSIGN = CLASSIFIED / "reason_codebook" / "assignments_v1.jsonl"
ASSIGN_POSTS = CLASSIFIED / "reason_codebook" / "assignments_posts_v1.jsonl"   # --kind posts
CODEBOOK = CLASSIFIED / "reason_codebook" / "reason_codebook_v1.json"
PLOTS = CLASSIFIED / "plots"

SPECIAL = {"general_sentiment", "promotion_or_spam", "off_topic_or_unclear"}
HIDDEN = SPECIAL | {"other"}          # never drawn as a line
OPINION = {"YES", "NO", "DEPENDS", "UNSURE"}
MIN_KEEP = 30                         # columns with fewer reasoned comments are dropped

# (header lines, date label, first day of window). Edit freely.
MOMENTS = [
    (("GPT-3",), "Jun 2020", dt.date(2020, 6, 1)),
    (("ChatGPT", "launch"), "Dec 2022", dt.date(2022, 12, 1)),
    (("GPT-4 and", "pause letter"), "Mar 2023", dt.date(2023, 3, 1)),
    (("Altman", "ousted"), "Nov 2023", dt.date(2023, 11, 1)),
    (("Sora", "revealed"), "Feb 2024", dt.date(2024, 2, 1)),
    (("DeepSeek R1", "and Stargate"), "Jan 2025", dt.date(2025, 1, 1)),
    (("Anthropic", "shutdown"), "Jun 2026", dt.date(2026, 6, 1)),
]

ACCENT = "#c2410c"
# plain mode (--highlight none): one colour per reason, colour-blind-safe (Okabe-Ito + extras)
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000",
           "#8C564B", "#999933", "#7F7F7F"]
STANCE_KEYS = {"critical": "NO", "supportive": "YES"}
INK, MUTED, FAINT = "#0f172a", "#64748b", "#94a3b8"
GREY_LINE, GREY_DOT = "#dde2e8", "#c3cad4"
FONT = "'Segoe UI','Helvetica Neue',Arial,sans-serif"


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def add_months(d: dt.date, m: int) -> dt.date:
    k = d.month - 1 + m
    return dt.date(d.year + k // 12, k % 12 + 1, 1)


def load_posts(stance_key=None):
    """--kind posts: one record per video, dated by publish date, clustered by channel.
    ``stance_key`` ("NO"/"YES") keeps only videos with that Jev stance."""
    book = json.loads(CODEBOOK.read_text(encoding="utf-8"))
    names = {c["id"]: c["name"] for c in book["categories"]}
    assigned = {r["record_id"]: [x["code"] for x in r["reasons"]] for r in read_jsonl(ASSIGN_POSTS)}
    recs, opinion_total, coded = [], 0, 0
    for p in read_jsonl(POSTS):
        if p.get("platform") != "youtube":
            continue
        cat = (p.get("jev_category") or {}).get("category")
        if cat not in OPINION or (stance_key and cat != stance_key):
            continue
        opinion_total += 1
        codes = assigned.get(p["record_id"])
        if codes is None:
            continue
        coded += 1
        real = sorted({c for c in codes if c not in SPECIAL})
        day = (p.get("published_at") or "")[:10]
        if not day or not real:
            continue
        recs.append((dt.date.fromisoformat(day), p["record_id"], p.get("author_id") or p["record_id"], real))
    return names, recs, coded, opinion_total


def load(by: str, stance_key=None):
    book = json.loads(CODEBOOK.read_text(encoding="utf-8"))
    names = {c["id"]: c["name"] for c in book["categories"]}
    assigned = {r["record_id"]: [x["code"] for x in r["reasons"]] for r in read_jsonl(ASSIGN)}

    posts = {}
    for p in read_jsonl(POSTS):
        if p.get("platform") == "youtube":
            posts[p["record_id"]] = (p.get("author_id") or p["record_id"],
                                     (p.get("published_at") or "")[:10])

    recs, opinion_total, coded = [], 0, 0
    for r in read_jsonl(COMMENTS):
        if r.get("platform") != "youtube":
            continue
        cat = (r.get("jev_category") or {}).get("category")
        if cat not in OPINION or (stance_key and cat != stance_key):
            continue
        opinion_total += 1
        codes = assigned.get(r["record_id"])
        if codes is None:
            continue
        coded += 1
        pid = r.get("post_record_id")
        channel, vdate = posts.get(pid, (f"orphan:{pid}", ""))
        day = (r.get("published_at") or "")[:10] if by == "comment" else vdate
        real = sorted({c for c in codes if c not in SPECIAL})
        if not day or not real:
            continue
        recs.append((dt.date.fromisoformat(day), pid, channel, real))
    return names, recs, coded, opinion_total


def moment_matrix(rows, code_ids):
    """Per-channel counts: column 0 = reasoned comments, then one column per code."""
    col = {c: i + 1 for i, c in enumerate(code_ids)}
    chans: dict[str, int] = {}
    data = []
    for _pid, ch, real in rows:
        j = chans.setdefault(ch, len(chans))
        if j == len(data):
            data.append(np.zeros(len(code_ids) + 1))
        data[j][0] += 1
        for c in real:
            if c in col:
                data[j][col[c]] += 1
    return np.array(data)


def ranks_of(shares: np.ndarray) -> np.ndarray:
    """1 = highest share; ties broken by index (stable)."""
    order = np.argsort(-shares, kind="stable")
    r = np.empty(len(shares), dtype=int)
    r[order] = np.arange(1, len(shares) + 1)
    return r


# --------------------------------------------------------------------------- #
# SVG
# --------------------------------------------------------------------------- #
def esc(s) -> str:
    return html.escape(str(s), quote=True)


def text(x, y, s, size=14, fill=INK, anchor="start", weight="normal", halo=False, style=""):
    h = ' paint-order="stroke" stroke="#ffffff" stroke-width="6" stroke-linejoin="round"' if halo else ""
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}"{h}{style}>{esc(s)}</text>')


def curve(points) -> str:
    (x0, y0), rest = points[0], points[1:]
    d = f"M{x0:.1f},{y0:.1f}"
    for x1, y1 in rest:
        mx = (x0 + x1) / 2
        d += f" C{mx:.1f},{y0:.1f} {mx:.1f},{y1:.1f} {x1:.1f},{y1:.1f}"
        x0, y0 = x1, y1
    return d


def render_svg(cols, disp, names, hl, args, coded, opinion_total) -> str:
    K = len(disp)
    W = 1400
    X0, X1 = 310, W - 310
    PT, ROW = 268, 62
    bottom = PT + (K - 1) * ROW
    H = bottom + 175
    xs = [X0 + i * (X1 - X0) / max(len(cols) - 1, 1) for i in range(len(cols))]
    y_of = lambda r: PT + (r - 1) * ROW
    plain = hl is None
    hi = None if plain else disp.index(hl)

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
           f'font-family="{FONT}">', f'<rect width="{W}" height="{H}" fill="#ffffff"/>']

    # title block
    unit = "videos" if args.kind == "posts" else "comments"
    stance = getattr(args, "stance", "all")
    if stance == "all":
        title, who = "What people argue about at AI's big moments", f"opinionated YouTube {unit}"
    else:
        title = f"What {stance} {unit} argue about at AI's big moments"
        who = f"{stance} ({STANCE_KEYS[stance]}) YouTube {unit}"
    out.append(text(60, 62, title, 30, INK, weight="700"))
    dated = "comment date" if args.by == "comment" and args.kind != "posts" else "video publish date"
    out.append(text(60, 94, f"Rank of the {K} most-cited reasons in {who}, "
                            f"{args.months} months from each event (by {dated})", 16, MUTED))
    if plain:
        out.append(text(60, 128, f"Each reason has its own colour. The % next to each name is its share of "
                                 f"{unit} at the first and last moment.", 15, MUTED))
    else:
        out.append(f'<circle cx="68" cy="125" r="8" fill="{ACCENT}"/>')
        out.append(text(84, 131, f"{names[hl]}", 16, ACCENT, weight="700"))
        out.append(text(84 + 9.2 * len(names[hl]) + 14, 131,
                        f"highlighted; label above each dot is its share of {unit}", 15, MUTED))

    # column guides and headers
    for x, c in zip(xs, cols):
        small = c["small"]
        out.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{PT - 30}" y2="{bottom + 30}" '
                   f'stroke="#f1f4f7" stroke-width="2"/>')
        hy = 178 if len(c["head"]) == 2 else 198
        for k, line in enumerate(c["head"]):
            out.append(text(x, hy + k * 20, line, 16, FAINT if small else INK, "middle", "700"))
        out.append(text(x, 222, c["date"], 14, FAINT if small else MUTED, "middle"))
        n_col = ACCENT if small else FAINT
        out.append(text(x, bottom + 58, f"n = {c['n']:,}", 13, n_col, "middle"))
        if small:
            out.append(text(x, bottom + 76, "small sample", 12, ACCENT, "middle"))

    if plain:
        # every reason in its own colour; labels carry the first/last share
        for i in range(K):
            color = PALETTE[i % len(PALETTE)]
            pts = [(x, y_of(c["rank"][i])) for x, c in zip(xs, cols)]
            out.append(f'<path d="{curve(pts)}" fill="none" stroke="{color}" stroke-width="4.5" '
                       f'stroke-linecap="round" opacity="0.9"/>')
            for (x, y), c in zip(pts, cols):
                fill = "#ffffff" if c["small"] else color
                out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="7" fill="{fill}" stroke="{color}" '
                           f'stroke-width="2.5"/>')
        for i in range(K):
            color = PALETTE[i % len(PALETTE)]
            first, last = cols[0]["share"][i] * 100, cols[-1]["share"][i] * 100
            out.append(text(X0 - 30, y_of(cols[0]["rank"][i]) + 5, f"{names[disp[i]]}  {first:.0f}%",
                            16, color, "end", "700"))
            out.append(text(X1 + 30, y_of(cols[-1]["rank"][i]) + 5, f"{last:.0f}%  {names[disp[i]]}",
                            16, color, "start", "700"))
    # grey lines first, highlight last
    order = [] if plain else [i for i in range(K) if i != hi] + [hi]
    for i in order:
        pts = [(x, y_of(c["rank"][i])) for x, c in zip(xs, cols)]
        is_hl = i == hi
        out.append(f'<path d="{curve(pts)}" fill="none" stroke="{ACCENT if is_hl else GREY_LINE}" '
                   f'stroke-width="{6 if is_hl else 4}" stroke-linecap="round" '
                   f'opacity="{1 if is_hl else 0.95}"/>')
        if not is_hl:
            for (x, y), c in zip(pts, cols):
                fill = "#ffffff" if c["small"] else GREY_DOT
                out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="{fill}" '
                           f'stroke="{GREY_DOT}" stroke-width="2"/>')

    # end labels (highlight mode)
    for i in (range(0) if plain else range(K)):
        is_hl = i == hi
        col_ = ACCENT if is_hl else "#334155"
        wt = "700" if is_hl else "normal"
        out.append(text(X0 - 30, y_of(cols[0]["rank"][i]) + 5, names[disp[i]], 16, col_, "end", wt))
        out.append(text(X1 + 30, y_of(cols[-1]["rank"][i]) + 5, names[disp[i]], 16, col_, "start", wt))

    # highlight dots, rank numbers, share labels, rank changes
    prev = None
    for x, c in ([] if plain else zip(xs, cols)):
        r = int(c["rank"][hi])
        y = y_of(r)
        hollow = c["small"]
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="16" fill="{"#ffffff" if hollow else ACCENT}" '
                   f'stroke="{ACCENT}" stroke-width="3"/>')
        out.append(text(x, y + 5, r, 15, ACCENT if hollow else "#ffffff", "middle", "700"))
        out.append(text(x, y - 26, f"{c['share'][hi] * 100:.0f}%", 15, ACCENT, "middle", "700", halo=True))
        if prev is not None and abs(prev - r) >= 2:
            up = r < prev
            label = f"{'▲' if up else '▼'} {abs(prev - r)}"
            out.append(text(x, y + 40, label, 13, ACCENT if up else MUTED, "middle", "700", halo=True))
        prev = r

    # footer
    cov = 100 * coded / opinion_total if opinion_total else 0
    one = unit[:-1]
    f1 = (f"Share = {unit} citing the reason / {who} that gave a stated reason "
          f"in the window. A {one} can cite up to 3 reasons. Rank is among the {K} reasons shown.")
    f2 = (f"Event labels mark timing, not cause. Hollow dots: fewer than {args.min_n} reasoned {unit}. "
          f"Reasons LLM-assigned from codebook v1 ({coded:,} of {opinion_total:,} "
          f"{'opinion' if stance == 'all' else stance} {unit} coded, "
          f"{cov:.0f}%); stance from Jev; bot flags not applied.")
    out.append(text(60, H - 48, f1, 12.5, MUTED))
    out.append(text(60, H - 28, f2, 12.5, MUTED))
    out.append("</svg>")
    return "\n".join(out)


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--highlight", default="none",
                    help="codebook id to highlight in orange, or 'none' (default) for a plain chart "
                         "with every reason in its own colour")
    ap.add_argument("--stance", choices=["all", "critical", "supportive"], default="all",
                    help="critical / supportive = only NO / YES comments (or videos)")
    ap.add_argument("--top", type=int, default=7, help="reasons shown (default 7)")
    ap.add_argument("--months", type=int, default=3, help="window length from the event month")
    ap.add_argument("--min-n", type=int, default=150, help="below this, the column is marked small")
    ap.add_argument("--by", choices=["comment", "video"], default="comment")
    ap.add_argument("--reps", type=int, default=2000, help="bootstrap replicates")
    ap.add_argument("--seed", type=int, default=133)
    ap.add_argument("--out-dir", type=Path, default=PLOTS)
    ap.add_argument("--kind", choices=["comments", "posts"], default="comments",
                    help="posts = videos, from assignments_posts_v1.jsonl (dated by publish date, "
                         "bootstrapped by channel)")
    args = ap.parse_args()

    print("Reading data ...")
    skey = STANCE_KEYS.get(args.stance)
    names, recs, coded, opinion_total = (load_posts(skey) if args.kind == "posts" else load(args.by, skey))
    if not recs:
        print(f"no coded {args.kind} found; run scripts/assign_reasons.py --kind {args.kind} first")
        return 1
    hl = None if args.highlight.lower() == "none" else args.highlight
    if hl is not None and (hl not in names or hl in HIDDEN):
        print(f"unknown or non-topic reason: {hl}. Options: none, "
              + ", ".join(c for c in names if c not in HIDDEN))
        return 2
    code_ids = [c for c in names if c not in HIDDEN]

    # per-moment data
    raw = []
    for head, date_label, start in MOMENTS:
        end = add_months(start, args.months)
        rows = [(pid, ch, real) for d, pid, ch, real in recs if start <= d < end]
        n = len(rows)
        if n < MIN_KEEP:
            print(f"  dropping {' '.join(head)} ({date_label}): only {n} reasoned comments")
            continue
        M = moment_matrix(rows, code_ids)
        tot = M.sum(axis=0)
        raw.append({"head": head, "date": date_label, "start": start, "end": end, "rows": rows,
                    "M": M, "n": n, "small": n < args.min_n, "share_all": tot[1:] / tot[0]})
    if len(raw) < 2:
        print("fewer than 2 usable moments; nothing to plot")
        return 1

    # pick the reasons to show: top-K by mean share across moments, highlight always in
    mean_share = np.mean([c["share_all"] for c in raw], axis=0)
    top = [code_ids[i] for i in np.argsort(-mean_share, kind="stable")[: args.top]]
    if hl is not None and hl not in top:
        top[-1] = hl
    idx = [code_ids.index(c) for c in top]
    hi = top.index(hl) if hl is not None else None

    rng = np.random.default_rng(args.seed)
    diag = []
    for c in raw:
        share = c["share_all"][idx]
        c["share"], c["rank"] = share, ranks_of(share)

        # channel-level cluster bootstrap of every displayed reason's share (and the highlight's rank)
        M = c["M"][:, [0] + [i + 1 for i in idx]]
        nc = len(M)
        boots = np.empty((args.reps, len(idx)))
        for b in range(args.reps):
            t = np.bincount(rng.integers(0, nc, nc), minlength=nc) @ M
            boots[b] = t[1:] / t[0]
        lo_all, hi_all = np.percentile(boots, [2.5, 97.5], axis=0)

        row = {"moment": " ".join(c["head"]), "window_start": c["start"].isoformat(),
               "window_end_excl": c["end"].isoformat(), "n_reasoned": c["n"],
               "n_videos": len({pid for pid, _, _ in c["rows"]}), "n_channels": nc,
               "small_sample": c["small"]}
        if hi is not None:
            bs_rank = 1 + np.sum(boots > boots[:, [hi]], axis=1)
            rlo, rhi = np.percentile(bs_rank, [2.5, 97.5])
            # concentration: top-5 videos (comments) or top-5 channels (videos) behind the highlight
            vids = Counter((ch if args.kind == "posts" else pid) for pid, ch, real in c["rows"] if hl in real)
            hl_total = sum(vids.values())
            top5 = sum(v for _, v in vids.most_common(5)) / hl_total if hl_total else float("nan")
            row.update({"hl_rank": int(c["rank"][hi]), "hl_rank_lo": int(rlo), "hl_rank_hi": int(rhi),
                        "hl_share": round(float(share[hi]), 4), "hl_share_lo": round(float(lo_all[hi]), 4),
                        "hl_share_hi": round(float(hi_all[hi]), 4), "hl_comments": hl_total,
                        "hl_top5_video_share": round(top5, 3)})
        for k, code in enumerate(top):
            row[f"rank_{code}"] = int(c["rank"][k])
            row[f"share_{code}"] = round(float(share[k]), 4)
            row[f"lo_{code}"] = round(float(lo_all[k]), 4)
            row[f"hi_{code}"] = round(float(hi_all[k]), 4)
        diag.append(row)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"reason_bump_{hl if hl else 'plain'}"
    if args.kind == "posts":
        stem += "_posts"
    elif args.by == "video":
        stem += "_video"
    if args.stance != "all":
        stem += f"_{args.stance}"
    svg_path = args.out_dir / f"{stem}.svg"
    svg_path.write_text(render_svg(raw, top, names, hl, args, coded, opinion_total), encoding="utf-8")
    csv_path = args.out_dir / f"{stem}_diagnostics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(diag[0]))
        w.writeheader()
        w.writerows(diag)

    if hl is not None:
        print(f"\n{names[hl]} by moment (95% channel-bootstrap intervals):")
        top_name = "top-5 chans" if args.kind == "posts" else "top-5 videos"
        print(f"  {'moment':<26}{'n':>7}{'rank':>6}{'rank CI':>10}{'share':>8}{'share CI':>16}{top_name:>14}")
        for d in diag:
            print(f"  {d['moment']:<26}{d['n_reasoned']:>7,}{d['hl_rank']:>6}"
                  f"{d['hl_rank_lo']:>5}-{d['hl_rank_hi']:<4}{d['hl_share'] * 100:>7.1f}%"
                  f"{d['hl_share_lo'] * 100:>8.1f}-{d['hl_share_hi'] * 100:.1f}%"
                  f"{d['hl_top5_video_share'] * 100:>13.0f}%")
    else:
        print(f"\nShare by moment ({args.stance}; 95% intervals in the CSV):")
        print(f"  {'reason':<34}" + "".join(f"{' '.join(c['head'])[:12]:>13}" for c in raw))
        for k, code in enumerate(top):
            print(f"  {names[code][:33]:<34}" + "".join(f"{c['share'][k] * 100:>12.1f}%" for c in raw))
        print("  " + " " * 34 + "".join(f"{'n=' + format(c['n'], ','):>13}" for c in raw))
    print(f"\nwrote {svg_path}\nwrote {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
