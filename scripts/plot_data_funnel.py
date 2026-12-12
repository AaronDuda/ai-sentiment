#!/usr/bin/env python3
"""Sankey diagram: how much of the raw comment data is usable for sentiment analysis.

Flow (every number is computed from the files, nothing is typed in):

    raw comment records  ->  duplicate re-scrapes (dropped)  |  unique comments
    unique comments      ->  no opinion about AI             |  opinion about AI
    opinion about AI     ->  usable for sentiment analysis   |  set aside
                             (``--stances`` instead shows Critical / Supportive / Mixed / Undecided)

Which stances count as "usable" is ``--usable`` (default YES,NO).

Raw records = every line in ``output/<platform>/*/comments/*.jsonl`` (the collector
re-scrapes popular videos, so the same comment appears many times). Unique comments
and Jev labels come from ``output_classified/masters/comments_classified.jsonl``.

Writes ``output_classified/plots/data_funnel.svg`` (vector, hover tooltips) and
``data_funnel.png``. No third-party packages beyond matplotlib.

Usage
-----
    python scripts/plot_data_funnel.py
    python scripts/plot_data_funnel.py --platform all --usable YES,NO,DEPENDS
    python scripts/plot_data_funnel.py --no-png
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from filter_bots import load_drop_ids  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
OUT_RAW = REPO / "output"
DATA_DIR = os.environ.get("AI_SENTIMENT_OUT", "output_classified")
SUBSET = Path(DATA_DIR).name != "output_classified"   # e.g. the transcript-labelled build
MASTER = REPO / DATA_DIR / "masters" / "comments_classified.jsonl"
FULL_MASTER = REPO / "output_classified" / "masters" / "comments_classified.jsonl"   # for a subset build
PLOTS = REPO / DATA_DIR / "plots"

STANCES = {  # jev label -> (plain-English name, colour)
    "NO": ("Critical", "#E69F00"),
    "YES": ("Supportive", "#009E73"),
    "DEPENDS": ("Mixed or conditional", "#56B4E9"),
    "UNSURE": ("Undecided", "#A8A79C"),
}

C_RAW, C_UNIQUE, C_DUP = "#334155", "#5b6b80", "#c3ccd6"
C_NOOP, C_OPINION = "#9aa6b2", "#0f766e"
C_USABLE, C_ASIDE = "#1d4e89", "#b8c0ca"

W, H = 1500, 840
TOP, PLOT_H = 210, 520
COL_X = [215, 450, 685, 920]
COL_X_BOTS = [215, 420, 625, 830, 1035]   # one extra column: bot filter
W_BOTS = 1560
NODE_W = 20
MIN_H = 4.0
GAP = {0: 0, 1: 26, 2: 26, 3: 38}
STANCE_GAP = 38
BRACKET_DX = 236  # from the stance nodes to the bracket line
FONT = "'Segoe UI', 'Helvetica Neue', Arial, sans-serif"


# --------------------------------------------------------------------------- #
# counting
# --------------------------------------------------------------------------- #
RID_RE = re.compile(rb'"record_id"\s*:\s*"([^"]+)"')


def count_raw(platforms: list[str], only_ids: set[str] | None = None) -> int:
    """Raw comment lines under output/. With ``only_ids``, count only the raw copies of
    those comments (used for a subset build such as the transcript one)."""
    n = 0
    for plat in platforms:
        if not (OUT_RAW / plat).is_dir():
            continue
        for p in (OUT_RAW / plat).rglob("*.jsonl"):
            if "comments" not in p.parts:
                continue
            with p.open("rb") as fh:
                if only_ids is None:
                    n += sum(1 for line in fh if line.strip())
                else:
                    for line in fh:
                        m = RID_RE.search(line)
                        if m and m.group(1).decode("utf-8", "replace") in only_ids:
                            n += 1
    return n


def master_ids(platforms: list[str]) -> set[str]:
    ids = set()
    with MASTER.open("r", encoding="utf-8") as fh:
        for line in fh:
            m = RID_RE.search(line.encode("utf-8"))
            if m and any(f'"platform": "{p}"' in line for p in platforms):
                ids.add(m.group(1).decode("utf-8"))
    return ids


def count_unique(path: Path, platforms: list[str]) -> int:
    ids = set()
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            m = RID_RE.search(line.encode("utf-8"))
            if m and any(f'"platform": "{p}"' in line for p in platforms):
                ids.add(m.group(1))
    return len(ids)


def count_master(platforms: list[str], drop_ids=None, checked_ids=None):
    """Returns (counts by Jev label, bot info). Bot info is None unless ``drop_ids`` is given:
    {"dropped": Counter by stance, "unchecked": opinion comments with no bot flag}."""
    counts: dict[str, int] = {}
    dropped: Counter = Counter()
    unchecked = 0
    seen: set[str] = set()
    with MASTER.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("platform") not in platforms or rec["record_id"] in seen:
                continue
            seen.add(rec["record_id"])
            cat = (rec.get("jev_category") or {}).get("category") or "UNLABELED"
            counts[cat] = counts.get(cat, 0) + 1
            if drop_ids is not None and cat in STANCES:
                if rec["record_id"] in drop_ids:
                    dropped[cat] += 1
                if checked_ids is not None and rec["record_id"] not in checked_ids:
                    unchecked += 1
    bot = {"dropped": dropped, "unchecked": unchecked} if drop_ids is not None else None
    return counts, bot


# --------------------------------------------------------------------------- #
# layout
# --------------------------------------------------------------------------- #
class Node:
    def __init__(self, key, label, sub, col, order, color, value):
        self.key, self.label, self.sub = key, label, sub
        self.col, self.order, self.color, self.value = col, order, color, value
        self.x = COL_X[col]
        self.y = 0.0
        self.h = 0.0
        self.out_off = 0.0
        self.in_off = 0.0


def pct(a, b):
    return f"{100 * a / b:.1f}%" if b else "n/a"


def build(raw, counts, usable, platform_label, bot=None, bot_conf=0.9, show_stances=False,
          full_unique=None):
    """``raw=None`` drops the raw/duplicate stage: the funnel starts at unique comments.
    ``full_unique`` (subset builds): all unique comments before the subset filter; adds a
    "Has a transcript / No transcript" stage after the unique-comments stage."""
    total_unique = sum(counts.values())   # comments in this (possibly subset) build
    has_raw = raw is not None
    tc = 1 if full_unique is not None else 0          # extra transcript column
    all_unique = full_unique if tc else total_unique
    no_tr = max(all_unique - total_unique, 0)
    base = raw if has_raw else all_unique
    base_name = "raw" if has_raw else "comments"
    shift = 0 if has_raw else 1   # without the raw column every stage moves one column left
    dup = max(raw - all_unique, 0) if has_raw else 0
    noop = counts.get("NOT_APPLICABLE", 0)
    stance_all = {k: counts.get(k, 0) for k in STANCES}
    opinion = sum(stance_all.values())
    dropped_by = {k: (bot["dropped"].get(k, 0) if bot else 0) for k in STANCES}
    dropped_n = sum(dropped_by.values())
    kept_n = opinion - dropped_n
    stance_n = {k: stance_all[k] - dropped_by[k] for k in STANCES}
    sc = (4 if bot else 3) - shift + tc   # column of the stance nodes
    unlabeled = counts.get("UNLABELED", 0)
    use_keys = [k for k in STANCES if k in usable]
    aside_keys = [k for k in STANCES if k not in usable]
    usable_n = sum(stance_n[k] for k in use_keys)
    aside_n = sum(stance_n[k] for k in aside_keys)

    nodes = {}

    def add(key, label, sub, col, order, color, value):
        if key in STANCES or key in ("usable", "aside"):
            pass                                   # placed at ``sc``, already shifted
        elif key in ("tr", "notr"):
            col = 2 - shift                        # the transcript stage
        else:
            col = col - shift + (tc if col >= 2 else 0)
        nodes[key] = Node(key, label, sub, col, order, color, value)

    if has_raw:
        add("raw", "Raw comment records", f"{raw:,} collected", 0, 0, C_RAW, raw)
        add("uniq", "Unique comments", f"{all_unique:,} \u00b7 {pct(all_unique, raw)} of raw", 1, 0, C_UNIQUE, all_unique)
        add("dup", "Duplicate re-scrapes", f"{dup:,} \u00b7 {pct(dup, raw)} of raw", 1, 1, C_DUP, dup)
    else:
        add("uniq", "Unique comments", f"{all_unique:,} classified", 1, 0, C_UNIQUE, all_unique)
    if tc:
        add("tr", "Has a transcript", f"{total_unique:,} \u00b7 {pct(total_unique, all_unique)} of unique",
            2, 0, C_UNIQUE, total_unique)
        add("notr", "No transcript", f"{no_tr:,} \u00b7 {pct(no_tr, all_unique)} of unique \u00b7 dropped",
            2, 1, C_DUP, no_tr)
    of = "of transcript set" if tc else "of unique"
    add("opin", "Opinion about AI", f"{opinion:,} \u00b7 {pct(opinion, total_unique)} {of}", 2, 0, C_OPINION, opinion)
    add("noop", "No opinion about AI", f"{noop:,} \u00b7 {pct(noop, total_unique)} {of}", 2, 1, C_NOOP, noop)
    if unlabeled:
        add("unl", "Not yet classified", f"{unlabeled:,}", 2, 2, "#d6dbe1", unlabeled)
    if bot:
        add("kept", "Kept after bot filter", f"{kept_n:,} \u00b7 {pct(kept_n, opinion)} of opinion", 3, 0, C_OPINION, kept_n)
        if dropped_n:
            add("bot", "Dropped: likely bot", f"{dropped_n:,} \u00b7 BOT at conf \u2265 {bot_conf:.2f}", 3, 1, "#b42318", dropped_n)
    if show_stances:
        order = 0
        for k in use_keys + aside_keys:
            name, color = STANCES[k]
            add(k, f"{name}", f"{k} \u00b7 {stance_n[k]:,} \u00b7 {pct(stance_n[k], total_unique)}", sc, order, color, stance_n[k])
            order += 1
    else:
        add("usable", "Usable for sentiment analysis",
            f"{usable_n:,} \u00b7 {pct(usable_n, base)} of {base_name} \u00b7 clear {' or '.join(use_keys)} stance",
            sc, 0, C_USABLE, usable_n)
        if aside_n:
            add("aside", "Set aside", f"{aside_n:,} \u00b7 mixed or undecided stance", sc, 1, C_ASIDE, aside_n)
    pre = "tr" if tc else "uniq"   # node the opinion split flows out of
    links = [("raw", "uniq", all_unique, C_UNIQUE), ("raw", "dup", dup, C_DUP),
             ("uniq", "tr", total_unique, C_UNIQUE), ("uniq", "notr", no_tr, C_DUP),
             (pre, "opin", opinion, C_OPINION), (pre, "noop", noop, C_NOOP)]
    if unlabeled:
        links.append((pre, "unl", unlabeled, "#d6dbe1"))
    if bot:
        links.append(("opin", "kept", kept_n, C_OPINION))
        links.append(("opin", "bot", dropped_n, "#b42318"))
    src = "kept" if bot else "opin"
    if show_stances:
        for k in STANCES:
            links.append((src, k, stance_n[k], STANCES[k][1]))
    else:
        links.append((src, "usable", usable_n, C_USABLE))
        links.append((src, "aside", aside_n, C_ASIDE))
    links = [l for l in links if l[2] > 0 and l[0] in nodes and l[1] in nodes]

    scale = (PLOT_H - GAP[1]) / base
    cols: dict[int, list[Node]] = {}
    for n in nodes.values():
        cols.setdefault(n.col, []).append(n)
    for c, lst in cols.items():
        lst.sort(key=lambda n: n.order)
        y = TOP
        gap = STANCE_GAP if c == sc else GAP.get(c, 26)
        for n in lst:
            n.h = max(n.value * scale, MIN_H)
            n.y = y
            y += n.h + gap
    # live links with geometry, ordered to avoid crossings
    geo = []
    for (s, t, v, color) in links:
        geo.append({"s": nodes[s], "t": nodes[t], "v": v, "color": color, "th": v * scale})
    for n in nodes.values():
        outs = sorted([g for g in geo if g["s"] is n], key=lambda g: g["t"].order)
        off = 0.0
        for g in outs:
            g["y0"] = n.y + off
            off += g["th"]
        ins = sorted([g for g in geo if g["t"] is n], key=lambda g: g["s"].order)
        off = 0.0
        for g in ins:
            g["y1"] = n.y + off
            off += g["th"]
    brackets = []
    for keys, n_val, title, color in ((use_keys, usable_n, "Usable for sentiment analysis", C_USABLE),
                                      (aside_keys, aside_n, "Set aside", "#8a94a0")):
        members = [nodes[k] for k in keys if k in nodes and nodes[k].value > 0]
        if not members:
            continue
        brackets.append({
            "x": COL_X[sc] + BRACKET_DX,
            "y0": members[0].y - 6,
            "y1": members[-1].y + max(members[-1].h, 34),
            "color": color, "title": title,
            "sub": f"{', '.join(keys)} \u00b7 {n_val:,} \u00b7 {pct(n_val, base)} of {base_name}",
        })
    summary = {
        "raw": raw, "has_raw": has_raw, "unique": all_unique, "dup": dup, "noop": noop, "opinion": opinion,
        "transcript": total_unique if tc else None, "no_transcript": no_tr,
        "usable": usable_n, "aside": aside_n, "use_keys": use_keys, "aside_keys": aside_keys,
        "stance": stance_n, "brackets": brackets,
        "bot": bool(bot), "bot_conf": bot_conf, "kept": kept_n, "dropped": dropped_n,
        "dropped_by": dropped_by,
        "bot_note": (f"Bot filter: comments Jev labels BOT with confidence \u2265 {bot_conf:.2f} are dropped "
                     f"({dropped_n:,}). {bot['unchecked']:,} of {opinion:,} opinion comments "
                     f"({pct(bot['unchecked'], opinion)}) have no bot flag yet and are kept unchecked.")
        if bot else "",
    }
    return nodes, geo, summary, platform_label


# --------------------------------------------------------------------------- #
# SVG
# --------------------------------------------------------------------------- #
def ribbon_d(g):
    x0 = g["s"].x + NODE_W
    x1 = g["t"].x
    xm = (x0 + x1) / 2
    y0t, y0b = g["y0"], g["y0"] + g["th"]
    y1t, y1b = g["y1"], g["y1"] + g["th"]
    return (x0, xm, x1, y0t, y0b, y1t, y1b)


def label_pos(n):
    """(x, y_name, y_sub, text_anchor). The opinion node is labelled above it so the
    text does not sit on the ribbons that fan out of it."""
    cy = n.y + n.h / 2
    if n.col == 0:
        return n.x - 14, cy - 3, cy + 15, "end"
    if n.key in ("opin", "kept", "tr", "uniq"):
        return n.x, n.y - 36, n.y - 18, "start"
    if n.key == "bot":   # tiny dead-end node: label to its left, clear of the ribbons on the right
        return n.x - 12, cy - 3, cy + 15, "end"
    return n.x + NODE_W + 12, cy - 3, cy + 15, "start"


def flow_line(summary):
    mid = (f" \u2192 {summary['kept']:,} kept after dropping {summary['dropped']:,} likely bots"
           if summary.get("bot") else "")
    start = f"{summary['raw']:,} raw records \u2192 " if summary.get("has_raw", True) else ""
    tr = (f"{summary['transcript']:,} on videos with a transcript \u2192 "
          if summary.get("transcript") is not None else "")
    return (f"{start}{summary['unique']:,} unique comments \u2192 {tr}"
            f"{summary['opinion']:,} with an opinion about AI{mid} \u2192 {summary['usable']:,} with a clear stance")


def subtitle(platform_label):
    scope = ("; stance labelled with the video's transcript as context, so comments on videos "
             "without a transcript are dropped" if SUBSET else "")
    return (f"{platform_label} comments about AI{scope}. "
            f"Ribbon width is proportional to the number of comments.")


def title_text(summary):
    """The headline number is the title: share of raw records (or of unique comments when
    there is no raw stage) that end up usable."""
    big, _ = headline(summary)
    if summary.get("has_raw", True):
        return f"Only {big} of the raw data is usable for sentiment analysis"
    return f"Only {big} of classified comments are usable for sentiment analysis"


def headline(summary):
    base = summary["raw"] if summary.get("has_raw", True) else summary["unique"]
    return (f"{100 * summary['usable'] / base:.1f}%",
            f"{100 * summary['usable'] / summary['unique']:.1f}%")


def render_svg(nodes, geo, summary, platform_label, path: Path):
    big, big_u = headline(summary)
    o = []
    o.append(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
             f'font-family="{FONT}">')
    o.append('<rect width="100%" height="100%" fill="#ffffff"/>')
    o.append('<defs><style>.halo{paint-order:stroke;stroke:#fff;stroke-width:4px;stroke-linejoin:round}'
             '.rib{transition:opacity .15s}.rib:hover{opacity:.95}</style></defs>')
    o.append(f'<text x="48" y="58" font-size="30" font-weight="700" fill="#0f172a">'
             f'{html.escape(title_text(summary))}</text>')
    o.append(f'<text x="48" y="88" font-size="16" fill="#475569">{html.escape(subtitle(platform_label))}</text>')
    o.append(f'<text x="48" y="112" font-size="14" fill="#64748b">{html.escape(flow_line(summary))}</text>')
    if summary.get("bot_note"):
        o.append(f'<text x="48" y="{H - 24}" font-size="12" fill="#64748b">{html.escape(summary["bot_note"])}</text>')
    for g in geo:
        x0, xm, x1, y0t, y0b, y1t, y1b = ribbon_d(g)
        d = (f"M{x0:.1f},{y0t:.1f} C{xm:.1f},{y0t:.1f} {xm:.1f},{y1t:.1f} {x1:.1f},{y1t:.1f} "
             f"L{x1:.1f},{y1b:.1f} C{xm:.1f},{y1b:.1f} {xm:.1f},{y0b:.1f} {x0:.1f},{y0b:.1f} Z")
        tip = f"{g['s'].label} \u2192 {g['t'].label}: {g['v']:,}"
        o.append(f'<path class="rib" d="{d}" fill="{g["color"]}" fill-opacity="0.42"><title>{html.escape(tip)}</title></path>')
    for n in nodes.values():
        o.append(f'<rect x="{n.x}" y="{n.y:.1f}" width="{NODE_W}" height="{n.h:.1f}" rx="3" fill="{n.color}">'
                 f'<title>{html.escape(n.label)}: {n.value:,}</title></rect>')
        tx, ty1, ty2, anchor = label_pos(n)
        o.append(f'<text class="halo" x="{tx}" y="{ty1:.1f}" text-anchor="{anchor}" font-size="15" '
                 f'font-weight="700" fill="#0f172a">{html.escape(n.label)}</text>')
        o.append(f'<text class="halo" x="{tx}" y="{ty2:.1f}" text-anchor="{anchor}" font-size="13" '
                 f'fill="#475569">{html.escape(n.sub)}</text>')
    for b in summary["brackets"]:
        x, y0, y1 = b["x"], b["y0"], b["y1"]
        o.append(f'<path d="M{x - 8},{y0:.1f} L{x},{y0:.1f} L{x},{y1:.1f} L{x - 8},{y1:.1f}" fill="none" '
                 f'stroke="{b["color"]}" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>')
        my = (y0 + y1) / 2
        o.append(f'<text x="{x + 16}" y="{my - 2:.1f}" font-size="16" font-weight="700" fill="{b["color"]}">'
                 f'{html.escape(b["title"])}</text>')
        o.append(f'<text x="{x + 16}" y="{my + 17:.1f}" font-size="13" fill="#475569">{html.escape(b["sub"])}</text>')
    o.append('</svg>')
    path.write_text("\n".join(o), encoding="utf-8")


# --------------------------------------------------------------------------- #
# PNG (same geometry, matplotlib)
# --------------------------------------------------------------------------- #
def render_png(nodes, geo, summary, platform_label, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patheffects as pe
    from matplotlib.patches import FancyBboxPatch, PathPatch, Rectangle
    from matplotlib.path import Path as MPath

    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    fig = plt.figure(figsize=(W / 96, H / 96), dpi=192)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    pt = lambda px: px * 0.75
    big, big_u = headline(summary)
    ax.text(48, 58, title_text(summary),
            fontsize=pt(30), fontweight="bold", color="#0f172a", va="baseline")
    ax.text(48, 88, subtitle(platform_label), fontsize=pt(16), color="#475569", va="baseline")
    ax.text(48, 112, flow_line(summary), fontsize=pt(14), color="#64748b", va="baseline")
    if summary.get("bot_note"):
        ax.text(48, H - 24, summary["bot_note"], fontsize=pt(12), color="#64748b", va="baseline")
    for g in geo:
        x0, xm, x1, y0t, y0b, y1t, y1b = ribbon_d(g)
        verts = [(x0, y0t), (xm, y0t), (xm, y1t), (x1, y1t), (x1, y1b),
                 (xm, y1b), (xm, y0b), (x0, y0b), (x0, y0t)]
        codes = [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.LINETO,
                 MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.CLOSEPOLY]
        ax.add_patch(PathPatch(MPath(verts, codes), facecolor=g["color"], alpha=0.42, lw=0))
    halo = [pe.withStroke(linewidth=3, foreground="white")]
    for n in nodes.values():
        ax.add_patch(FancyBboxPatch((n.x, n.y), NODE_W, n.h, boxstyle="round,pad=0,rounding_size=3",
                                    facecolor=n.color, lw=0))
        tx, ty1, ty2, anchor = label_pos(n)
        ha = "right" if anchor == "end" else "left"
        ax.text(tx, ty1, n.label, fontsize=pt(15), fontweight="bold", color="#0f172a",
                ha=ha, va="baseline", path_effects=halo)
        ax.text(tx, ty2, n.sub, fontsize=pt(13), color="#475569",
                ha=ha, va="baseline", path_effects=halo)
    for b in summary["brackets"]:
        x, y0, y1 = b["x"], b["y0"], b["y1"]
        ax.plot([x - 8, x, x, x - 8], [y0, y0, y1, y1], color=b["color"], lw=2.2,
                solid_capstyle="round", solid_joinstyle="round")
        my = (y0 + y1) / 2
        ax.text(x + 16, my - 2, b["title"], fontsize=pt(16), fontweight="bold", color=b["color"],
                ha="left", va="baseline")
        ax.text(x + 16, my + 17, b["sub"], fontsize=pt(13), color="#475569", ha="left", va="baseline")
    fig.savefig(path, dpi=192, facecolor="white")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--platform", choices=["youtube", "hackernews", "all"], default="youtube")
    ap.add_argument("--usable", default="YES,NO",
                    help="stances that count as usable for sentiment analysis (default YES,NO)")
    ap.add_argument("--out-dir", type=Path, default=PLOTS)
    ap.add_argument("--no-png", action="store_true")
    ap.add_argument("--bot-conf", type=float, default=0.9,
                    help="drop comments Jev labels BOT with at least this confidence (default 0.9)")
    ap.add_argument("--no-bot-drop", action="store_true",
                    help="skip the bot filter (writes data_funnel.* instead of data_funnel_bots.*)")
    ap.add_argument("--no-raw", action="store_true",
                    help="start at unique comments (no raw/duplicate stage); writes *_noraw.*. "
                         "Automatic when output/ has no raw records and --raw-count is not given.")
    ap.add_argument("--stances", action="store_true",
                    help="end with one box per stance (Critical, Supportive, ...) instead of "
                         "usable / set aside")
    ap.add_argument("--raw-count", type=int, default=None,
                    help="use this raw-record total instead of counting output/ (full dataset only; "
                         "e.g. 297193 for YouTube, from the funnel made when the raw data was present)")
    args = ap.parse_args()
    global W, COL_X

    usable = {s.strip().upper() for s in args.usable.split(",") if s.strip()}
    bad = usable - set(STANCES)
    if bad:
        ap.error(f"--usable must be from {sorted(STANCES)}; got {sorted(bad)}")
    platforms = ["youtube", "hackernews"] if args.platform == "all" else [args.platform]
    label = {"youtube": "YouTube", "hackernews": "Hacker News", "all": "YouTube and Hacker News"}[args.platform]

    # A subset build (e.g. transcripts) starts from the FULL collection and shows the subset
    # filter as its own stage, so the loss is visible.
    full_unique = None
    if SUBSET and FULL_MASTER.is_file():
        print("Subset build: counting all unique comments in output_classified ...")
        full_unique = count_unique(FULL_MASTER, platforms)
    elif SUBSET:
        print(f"note: {FULL_MASTER} not found; the transcript stage is left out")

    raw = None
    if args.raw_count is not None:
        if SUBSET and full_unique is None:
            ap.error("--raw-count is a full-dataset total; it needs output_classified/masters to show "
                     "the subset stage")
        raw = args.raw_count
        print(f"Using --raw-count {raw:,}")
    elif not args.no_raw:
        if SUBSET and full_unique is None:
            print("Subset build: counting raw copies of this build's comments only ...")
            raw = count_raw(platforms, master_ids(platforms)) or None
        else:
            print("Counting raw records ...")
            raw = count_raw(platforms) or None
        if raw is None:
            print(f"No raw records under {OUT_RAW}; drawing the funnel from unique comments (*_noraw). "
                  f"Pass --raw-count (full dataset) or restore output/ to include the raw stage.")
    drop_ids = checked_ids = None
    if not args.no_bot_drop:
        drop_ids, checked_ids = load_drop_ids(args.bot_conf, set(platforms))
        print(f"Bot filter: {len(drop_ids):,} comments to drop (BOT, confidence >= {args.bot_conf}); "
              f"{len(checked_ids):,} comments have a bot flag")
        W, COL_X = W_BOTS, COL_X_BOTS
    if full_unique is not None:   # transcript stage adds a column
        n_cols = (1 if raw is not None else 0) + 4 + (1 if drop_ids is not None else 0)
        if n_cols >= 6:
            W, COL_X = 1620, [215, 405, 595, 785, 975, 1165]
        else:
            W, COL_X = W_BOTS, COL_X_BOTS
    print("Reading classified master ...")
    counts, bot = count_master(platforms, drop_ids, checked_ids)
    floor = full_unique if full_unique is not None else sum(counts.values())
    if raw is not None and raw < floor:
        ap.error(f"raw count {raw:,} is below the {floor:,} unique comments; "
                 f"it must come from the same data")
    print(f"raw={raw if raw is None else f'{raw:,}'}  unique={floor:,}  "
          f"in this build={sum(counts.values()):,}  labels={counts}")

    nodes, geo, summary, label = build(raw, counts, usable, label, bot=bot, bot_conf=args.bot_conf,
                                       show_stances=args.stances, full_unique=full_unique)
    if bot:
        print(f"dropped by stance: { {k: v for k, v in summary['dropped_by'].items() if v} }  "
              f"unchecked opinion comments: {bot['unchecked']:,}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = "data_funnel" if args.platform == "youtube" else f"data_funnel_{args.platform}"
    if bot:
        stem += "_bots"
    if raw is None:
        stem += "_noraw"
    elif args.raw_count is not None:
        stem += "_rawcount"   # never overwrite the funnels made from the real raw files
    svg = args.out_dir / f"{stem}.svg"
    render_svg(nodes, geo, summary, label, svg)
    print(f"wrote {svg}")
    if not args.no_png:
        png = args.out_dir / f"{stem}.png"
        render_png(nodes, geo, summary, label, png)
        print(f"wrote {png}")
    of_raw = f"{100 * summary['usable'] / raw:.1f}% of raw, " if raw else ""
    print(f"usable: {summary['usable']:,} = {of_raw}{100 * summary['usable'] / summary['unique']:.1f}% of unique")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
