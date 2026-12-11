#!/usr/bin/env python3
"""Flow diagram: how Jev labels change when the classifier also sees the transcript.

Left column = label from title + description only, right column = label with a
transcript excerpt. Ribbons connect the two. Ribbons for items whose label changed
are drawn bold with a colour gradient; unchanged ones are faded, so the changes
stand out. The headline states the share that changed.

Input is the sidecar from ``classify_posts_transcript_jev.py`` by default. Any JSONL
with two ``{category, confidence}`` blocks works via ``--old-field`` / ``--new-field``
(for example a future comment-level sidecar).

Usage
-----
    uv run python scripts/plot_transcript_flow.py
    uv run python scripts/plot_transcript_flow.py --input <sidecar.jsonl> --unit comments

Output: ``output_classified/plots/<input stem>_flow.svg``. Standard library only.
"""

from __future__ import annotations

import argparse
import html
import json
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = REPO / "output_classified" / "transcript_context" / "posts_transcript_classified.jsonl"
PLOTS = REPO / "output_classified" / "plots"

# top-to-bottom order, display label, colour
CATS = [
    ("YES", "Supportive", "#88D4C5"),
    ("DEPENDS", "Depends", "#F6D27A"),
    ("UNSURE", "Unsure", "#C8B8E9"),
    ("NO", "Critical", "#FFB38C"),
    ("NOT_APPLICABLE", "No AI opinion", "#D9E2E4"),
]

LABEL = {k: l for k, l, _ in CATS}
COLOR = {k: c for k, _, c in CATS}
ORDER = [k for k, _, _ in CATS]
OPINION = {"YES", "NO", "DEPENDS", "UNSURE"}

INK, MUTED = "#0f172a", "#64748b"
FONT = "'Segoe UI','Helvetica Neue',Arial,sans-serif"

W = 1200
LX, RX, BW = 330, 852, 18          # left bar x, right bar x, bar width
PT, PH, GAP = 196, 470, 16         # plot top, plot height, gap between nodes


def esc(s) -> str:
    return html.escape(str(s), quote=True)


def text(x, y, s, size=14, fill=INK, anchor="start", weight="normal"):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{esc(s)}</text>')


def load(path: Path, old_f: str, new_f: str):
    rows = {}
    for line in path.open(encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        o, n = (r.get(old_f) or {}), (r.get(new_f) or {})
        if o.get("category") in LABEL and n.get("category") in LABEL:
            rows[r.get("record_id") or len(rows)] = (o["category"], n["category"],
                                                     o.get("confidence"), n.get("confidence"))
    return list(rows.values())  # later rows win on repeated record_id


def layout(counts: Counter, n_total: int):
    """Return {cat: (y0, height)} for the non-empty categories."""
    cats = [c for c in ORDER if counts[c] > 0]
    scale = (PH - GAP * (len(cats) - 1)) / n_total
    pos, y = {}, PT
    for c in cats:
        h = max(counts[c] * scale, 2.0)
        pos[c] = (y, h)
        y += h + GAP
    return pos, scale


def spread(ys: list[float], gap: float, lo: float, hi: float) -> list[float]:
    """Push label centres apart so two-line labels never overlap."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    v = [ys[i] for i in order]
    for i in range(1, len(v)):
        v[i] = max(v[i], v[i - 1] + gap)
    if v and v[-1] > hi:
        v[-1] = hi
        for i in range(len(v) - 2, -1, -1):
            v[i] = min(v[i], v[i + 1] - gap)
    v = [max(x, lo) for x in v]
    out = [0.0] * len(ys)
    for k, i in enumerate(order):
        out[i] = v[k]
    return out


def ribbon(x0, a0, a1, x1, b0, b1) -> str:
    m = (x0 + x1) / 2
    return (f"M{x0:.1f},{a0:.2f} C{m:.1f},{a0:.2f} {m:.1f},{b0:.2f} {x1:.1f},{b0:.2f} "
            f"L{x1:.1f},{b1:.2f} C{m:.1f},{b1:.2f} {m:.1f},{a1:.2f} {x0:.1f},{a1:.2f} Z")


def render(rows, unit: str, old_name: str, new_name: str) -> str:
    n = len(rows)
    flows = Counter((o, nw) for o, nw, _, _ in rows)
    left = Counter(o for o, _, _, _ in rows)
    right = Counter(nw for _, nw, _, _ in rows)
    lpos, scale = layout(left, n)
    rpos, _ = layout(right, n)
    changed = sum(v for (o, nw), v in flows.items() if o != nw)
    pct = 100 * changed / n

    H = PT + PH + 150
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
           f'font-family="{FONT}">', f'<rect width="{W}" height="{H}" fill="#ffffff"/>', "<defs>"]
    for (o, nw) in flows:
        if o != nw:
            out.append(f'<linearGradient id="g_{o}_{nw}" gradientUnits="userSpaceOnUse" '
                       f'x1="{LX + BW}" x2="{RX}" y1="0" y2="0">'
                       f'<stop offset="0" stop-color="{COLOR[o]}"/>'
                       f'<stop offset="1" stop-color="{COLOR[nw]}"/></linearGradient>')
    out.append("</defs>")

    # headline
    out.append(text(60, 62, f"Seeing the video changes the label for {pct:.0f}% of {unit}", 30, INK, weight="700"))
    out.append(text(60, 94, f"Jev stance for {n:,} YouTube {unit}: {old_name.lower()} (left) "
                            f"vs. {new_name.lower()} (right)", 16, MUTED))
    out.append(text(60, 120, "Bold ribbons changed label; faded ribbons kept it.", 15, MUTED))
    out.append(text(LX + BW / 2, PT - 26, old_name, 16, INK, "middle", "700"))
    out.append(text(RX + BW / 2, PT - 26, new_name, 16, INK, "middle", "700"))

    # ribbons: stack outgoing by target order on the left, incoming by source order on the right
    l_off = {c: lpos[c][0] for c in lpos}
    r_off = {c: rpos[c][0] for c in rpos}
    paths_same, paths_diff = [], []
    for o in ORDER:
        for nw in ORDER:
            v = flows.get((o, nw), 0)
            if not v:
                continue
            h = v * scale
            a0 = l_off[o]
            l_off[o] += h
            paths = (o, nw, a0, h)
            (paths_same if o == nw else paths_diff).append(paths)
    rib = {}
    for nw in ORDER:
        for o in ORDER:
            v = flows.get((o, nw), 0)
            if not v:
                continue
            h = v * scale
            rib[(o, nw)] = r_off[nw]
            r_off[nw] += h
    for o, nw, a0, h in paths_same:
        b0 = rib[(o, nw)]
        out.append(f'<path d="{ribbon(LX + BW, a0, a0 + h, RX, b0, b0 + h)}" fill="{COLOR[o]}" opacity="0.16"/>')
    for o, nw, a0, h in paths_diff:
        b0 = rib[(o, nw)]
        out.append(f'<path d="{ribbon(LX + BW, a0, a0 + h, RX, b0, b0 + h)}" fill="url(#g_{o}_{nw})" '
                   f'opacity="0.78"/>')

    # node bars and labels
    def node_side(pos, counts, x_bar, x_lab, anchor):
        cats = list(pos)
        centres = spread([pos[c][0] + pos[c][1] / 2 for c in cats], 40, PT + 8, PT + PH - 8)
        for c, cy in zip(cats, centres):
            y0, h = pos[c]
            out.append(f'<rect x="{x_bar}" y="{y0:.2f}" width="{BW}" height="{h:.2f}" rx="4" fill="{COLOR[c]}"/>')
            out.append(text(x_lab, cy - 2, LABEL[c], 16, COLOR[c] if c != "NOT_APPLICABLE" else "#475569",
                            anchor, "700"))
            out.append(text(x_lab, cy + 17, f"{counts[c]:,}  ({100 * counts[c] / n:.0f}%)", 14, MUTED, anchor))

    node_side(lpos, left, LX, LX - 16, "end")
    node_side(rpos, right, RX, RX + BW + 16, "start")

    # the biggest changes, as one plain line
    top = sorted(((v, o, nw) for (o, nw), v in flows.items() if o != nw), reverse=True)[:3]
    y = PT + PH + 58
    x = 60
    out.append(text(x, y, "Biggest changes:", 15, INK, weight="700"))
    x += 140
    for v, o, nw in top:
        s = f"{LABEL[o]} \u2192 {LABEL[nw]}  {v:,}"
        out.append(f'<rect x="{x}" y="{y - 12}" width="22" height="12" rx="3" fill="url(#g_{o}_{nw})"/>')
        out.append(text(x + 30, y, s, 15, INK))
        x += 30 + 8.0 * len(s) + 34

    # footer stats
    op_old = sum(1 for o, _, _, _ in rows if o in OPINION)
    op_new = sum(1 for _, nw, _, _ in rows if nw in OPINION)
    co = [c for _, _, c, _ in rows if isinstance(c, (int, float))]
    cn = [c for _, _, _, c in rows if isinstance(c, (int, float))]
    conf = (f"  Mean confidence {sum(co) / len(co):.2f} \u2192 {sum(cn) / len(cn):.2f}."
            if co and cn else "")
    out.append(text(60, H - 48, f"Opinion-bearing (not 'No AI opinion'): {op_old:,} \u2192 {op_new:,}.{conf} "
                                f"Only {unit} with a fetched transcript are included.", 12.5, MUTED))
    out.append(text(60, H - 28, "Labels from Jev (jev-1.13.0); neither label is ground truth. "
                                "A change means the context mattered, not that the new label is right.",
                    12.5, MUTED))
    out.append("</svg>")
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    ap.add_argument("--old-field", default="jev_title_only")
    ap.add_argument("--new-field", default="jev_with_transcript")
    ap.add_argument("--old-name", default="Title only")
    ap.add_argument("--new-name", default="With transcript")
    ap.add_argument("--unit", default="videos", help="noun used in the text, e.g. videos or comments")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    if not args.input.is_file():
        print(f"input not found: {args.input}")
        return 2
    rows = load(args.input, args.old_field, args.new_field)
    if not rows:
        print("no rows with both labels")
        return 1
    out = args.out or PLOTS / f"{args.input.stem}_flow.svg"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(rows, args.unit, args.old_name, args.new_name), encoding="utf-8")

    flows = Counter((o, n) for o, n, _, _ in rows)
    print(f"{len(rows):,} {args.unit}, {sum(v for (o, n), v in flows.items() if o != n):,} changed")
    for (o, n), v in sorted(flows.items(), key=lambda kv: -kv[1]):
        print(f"  {o:>15} -> {n:<15}{v:>6,}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
