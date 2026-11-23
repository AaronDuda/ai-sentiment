#!/usr/bin/env python3
"""Extra analysis of hand labels vs Jev: label merges, polarity errors,
bootstrap intervals, and Jev-corrected population shares.

    python scripts/handlabel_analysis.py [--labeler aaron] [--dir output_classified/handlabel]
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
LABELS = ["YES", "NO", "DEPENDS", "UNSURE", "NOT_APPLICABLE"]

SCHEMES = {
    "5-way (as labeled)": {l: l for l in LABELS},
    "YES+DEPENDS merged": {"YES": "POS/MIXED", "DEPENDS": "POS/MIXED", "NO": "NO",
                           "UNSURE": "UNSURE", "NOT_APPLICABLE": "NA"},
    "YES+DEPENDS+UNSURE merged": {"YES": "NON-NEG", "DEPENDS": "NON-NEG", "UNSURE": "NON-NEG",
                                  "NO": "NO", "NOT_APPLICABLE": "NA"},
    "DEPENDS+UNSURE merged": {"YES": "YES", "NO": "NO", "DEPENDS": "MIXED/UNSURE",
                              "UNSURE": "MIXED/UNSURE", "NOT_APPLICABLE": "NA"},
    "YES vs NO vs other": {"YES": "YES", "NO": "NO", "DEPENDS": "OTHER",
                           "UNSURE": "OTHER", "NOT_APPLICABLE": "OTHER"},
    "opinion vs none": {l: ("NA" if l == "NOT_APPLICABLE" else "OPINION") for l in LABELS},
}


def read_jsonl(p: Path):
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            yield json.loads(line)


def kappa(pairs):
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[c] * cb[c] for c in set(ca) | set(cb)) / n ** 2
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def weighted_acc(rows, mapping):
    """Population-weighted accuracy; strata = Jev's 5 labels, weights = stratum_pop."""
    by = defaultdict(list)
    for it, h in rows:
        by[it["jev"]["category"]].append(mapping[h] == mapping[it["jev"]["category"]])
    pop = {c: next(it["stratum_pop"] for it, _ in rows if it["jev"]["category"] == c) for c in by}
    tot = sum(pop.values())
    return sum(pop[c] * sum(v) / len(v) for c, v in by.items()) / tot


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=REPO / "output_classified" / "handlabel")
    ap.add_argument("--labeler", default="aaron")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()

    items = {r["id"]: r for r in read_jsonl(a.dir / "sample.jsonl")}
    labels, notes = {}, {}
    for r in read_jsonl(a.dir / f"labels_{a.labeler}.jsonl"):
        if r.get("label") in LABELS:
            labels[r["id"]] = r["label"]
            if r.get("note"):
                notes[r["id"]] = r["note"]
        else:
            labels.pop(r["id"], None)
            notes.pop(r["id"], None)
    rows = [(items[i], h) for i, h in labels.items() if i in items]
    n = len(rows)
    out = [f"{n} labeled rows, labeler {a.labeler}\n"]

    # 1) label-merge schemes
    out.append("== Agreement under different label merges ==")
    out.append(f"{'scheme':<30}{'raw':>7}{'kappa':>7}{'pop-weighted':>14}{'95% CI (pop-w)':>20}")
    rng = random.Random(0)
    for name, m in SCHEMES.items():
        pairs = [(m[h], m[it["jev"]["category"]]) for it, h in rows]
        raw = sum(x == y for x, y in pairs) / n
        pw = weighted_acc(rows, m)
        # stratified bootstrap
        strata = defaultdict(list)
        for r in rows:
            strata[r[0]["jev"]["category"]].append(r)
        bs = []
        for _ in range(a.boot):
            res = []
            for c, lst in strata.items():
                res += [rng.choice(lst) for _ in lst]
            bs.append(weighted_acc(res, m))
        bs.sort()
        out.append(f"{name:<30}{raw:>7.0%}{kappa(pairs):>7.2f}{pw:>14.1%}"
                   f"{f'{bs[int(.025 * a.boot)]:.0%}-{bs[int(.975 * a.boot)]:.0%}':>20}")

    # 2) kind of disagreement
    out.append("\n== What kind of disagreements? (Jev label differs from yours) ==")
    kinds = Counter()
    for it, h in rows:
        j = it["jev"]["category"]
        if h == j:
            continue
        if {h, j} == {"YES", "NO"}:
            k = "polarity flip (YES<->NO)"
        elif "NOT_APPLICABLE" in (h, j):
            k = "opinion vs no-opinion"
        elif "NO" in (h, j) and ({h, j} - {"NO"}) <= {"DEPENDS", "UNSURE"}:
            k = "NO vs hedged (DEPENDS/UNSURE)"
        elif "YES" in (h, j) and ({h, j} - {"YES"}) <= {"DEPENDS", "UNSURE"}:
            k = "YES vs hedged (DEPENDS/UNSURE)"
        else:
            k = "DEPENDS <-> UNSURE"
        kinds[k] += 1
    for k, v in kinds.most_common():
        out.append(f"  {k:<36}{v:>3}  ({v / n:.0%} of sample)")

    # 3) your own uncertainty: how often you used the hedged labels
    hc = Counter(h for _, h in rows)
    hedged = hc["DEPENDS"] + hc["UNSURE"]
    out.append(f"\n== Your labels ==\n  {dict(hc)}\n  hedged (DEPENDS+UNSURE): {hedged}/{n}")
    out.append("  Jev's labels in this (stratified) sample: "
               + str(dict(Counter(it['jev']['category'] for it, _ in rows))))

    # 4) agreement by whether Jev was confident, merged scheme
    m = SCHEMES["YES+DEPENDS merged"]
    out.append("\n== Agreement by Jev confidence (5-way vs YES+DEPENDS merged) ==")
    for lo, hi in [(0, .5), (.5, .7), (.7, .9), (.9, 1.01)]:
        band = [(it, h) for it, h in rows if lo <= it["jev"]["confidence"] < hi]
        if band:
            f5 = sum(h == it["jev"]["category"] for it, h in band)
            fm = sum(m[h] == m[it["jev"]["category"]] for it, h in band)
            out.append(f"  conf {lo:.1f}-{min(hi, 1):.1f}  n={len(band):>3}  5-way {f5 / len(band):>4.0%}  merged {fm / len(band):>4.0%}")

    # 5) Jev-corrected population shares (uses your labels as ground truth)
    out.append("\n== Estimated population shares (your labels, reweighted by Jev stratum size) ==")
    pop = {}
    by = defaultdict(list)
    for it, h in rows:
        pop[it["jev"]["category"]] = it["stratum_pop"]
        by[it["jev"]["category"]].append(h)
    tot = sum(pop.values())
    est = Counter()
    for j, hs in by.items():
        for h, c in Counter(hs).items():
            est[h] += pop[j] * c / len(hs)
    out.append(f"{'':<16}{'Jev says':>10}{'your-labels est.':>18}")
    for l in LABELS:
        out.append(f"{l:<16}{pop.get(l, 0) / tot:>10.1%}{est[l] / tot:>18.1%}")
    out.append("  (rare strata have only ~15-25 rows, so treat these as rough.)")

    # 6) examples worth re-reading
    out.append("\n== Polarity flips: re-read these ==")
    for it, h in rows:
        j = it["jev"]["category"]
        if {h, j} == {"YES", "NO"}:
            out.append(f"  you={h} jev={j} conf={it['jev']['confidence']:.2f}  "
                       f"{' '.join(it['body'].split())[:220]}")
    if notes:
        out.append("\n== Your notes ==")
        for i, nt in notes.items():
            it = items[i]
            out.append(f"  [{labels[i]} / jev {it['jev']['category']}] {nt}\n      "
                       f"{' '.join(it['body'].split())[:160]}")

    text = "\n".join(out)
    (a.dir / "analysis.txt").write_text(text + "\n", encoding="utf-8")
    print(text.encode("ascii", "replace").decode("ascii"))  # console-safe (emoji etc.)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
