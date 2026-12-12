import json
from collections import Counter, defaultdict
from pathlib import Path

D = Path(__file__).resolve().parent.parent / "output_classified" / "handlabel_transcript_comments"
items = {json.loads(l)["id"]: json.loads(l) for l in open(D / "sample.jsonl", encoding="utf-8") if l.strip()}
rev = {}
for l in open(D / "reviews_aaron.jsonl", encoding="utf-8"):
    if l.strip():
        r = json.loads(l)
        if r.get("label") is None:
            rev.pop(r.get("id"), None)
        else:
            rev[r["id"]] = r["label"]
meta = json.loads((D / "sample_meta.json").read_text(encoding="utf-8"))
pop = meta["population"]
by = defaultdict(Counter)
by_lab = defaultdict(Counter)
for i, lab in rev.items():
    it = items[i]
    by[it["stratum"]][lab] += 1
    by_lab[(it["stratum"], it["jev"]["category"])][lab] += 1
out = []
tot = sum(pop.values())
w_strict = w_len = 0.0
for s in ("changed", "same"):
    c = by[s]
    n = sum(c.values())
    strict, lenient = c["REASONABLE"] / n, (n - c["NOT_REASONABLE"]) / n
    w_strict += pop[s] / tot * strict
    w_len += pop[s] / tot * lenient
    out.append(f"{s:<8} n={n:>3}  reasonable {c['REASONABLE']:>3}  borderline {c['BORDERLINE']:>3}  "
               f"not {c['NOT_REASONABLE']:>2}  strict {strict:.1%}  lenient {lenient:.1%}  (population {pop[s]:,})")
out.append(f"weighted to the real mix: strict {w_strict:.1%}  lenient {w_len:.1%}")
out.append("")
for (s, k), c in sorted(by_lab.items()):
    n = sum(c.values())
    out.append(f"  {s:<8}{k:<16} n={n:>3}  strict {c['REASONABLE'] / n:.0%}  lenient {(n - c['NOT_REASONABLE']) / n:.0%}")
(Path(__file__).with_suffix(".txt")).write_text("\n".join(out) + "\n", encoding="utf-8")
