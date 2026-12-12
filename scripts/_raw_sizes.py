import traceback
from collections import defaultdict
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "output"
RES = Path(__file__).with_suffix(".txt")
size, files, lines = defaultdict(int), defaultdict(int), defaultdict(int)
try:
    RES.write_text("started\n", encoding="utf-8")
    for p in OUT.rglob("*"):
        if not p.is_file():
            continue
        parts = p.relative_to(OUT).parts
        plat = parts[0] if len(parts) > 1 else "(top level)"
        kind = next((k for k in ("comments", "posts") if k in parts), "other " + (p.suffix or "(none)"))
        key = (plat, kind)
        size[key] += p.stat().st_size
        files[key] += 1
        if p.suffix == ".jsonl":
            with p.open("rb") as fh:
                lines[key] += sum(1 for l in fh if l.strip())
    out = [f"{'platform':<14}{'kind':<18}{'files':>7}{'MB':>10}{'lines':>12}"]
    for k in sorted(size, key=lambda k: -size[k]):
        out.append(f"{k[0]:<14}{k[1]:<18}{files[k]:>7}{size[k] / 1e6:>10.1f}{lines[k]:>12,}")
    out.append(f"total MB {sum(size.values()) / 1e6:,.1f}")
    RES.write_text("\n".join(out) + "\n", encoding="utf-8")
except Exception:
    RES.write_text("ERROR\n" + traceback.format_exc(), encoding="utf-8")
