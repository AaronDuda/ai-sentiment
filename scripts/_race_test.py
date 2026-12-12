"""Throwaway: build the four stance races (HTML only) on the main data and record the output."""
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TMP = REPO / "scripts" / "_race_test_out"
lines = []
for kind in ("comments", "posts"):
    for stance in ("critical", "supportive"):
        r = subprocess.run([sys.executable, "scripts/plot_reason_race.py", "--kind", kind, "--stance", stance,
                            "--out-dir", str(TMP)], cwd=REPO, capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        lines.append(f"[{kind} {stance}] exit {r.returncode}\n  " + "\n  ".join((r.stdout + r.stderr).strip().splitlines()[-4:]))
for p in sorted(TMP.glob("*.html")) if TMP.exists() else []:
    t = p.read_text(encoding="utf-8")
    lines.append(f"{p.name}: title='{t.split('<title>')[1].split('</title>')[0]}' size={len(t):,}")
(REPO / "scripts" / "_race_test.txt").write_text("\n".join(lines), encoding="utf-8")
