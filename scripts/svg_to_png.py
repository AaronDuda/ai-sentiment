#!/usr/bin/env python3
"""Convert the SVG charts to PNG with headless Microsoft Edge (ships with Windows).

No Python packages or native libraries needed. Each SVG is opened in Edge at its own
width x height and screenshotted at ``--scale`` (default 2x, sharp on slides). The PNG
is written next to the SVG with the same name.

By default every ``*.svg`` in ``output_classified/plots`` and
``output_classified_transcript/plots`` that has NO png beside it is converted, so PNGs
made another way (e.g. the matplotlib funnel) are never overwritten. ``--force``
reconverts everything given.

Usage
-----
    uv run python scripts/svg_to_png.py
    uv run python scripts/svg_to_png.py output_classified/plots/reasons_by_stance.svg --force
    uv run python scripts/svg_to_png.py --scale 3
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DEFAULT_DIRS = [REPO / "output_classified" / "plots", REPO / "output_classified_transcript" / "plots"]
EDGE_PATHS = [
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
]


def find_edge() -> str | None:
    for p in EDGE_PATHS:
        if p.is_file():
            return str(p)
    return shutil.which("msedge")


def svg_size(path: Path) -> tuple[int, int]:
    head = path.read_text(encoding="utf-8", errors="replace")[:2000]
    w = re.search(r'<svg[^>]*\swidth="([\d.]+)', head)
    h = re.search(r'<svg[^>]*\sheight="([\d.]+)', head)
    if w and h:
        return int(float(w.group(1))), int(float(h.group(1)))
    vb = re.search(r'viewBox="[\d.\-]+ [\d.\-]+ ([\d.]+) ([\d.]+)"', head)
    if vb:
        return int(float(vb.group(1))), int(float(vb.group(2)))
    return 1400, 800


def convert(edge: str, svg: Path, scale: float) -> Path:
    png = svg.with_suffix(".png")
    w, h = svg_size(svg)
    with tempfile.TemporaryDirectory() as profile:   # own profile so a running Edge is not reused
        cmd = [edge, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--no-first-run",
               f"--user-data-dir={profile}", f"--force-device-scale-factor={scale}",
               f"--window-size={w},{h}", "--default-background-color=ffffffff",
               f"--screenshot={png}", svg.resolve().as_uri()]
        subprocess.run(cmd, capture_output=True, timeout=120)
    if not png.is_file() or png.stat().st_size == 0:
        raise RuntimeError("Edge did not write a PNG")
    return png


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", type=Path, help="SVG files or folders (default: both plots folders)")
    ap.add_argument("--scale", type=float, default=2.0, help="pixel density (default 2)")
    ap.add_argument("--force", action="store_true", help="overwrite existing PNGs")
    args = ap.parse_args()

    edge = find_edge()
    if not edge:
        print("Microsoft Edge not found; install it or pass a different converter.", file=sys.stderr)
        return 2
    targets = []
    for p in (args.paths or DEFAULT_DIRS):
        p = p if p.is_absolute() else REPO / p
        if p.is_dir():
            targets += sorted(p.glob("*.svg"))
        elif p.suffix.lower() == ".svg" and p.is_file():
            targets.append(p)
    done = skipped = failed = 0
    for svg in targets:
        if svg.with_suffix(".png").exists() and not args.force:
            skipped += 1
            print(f"skip (png exists): {svg.relative_to(REPO)}")
            continue
        try:
            png = convert(edge, svg, args.scale)
            done += 1
            print(f"wrote {png.relative_to(REPO)}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAILED {svg.relative_to(REPO)}: {exc}", file=sys.stderr)
    print(f"\n{done} converted, {skipped} skipped (png already there; --force to redo), {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
