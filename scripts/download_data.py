#!/usr/bin/env python3
"""Download the project data using a ``data_links.json`` file. Standard library only.

No AWS account, AWS CLI, or pip installs needed.

Setup
-----
1. Put the ``data_links.json`` you were sent in the repo root
   (or pass its path with ``--links``).
2. Run:  python scripts/download_data.py

Files land under ``output_classified/`` (gunzipped), each checked against a SHA-256.
Files that are already present and match are skipped, so it is safe to re-run.
If you get "Forbidden" the links have expired; ask for a fresh ``data_links.json``.

Options
-------
    --only masters          only files whose path starts with this text
    --dest output_classified
"""

from __future__ import annotations

import argparse
import datetime as _dt
import gzip
import hashlib
import json
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--links", default="data_links.json")
    p.add_argument("--dest", default="output_classified")
    p.add_argument("--only", default="", help="Only paths starting with this text.")
    args = p.parse_args(argv)

    repo_root = Path(__file__).resolve().parents[1]
    links_path = Path(args.links)
    if not links_path.is_absolute() and not links_path.exists():
        links_path = repo_root / args.links
    dest = Path(args.dest)
    if not dest.is_absolute():
        dest = repo_root / dest

    if not links_path.is_file():
        print(f"ERROR: {args.links} not found. Put the file you were sent in the "
              f"repo root, or pass --links <path>.", file=sys.stderr)
        return 2

    meta = json.loads(links_path.read_text(encoding="utf-8"))
    expires = _dt.datetime.fromisoformat(meta["expires_at"])
    if expires < _dt.datetime.now(_dt.timezone.utc):
        print(f"ERROR: these links expired on {meta['expires_at']}. "
              f"Ask for a fresh data_links.json.", file=sys.stderr)
        return 2

    entries = [e for e in meta["files"] if e["path"].startswith(args.only)]
    print(f"{len(entries)} file(s) -> {dest}")
    failed = 0
    for e in entries:
        target = dest / e["path"]
        if target.is_file() and target.stat().st_size == e["size"] \
                and sha256_of(target) == e["sha256"]:
            print(f"skip   {e['path']} (up to date)")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_gz = target.with_name(target.name + ".part.gz")
        print(f"fetch  {e['path']}  ({e['size'] / 1e6:,.1f} MB)")
        try:
            with urllib.request.urlopen(e["url"], timeout=60) as resp, \
                    tmp_gz.open("wb") as fh:
                shutil.copyfileobj(resp, fh, 1 << 20)
            with gzip.open(tmp_gz, "rb") as fin, target.open("wb") as fout:
                shutil.copyfileobj(fin, fout, 1 << 20)
        except urllib.error.HTTPError as exc:
            print(f"  FAILED HTTP {exc.code} ({'links expired?' if exc.code == 403 else exc.reason})",
                  file=sys.stderr)
            failed += 1
            continue
        except (urllib.error.URLError, OSError, EOFError) as exc:
            print(f"  FAILED {exc}", file=sys.stderr)
            failed += 1
            continue
        finally:
            tmp_gz.unlink(missing_ok=True)
        if sha256_of(target) != e["sha256"]:
            print("  FAILED checksum mismatch; deleting", file=sys.stderr)
            target.unlink(missing_ok=True)
            failed += 1

    print("done." if not failed else f"done with {failed} failure(s); re-run to retry.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
