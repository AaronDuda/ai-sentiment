#!/usr/bin/env python3
"""Download the project data. Two modes.

1) Links mode (default). Standard library only, no AWS account needed.
   Put the ``data_links.json`` you were sent in the repo root (or pass --links),
   then run:  python scripts/download_data.py
   If you get "Forbidden" the links have expired; ask for a fresh file.

2) AWS mode. If you have access to the bucket, pass --bucket and your own AWS
   credentials are used (needs ``pip install boto3``). Credentials come from the
   normal AWS chain: env vars, ``~/.aws``, ``--profile``, SSO / ``aws login``:

       python scripts/download_data.py --bucket my-team-data
       python scripts/download_data.py --bucket my-team-data --profile myprofile --only masters

   Needs s3:ListBucket on the bucket and s3:GetObject on the prefix.

Files land under ``output_classified/`` (gunzipped), each checked against a SHA-256.
Files that are already present and match are skipped, so it is safe to re-run.

Options
-------
    --only masters          only files whose path starts with this text
    --dest output_classified
    --bucket NAME           AWS mode: download from S3 with your credentials
    --prefix youtube-scraper-data   S3 key prefix (matches publish_data.py)
    --profile NAME          AWS profile to use
    --region us-east-1
"""

from __future__ import annotations

import argparse
import datetime as _dt
import gzip
import hashlib
import json
import os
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


def _gunzip(tmp_gz: Path, target: Path) -> None:
    with gzip.open(tmp_gz, "rb") as fin, target.open("wb") as fout:
        shutil.copyfileobj(fin, fout, 1 << 20)


def list_s3_entries(args) -> list[dict]:
    """List objects under the prefix. Each entry has path, sha256 (may be None), size."""
    try:
        import boto3
    except ImportError:
        raise SystemExit("AWS mode needs boto3: pip install boto3")
    session = boto3.Session(profile_name=args.profile, region_name=args.region)
    if session.get_credentials() is not None:
        s3 = session.client("s3")
    else:
        # `aws login` / some SSO setups are unreadable by older boto3. Borrow the
        # AWS CLI's resolved credentials instead.
        import subprocess
        cmd = ["aws", "configure", "export-credentials", "--format", "process"]
        if args.profile:
            cmd += ["--profile", args.profile]
        try:
            data = json.loads(subprocess.run(
                cmd, capture_output=True, text=True, check=True).stdout)
        except (OSError, subprocess.CalledProcessError, json.JSONDecodeError):
            raise SystemExit("No AWS credentials found. Set AWS_ACCESS_KEY_ID / "
                             "AWS_SECRET_ACCESS_KEY, use --profile, or sign in with "
                             "`aws sso login` / `aws login`.")
        s3 = boto3.client(
            "s3", region_name=args.region,
            aws_access_key_id=data["AccessKeyId"],
            aws_secret_access_key=data["SecretAccessKey"],
            aws_session_token=data.get("SessionToken"))
    prefix = args.prefix.strip("/") + "/"
    entries = []
    for page in s3.get_paginator("list_objects_v2").paginate(
            Bucket=args.bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if not key.endswith(".gz"):
                continue
            rel = key[len(prefix):-3]
            if not rel.startswith(args.only):
                continue
            head = s3.head_object(Bucket=args.bucket, Key=key)
            entries.append({"path": rel, "key": key,
                            "sha256": head.get("Metadata", {}).get("sha256"),
                            "size": None, "_s3": s3})
    return entries


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--links", default="data_links.json")
    p.add_argument("--dest", default="output_classified")
    p.add_argument("--only", default="", help="Only paths starting with this text.")
    p.add_argument("--bucket", default=None,
                   help="S3 bucket. If set, download with your AWS credentials.")
    p.add_argument("--prefix", default="youtube-scraper-data")
    p.add_argument("--profile", default=None)
    p.add_argument("--region", default=os.environ.get("AWS_REGION", "us-east-1"))
    args = p.parse_args(argv)

    repo_root = Path(__file__).resolve().parents[1]
    dest = Path(args.dest)
    if not dest.is_absolute():
        dest = repo_root / dest

    aws_mode = args.bucket is not None
    if aws_mode:
        entries = list_s3_entries(args)
        if not entries:
            print(f"No objects found at s3://{args.bucket}/{args.prefix}/ "
                  f"matching '{args.only}'.", file=sys.stderr)
            return 2
    else:
        links_path = Path(args.links)
        if not links_path.is_absolute() and not links_path.exists():
            links_path = repo_root / args.links
        if not links_path.is_file():
            print(f"ERROR: {args.links} not found. Put the file you were sent in the "
                  f"repo root, pass --links <path>, or use --bucket with your AWS "
                  f"credentials.", file=sys.stderr)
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
        if target.is_file() and e["sha256"] \
                and (e["size"] is None or target.stat().st_size == e["size"]) \
                and sha256_of(target) == e["sha256"]:
            print(f"skip   {e['path']} (up to date)")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_gz = target.with_name(target.name + ".part.gz")
        size_txt = f"  ({e['size'] / 1e6:,.1f} MB)" if e["size"] else ""
        print(f"fetch  {e['path']}{size_txt}")
        try:
            if aws_mode:
                e["_s3"].download_file(args.bucket, e["key"], str(tmp_gz))
            else:
                with urllib.request.urlopen(e["url"], timeout=60) as resp, \
                        tmp_gz.open("wb") as fh:
                    shutil.copyfileobj(resp, fh, 1 << 20)
            _gunzip(tmp_gz, target)
        except urllib.error.HTTPError as exc:
            print(f"  FAILED HTTP {exc.code} ({'links expired?' if exc.code == 403 else exc.reason})",
                  file=sys.stderr)
            failed += 1
            continue
        except Exception as exc:  # boto3 ClientError, network, gzip, disk
            print(f"  FAILED {exc}", file=sys.stderr)
            failed += 1
            continue
        finally:
            tmp_gz.unlink(missing_ok=True)
        if e["sha256"] and sha256_of(target) != e["sha256"]:
            print("  FAILED checksum mismatch; deleting", file=sys.stderr)
            target.unlink(missing_ok=True)
            failed += 1

    print("done." if not failed else f"done with {failed} failure(s); re-run to retry.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
