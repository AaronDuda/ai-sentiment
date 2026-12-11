#!/usr/bin/env python3
"""Publish the project data to a private S3 bucket and make shareable links.

Each file under ``output_classified/`` (minus the excluded folders) is gzipped,
uploaded to ``s3://<bucket>/<prefix>/<relative path>.gz``, and given a presigned
GET URL. The URLs are written to ``data_links.json`` (git-ignored). Send that one
file to coworkers; they run ``python scripts/download_data.py`` and need no AWS
account, no AWS CLI, and no extra packages.

Presigned URLs are the access control. Anyone holding the file can download until
the URLs expire (S3 allows at most 7 days when signed with IAM *user* access keys;
less with temporary/role credentials). Re-run with ``--links-only`` to mint fresh
links without re-uploading.

The data contains public comments plus author handles. Keep the bucket private
(this script blocks public access on buckets it creates) and share the links
privately, not in the repo or a public channel.

Usage
-----
    python scripts/publish_data.py --bucket my-team-data --create-bucket --dry-run
    python scripts/publish_data.py --bucket my-team-data --create-bucket
    python scripts/publish_data.py --bucket my-team-data --links-only --days 7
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
import tempfile
from pathlib import Path

DEFAULT_EXCLUDE_DIRS = {"split", "llm_input"}  # split/ duplicates masters/
DEFAULT_EXCLUDE_NAMES = {".done"}  # resume markers are not data
MAX_PRESIGN_SECONDS = 7 * 24 * 3600


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_files(root: Path, exclude_dirs: set[str]) -> list[Path]:
    files = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        if rel.parts[0] in exclude_dirs or path.suffix in DEFAULT_EXCLUDE_NAMES:
            continue
        files.append(path)
    return files


def make_s3_client(region: str, profile: str | None):
    """Return ``(client, temporary, session_expiry)``.

    Uses boto3's normal credential chain. If that finds nothing (e.g. you are
    signed in with ``aws login`` / SSO, which older boto3 cannot read), borrow
    the AWS CLI's resolved credentials via ``aws configure export-credentials``.
    ``temporary`` is True for session credentials; presigned URLs signed with
    them die when the session does, regardless of ``--days``.
    """
    import subprocess
    import boto3

    session = boto3.Session(profile_name=profile, region_name=region)
    creds = session.get_credentials()
    if creds is not None:
        frozen = creds.get_frozen_credentials()
        expiry = getattr(creds, "_expiry_time", None) if frozen.token else None
        return session.client("s3"), bool(frozen.token), expiry

    cmd = ["aws", "configure", "export-credentials", "--format", "process"]
    if profile:
        cmd += ["--profile", profile]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
        data = json.loads(out)
    except (OSError, subprocess.CalledProcessError, json.JSONDecodeError) as exc:
        raise SystemExit(
            "No AWS credentials found by boto3 or the AWS CLI. Run `aws login` "
            f"or configure an IAM user. ({type(exc).__name__})")
    client = boto3.client(
        "s3", region_name=region,
        aws_access_key_id=data["AccessKeyId"],
        aws_secret_access_key=data["SecretAccessKey"],
        aws_session_token=data.get("SessionToken"),
    )
    expiry = None
    if data.get("Expiration"):
        expiry = _dt.datetime.fromisoformat(data["Expiration"].replace("Z", "+00:00"))
    return client, bool(data.get("SessionToken")), expiry


def ensure_bucket(s3, bucket: str, region: str) -> None:
    from botocore.exceptions import ClientError
    try:
        s3.head_bucket(Bucket=bucket)
        return
    except ClientError as exc:
        code = exc.response["Error"]["Code"]
        if code not in ("404", "NoSuchBucket"):
            raise
    kwargs = {"Bucket": bucket}
    if region != "us-east-1":
        kwargs["CreateBucketConfiguration"] = {"LocationConstraint": region}
    s3.create_bucket(**kwargs)
    s3.put_public_access_block(
        Bucket=bucket,
        PublicAccessBlockConfiguration={
            "BlockPublicAcls": True, "IgnorePublicAcls": True,
            "BlockPublicPolicy": True, "RestrictPublicBuckets": True,
        },
    )
    print(f"created private bucket {bucket} in {region}")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bucket", required=True)
    p.add_argument("--prefix", default="youtube-scraper-data")
    p.add_argument("--region", default=os.environ.get("AWS_REGION", "us-east-1"))
    p.add_argument("--source", default="output_classified")
    p.add_argument("--exclude-dir", action="append", default=[],
                   help="Extra top-level folders under --source to skip (repeatable).")
    p.add_argument("--links-file", default="data_links.json")
    p.add_argument("--days", type=float, default=7.0,
                   help="Link lifetime in days (max 7; default 7).")
    p.add_argument("--profile", default=None, help="AWS profile name (optional).")
    p.add_argument("--create-bucket", action="store_true")
    p.add_argument("--links-only", action="store_true",
                   help="Skip uploading; mint fresh links for already-uploaded files.")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    repo_root = Path(__file__).resolve().parents[1]
    src = Path(args.source) if os.path.isabs(args.source) else repo_root / args.source
    if not src.is_dir():
        print(f"ERROR: source folder not found: {src}", file=sys.stderr)
        return 2

    expires = int(args.days * 86400)
    if not 60 <= expires <= MAX_PRESIGN_SECONDS:
        print("ERROR: --days must be between ~0.001 and 7.", file=sys.stderr)
        return 2

    files = collect_files(src, DEFAULT_EXCLUDE_DIRS | set(args.exclude_dir))
    total = sum(f.stat().st_size for f in files)
    print(f"{len(files)} file(s), {total / 1e6:,.0f} MB uncompressed under {src}")
    if args.dry_run:
        for f in files:
            print(f"  {f.relative_to(src).as_posix()}  {f.stat().st_size / 1e6:,.1f} MB")
        print("[dry-run] nothing uploaded.")
        return 0

    s3, temporary, session_expiry = make_s3_client(args.region, args.profile)
    if temporary:
        print("WARNING: signed in with temporary credentials (key id starts with "
              "ASIA). Presigned links stop working for EVERYONE when this session "
              "ends (hours at most), not after --days. For multi-day links, re-run "
              "with --links-only using an IAM user's access keys.")
        if session_expiry is not None:
            remaining = int((session_expiry - _dt.datetime.now(_dt.timezone.utc)).total_seconds())
            expires = max(60, min(expires, remaining))
    if args.create_bucket and not args.links_only:
        ensure_bucket(s3, args.bucket, args.region)

    entries = []
    with tempfile.TemporaryDirectory() as tmp:
        for f in files:
            rel = f.relative_to(src).as_posix()
            key = f"{args.prefix}/{rel}.gz"
            digest = sha256_of(f)
            if not args.links_only:
                gz = Path(tmp) / "upload.gz"
                with f.open("rb") as fin, gzip.open(gz, "wb", compresslevel=6) as fout:
                    shutil.copyfileobj(fin, fout)
                print(f"uploading {rel}  ({gz.stat().st_size / 1e6:,.1f} MB gz)")
                s3.upload_file(
                    str(gz), args.bucket, key,
                    ExtraArgs={"ContentType": "application/gzip",
                               "Metadata": {"sha256": digest}},
                )
                gz.unlink()
            url = s3.generate_presigned_url(
                "get_object", Params={"Bucket": args.bucket, "Key": key},
                ExpiresIn=expires)
            entries.append({"path": rel, "sha256": digest,
                            "size": f.stat().st_size, "url": url})

    now = _dt.datetime.now(_dt.timezone.utc)
    links = {
        "generated_at": now.isoformat(),
        "expires_at": (now + _dt.timedelta(seconds=expires)).isoformat(),
        "files": entries,
    }
    out = Path(args.links_file) if os.path.isabs(args.links_file) else repo_root / args.links_file
    out.write_text(json.dumps(links, indent=2), encoding="utf-8")
    print(f"\nWrote {out} ({len(entries)} links, expires {links['expires_at']}).")
    print("Send that file to coworkers privately; do NOT commit it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
