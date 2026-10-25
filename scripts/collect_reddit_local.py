"""Local Reddit collector -> S3 (run from your machine, not Lambda).

Reddit''s public ``.json`` endpoints block AWS data-center IPs (HTTP 403), so
Reddit is collected here, from your home IP, and the results are uploaded to
the same S3 bucket the Lambda writes to -- using the same partitioned JSONL
layout and the same cumulative volume counter. Run it whenever you want a fresh
Reddit pull:

    .venv\\Scripts\\python.exe scripts/collect_reddit_local.py

It reads AWS credentials from your environment / default profile (same ones the
CLI uses) and the bucket name is auto-discovered from the CloudFormation stack
(or pass --bucket). The Phase 0 gate is skipped (collect-first); comments are
stored raw for later offline gating, exactly like the Lambda.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import uuid

import boto3

from ai_sentiment_scraper.adapters import RedditJsonAdapter
from ai_sentiment_scraper.collect import run_collection
from ai_sentiment_scraper.models import JobConfig, OutputFormat, Platform
from ai_sentiment_scraper.storage import serialize_record, partition_key

STACK = "AiSentimentScraperStack"
REGION = "us-east-2"
DEFAULT_KEYWORDS = [
    "artificial intelligence", "AI", "machine learning", "LLM", "ChatGPT",
    "OpenAI", "Anthropic", "AI data center", "GPU cluster",
    "AI energy consumption", "data center water usage", "AI regulation",
]


def _utc_now():
    return _dt.datetime.now(_dt.timezone.utc)


def _discover_bucket(region: str) -> str:
    cf = boto3.client("cloudformation", region_name=region)
    outs = cf.describe_stacks(StackName=STACK)["Stacks"][0]["Outputs"]
    for o in outs:
        if o["OutputKey"] == "BucketName":
            return o["OutputValue"]
    raise SystemExit("Could not find BucketName output on the stack.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bucket", default=None, help="S3 bucket (auto-discovered if omitted)")
    ap.add_argument("--region", default=REGION)
    ap.add_argument("--user-agent", default="ai-sentiment-scraper/0.1 by u/aaron")
    ap.add_argument("--max-posts", type=int, default=15)
    ap.add_argument("--max-comments", type=int, default=300)
    ap.add_argument("--comment-depth", type=int, default=5)
    ap.add_argument("--keywords", default=",".join(DEFAULT_KEYWORDS))
    args = ap.parse_args()

    region = args.region
    bucket = args.bucket or _discover_bucket(region)
    s3 = boto3.client("s3", region_name=region)

    keywords = [k.strip() for k in args.keywords.split(",") if k.strip()]
    config = JobConfig(
        keywords=keywords,
        platforms=[Platform.REDDIT],
        max_posts_per_keyword=args.max_posts,
        max_comments_per_post=args.max_comments,
        comment_depth=args.comment_depth,
        max_searches=30,
        output_formats=[OutputFormat.JSON],
        output_dir="./_reddit_tmp",
    )
    adapters = {Platform.REDDIT: RedditJsonAdapter(user_agent=args.user_agent)}
    job_id = f"reddit-local-{_utc_now().strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:8]}"

    print(f"Collecting Reddit for {len(keywords)} keywords -> s3://{bucket}")
    summary = run_collection(config, adapters, None, job_id=job_id, write=False)
    posts = summary.run.posts
    comments = summary.run.comments
    print(f"Collected {len(posts)} posts, {len(comments)} comments.")

    total_bytes = 0

    def _put(records, kind):
        nonlocal total_bytes
        groups = {}
        for r in records:
            groups.setdefault(partition_key(r), []).append(r)
        for (plat, day), recs in groups.items():
            body = "\n".join(json.dumps(serialize_record(r), ensure_ascii=False) for r in recs).encode("utf-8")
            key = f"{plat}/{day}/{kind}/{job_id}.jsonl"
            s3.put_object(Bucket=bucket, Key=key, Body=body, ContentType="application/x-ndjson")
            total_bytes += len(body)
            print(f"  wrote s3://{bucket}/{key} ({len(body)} bytes)")

    _put(posts, "posts")
    _put(comments, "comments")

    # Update the shared cumulative volume counter.
    counter_key = "_manifest/volume_counter.json"
    try:
        counter = json.loads(s3.get_object(Bucket=bucket, Key=counter_key)["Body"].read())
    except Exception:
        counter = {"record_count": 0, "volume_bytes": 0, "first_run": None}
    if not counter.get("first_run"):
        counter["first_run"] = _utc_now().isoformat()
    counter["record_count"] = int(counter.get("record_count", 0)) + len(posts) + len(comments)
    counter["volume_bytes"] = int(counter.get("volume_bytes", 0)) + total_bytes
    counter["last_reddit_local_run"] = _utc_now().isoformat()
    s3.put_object(Bucket=bucket, Key=counter_key, Body=json.dumps(counter).encode("utf-8"),
                  ContentType="application/json")
    print(f"Done. Uploaded {total_bytes} bytes. Cumulative records: {counter['record_count']}")


if __name__ == "__main__":
    main()
