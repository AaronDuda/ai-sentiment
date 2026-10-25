"""Reaper Lambda handler (task 14.4).

Evaluates the cumulative volume counter against the data-volume (primary) and
elapsed-days (backstop) thresholds. When either fires (whichever first,
Property 11), it disables the collector EventBridge schedule, PRESERVES the S3
bucket and its data (Requirement 14.7), and publishes an SNS notification that
the data is ready to pull (Requirement 14.8). It never deletes the bucket.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone

from ai_sentiment_scraper.infra.reaper_logic import should_self_destruct


def _int_or_none(v):
    return int(v) if v not in (None, "") else None


def handler(event, context):  # noqa: ANN001 - Lambda signature
    import boto3

    bucket = os.environ["S3_BUCKET"]
    s3 = boto3.client("s3")
    events = boto3.client("events")
    sns = boto3.client("sns")

    counter_key = "_manifest/volume_counter.json"
    try:
        obj = s3.get_object(Bucket=bucket, Key=counter_key)
        counter = json.loads(obj["Body"].read())
    except Exception:
        counter = {"record_count": 0, "volume_bytes": 0, "first_run": None}

    first_run = counter.get("first_run")
    if first_run:
        started = datetime.fromisoformat(first_run)
        elapsed_days = (datetime.now(timezone.utc) - started).total_seconds() / 86400.0
    else:
        elapsed_days = 0.0

    decision = should_self_destruct(
        volume_bytes=int(counter.get("volume_bytes", 0)),
        record_count=int(counter.get("record_count", 0)),
        elapsed_days=elapsed_days,
        max_data_bytes=_int_or_none(os.environ.get("MAX_DATA_BYTES")),
        max_records=_int_or_none(os.environ.get("MAX_RECORDS")),
        max_days=_int_or_none(os.environ.get("MAX_DAYS")),
    )

    if not decision.trigger:
        return {"status": "running", "elapsed_days": elapsed_days}

    # Self-destruct: disable the collector schedule, keep the bucket, notify.
    rule_name = os.environ.get("COLLECT_RULE_NAME")
    if rule_name:
        events.disable_rule(Name=rule_name)

    topic_arn = os.environ.get("SNS_TOPIC_ARN")
    if topic_arn:
        sns.publish(
            TopicArn=topic_arn,
            Subject="AI Sentiment Scraper: collection complete",
            Message=(
                "Collection halted by self-destruct "
                f"(trigger: {decision.reason}). The S3 bucket and its data are "
                "PRESERVED and ready to pull with:\n\n"
                f"  aws s3 sync s3://{bucket} ./output\n\n"
                "After verifying the pulled data, run 'cdk destroy' (and the "
                "explicit force-delete path) to remove the bucket."
            ),
        )
    return {"status": "self_destruct", "trigger": decision.reason}
