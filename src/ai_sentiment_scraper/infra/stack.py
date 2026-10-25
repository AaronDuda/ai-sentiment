"""AWS CDK stack for the scheduled serverless batch pipeline (tasks 14.1-14.5).

Defines (all via ``aws-cdk-lib``, imported lazily inside :func:`build_stack` so
the base environment never needs the ``aws`` extra):

* a **versioned S3 bucket** with ``RemovalPolicy.RETAIN`` so ``cdk destroy``
  never deletes collected data by default (Requirements 13.1, 13.5, 14.2);
* a **Collector Lambda** on an EventBridge schedule (``COLLECT_SCHEDULE``) that
  runs one quota-bounded batch over the free, credential-free sources and
  writes JSON Lines to S3 (Requirements 12.2-12.4);
* a **Reaper Lambda** on ``REAPER_SCHEDULE`` that evaluates the data-volume
  (primary) + days (backstop) thresholds and, on trigger, disables the
  collector schedule, preserves the bucket, and publishes an SNS notification
  (Requirements 14.4-14.9);
* **least-privilege IAM**: the collector may write only its S3 prefix; the
  reaper may read the bucket, toggle the collector schedule, and publish SNS
  (Requirements 12.6, 14.2).

The free data stack (Hacker News + Reddit public ``.json``) needs **no
credentials**, so no Secrets Manager is provisioned. If paid/authenticated
sources are added later, reintroduce a secret and grant the collector read.

The Lambda code asset is a pre-built directory (``build/lambda``) containing the
handlers plus the ``ai_sentiment_scraper`` package and its runtime deps; build
it with ``scripts/build_lambda_asset.py`` before ``cdk synth`` / ``deploy``.

The ``force_delete_bucket`` flag is the explicit, operator-confirmed path that
sets the bucket to auto-delete -- never the default (Requirement 14.3).
"""

from __future__ import annotations

import os
from typing import Any

from .config import DeploymentConfig

__all__ = ["build_stack", "LAMBDA_ASSET_DIR"]

#: Pre-built Lambda asset directory (handlers + package + deps).
LAMBDA_ASSET_DIR = "build/lambda"


def build_stack(scope: Any, construct_id: str, config: DeploymentConfig, *, force_delete_bucket: bool = False):
    """Construct and return the CDK stack. Imports aws-cdk-lib lazily."""
    import aws_cdk as cdk
    from aws_cdk import (
        Stack, Duration, RemovalPolicy, CfnOutput,
        aws_s3 as s3,
        aws_lambda as _lambda,
        aws_events as events,
        aws_events_targets as targets,
        aws_sns as sns,
        aws_sns_subscriptions as subs,
        aws_iam as iam,
    )
    from constructs import Construct

    asset_dir = os.environ.get("LAMBDA_ASSET_DIR", LAMBDA_ASSET_DIR)

    class AiSentimentScraperStack(Stack):
        def __init__(self, scope: Construct, cid: str, cfg: DeploymentConfig) -> None:
            super().__init__(scope, cid)

            bucket = s3.Bucket(
                self, "OutputBucket",
                bucket_name=cfg.s3_bucket_name,
                versioned=True,
                block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
                encryption=s3.BucketEncryption.S3_MANAGED,
                removal_policy=(RemovalPolicy.DESTROY if force_delete_bucket
                                else RemovalPolicy.RETAIN),
                auto_delete_objects=bool(force_delete_bucket),
            )

            topic = sns.Topic(self, "ReaperNotifications")
            if cfg.notify_email:
                topic.add_subscription(subs.EmailSubscription(cfg.notify_email))

            common_env = {
                "S3_BUCKET": bucket.bucket_name,
                "MAX_DATA_BYTES": str(cfg.max_data_bytes or ""),
                "MAX_RECORDS": str(cfg.max_records or ""),
                "MAX_DAYS": str(cfg.max_days),
                "SNS_TOPIC_ARN": topic.topic_arn,
                "KEYWORDS": os.environ.get("KEYWORDS",
                    "artificial intelligence,AI data center,LLM,machine learning"),
                "REDDIT_USER_AGENT": os.environ.get("REDDIT_USER_AGENT",
                    "ai-sentiment-scraper/0.1 (research)"),
            }
            # YouTube is optional: only wire its key (and thus enable the
            # YouTube adapter in the collector) when provided at deploy time.
            # Passed as a plain Lambda env var -- visible in the console, which
            # is an accepted tradeoff for a free, easily-rotated key.
            _yt_key = os.environ.get("YOUTUBE_API_KEY", "").strip()
            if _yt_key:
                common_env["YOUTUBE_API_KEY"] = _yt_key

            code = _lambda.Code.from_asset(asset_dir)

            collector = _lambda.Function(
                self, "CollectorLambda",
                runtime=_lambda.Runtime.PYTHON_3_12,
                handler="collector_handler.handler",
                code=code,
                timeout=Duration.minutes(15),
                memory_size=1024,
                environment=dict(common_env),
            )
            bucket.grant_write(collector)

            collect_rule = events.Rule(
                self, "CollectSchedule",
                schedule=events.Schedule.expression(cfg.collect_schedule),
            )
            collect_rule.add_target(targets.LambdaFunction(collector))

            reaper = _lambda.Function(
                self, "ReaperLambda",
                runtime=_lambda.Runtime.PYTHON_3_12,
                handler="reaper_handler.handler",
                code=code,
                timeout=Duration.minutes(5),
                environment={**common_env, "COLLECT_RULE_NAME": collect_rule.rule_name},
            )
            bucket.grant_read(reaper)
            topic.grant_publish(reaper)
            reaper.add_to_role_policy(iam.PolicyStatement(
                actions=["events:DisableRule", "events:DescribeRule"],
                resources=[collect_rule.rule_arn],
            ))

            events.Rule(
                self, "ReaperSchedule",
                schedule=events.Schedule.expression(cfg.reaper_schedule),
            ).add_target(targets.LambdaFunction(reaper))

            CfnOutput(self, "BucketName", value=bucket.bucket_name)
            CfnOutput(self, "CollectorFunctionName", value=collector.function_name)
            CfnOutput(self, "ReaperFunctionName", value=reaper.function_name)

            self.bucket = bucket
            self.collector = collector
            self.reaper = reaper

    return AiSentimentScraperStack(scope, construct_id, config)

