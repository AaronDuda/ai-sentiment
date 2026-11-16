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

            # The Lambda environment is defined *entirely* here so the stack is
            # the single source of truth: a plain ``cdk deploy`` reproduces the
            # running configuration rather than clobbering out-of-band tweaks.
            # Every collector runtime knob is read from the deploy-time
            # environment with a default that matches production, so overriding
            # one at deploy time is a one-liner and omitting it keeps the known
            # value. (Collector-only vars are harmless on the reaper, which
            # ignores them, so a single shared map keeps this readable.)
            common_env = {
                "S3_BUCKET": bucket.bucket_name,
                "MAX_DATA_BYTES": str(cfg.max_data_bytes or ""),
                "MAX_RECORDS": str(cfg.max_records or ""),
                "MAX_DAYS": str(cfg.max_days),
                "SNS_TOPIC_ARN": topic.topic_arn,
                "KEYWORDS": os.environ.get("KEYWORDS",
                    "artificial intelligence,AI,machine learning,deep learning,"
                    "neural network,LLM,ChatGPT,OpenAI,Anthropic,Nvidia,"
                    "AI data center,GPU cluster,AI energy consumption,"
                    "data center water usage,AI regulation"),
                "REDDIT_USER_AGENT": os.environ.get("REDDIT_USER_AGENT",
                    "ai-sentiment-scraper/0.1 (research)"),
                # Which platforms the collector runs. YouTube only by default:
                # Hacker News collection is stopped (existing HN data is kept;
                # set PLATFORMS=hackernews,youtube to turn it back on), and
                # Reddit is omitted (its public .json is IP-blocked from AWS).
                "PLATFORMS": os.environ.get("PLATFORMS", "youtube"),
                # Per-batch collection caps (collector).
                # Defaults match the values running in production (a "5" here
                # would cap search-discovered posts at 5 per run).
                "MAX_POSTS_PER_KEYWORD": os.environ.get("MAX_POSTS_PER_KEYWORD", "5000"),
                "MAX_COMMENTS_PER_POST": os.environ.get("MAX_COMMENTS_PER_POST", "100"),
                "COMMENT_DEPTH": os.environ.get("COMMENT_DEPTH", "2"),
                "MAX_SEARCHES": os.environ.get("MAX_SEARCHES", "30"),
                # YouTube stateless coverage-rotation knobs (collector). The
                # sweep offset the handler derives per run uses SWEEP_INTERVAL
                # _HOURS, which should match the collect schedule so the offset
                # advances once per run; YT_WINDOWS_PER_RUN sets how many
                # 100-unit searches each keyword issues; YT_YEAR_START is the
                # earliest year swept.
                "SWEEP_INTERVAL_HOURS": os.environ.get("SWEEP_INTERVAL_HOURS", "1"),
                "YT_WINDOWS_PER_RUN": os.environ.get("YT_WINDOWS_PER_RUN", "7"),
                "YT_YEAR_START": os.environ.get("YT_YEAR_START", "2020"),
                # Videos harvested per 100-unit search (full page = 50) to
                # maximize unique posts discovered per unit of quota.
                "YT_POSTS_PER_SEARCH": os.environ.get("YT_POSTS_PER_SEARCH", "50"),
                # YouTube adaptive discovery (adapters/youtube_discovery.py):
                # "adaptive" keeps a cross-run registry in S3 so every run
                # collects only never-seen videos, plans searches over a facet
                # catalog, and crawls channel uploads (1 unit per 50 videos);
                # "legacy" restores the old stateless sweep (rollback switch).
                "YT_DISCOVERY": os.environ.get("YT_DISCOVERY", "adaptive"),
                # Ceilings on one run's work, across ALL queries (unlike
                # YT_WINDOWS_PER_RUN, which was per keyword). They are set high:
                # in burn mode the real limits are the day's quota and the time
                # budget, and the run schedules its own follow-up when it stops.
                "YT_SEARCHES_PER_RUN": os.environ.get("YT_SEARCHES_PER_RUN", "60"),
                # Share of each run's quota AND time held for the channel crawl.
                "YT_CHANNEL_SHARE": os.environ.get("YT_CHANNEL_SHARE", "0.7"),
                "YT_CHANNEL_PAGES_PER_RUN": os.environ.get("YT_CHANNEL_PAGES_PER_RUN", "400"),
                # Self-scheduling. The daily rule always fires once; each run
                # then decides whether it needs more:
                #   YT_PACING=burn   spend all of the day's remaining quota per run
                #                    ("even" splits it over the expected runs)
                #   YT_SELF_SCHEDULE 1 = schedule a follow-up while quota remains
                #   YT_FOLLOWUP_DELAY_S  delay before the follow-up (default 1 hour)
                #   YT_MIN_REMAINING stop chaining below this many unspent units
                #   YT_MAX_RUNS_PER_DAY / YT_MAX_IDLE_RUNS  loop guards
                #   YT_TIME_SAFETY_S stop collecting this long before the Lambda
                #                    timeout so records + registry still get written
                "YT_PACING": os.environ.get("YT_PACING", "burn"),
                "YT_SELF_SCHEDULE": os.environ.get("YT_SELF_SCHEDULE", "1"),
                "YT_FOLLOWUP_DELAY_S": os.environ.get("YT_FOLLOWUP_DELAY_S", "3600"),
                "YT_MIN_REMAINING": os.environ.get("YT_MIN_REMAINING", "300"),
                "YT_MAX_RUNS_PER_DAY": os.environ.get("YT_MAX_RUNS_PER_DAY", "24"),
                "YT_MAX_IDLE_RUNS": os.environ.get("YT_MAX_IDLE_RUNS", "2"),
                "YT_TIME_SAFETY_S": os.environ.get("YT_TIME_SAFETY_S", "150"),
                "YT_PAGES_PER_CHANNEL": os.environ.get("YT_PAGES_PER_CHANNEL", "2"),
                # 1 = fetch comments for channel-crawled videos (costs >=1 unit
                # each); 0 = videos only, ~10x more videos per quota unit.
                "YT_CRAWL_COMMENTS": os.environ.get("YT_CRAWL_COMMENTS", "1"),
                # 1 = also use the built-in facet query catalog; 0 = KEYWORDS only.
                "YT_USE_CATALOG": os.environ.get("YT_USE_CATALOG", "1"),
                # Videos kept per publish year, from YT_YEAR_START to today
                # (0 = no cap). Keeps the sample from piling up in recent years.
                "YT_YEAR_CAP": os.environ.get("YT_YEAR_CAP", "1500"),
                # 1 = spend an extra unit per comment thread on reply pages
                # (the old behaviour; up to ~100 units/video). 0 = embedded
                # replies only.
                "YT_FETCH_EXTRA_REPLIES": os.environ.get("YT_FETCH_EXTRA_REPLIES", "0"),
                "YT_RELEVANCE_LANGUAGE": os.environ.get("YT_RELEVANCE_LANGUAGE", "en"),
                # Comment selection: "relevance" = the video's top comments
                # first, "time" = newest first (same 1 unit per page either way).
                "YT_COMMENT_ORDER": os.environ.get("YT_COMMENT_ORDER", "relevance"),
                # 1 = don't spend a unit on commentThreads for videos that
                # report commentCount == 0.
                "YT_SKIP_EMPTY_COMMENTS": os.environ.get("YT_SKIP_EMPTY_COMMENTS", "1"),
                # Optional fixed per-run quota slice (0 = use the YT_PACING rule).
                "YT_RUN_QUOTA": os.environ.get("YT_RUN_QUOTA", "0"),
                # HackerNews coverage knobs (collector). HN is free (no quota),
                # so it sweeps a wide year range (2013..now) and harvests a full
                # Algolia page of stories per date-window (default 50; the API
                # default of 20 had starved HN relative to YouTube).
                "HN_WINDOWS_PER_RUN": os.environ.get("HN_WINDOWS_PER_RUN", "12"),
                "HN_YEAR_START": os.environ.get("HN_YEAR_START", "2013"),
                "HN_HITS_PER_PAGE": os.environ.get("HN_HITS_PER_PAGE", "50"),
                # Per-adapter rate limits. The 1 req/s default throttled HN to
                # ~1 story/sec (each story needs its own /items fetch), which
                # was the real reason HN lagged YouTube. The Algolia HN API
                # tolerates far more, so loosen HN specifically: ~20 req/s, no
                # rolling-window cap. Other adapters keep the polite default.
                "RATE_HACKERNEWS_MIN_INTERVAL_S":
                    os.environ.get("RATE_HACKERNEWS_MIN_INTERVAL_S", "0.05"),
                "RATE_HACKERNEWS_MAX_PER_WINDOW":
                    os.environ.get("RATE_HACKERNEWS_MAX_PER_WINDOW", "0"),
            }
            # YouTube is optional: only wire its key (and thus enable the
            # YouTube adapter in the collector) when provided at deploy time.
            # Passed as a plain Lambda env var -- visible in the console, which
            # is an accepted tradeoff for a free, easily-rotated key.
            _yt_key = os.environ.get("YOUTUBE_API_KEY", "").strip()
            if _yt_key:
                common_env["YOUTUBE_API_KEY"] = _yt_key

            code = _lambda.Code.from_asset(asset_dir)

            # Role EventBridge Scheduler assumes to re-invoke the collector for
            # the one-time follow-up runs the collector schedules for itself. Its
            # invoke permission is attached below, *after* the function exists, as
            # a separate policy, so the function's env can reference the role ARN
            # without a circular dependency.
            scheduler_role = iam.Role(
                self, "FollowUpSchedulerRole",
                assumed_by=iam.ServicePrincipal("scheduler.amazonaws.com").with_conditions({
                    "StringEquals": {"aws:SourceAccount": self.account},
                }),
            )

            collector = _lambda.Function(
                self, "CollectorLambda",
                runtime=_lambda.Runtime.PYTHON_3_12,
                handler="collector_handler.handler",
                code=code,
                timeout=Duration.minutes(15),
                memory_size=1024,
                environment={
                    **common_env,
                    "SELF_SCHEDULE_ROLE_ARN": scheduler_role.role_arn,
                },
            )
            # Read AND write: the collector keeps its YouTube quota counter, volume
            # counter, discovery registry and run lease in the bucket and must read
            # them back. (The previous write-only grant made every read fail
            # silently, so the quota counter never persisted between runs.)
            bucket.grant_read_write(collector)

            iam.Policy(
                self, "FollowUpInvokePolicy",
                roles=[scheduler_role],
                statements=[iam.PolicyStatement(
                    actions=["lambda:InvokeFunction"],
                    resources=[collector.function_arn],
                )],
            )
            # Self-scheduling: create/inspect/delete its own one-time schedules,
            # hand the scheduler role to the Scheduler service, and check whether
            # the Reaper has disabled the daily rule (which means: stop chaining).
            collector.add_to_role_policy(iam.PolicyStatement(
                actions=["scheduler:CreateSchedule", "scheduler:GetSchedule",
                         "scheduler:DeleteSchedule"],
                resources=[f"arn:aws:scheduler:{self.region}:{self.account}"
                           f":schedule/default/yt-continue-*"],
            ))
            collector.add_to_role_policy(iam.PolicyStatement(
                actions=["iam:PassRole"],
                resources=[scheduler_role.role_arn],
                conditions={"StringEquals": {
                    "iam:PassedToService": "scheduler.amazonaws.com"}},
            ))
            collector.add_to_role_policy(iam.PolicyStatement(
                actions=["events:ListRuleNamesByTarget"],
                resources=["*"],  # this action does not support resource scoping
            ))
            collector.add_to_role_policy(iam.PolicyStatement(
                actions=["events:DescribeRule"],
                resources=[f"arn:aws:events:{self.region}:{self.account}:rule/*"],
            ))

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

