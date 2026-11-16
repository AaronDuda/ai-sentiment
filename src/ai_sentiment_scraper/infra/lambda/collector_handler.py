"""Collector Lambda handler (task 14.3) -- real collection into S3.

Each EventBridge-scheduled invocation runs one quota-bounded collection batch
over the free, credential-free sources (Hacker News + Reddit public ``.json``)
and -- when a YouTube API key is provided -- YouTube as well. Normalized records
are written straight to S3 as JSON Lines, partitioned by platform and UTC date.
A cumulative volume counter under the ``_manifest/`` prefix is maintained for
the Reaper Lambda to read (Requirements 12.3, 12.4, 13.3, 13.4).

The Phase 0 LLM gate is intentionally **skipped** here ("collect first, gate
later"): comments are stored raw and can be gated offline over the stored data.

YouTube quota, persisted across invocations
--------------------------------------------
YouTube's 10,000-unit/day budget must be respected *across* the 4-hourly runs,
not just within one. A naive in-memory ``QuotaBudget`` would reset every
invocation and could blow the daily cap. So this handler persists the consumed
unit count in ``_manifest/youtube_quota.json`` keyed by the Pacific-time date:

* On each run it reads the stored ``consumed`` for today (PT); if the stored
  date is an earlier PT day it resets to 0 (the midnight-PT daily reset,
  Requirement 5.5).
* It seeds ``QuotaBudget(consumed=stored)`` so the adapter only spends what is
  left of today's 10,000 units (Requirements 5.1-5.4).
* After the run it writes the new ``consumed`` back, so the next invocation
  continues from where this one stopped.

HN and Reddit (public ``.json``) need no credentials; YouTube is enabled only
when ``YOUTUBE_API_KEY`` is present in the environment.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import uuid


def _utc_now():
    return _dt.datetime.now(_dt.timezone.utc)


def _pacific_date_str():
    """Today's date in US Pacific time (UTC-8 approx), for the quota reset.

    Uses a fixed UTC-8 offset rather than a tz database (not guaranteed in the
    Lambda runtime without extra layers). This can be off by one hour around
    DST, which is immaterial for a once-a-day quota reset boundary.
    """
    return (_utc_now() - _dt.timedelta(hours=8)).strftime("%Y-%m-%d")


def _env_int(name, default):
    v = os.environ.get(name)
    return int(v) if v not in (None, "") else default


def _read_json(s3, bucket, key, default):
    try:
        obj = s3.get_object(Bucket=bucket, Key=key)
        return json.loads(obj["Body"].read())
    except Exception:
        return dict(default)


def handler(event, context):  # noqa: ANN001 - Lambda signature
    import boto3

    from ai_sentiment_scraper.adapters import HackerNewsAdapter, RedditJsonAdapter
    from ai_sentiment_scraper.collect import run_collection
    from ai_sentiment_scraper.models import JobConfig, OutputFormat, Platform
    from ai_sentiment_scraper.storage import serialize_record, partition_key

    bucket = os.environ["S3_BUCKET"]
    s3 = boto3.client("s3")

    keywords = [k.strip() for k in os.environ.get(
        "KEYWORDS", "artificial intelligence,AI data center,LLM"
    ).split(",") if k.strip()]
    user_agent = os.environ.get(
        "REDDIT_USER_AGENT", "ai-sentiment-scraper/0.1 (research)"
    )
    youtube_key = os.environ.get("YOUTUBE_API_KEY", "").strip()

    # Which platforms this Lambda collects. Reddit''s public .json endpoints
    # are IP-blocked from AWS data-center ranges (HTTP 403), so Reddit is
    # collected locally instead and is NOT in the Lambda default. Override with
    # the PLATFORMS env var (comma-separated), e.g. "youtube" for a quota-burn
    # run or "hackernews,youtube" (the default).
    requested = [p.strip().lower() for p in os.environ.get(
        "PLATFORMS", "hackernews,youtube"
    ).split(",") if p.strip()]

    platforms = []
    adapters = {}
    if "hackernews" in requested:
        platforms.append(Platform.HACKERNEWS)
        adapters[Platform.HACKERNEWS] = HackerNewsAdapter()
    if "reddit" in requested:
        platforms.append(Platform.REDDIT)
        adapters[Platform.REDDIT] = RedditJsonAdapter(user_agent=user_agent)
    _want_youtube = "youtube" in requested

    # --- YouTube (optional), with quota persisted across invocations -------
    yt_quota_key = "_manifest/youtube_quota.json"
    yt_budget = None
    today_pt = _pacific_date_str()
    if youtube_key and _want_youtube:
        from ai_sentiment_scraper.adapters import YouTubeAdapter, QuotaBudget, build_client

        stored = _read_json(s3, bucket, yt_quota_key,
                             {"date_pt": today_pt, "consumed": 0})
        # Daily reset: if the stored day is not today (PT), start fresh (Req 5.5).
        consumed = int(stored.get("consumed", 0)) if stored.get("date_pt") == today_pt else 0
        yt_budget = QuotaBudget(consumed=consumed)

        try:
            yt_client = build_client(youtube_key)
            adapters[Platform.YOUTUBE] = YouTubeAdapter(yt_client, quota_budget=yt_budget)
            platforms.append(Platform.YOUTUBE)
        except Exception as exc:  # noqa: BLE001 - don't let YT setup abort HN/Reddit
            # If the client can't be built, carry on with the free sources.
            yt_budget = None

    config = JobConfig(
        keywords=keywords,
        platforms=platforms,
        max_posts_per_keyword=_env_int("MAX_POSTS_PER_KEYWORD", 10),
        max_comments_per_post=_env_int("MAX_COMMENTS_PER_POST", 200),
        comment_depth=_env_int("COMMENT_DEPTH", 4),
        max_searches=_env_int("MAX_SEARCHES", 10),
        output_formats=[OutputFormat.JSON],
        output_dir="/tmp/out",  # unused: we stream to S3 below
    )

    job_id = f"collect-{_utc_now().strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:8]}"

    # --- Per-run sweep offset for stateless YouTube coverage rotation ------
    # The YouTube adapter sweeps a rotating slice of (month-window x ordering)
    # search jobs chosen by this integer offset; advancing it every run makes
    # successive runs search *different* months/orderings and keep discovering
    # new videos instead of re-fetching the same "newest" page (quota is the
    # bottleneck, so every 100-unit search must land on fresh ground). It is
    # derived purely from wall-clock time -- the count of scheduler intervals
    # since the epoch -- so it increments once per scheduled run with no stored
    # state and no awareness of what is already in S3.
    sweep_interval_hours = _env_int("SWEEP_INTERVAL_HOURS", 4)
    sweep_offset = int(_utc_now().timestamp() // (sweep_interval_hours * 3600))
    platform_extras: dict = {}
    if _want_youtube:
        platform_extras[Platform.YOUTUBE] = {
            "sweep_offset": sweep_offset,
            "windows_per_run": _env_int("YT_WINDOWS_PER_RUN", 7),
            "year_start": _env_int("YT_YEAR_START", 2020),
            # Harvest the full page of videos each 100-unit search returns
            # (default 50) rather than only MAX_POSTS_PER_KEYWORD of them, so
            # every search maximizes unique posts discovered per unit of quota.
            "posts_per_search": _env_int("YT_POSTS_PER_SEARCH", 50),
        }
    if "hackernews" in requested:
        # Same per-run rotating offset so HN also sweeps evenly across time and
        # avoids re-fetching the same stories. HN has no API quota, so it sweeps
        # a wider slice and a deeper year range (2013..now) by default.
        platform_extras[Platform.HACKERNEWS] = {
            "sweep_offset": sweep_offset,
            "windows_per_run": _env_int("HN_WINDOWS_PER_RUN", 12),
            "year_start": _env_int("HN_YEAR_START", 2013),
            # Algolia returns only 20 hits/page by default, which starved HN
            # relative to YouTube; harvest a full page of stories per window.
            "hits_per_page": _env_int("HN_HITS_PER_PAGE", 50),
        }
    platform_extras = platform_extras or None

    # Gate skipped (None) and local write disabled; we stream to S3 ourselves.
    summary = run_collection(
        config, adapters, None,
        job_id=job_id, write=False,
        platform_extras=platform_extras,
    )

    # --- Diagnostics (print -> CloudWatch; loguru output does not surface) ---
    # Surface seed vs browse yield and any platform the resilience layer marked
    # degraded/failed, so a scheduled run tells us *why* a tier produced nothing
    # instead of failing silently.
    try:
        run = summary.run
        by_tier: dict = {}
        for g in run.collected:
            t = getattr(g.post, "discovery_tier", None)
            t = getattr(t, "value", t)
            by_tier[t] = by_tier.get(t, 0) + 1
        print("DIAG tier_counts=" + json.dumps(by_tier))
        print("DIAG degraded=" + json.dumps(
            [getattr(p, "value", str(p)) for p in getattr(run, "degraded_platforms", [])]))
        print("DIAG failed=" + json.dumps(
            [getattr(p, "value", str(p)) for p in getattr(run, "failed_platforms", [])]))
        for plat, ps in getattr(run, "per_platform", {}).items():
            print("DIAG platform=%s posts=%s searches_used=%s" % (
                getattr(plat, "value", plat),
                getattr(ps, "posts", "?"),
                getattr(ps, "searches_used", "?"),
            ))
    except Exception as _diag_exc:  # noqa: BLE001 - diagnostics must never break the run
        print("DIAG error: " + repr(_diag_exc))

    # --- Persist YouTube quota consumption for the next invocation ---------
    if yt_budget is not None:
        s3.put_object(
            Bucket=bucket, Key=yt_quota_key,
            Body=json.dumps({"date_pt": today_pt,
                             "consumed": int(yt_budget.consumed)}).encode("utf-8"),
            ContentType="application/json",
        )

    # --- Write records to S3 as partitioned JSON Lines ---------------------
    posts = summary.run.posts
    comments = summary.run.comments
    total_bytes = 0
    written_keys = []

    def _put_jsonl(records, kind):
        nonlocal total_bytes
        groups = {}
        for r in records:
            plat, day = partition_key(r)
            groups.setdefault((plat, day), []).append(r)
        for (plat, day), recs in groups.items():
            body = "\n".join(
                json.dumps(serialize_record(r), ensure_ascii=False) for r in recs
            ).encode("utf-8")
            key = f"{plat}/{day}/{kind}/{job_id}.jsonl"
            s3.put_object(Bucket=bucket, Key=key, Body=body,
                          ContentType="application/x-ndjson")
            total_bytes += len(body)
            written_keys.append(key)

    _put_jsonl(posts, "posts")
    _put_jsonl(comments, "comments")

    # --- Update the cumulative volume counter (read by the Reaper) ---------
    counter_key = "_manifest/volume_counter.json"
    counter = _read_json(s3, bucket, counter_key,
                         {"record_count": 0, "volume_bytes": 0, "first_run": None})
    if not counter.get("first_run"):
        counter["first_run"] = _utc_now().isoformat()
    counter["record_count"] = int(counter.get("record_count", 0)) + len(posts) + len(comments)
    counter["volume_bytes"] = int(counter.get("volume_bytes", 0)) + total_bytes
    counter["last_run"] = _utc_now().isoformat()
    counter["last_job_id"] = job_id
    s3.put_object(Bucket=bucket, Key=counter_key,
                  Body=json.dumps(counter).encode("utf-8"),
                  ContentType="application/json")

    return {
        "status": "ok",
        "job_id": job_id,
        "platforms": [p.value for p in platforms],
        "sweep_offset": sweep_offset,
        "posts": len(posts),
        "comments": len(comments),
        "bytes_written": total_bytes,
        "youtube_quota": (
            {"date_pt": today_pt, "consumed": int(yt_budget.consumed)}
            if yt_budget is not None else None
        ),
        "cumulative": {"record_count": counter["record_count"],
                       "volume_bytes": counter["volume_bytes"]},
    }

