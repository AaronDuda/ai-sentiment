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
import time
import uuid

#: Run bookkeeping: overlap guard + per-day follow-up counters.
SCHED_KEY = "_manifest/youtube_schedule.json"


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


def _read_json_strict(s3, bucket, key):
    """Read a JSON object; ``{}`` only when the key does not exist yet.

    Unlike :func:`_read_json` this re-raises every other error (throttling,
    network, permissions, corrupt JSON). The discovery registry must never be
    mistaken for "empty" after a transient failure, or the run would re-collect
    everything and then overwrite the real registry with a near-empty one.
    """
    try:
        obj = s3.get_object(Bucket=bucket, Key=key)
    except s3.exceptions.NoSuchKey:
        return {}
    return json.loads(obj["Body"].read())


def _write_json(s3, bucket, key, payload):
    s3.put_object(
        Bucket=bucket, Key=key,
        Body=json.dumps(payload, separators=(",", ":")).encode("utf-8"),
        ContentType="application/json",
    )


def _comment_order():
    """``YT_COMMENT_ORDER``: "relevance" (top comments first, default) or "time"."""
    value = os.environ.get("YT_COMMENT_ORDER", "relevance").strip().lower()
    return value if value in ("relevance", "time") else "relevance"


def _now_ts():
    """Epoch seconds; a seam so simulations can substitute a fake clock."""
    return time.time()


def _remaining_seconds(context):
    """Seconds until Lambda kills this invocation (15 min when unknown)."""
    getter = getattr(context, "get_remaining_time_in_millis", None)
    try:
        return float(getter()) / 1000.0 if getter else 900.0
    except Exception:  # noqa: BLE001
        return 900.0


def _base_function_arn(context):
    """Function ARN without any alias/version qualifier."""
    arn = getattr(context, "invoked_function_arn", "") or ""
    return ":".join(arn.split(":")[:7])


def _collection_halted(events_client, function_arn):
    """True when every EventBridge rule targeting this function is DISABLED.

    The Reaper halts collection by disabling the daily rule. One-time follow-up
    schedules live outside EventBridge rules, so without this check a follow-up
    created before the Reaper fired would keep the chain going. An unanswerable
    check returns False (do not block on a lookup failure).
    """
    try:
        names = events_client.list_rule_names_by_target(
            TargetArn=function_arn).get("RuleNames", [])
        if not names:
            return False
        return all(
            events_client.describe_rule(Name=n).get("State") == "DISABLED"
            for n in names
        )
    except Exception:  # noqa: BLE001
        return False


def _schedule_followup(scheduler_client, function_arn, role_arn, delay_s, chain):
    """Create a one-time EventBridge Scheduler schedule that re-invokes this function.

    The schedule name is unique per call, and ``ActionAfterCompletion=DELETE``
    makes the schedule remove itself once it has fired. Returns ``(name, when)``.
    """
    when = _utc_now() + _dt.timedelta(seconds=delay_s)
    name = f"yt-continue-{when.strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:6]}"
    scheduler_client.create_schedule(
        Name=name,
        ScheduleExpression=f"at({when.strftime('%Y-%m-%dT%H:%M:%S')})",
        ScheduleExpressionTimezone="UTC",
        FlexibleTimeWindow={"Mode": "OFF"},
        ActionAfterCompletion="DELETE",
        Target={
            "Arn": function_arn,
            "RoleArn": role_arn,
            "Input": json.dumps({"source": "self-schedule", "chain": chain}),
            "RetryPolicy": {"MaximumRetryAttempts": 3,
                            "MaximumEventAgeInSeconds": 3600},
        },
    )
    return name, when.isoformat()


def _plan_followup(*, sched, yt_state, yt_budget, today_pt, context, event, daily_units):
    """Decide whether this run needs a follow-up and, if so, schedule it.

    Rule: keep going while there is unspent quota worth using AND the run was
    productive (found new videos, or was cut off by time with work still
    queued). Stops on: quota nearly exhausted (the always-on daily rule takes
    over after the midnight-PT reset), a per-day run cap, repeated idle runs, a
    halted collection, or a missing scheduler role. Never raises.
    """
    import boto3

    remaining_units = max(0, daily_units - int(yt_budget.consumed))
    if sched.get("date_pt") != today_pt:
        sched.update({"date_pt": today_pt, "runs": 0, "idle": 0})
    sched["runs"] = int(sched.get("runs", 0)) + 1
    productive = yt_state.seen_added > 0 or yt_state.time_cutoff
    sched["idle"] = 0 if productive else int(sched.get("idle", 0)) + 1

    info = {
        "remaining_units": remaining_units,
        "runs_today": sched["runs"],
        "idle_runs": sched["idle"],
        "new_videos": yt_state.seen_added,
        "time_cutoff": bool(yt_state.time_cutoff),
        "scheduled": False,
        "reason": None,
    }
    try:
        role_arn = os.environ.get("SELF_SCHEDULE_ROLE_ARN", "").strip()
        function_arn = _base_function_arn(context)
        if remaining_units < _env_int("YT_MIN_REMAINING", 300):
            info["reason"] = "quota_exhausted"
        elif sched["runs"] >= _env_int("YT_MAX_RUNS_PER_DAY", 24):
            info["reason"] = "max_runs_per_day"
        elif sched["idle"] >= _env_int("YT_MAX_IDLE_RUNS", 2):
            info["reason"] = "idle"
        elif not role_arn or not function_arn:
            info["reason"] = "no_scheduler_role"
        elif _collection_halted(boto3.client("events"), function_arn):
            info["reason"] = "collection_halted"
        else:
            chain = int((event or {}).get("chain", 0)) + 1
            name, when = _schedule_followup(
                boto3.client("scheduler"), function_arn, role_arn,
                _env_int("YT_FOLLOWUP_DELAY_S", 3600), chain,
            )
            info.update({"scheduled": True, "reason": "quota_remaining",
                         "schedule_name": name, "run_at": when})
    except Exception as exc:  # noqa: BLE001 - never break a finished run
        info["reason"] = "schedule_error: " + repr(exc)[:200]
    sched["last_decision"] = dict(info, at=_utc_now().isoformat())
    return info


def _run_quota_slice(consumed, daily_budget, interval_hours, override, mode="burn"):
    """Units this run may spend.

    ``mode="burn"`` (default): everything left of today's quota, since the Lambda
    schedules its own follow-ups until the day's units are used. ``mode="even"``
    paces the remainder across the runs still expected today (the earlier
    behaviour). ``override`` (``YT_RUN_QUOTA``) pins a fixed slice in either mode.
    """
    remaining = max(0, daily_budget - consumed)
    if override and override > 0:
        return min(remaining, override)
    if mode != "even":
        return remaining
    now_pt = _utc_now() - _dt.timedelta(hours=8)
    hours_left = 24 - (now_pt.hour + now_pt.minute / 60.0)
    runs_left = max(1, int(hours_left // max(1, interval_hours)))
    return remaining // runs_left


def handler(event, context):  # noqa: ANN001 - Lambda signature
    """Entry point: guard against overlap/halt, run one batch, release the guard.

    The always-on daily rule and any self-scheduled follow-ups all land here.
    State reads are strict: if the bookkeeping cannot be read the run does
    nothing rather than guess (a guess could re-spend the day's quota or loop).
    """
    import boto3

    event = event if isinstance(event, dict) else {}
    bucket = os.environ["S3_BUCKET"]
    s3 = boto3.client("s3")
    t_start = _now_ts()
    remaining_s = _remaining_seconds(context)

    try:
        sched = _read_json_strict(s3, bucket, SCHED_KEY)
    except Exception as exc:  # noqa: BLE001
        print("DIAG run skipped: schedule state unreadable: " + repr(exc))
        return {"status": "state_unreadable"}

    # Another invocation is still inside its lease (its Lambda timeout).
    if float(sched.get("running_until", 0) or 0) > t_start:
        print("DIAG run skipped: another run is in progress until "
              + str(sched.get("running_until")))
        return {"status": "skipped_overlap"}

    # A follow-up created before the Reaper halted collection must not run.
    if event.get("source") == "self-schedule" and _collection_halted(
            boto3.client("events"), _base_function_arn(context)):
        print("DIAG run skipped: collection halted by the Reaper")
        return {"status": "halted"}

    sched["running_until"] = t_start + remaining_s
    _write_json(s3, bucket, SCHED_KEY, sched)
    try:
        return _run(event, context, sched, t_start, remaining_s)
    finally:
        sched["running_until"] = 0
        try:
            _write_json(s3, bucket, SCHED_KEY, sched)
        except Exception as exc:  # noqa: BLE001
            print("DIAG could not release run lease: " + repr(exc))


def _run(event, context, sched, t_start, remaining_s):  # noqa: ANN001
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
    # collected locally instead and is NOT in the Lambda default. Hacker News
    # collection is stopped by default too. Override with the PLATFORMS env var
    # (comma-separated), e.g. "hackernews,youtube" to re-enable HN.
    requested = [p.strip().lower() for p in os.environ.get(
        "PLATFORMS", "youtube"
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
    YT_SEEN_KEY = "_manifest/youtube_seen.json"
    YT_SEARCH_KEY = "_manifest/youtube_search_state.json"
    YT_CHANNELS_KEY = "_manifest/youtube_channels.json"
    YT_QUERIES_KEY = "_manifest/youtube_queries.json"
    yt_budget = None
    yt_state = None
    yt_extra_queries = []
    yt_slice = 0
    # "adaptive" (default): cross-run registry, planned searches, channel crawl.
    # "legacy": the original stateless sweep (rollback switch).
    yt_adaptive = os.environ.get("YT_DISCOVERY", "adaptive").strip().lower() == "adaptive"
    today_pt = _pacific_date_str()
    # Strict read: if today's consumed-units counter can't be read, skip YouTube
    # rather than assume 0 and risk overspending the day's quota (in burn mode a
    # wrong guess would blow through the whole daily limit).
    yt_quota_stored = None
    yt_quota_error = None
    if youtube_key and _want_youtube:
        try:
            yt_quota_stored = _read_json_strict(s3, bucket, yt_quota_key)
        except Exception as exc:  # noqa: BLE001
            yt_quota_error = repr(exc)
            print("DIAG youtube disabled this run: quota state unreadable: "
                  + yt_quota_error)
    if youtube_key and _want_youtube and yt_quota_error is None:
        from ai_sentiment_scraper.adapters import YouTubeAdapter, QuotaBudget, build_client

        stored = yt_quota_stored or {}
        # Daily reset: if the stored day is not today (PT), start fresh (Req 5.5).
        consumed = int(stored.get("consumed", 0)) if stored.get("date_pt") == today_pt else 0

        # "burn" (default): this run may spend everything left today; it will
        # schedule its own follow-up if it runs out of time first. "even" splits
        # the remainder across the runs still expected today.
        from ai_sentiment_scraper.adapters.youtube import DAILY_QUOTA_UNITS
        yt_slice = _run_quota_slice(
            consumed, DAILY_QUOTA_UNITS,
            _env_int("SWEEP_INTERVAL_HOURS", 4), _env_int("YT_RUN_QUOTA", 0),
            os.environ.get("YT_PACING", "burn").strip().lower(),
        )
        yt_budget = QuotaBudget(
            daily_budget=min(DAILY_QUOTA_UNITS, consumed + yt_slice),
            consumed=consumed,
        )

        try:
            if yt_adaptive:
                from ai_sentiment_scraper.adapters.youtube_discovery import DiscoveryState
                # Strict reads: a transient S3 error must not look like an empty
                # registry (see _read_json_strict).
                yt_state = DiscoveryState.from_blobs(
                    _read_json_strict(s3, bucket, YT_SEEN_KEY),
                    _read_json_strict(s3, bucket, YT_SEARCH_KEY),
                    _read_json_strict(s3, bucket, YT_CHANNELS_KEY),
                )
                yt_extra_queries = _read_json(
                    s3, bucket, YT_QUERIES_KEY, {"queries": []}
                ).get("queries", [])
            yt_client = build_client(youtube_key)
            adapters[Platform.YOUTUBE] = YouTubeAdapter(yt_client, quota_budget=yt_budget)
            platforms.append(Platform.YOUTUBE)
        except Exception as exc:  # noqa: BLE001 - don't let YT setup abort HN/Reddit
            # If the client or the discovery state can't be loaded, carry on with
            # the free sources and skip YouTube this run (state stays untouched).
            print("DIAG youtube disabled this run: " + repr(exc))
            yt_budget = None
            yt_state = None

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
    # Stop collecting this long before Lambda's hard timeout (leaves time to
    # write records, the registry and the follow-up schedule).
    hard_deadline = t_start + max(30.0, remaining_s - _env_int("YT_TIME_SAFETY_S", 150))
    platform_extras: dict = {}
    if _want_youtube:
        yt_extras = {
            "sweep_offset": sweep_offset,
            "windows_per_run": _env_int("YT_WINDOWS_PER_RUN", 7),
            "year_start": _env_int("YT_YEAR_START", 2020),
            # Harvest the full page of videos each 100-unit search returns
            # (default 50) rather than only MAX_POSTS_PER_KEYWORD of them, so
            # every search maximizes unique posts discovered per unit of quota.
            "posts_per_search": _env_int("YT_POSTS_PER_SEARCH", 50),
        }
        if yt_state is not None:
            # Adaptive discovery (see adapters/youtube_discovery.py). Share of
            # this run's quota slice held back for the cheap channel crawl; the
            # searches stop early enough to leave it.
            crawl_share = float(os.environ.get("YT_CHANNEL_SHARE", "0.7") or 0.7)
            yt_extras.update({
                "discovery": "adaptive",
                "state": yt_state,
                "extra_queries": yt_extra_queries,
                "use_catalog": _env_int("YT_USE_CATALOG", 1) == 1,
                # Max videos kept per publish year (0 = no cap). Full years stop
                # taking videos and their quota flows to the other years.
                "year_cap": _env_int("YT_YEAR_CAP", 1500),
                # High ceilings: in burn mode the real limits are the day's quota
                # and the time budget below, not these per-run caps.
                "searches_per_run": _env_int("YT_SEARCHES_PER_RUN", 60),
                "crawl_reserve_units": int(yt_slice * max(0.0, min(1.0, crawl_share))),
                "channel_pages_per_run": _env_int("YT_CHANNEL_PAGES_PER_RUN", 400),
                # Time budget. ``deadline_ts`` is when work must stop so the run
                # can still write its records, registry and follow-up before
                # Lambda's hard timeout; searching yields to the channel crawl at
                # ``search_deadline_ts`` so the crawl is never starved of time.
                "deadline_ts": hard_deadline,
                "search_deadline_ts": t_start + (hard_deadline - t_start)
                                      * (1.0 - max(0.0, min(1.0, crawl_share))),
                "pages_per_channel": _env_int("YT_PAGES_PER_CHANNEL", 2),
                # 0 = store channel-crawled videos without comments (many more
                # videos per quota unit; comments can be backfilled later).
                "crawl_comments": _env_int("YT_CRAWL_COMMENTS", 1) == 1,
                # Extra comments.list call per thread is the hidden quota sink.
                "fetch_extra_replies": _env_int("YT_FETCH_EXTRA_REPLIES", 0) == 1,
                # Which 100 comments a video yields: "relevance" = top comments
                # first (the API default is newest first); "time" = newest first.
                "comment_order": _comment_order(),
                # Skip the commentThreads call for videos whose (free) commentCount is 0.
                "skip_empty_comments": _env_int("YT_SKIP_EMPTY_COMMENTS", 1) == 1,
                "relevance_language": os.environ.get("YT_RELEVANCE_LANGUAGE", "en"),
            })
        platform_extras[Platform.YOUTUBE] = yt_extras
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

    # --- Persist the YouTube discovery registry ----------------------------
    # Written only after the records are safely in S3: if this run dies earlier
    # the videos are simply re-discovered next time (a few duplicates, which
    # downstream dedup-by-record_id already handles) instead of being marked as
    # seen without ever having been stored.
    yt_discovery_summary = None
    if yt_state is not None:
        if yt_state.seen_added:
            _write_json(s3, bucket, YT_SEEN_KEY, yt_state.seen_blob())
        _write_json(s3, bucket, YT_SEARCH_KEY, yt_state.search_blob())
        _write_json(s3, bucket, YT_CHANNELS_KEY, yt_state.channels_blob())
        yt_discovery_summary = {
            "seen_total": len(yt_state.seen),
            "seen_added": yt_state.seen_added,
            "searches_logged": len(yt_state.searches),
            "channels_tracked": len(yt_state.channels),
            "run_quota_slice": yt_slice,
            "videos_by_year": dict(sorted(yt_state.years.items())),
            "comments_by_year": dict(sorted(yt_state.comment_years.items())),
        }
        print("DIAG youtube_discovery=" + json.dumps(yt_discovery_summary))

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

    # --- Decide whether this run needs a follow-up -------------------------
    # Runs last, after the records and registry are safely stored, so a failure
    # here can never lose data. The always-on daily rule is the safety net: if
    # no follow-up is scheduled, the next daily run still happens.
    followup = None
    if (yt_budget is not None and yt_state is not None
            and _env_int("YT_SELF_SCHEDULE", 1) == 1):
        from ai_sentiment_scraper.adapters.youtube import DAILY_QUOTA_UNITS
        followup = _plan_followup(
            sched=sched, yt_state=yt_state, yt_budget=yt_budget,
            today_pt=today_pt, context=context, event=event,
            daily_units=DAILY_QUOTA_UNITS,
        )
        print("DIAG followup=" + json.dumps(followup))

    return {
        "status": "ok",
        "job_id": job_id,
        "followup": followup,
        "platforms": [p.value for p in platforms],
        "sweep_offset": sweep_offset,
        "posts": len(posts),
        "comments": len(comments),
        "bytes_written": total_bytes,
        "youtube_quota": (
            {"date_pt": today_pt, "consumed": int(yt_budget.consumed)}
            if yt_budget is not None else None
        ),
        "youtube_discovery": yt_discovery_summary,
        "cumulative": {"record_count": counter["record_count"],
                       "volume_bytes": counter["volume_bytes"]},
    }

