"""JobConfig-driven fan-out and aggregate caps enforcement (task 9.1).

This module is the orchestrator's collection entry point. Given a
:class:`~ai_sentiment_scraper.models.JobConfig` and a mapping of
:class:`~ai_sentiment_scraper.models.Platform` to adapter instance, it fans out
seed (Tier 1) and browse (Tier 2) collection across the *enabled* platforms and
returns the filtered/capped records, ready for the storage layer (task 4.2) and
the opinion gate.

Why the orchestrator enforces caps (and not just the adapters)
--------------------------------------------------------------
The caps also travel into adapters via :class:`AdapterContext`, so a
well-behaved adapter already self-limits. But the requirements make the
*System* the authority over the aggregate bounds (Requirement 4), so this layer
re-enforces every cap defensively: even if an adapter over-produces, the
orchestrator guarantees the invariants hold on the records it returns. That
keeps correctness independent of any single adapter's discipline.

What this layer does
--------------------
* **Fan-out** (Requirement 1.8): dispatch only to platforms that are both
  listed in ``JobConfig.platforms`` *and* have an adapter supplied. A platform
  absent from the list is skipped and its credentials are never touched. Adapters
  are dependency-injected (a plain ``Mapping``) so tests need no real clients.
* **Seed + browse collection** per platform, via the sampling layer
  (:func:`collect_seed` / :func:`collect_browse`) driven by an
  :class:`AdapterContext` built from the ``JobConfig``.
* **Caps** (Requirement 4):

  - ``max_posts_per_keyword`` (4.2): at most this many posts per keyword per
    platform for seed collection; enforced here even if an adapter yields more.
  - ``max_comments_per_post`` (4.3): no returned post retains more than this
    many comments.
  - ``comment_depth`` retention bound (4.4, Property 5): any comment whose
    ``depth`` exceeds ``comment_depth`` is dropped.
  - ``max_searches`` (4.5): a job-wide counter over ``search_posts``-style
    calls; once reached no further seed search is issued. Browse enumeration is
    not a "search" in the quota sense and is not counted.

* **Date range** (4.6, 4.11): when ``date_from`` / ``date_to`` are set, retain
  only records whose ``published_at`` (UTC calendar day) falls within
  ``[date_from, date_to]`` inclusive; when unset, no date restriction.
* **Language filter** (4.7, 4.10): when ``language_filter`` is set, retain only
  records whose language matches; records whose language cannot be determined
  (``Post.language`` is ``None`` / empty) are excluded.

Scope and seams (deliberately out of scope for 9.1)
---------------------------------------------------
* Tier 3 snowball (task 8.2) is *not* wired into this automatic fan-out -- it
  needs a human-approval loop. :func:`run_job` leaves a clean extension point
  (see ``_collect_platform``) but only runs seed + browse here.
* Per-adapter rate limiting (task 9.2): ``run_job`` builds one
  :class:`~ai_sentiment_scraper.orchestrator.ratelimit.RateLimiter` *per*
  dispatched adapter by default (honoring the per-adapter bound of Requirement
  11.2) and threads it into that adapter's :class:`AdapterContext`; a disabled
  adapter (e.g. a disabled LinkedIn adapter) is excluded from dispatch entirely
  (Requirement 11.7). The limiter itself lives in :mod:`.ratelimit`.
* Retry / back-off / graceful per-platform degradation (task 9.3): each
  platform's collection (the :func:`_collect_platform` seam) is run inside
  :func:`~ai_sentiment_scraper.orchestrator.resilience.run_with_resilience`, so
  a failure confined to one adapter is caught, retried where transient (HTTP
  429 / network timeout), and recorded as ``DEGRADED`` or ``FAILED`` on the run
  outcome while the remaining platforms keep collecting (Requirements 1.10,
  10.1-10.3, 10.5). The retry/degradation machinery lives in :mod:`.resilience`.
* Referential-integrity / orphan reporting (task 9.4): once collection
  completes, :func:`run_job` runs
  :func:`~ai_sentiment_scraper.orchestrator.integrity.check_referential_integrity`
  over the flattened batch and records an
  :class:`~ai_sentiment_scraper.orchestrator.integrity.IntegrityReport` on
  :attr:`RunResult.integrity` (Requirements 3.9 / 3.10, Property 1). Each
  comment whose ``post_record_id`` names no post in the batch is *flagged* as
  an orphan -- it is retained in ``collected`` (no collected comment is ever
  deleted), only its id is surfaced in the report. The checker itself lives in
  :mod:`.integrity`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Any, Callable, Iterator, Mapping, Optional

from ..adapters import AdapterContext, LinkedInAdapter, PlatformAdapter
from ..models import Comment, JobConfig, Platform, Post
from ..sampling import CollectedPost, collect_browse, collect_seed
from .integrity import IntegrityReport, check_referential_integrity
from .ratelimit import RateLimiter
from .resilience import (
    PlatformOutcome,
    PlatformStatus,
    RetryConfig,
    run_with_resilience,
)

__all__ = [
    "IntegrityReport",
    "PlatformSummary",
    "RunResult",
    "SearchBudget",
    "check_referential_integrity",
    "run_job",
]


@dataclass
class SearchBudget:
    """Job-wide counter guarding ``search_posts``-style calls (Requirement 4.5).

    ``max_searches`` bounds the number of keyword *search* calls the whole job
    may issue. The orchestrator consumes one unit per seed search it issues for
    a platform; once the budget is exhausted no further search is issued and
    later platforms simply skip their seed phase (browse is unaffected).

    A ``max_searches`` of 0 means "issue no searches at all". ``None`` is
    treated as unlimited, though :class:`JobConfig` always supplies an int.
    """

    max_searches: Optional[int]
    used: int = 0

    def can_search(self) -> bool:
        """True when at least one more search call is allowed."""
        if self.max_searches is None:
            return True
        return self.used < self.max_searches

    def consume(self) -> bool:
        """Reserve one search call; return False when none remain.

        Consuming is atomic from the caller's view: it returns True and
        increments the counter only when a call was actually available, so a
        caller can gate a search behind a single ``if budget.consume():``.
        """
        if not self.can_search():
            return False
        self.used += 1
        return True


@dataclass
class PlatformSummary:
    """Per-platform collection counts (minimal run-outcome seam for task 9.4)."""

    platform: Platform
    posts: int = 0
    comments: int = 0
    #: Posts dropped entirely by the date / language filters.
    posts_filtered_out: int = 0
    #: Comments dropped by the depth bound, comment cap, or a filtered-out post.
    comments_dropped: int = 0
    #: Seed search calls this platform issued against the shared budget.
    searches_used: int = 0
    #: How this platform's collection ended (task 9.3). ``OK`` normally;
    #: ``DEGRADED`` when transient failures (rate limit / timeout) survived
    #: their retries (Requirements 10.1/10.5); ``FAILED`` when a hard failure
    #: aborted this adapter only (auth unrecoverable / unexpected error,
    #: Requirements 10.3/1.10). Other platforms are unaffected either way.
    status: PlatformStatus = PlatformStatus.OK
    #: Short message describing the failure when ``status`` is not ``OK``.
    error: Optional[str] = None


@dataclass
class RunResult:
    """The outcome of a fan-out run: filtered/capped records + a count summary.

    ``posts`` and ``comments`` are the flattened, fully filtered records ready
    to hand to the storage layer; ``collected`` preserves the post->comment
    grouping for consumers that want it. ``per_platform`` is a light summary;
    full referential-integrity / orphan reporting is task 9.4.
    """

    collected: list[CollectedPost] = field(default_factory=list)
    per_platform: dict[Platform, PlatformSummary] = field(default_factory=dict)
    #: Platforms that were requested but skipped (no adapter supplied).
    skipped_platforms: list[Platform] = field(default_factory=list)
    #: Platforms whose adapter was supplied but excluded from dispatch because
    #: it is disabled (e.g. a disabled LinkedIn adapter). Its fetch methods are
    #: never called, so a disabled LinkedIn adapter never raises
    #: ``LinkedInDisabledError`` from the orchestrator (Requirement 11.7).
    disabled_platforms: list[Platform] = field(default_factory=list)
    #: Platforms that were dispatched but aborted by a hard failure for that
    #: adapter only (task 9.3, Requirements 10.3 / 1.10). The job still
    #: collected from the remaining platforms. Each also has its
    #: :class:`PlatformSummary.status` set to ``FAILED``.
    failed_platforms: list[Platform] = field(default_factory=list)
    #: Platforms whose collection was abandoned after transient failures
    #: (rate limit / network timeout) survived their retries (task 9.3,
    #: Requirements 10.1 / 10.5). Any records collected before the failure are
    #: retained. Each also has its :class:`PlatformSummary.status` set to
    #: ``DEGRADED``.
    degraded_platforms: list[Platform] = field(default_factory=list)
    #: Batch referential-integrity / orphan report (task 9.4, Requirements
    #: 3.9 / 3.10, Property 1). Computed over the *flattened* batch once
    #: collection completes: it lists the record_id of every comment whose
    #: ``post_record_id`` names no post in the batch. Orphans are *flagged, not
    #: dropped* -- they remain in :attr:`collected` / :attr:`comments` -- so the
    #: no-deletion rule holds. An empty report (the normal case) means Property
    #: 1 holds for this run.
    integrity: IntegrityReport = field(default_factory=IntegrityReport)

    @property
    def orphan_comment_ids(self) -> list[str]:
        """Record ids of comments flagged as orphans (shortcut for the report)."""
        return self.integrity.orphan_comment_ids

    @property
    def referential_integrity_ok(self) -> bool:
        """True when no comment in the batch is an orphan (Property 1 holds)."""
        return self.integrity.referential_integrity_ok

    @property
    def posts(self) -> list[Post]:
        """All retained posts, flattened across platforms."""
        return [group.post for group in self.collected]

    @property
    def comments(self) -> list[Comment]:
        """All retained comments, flattened across platforms."""
        return [c for group in self.collected for c in group.comments]


def _to_utc_date(value: datetime) -> date:
    """Return the UTC calendar day of ``value``.

    ``JobConfig.date_from`` / ``date_to`` are plain dates, while
    ``Post.published_at`` is a timezone-aware (or naive-UTC) datetime. The
    date-range bound (Requirement 4.6) compares calendar days, so a
    timezone-aware instant is first shifted to UTC and a naive instant is
    assumed already-UTC (the normalization layer emits UTC).
    """
    if value.tzinfo is not None:
        value = value.astimezone(timezone.utc)
    return value.date()


def _passes_date_filter(
    post: Post,
    date_from: Optional[date],
    date_to: Optional[date],
) -> bool:
    """True when ``post.published_at`` falls within the configured range.

    With no range set, every record passes (Requirement 4.11). Otherwise the
    UTC calendar day of ``published_at`` must be ``>= date_from`` (when set) and
    ``<= date_to`` (when set), inclusive on both ends (Requirement 4.6).
    """
    if date_from is None and date_to is None:
        return True
    published_day = _to_utc_date(post.published_at)
    if date_from is not None and published_day < date_from:
        return False
    if date_to is not None and published_day > date_to:
        return False
    return True


def _passes_language_filter(post: Post, language_filter: Optional[str]) -> bool:
    """True when ``post.language`` satisfies the language filter.

    With no filter set, every record passes. With a filter set, a record is
    kept only when its detected language equals the filter (Requirement 4.7);
    a record whose language cannot be determined -- ``None`` or blank -- is
    excluded rather than kept (Requirement 4.10). Comparison is
    case-insensitive and whitespace-insensitive so ``"EN"`` matches ``"en"``.
    """
    if language_filter is None:
        return True
    language = (post.language or "").strip()
    if not language:
        return False
    return language.casefold() == language_filter.strip().casefold()


def _cap_and_bound_comments(
    comments: list[Comment],
    *,
    max_comments: Optional[int],
    comment_depth: Optional[int],
) -> tuple[list[Comment], int]:
    """Apply the depth bound then the per-post comment cap.

    Order matters: the depth bound (Requirement 4.4 / Property 5) drops any
    comment deeper than ``comment_depth`` *first*, so the subsequent
    ``max_comments`` cap (Requirement 4.3) counts only comments that would
    actually be retained. Returns the kept comments plus how many were dropped,
    so the caller can record it in the run summary.
    """
    original = len(comments)
    kept = comments

    if comment_depth is not None:
        kept = [c for c in kept if c.depth <= comment_depth]

    if max_comments is not None:
        if max_comments <= 0:
            kept = []
        else:
            kept = kept[:max_comments]

    return kept, original - len(kept)


def _collect_platform(
    platform: Platform,
    adapter: PlatformAdapter,
    config: JobConfig,
    *,
    search_budget: SearchBudget,
    rate_limiter: Any,
    extras: Optional[dict[str, Any]],
) -> Iterator[tuple[CollectedPost, int, int]]:
    """Run seed + browse collection for one platform, applying all caps/filters.

    Yields ``(group, comments_dropped, filtered_out)`` tuples where ``group`` is
    a retained :class:`CollectedPost`, ``comments_dropped`` counts comments this
    group lost to the depth bound / comment cap, and ``filtered_out`` is 1 when
    the post itself was dropped by a date / language filter (in which case no
    group is yielded for it -- it is accounted via the caller's running total,
    see :func:`run_job`). Concretely, a filtered-out post yields nothing here;
    the caller derives the filtered-out count from the seed/browse totals.

    This generator is the single per-platform collection seam. Task 9.3 wraps
    it (via :func:`run_with_resilience` in :func:`run_job`) in retry / back-off
    and graceful degradation, and Tier 3 snowball could later be appended after
    seed + browse. The seam itself stays policy-free: it just produces records,
    and the caller decides what to do when it raises.
    """
    context = AdapterContext.from_job_config(
        config,
        rate_limiter=rate_limiter,
        extras=extras,
    )

    # --- Tier 1: seed collection, gated by the shared search budget. ---
    # Each platform's seed phase issues one keyword search; count it against
    # max_searches (Requirement 4.5). When the budget is exhausted, skip seed
    # for this platform but still allow browse.
    if config.keywords and search_budget.consume():
        yield from _collect_phase(
            collect_seed(adapter, config.keywords, context=context),
            config,
            max_posts_per_keyword=config.max_posts_per_keyword,
        )

    # --- Tier 2: browse collection (no keyword filter, not a "search"). ---
    yield from _collect_phase(
        collect_browse(adapter, context=context),
        config,
        max_posts_per_keyword=None,
    )


def _collect_phase(
    groups: Iterator[CollectedPost],
    config: JobConfig,
    *,
    max_posts_per_keyword: Optional[int],
) -> Iterator[tuple[CollectedPost, int, int]]:
    """Enforce caps + filters over one collection phase (seed or browse).

    ``max_posts_per_keyword`` bounds how many *retained* posts this phase emits
    (Requirement 4.2); ``None`` means no post cap (browse). The post cap counts
    only posts that survive the date / language filters, so a cap of N yields up
    to N kept posts rather than up to N fetched-then-mostly-discarded posts.

    For each group: apply the date (4.6/4.11) and language (4.7/4.10) filters to
    the post; if it fails either, yield a filtered-out marker and move on. If it
    passes, bound/cap its comments (4.4/4.3) and yield the trimmed group.
    """
    kept_posts = 0
    for group in groups:
        if max_posts_per_keyword is not None and kept_posts >= max_posts_per_keyword:
            break

        post = group.post
        if not _passes_date_filter(post, config.date_from, config.date_to):
            yield group, 0, 1
            continue
        if not _passes_language_filter(post, config.language_filter):
            yield group, 0, 1
            continue

        kept_comments, dropped = _cap_and_bound_comments(
            group.comments,
            max_comments=config.max_comments_per_post,
            comment_depth=config.comment_depth,
        )
        kept_posts += 1
        yield CollectedPost(post=post, comments=kept_comments), dropped, 0


def _is_disabled_adapter(adapter: PlatformAdapter) -> bool:
    """True when this adapter should be excluded from dispatch while disabled.

    The motivating case is LinkedIn (Requirement 11.7): a disabled LinkedIn
    adapter must be excluded from dispatched work so the orchestrator never
    calls its fetch methods (and thus never triggers ``LinkedInDisabledError``).
    We detect it two ways so the rule stays robust:

    * a :class:`LinkedInAdapter` whose ``enabled`` is ``False``, and
    * generically, *any* adapter that exposes ``enabled is False``.

    The generic check means a future opt-in adapter that models itself the same
    way is honored without special-casing. An adapter with no ``enabled``
    attribute is treated as always-on.
    """
    enabled = getattr(adapter, "enabled", True)
    if enabled is False:
        return True
    # Explicit isinstance guard keeps the LinkedIn contract obvious even if the
    # attribute convention above ever changes.
    if isinstance(adapter, LinkedInAdapter) and adapter.enabled is False:
        return True
    return False


def _default_rate_limiter_factory(platform: Platform) -> RateLimiter:
    """Build a fresh per-adapter limiter, tunable per platform via environment.

    One instance *per platform* so each adapter gets its own independent budget.
    The Requirement 11.2 defaults (<= 1 req/s and <= 60 req / 60 s) are polite
    and safe, but far more conservative than some APIs actually require -- the
    public Algolia HN Search API, for example, tolerates many requests per
    second, and at 1 req/s HN collection is throttled to roughly one story per
    second (each story needs its own ``/items`` fetch), which starves it badly
    in a bounded Lambda run.

    So the interval and window caps are overridable per platform via env vars,
    read here at dispatch time:

        RATE_<PLATFORM>_MIN_INTERVAL_S   -> min_interval_seconds (float)
        RATE_<PLATFORM>_MAX_PER_WINDOW   -> max_per_window (int; 0/empty = unlimited)
        RATE_<PLATFORM>_WINDOW_S         -> window_seconds (float)

    e.g. ``RATE_HACKERNEWS_MIN_INTERVAL_S=0.05`` and
    ``RATE_HACKERNEWS_MAX_PER_WINDOW=0`` lets HN run ~20 req/s with no rolling
    cap. Absent env vars keep the conservative defaults, so behavior is
    unchanged unless an operator opts in.
    """
    import os

    key = platform.value.upper()

    def _f(name: str):
        v = os.environ.get(f"RATE_{key}_{name}")
        return v if v not in (None, "") else None

    kwargs: dict[str, Any] = {}
    mi = _f("MIN_INTERVAL_S")
    if mi is not None:
        kwargs["min_interval_seconds"] = float(mi)
    mw = _f("MAX_PER_WINDOW")
    if mw is not None:
        # 0 (or negative) means "no rolling-window cap" -> None.
        n = int(mw)
        kwargs["max_per_window"] = n if n > 0 else None
    ws = _f("WINDOW_S")
    if ws is not None:
        kwargs["window_seconds"] = float(ws)

    return RateLimiter(**kwargs)


def run_job(
    config: JobConfig,
    adapters: Mapping[Platform, PlatformAdapter],
    *,
    rate_limiter: Any = None,
    rate_limiter_factory: Optional[Callable[[Platform], Any]] = None,
    platform_extras: Optional[Mapping[Platform, dict[str, Any]]] = None,
    retry_config: Optional[RetryConfig] = None,
) -> RunResult:
    """Fan out collection across the job's enabled platforms and enforce caps.

    Parameters
    ----------
    config:
        The validated job configuration. Its ``platforms`` list selects which
        adapters run; its caps / date range / language filter are enforced here.
    adapters:
        Dependency-injected mapping of :class:`Platform` -> adapter instance.
        Only platforms present in *both* ``config.platforms`` and this mapping
        are dispatched, so a platform absent from the job (or without a supplied
        adapter) is skipped and its credentials are never required
        (Requirement 1.8).
    rate_limiter:
        Optional *explicit* rate limiter handle (task 9.2). When provided it is
        threaded into *every* dispatched adapter's :class:`AdapterContext` --
        useful for dependency injection in tests or to deliberately share one
        budget across adapters. When ``None`` (the default), each adapter gets
        its *own* fresh per-adapter limiter from ``rate_limiter_factory`` so the
        per-adapter guarantee of Requirement 11.2 holds.
    rate_limiter_factory:
        Optional ``Platform -> limiter`` factory used to build a *separate*
        limiter per dispatched platform. Defaults to one that produces a
        :class:`RateLimiter` with the Requirement 11.2 defaults (<= 1 req/s and
        <= 60 req / 60 s). Ignored when an explicit ``rate_limiter`` is passed.

        Precedence: an explicit ``rate_limiter`` wins (shared across adapters);
        otherwise ``rate_limiter_factory`` is invoked once per platform; the
        factory default gives each adapter an independent per-adapter limit.
    platform_extras:
        Optional per-platform ``extras`` dicts (e.g. curated subreddits for a
        Reddit browse) forwarded into that platform's :class:`AdapterContext`.
    retry_config:
        Optional :class:`~ai_sentiment_scraper.orchestrator.resilience.RetryConfig`
        controlling the back-off used by the task-9.3 resilience layer that
        wraps each platform's collection. When ``None`` the production defaults
        apply (capped exponential back-off with jitter). Tests pass
        :func:`~ai_sentiment_scraper.orchestrator.resilience.instant` so retries
        run without real sleeping.

    Resilience (task 9.3)
    ---------------------
    Each platform's collection runs inside
    :func:`~ai_sentiment_scraper.orchestrator.resilience.run_with_resilience`,
    so a failure confined to one adapter never aborts the job (Requirement
    1.10). Transient failures are retried -- HTTP 429 with capped jittered
    back-off up to 5 attempts (Requirement 10.1), network timeouts up to 3
    retries (Requirement 10.5) -- and if they persist that platform is recorded
    as ``DEGRADED`` (in :attr:`RunResult.degraded_platforms`). An expired OAuth
    token triggers a bounded refresh via the adapter's optional
    ``refresh_credentials`` hook (Requirement 10.2); if auth cannot be restored,
    or any other hard error occurs, the platform is recorded as ``FAILED`` (in
    :attr:`RunResult.failed_platforms`) and the remaining platforms continue
    (Requirement 10.3). Records collected before a mid-stream failure are
    retained.

    Returns
    -------
    RunResult
        The retained, filtered, capped records grouped by post, plus a minimal
        per-platform count summary. Nothing is written to storage here.

    Notes
    -----
    Platforms are processed in a deterministic order (sorted by the platform
    enum value) so repeated runs over the same inputs yield the same result and
    the shared ``max_searches`` budget is consumed in a stable sequence.
    """
    search_budget = SearchBudget(max_searches=config.max_searches)
    result = RunResult()

    # Rate-limiter selection (Requirement 11.2): an explicit limiter is shared
    # across adapters; otherwise each adapter gets its own via the factory so
    # the limit is genuinely *per adapter*.
    factory = rate_limiter_factory or _default_rate_limiter_factory

    # Deterministic dispatch order over the platforms the job requested.
    requested = sorted(set(config.platforms), key=lambda p: p.value)

    for platform in requested:
        adapter = adapters.get(platform)
        if adapter is None:
            # Requirement 1.8: absent adapter -> skip, do not require creds.
            result.skipped_platforms.append(platform)
            continue

        if _is_disabled_adapter(adapter):
            # Requirement 11.7: exclude a disabled adapter (e.g. disabled
            # LinkedIn) from dispatched work entirely -- its fetch methods are
            # never called, so no LinkedInDisabledError is triggered here.
            result.disabled_platforms.append(platform)
            continue

        summary = PlatformSummary(platform=platform)
        result.per_platform[platform] = summary
        searches_before = search_budget.used

        extras = dict(platform_extras.get(platform, {})) if platform_extras else None

        # One limiter per adapter unless the caller shares an explicit one.
        platform_limiter = rate_limiter if rate_limiter is not None else factory(platform)

        # Collection runs inside the resilience seam (task 9.3). We aggregate
        # into the summary *as records arrive* so anything collected before a
        # mid-stream failure is retained even when the platform is later marked
        # degraded/failed. The thunk returns nothing meaningful -- its side
        # effect is the aggregation -- so a caught exception simply stops it.
        def _aggregate() -> None:
            for group, comments_dropped, filtered_out in _collect_platform(
                platform,
                adapter,
                config,
                search_budget=search_budget,
                rate_limiter=platform_limiter,
                extras=extras,
            ):
                if filtered_out:
                    summary.posts_filtered_out += filtered_out
                    summary.comments_dropped += len(group.comments)
                    continue
                result.collected.append(group)
                summary.posts += 1
                summary.comments += len(group.comments)
                summary.comments_dropped += comments_dropped

        _, outcome = run_with_resilience(
            _aggregate,
            adapter=adapter,
            platform_label=platform.value,
            config=retry_config,
        )
        _record_outcome(result, summary, platform, outcome)

        summary.searches_used = search_budget.used - searches_before

    # Referential-integrity / orphan reporting (task 9.4, Requirements 3.9 /
    # 3.10). Run the batch-level check over the fully flattened set of retained
    # records. Orphans are flagged in the report but left in ``collected`` -- no
    # collected comment is ever deleted.
    result.integrity = check_referential_integrity(result.posts, result.comments)

    return result


def _record_outcome(
    result: RunResult,
    summary: PlatformSummary,
    platform: Platform,
    outcome: PlatformOutcome,
) -> None:
    """Fold a platform's resilience verdict into the run outcome (task 9.3).

    Copies the :class:`PlatformStatus` and any error message onto the
    platform's :class:`PlatformSummary` and appends the platform to the
    matching bucket on :class:`RunResult` (``failed_platforms`` /
    ``degraded_platforms``). An ``OK`` outcome leaves the summary's default
    status untouched and adds the platform to neither bucket.
    """
    summary.status = outcome.status
    summary.error = outcome.error
    if outcome.status is PlatformStatus.FAILED:
        result.failed_platforms.append(platform)
    elif outcome.status is PlatformStatus.DEGRADED:
        result.degraded_platforms.append(platform)
