"""YouTube Data API v3 adapter with quota accounting (task 6.6).

This adapter collects video metadata and comment threads from YouTube and
yields them to the normalization layer as :class:`FetchedPost` records. It is
the one adapter in the system that must actively manage a *budget*: the
YouTube Data API grants 10,000 quota units per day and prices calls very
unevenly -- a ``search.list`` costs 100 units while ``videos.list``,
``commentThreads.list`` and ``comments.list`` each cost only 1 (see the design's
"YouTube Quota Cost Model"). Search is therefore the scarce resource, and the
whole of Requirement 5 is about spending it wisely.

Quota policy (Requirement 5)
----------------------------
The policy lives in :class:`QuotaBudget`, a small, injectable accumulator the
adapter consults before every call:

* A running total of consumed units is kept and capped at a daily budget of
  10,000 units (Req 5.1 / 5.2).
* ``search.list`` reserves 100 units *before* it is issued; if fewer than 100
  units remain the call is not issued at all (Req 5.1 / 5.3). ``search_posts``
  stops issuing further searches the moment the budget can no longer afford one.
* Cheap 1-unit calls (``videos.list`` / ``commentThreads.list`` /
  ``comments.list``) keep going while search is halted, right down until the
  budget reaches zero (Req 5.4).
* A :meth:`QuotaBudget.reset` models the midnight-Pacific daily reset after
  which search may resume (Req 5.5). The real scheduler/Reaper drives resets
  between runs; within a single run the adapter only *enforces* the budget.

Tier 2 browse (Req 5.6) deliberately uses ``videos.list`` (1 unit) rather than
``search.list`` (100 units) to enumerate videos, so a browse pass costs a
fraction of a keyword search.

Dependency injection
--------------------
Both the quota budget and the underlying googleapiclient "discovery" resource
are injected. Tests (task 6.7) construct a :class:`QuotaBudget` directly and
pass a fake client returning canned responses, so the quota math and record
construction can be verified without any live API call. :func:`build_client`
is the production factory that builds a real client from ``YOUTUBE_API_KEY``
loaded via :mod:`ai_sentiment_scraper.config` -- the key is never hardcoded.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Iterable, Iterator, Optional

from loguru import logger

from ..models import DiscoveryTier, Platform
from ..normalization import RawComment, RawPost
from .base import AdapterContext, BaseAdapter, FetchedPost, PostRef
from .youtube_discovery import (
    SEARCH_ORDERS,
    DiscoveryState,
    build_queries,
    is_relevant,
    month_windows,
    pick_channels,
    plan_search_jobs,
    uploads_playlist_id,
)

__all__ = [
    "DAILY_QUOTA_UNITS",
    "SEARCH_LIST_COST",
    "VIDEOS_LIST_COST",
    "COMMENT_THREADS_LIST_COST",
    "COMMENTS_LIST_COST",
    "QuotaExceededError",
    "QuotaBudget",
    "YouTubeAdapter",
    "build_client",
]


# --- Quota cost constants (design: "YouTube Quota Cost Model") --------------

#: Daily quota budget granted by the YouTube Data API v3 (resets midnight PT).
DAILY_QUOTA_UNITS = 10_000
#: Cost of one ``search.list`` call -- the scarce resource (Req 5.1).
SEARCH_LIST_COST = 100
#: Cost of one ``videos.list`` call -- used for cheap Tier 2 browse (Req 5.6).
VIDEOS_LIST_COST = 1
#: Cost of one ``commentThreads.list`` page.
COMMENT_THREADS_LIST_COST = 1
#: Cost of one ``comments.list`` page of replies.
COMMENTS_LIST_COST = 1
#: Cost of one ``playlistItems.list`` page (up to 50 video ids) -- the cheap way
#: to enumerate a channel's uploads (adaptive discovery).
PLAYLIST_ITEMS_COST = 1


class QuotaExceededError(RuntimeError):
    """Raised when a reservation would exceed the daily quota budget.

    This is a guard of last resort. Callers are expected to consult
    :meth:`QuotaBudget.can_afford` (or :attr:`QuotaBudget.has_search_budget`)
    and gracefully stop *before* over-spending; reaching this exception means a
    1-unit call was attempted with a fully exhausted budget.
    """


# Default earliest year to sweep when discovering videos across time. 2020 is a
# sensible floor for AI/data-center discourse (pre-dates the ChatGPT surge so
# the "before vs after" arc is captured) while keeping the window count modest.
DEFAULT_START_YEAR = 2020

# search.list orderings rotated across runs. The same (keyword, month) query
# returns a *different* set of videos under each ordering, so cycling the order
# per run surfaces fresh videos for the same 100-unit cost instead of the same
# "newest" page every time. All are accepted by search.list at identical cost.
SWEEP_ORDERS = ("date", "relevance", "viewCount", "rating")


def _month_windows(extras: dict) -> list[tuple[str, str, str]]:
    """Enumerate every ``(label, publishedAfter, publishedBefore)`` month window.

    The discovery space is sliced to **calendar months** (UTC, RFC 3339) rather
    than whole years. Month granularity is the key to coverage: a single
    ``search.list`` returns at most ~50 ids for a query, so a year-wide window
    can only ever expose 50 of a year's videos no matter how many runs hit it.
    Twelve month-windows per year expose up to ~12x more distinct videos across
    runs, and rotating *which* months a run searches (see
    :func:`_resolve_sweep`) means consecutive runs pull from different months.

    Configuration via ``extras`` (all optional):

    * ``year_start`` / ``year_end`` -- inclusive year range. ``year_end``
      defaults to the current UTC year; ``year_start`` to
      :data:`DEFAULT_START_YEAR`.

    Windows are returned oldest-first and capped at the current month (no future
    windows). Always returns at least one window.
    """
    import datetime as _dt

    now = _dt.datetime.now(_dt.timezone.utc)
    start_year = int(extras.get("year_start", DEFAULT_START_YEAR))
    end_year = int(extras.get("year_end", now.year))

    windows: list[tuple[str, str, str]] = []
    for year in range(start_year, end_year + 1):
        for month in range(1, 13):
            # Don't emit windows that start in the future.
            if year > now.year or (year == now.year and month > now.month):
                break
            if month == 12:
                after = f"{year}-12-01T00:00:00Z"
                before = f"{year + 1}-01-01T00:00:00Z"
            else:
                after = f"{year}-{month:02d}-01T00:00:00Z"
                before = f"{year}-{month + 1:02d}-01T00:00:00Z"
            windows.append((f"{year}-{month:02d}", after, before))

    if not windows:
        windows.append(("all", "", ""))
    return windows


def _resolve_sweep(extras: dict) -> list[tuple[str, str, str, str]]:
    """Pick this run's rotating subset of ``(label, after, before, order)`` jobs.

    This is the whole coverage strategy, and it is **stateless** -- it never
    consults what has already been collected. Instead it partitions the full
    ``(month-window x ordering)`` search space and hands each run a different
    slice, driven by an integer ``sweep_offset`` the caller advances every run
    (e.g. from a time bucket). Over successive runs the offset walks the space,
    so each invocation spends its 100-unit searches on months/orderings the
    previous runs did not, maximizing *new* videos per unit of quota.

    ``extras`` knobs (all optional):

    * ``sweep_offset`` -- integer advanced per run; selects the rotation phase.
      Defaults to 0 (deterministic first slice).
    * ``windows_per_run`` -- how many ``search.list`` calls one keyword issues
      this run. Defaults to 7 (so 15 keywords x 7 ~= 105 searches ~= the daily
      10k-unit cap). Bounded to at least 1.
    * ``year_start`` / ``year_end`` -- forwarded to :func:`_month_windows`.

    The returned list has exactly ``windows_per_run`` entries (or fewer only if
    the whole space is smaller), each tagged with the ordering to apply.
    """
    windows = _month_windows(extras)
    offset = int(extras.get("sweep_offset", 0))
    per_run = max(1, int(extras.get("windows_per_run", 7)))

    n = len(windows)
    jobs: list[tuple[str, str, str, str]] = []
    for i in range(min(per_run, n * len(SWEEP_ORDERS))):
        idx = (offset * per_run + i) % n
        label, after, before = windows[idx]
        # Advance the ordering once per full pass over the windows so that, as
        # the offset wraps around the month list, a given month is revisited
        # under a *new* ordering rather than repeating the same result page.
        order_idx = ((offset * per_run + i) // n) % len(SWEEP_ORDERS)
        order = SWEEP_ORDERS[order_idx]
        jobs.append((f"{label}:{order}", after, before, order))
    return jobs

@dataclass
class QuotaBudget:
    """A running account of consumed YouTube quota units against a daily cap.

    This is the component Requirement 5 is written about. It is deliberately a
    plain, injectable object with no knowledge of the API client so it can be
    unit-tested in isolation (task 6.7): construct one, call :meth:`reserve`
    with the documented call costs, and assert on :attr:`consumed`,
    :attr:`remaining`, and :attr:`has_search_budget`.

    The adapter checks :meth:`can_afford` / :attr:`has_search_budget` *before*
    each call and only :meth:`reserve` s once it has decided to proceed, so the
    running total never overshoots the cap (Req 5.2). :meth:`reset` models the
    midnight-Pacific daily reset that lets search resume (Req 5.5).
    """

    #: Total units available per day. Defaults to the API's 10,000-unit grant.
    daily_budget: int = DAILY_QUOTA_UNITS
    #: Units consumed so far in the current day. Starts at zero.
    consumed: int = 0

    @property
    def remaining(self) -> int:
        """Units still available before the daily cap is hit (never negative)."""
        return max(0, self.daily_budget - self.consumed)

    @property
    def has_search_budget(self) -> bool:
        """Whether a 100-unit ``search.list`` can still be afforded (Req 5.3).

        ``False`` means search must halt; cheap 1-unit calls may still proceed
        while :attr:`remaining` is above zero (Req 5.4).
        """
        return self.remaining >= SEARCH_LIST_COST

    def can_afford(self, cost: int) -> bool:
        """Return whether reserving ``cost`` units stays within the daily cap."""
        return self.consumed + cost <= self.daily_budget

    def reserve(self, cost: int) -> int:
        """Reserve ``cost`` units, adding them to the running total.

        Returns the new :attr:`consumed` total. Raises
        :class:`QuotaExceededError` if the reservation would breach the daily
        cap (Req 5.2) -- callers must gate on :meth:`can_afford` /
        :attr:`has_search_budget` first so this never fires in normal flow.
        """
        if cost < 0:
            raise ValueError(f"quota cost must be non-negative, got {cost}")
        if not self.can_afford(cost):
            raise QuotaExceededError(
                f"reserving {cost} units would exceed the daily budget "
                f"({self.consumed}/{self.daily_budget} consumed, "
                f"{self.remaining} remaining)"
            )
        self.consumed += cost
        return self.consumed

    def reset(self) -> None:
        """Reset consumption to zero for a new daily quota window (Req 5.5).

        Called by the scheduler/Reaper after the midnight-Pacific reset so that
        ``search.list`` may resume on the next run.
        """
        self.consumed = 0


def build_client(api_key: Optional[str] = None) -> Any:
    """Build a real YouTube Data API v3 discovery client.

    When ``api_key`` is omitted it is loaded from ``YOUTUBE_API_KEY`` via
    :func:`ai_sentiment_scraper.config.load_config` -- the key is read from the
    environment / ``.env`` and never hardcoded (Requirement 8). Imports of
    :mod:`googleapiclient` and :mod:`ai_sentiment_scraper.config` are deferred
    into this function so merely importing the adapter (e.g. in tests that
    inject a fake client) neither requires the API key nor touches the network.
    """
    if api_key is None:
        from ..config import load_config

        config = load_config([Platform.YOUTUBE])
        api_key = config.get_credential("YOUTUBE_API_KEY")

    from googleapiclient.discovery import build

    return build("youtube", "v3", developerKey=api_key, cache_discovery=False)


def _now() -> float:
    """Wall-clock seconds; a seam so simulations can substitute a fake clock."""
    return time.time()


def _time_up(extras: dict[str, Any], key: str = "deadline_ts") -> bool:
    """True once the epoch-seconds deadline in ``extras[key]`` has passed.

    ``deadline_ts`` is the hard stop (the Lambda is about to time out);
    ``search_deadline_ts`` is the earlier point where searching yields to the
    channel crawl so the crawl is not starved of time. A missing key means "no
    deadline".
    """
    deadline = extras.get(key)
    return deadline is not None and _now() >= float(deadline)


def _is_quota_error(exc: Exception) -> bool:
    """Return whether ``exc`` is a YouTube ``quotaExceeded`` 403 (daily cap hit)."""
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(getattr(exc, "resp", None), "status", None)
    try:
        status = int(status) if status is not None else None
    except (TypeError, ValueError):
        status = None
    if status != 403:
        return False
    text = f"{getattr(exc, 'reason', '')} {getattr(exc, 'content', '')} {exc}".lower()
    return "quotaexceeded" in text or "dailylimitexceeded" in text


def _is_comments_disabled_error(exc: Exception) -> bool:
    """Return whether ``exc`` is the YouTube "comments disabled" 403 error.

    When a video has comments turned off, ``commentThreads.list`` raises a
    :class:`googleapiclient.errors.HttpError` with HTTP 403 and a reason of
    ``commentsDisabled``. We detect it structurally (status + reason substring)
    rather than importing ``HttpError`` at module load, so the adapter stays
    importable without googleapiclient present and fakes can raise a
    look-alike. The design maps this case to ``comment_count 0`` / no comment
    fetch, so the caller treats it as "no comments", not a failure.
    """
    status = getattr(exc, "status_code", None)
    if status is None:
        resp = getattr(exc, "resp", None)
        status = getattr(resp, "status", None)
    try:
        status = int(status) if status is not None else None
    except (TypeError, ValueError):
        status = None
    if status != 403:
        return False
    text = f"{getattr(exc, 'reason', '')} {getattr(exc, 'content', '')} {exc}".lower()
    return "commentsdisabled" in text or "disabled comments" in text


class YouTubeAdapter(BaseAdapter):
    """Collects YouTube videos and comment threads under a quota budget.

    See the module docstring for the full quota policy. The adapter holds an
    injected discovery ``client`` and a :class:`QuotaBudget`; every method
    consults the budget before spending and reserves units only for calls it
    actually issues. All three fetch methods honor the caps in the supplied
    :class:`AdapterContext` (``max_posts`` / ``max_comments`` /
    ``comment_depth``).
    """

    platform_value = Platform.YOUTUBE

    def __init__(
        self,
        client: Any,
        *,
        quota_budget: Optional[QuotaBudget] = None,
    ) -> None:
        """Create an adapter over an injected YouTube client.

        Args:
            client: A googleapiclient discovery resource (or a test fake with
                the same ``.search()/.videos()/.commentThreads()/.comments()``
                shape). Injected so tests never make live calls; use
                :func:`build_client` to construct a real one in production.
            quota_budget: The budget to enforce. Defaults to a fresh
                :class:`QuotaBudget` with the full 10,000-unit daily cap.
        """
        super().__init__()
        self._client = client
        self.quota_budget = quota_budget if quota_budget is not None else QuotaBudget()

    # -- budget resolution --------------------------------------------------

    def _budget(self, context: AdapterContext) -> QuotaBudget:
        """Resolve the active budget: the context's handle wins if it is one.

        The orchestrator may hand a shared :class:`QuotaBudget` through
        ``context.quota_budget`` so several passes in one job spend from the
        same account; if it does, that budget is authoritative. Otherwise the
        adapter's own budget is used.
        """
        candidate = getattr(context, "quota_budget", None)
        if isinstance(candidate, QuotaBudget):
            return candidate
        return self.quota_budget

    # -- Tier 1 / Tier 3: keyword search -----------------------------------

    def search_posts(
        self,
        keywords: list[str],
        *,
        context: AdapterContext,
    ) -> Iterator[FetchedPost]:
        """Keyword-driven fetch via ``search.list`` (Tier 1 / Tier 3).

        For each keyword, *before* issuing the 100-unit ``search.list`` the
        budget is checked: if it can no longer afford a search the method stops
        issuing searches entirely (Req 5.1 / 5.3) -- it does not simply skip one
        keyword and try the next, because the budget only shrinks. On a
        permitted search it reserves 100 units, calls ``search.list``
        (``type=video``), takes up to ``context.max_posts`` video ids, enriches
        them with a 1-unit ``videos.list``, and yields a :class:`FetchedPost`
        per video with its comment thread attached. Records carry
        ``discovery_tier=seed``, ``sample_method="keyword_search"`` and
        ``keyword_match=[keyword]``.
        """
        budget = self._budget(context)
        extras = getattr(context, "extras", {}) or {}
        if extras.get("discovery") == "adaptive":
            yield from self._search_posts_adaptive(keywords, context, budget, extras)
            return
        sweep = _resolve_sweep(extras)
        # Sweep each keyword across this run's rotating slice of month-windows
        # and orderings (see _resolve_sweep). The slice is chosen per run from a
        # sweep_offset so successive runs search *different* months/orderings
        # and keep discovering new videos instead of re-fetching the same page.
        # Each (keyword, window) pair is one 100-unit search.list.
        for keyword in keywords:
            for (win_label, after, before, order) in sweep:
                if not budget.has_search_budget:
                    # Req 5.3: remaining < 100 -> issue no further search.list.
                    logger.info(
                        "YouTube search halted: {remaining} units remain "
                        "(< {cost} needed); stopping at keyword {kw!r} "
                        "window {win}.",
                        remaining=budget.remaining,
                        cost=SEARCH_LIST_COST,
                        kw=keyword,
                        win=win_label,
                    )
                    return
                budget.reserve(SEARCH_LIST_COST)  # Req 5.1: reserve before issuing.
                video_ids = self._search_video_ids(
                    keyword, context,
                    published_after=after, published_before=before,
                    order=order,
                )
                if not video_ids:
                    continue
                videos = self._videos_list(video_ids, budget)
                for item in videos:
                    raw_post = self._build_raw_post(item)
                    if raw_post is None:
                        continue
                    raw_comments = list(
                        self._fetch_comments_for_video(
                            str(raw_post["native_id"]), context, budget
                        )
                    )
                    yield FetchedPost(
                        raw_post=raw_post,
                        raw_comments=raw_comments,
                        discovery_tier=DiscoveryTier.SEED,
                        sample_method=f"keyword_search:{win_label}",
                        keyword_match=[keyword],
                )

    # -- Tier 2: browse via videos.list (NO search.list, Req 5.6) ----------

    def browse_posts(
        self,
        *,
        context: AdapterContext,
    ) -> Iterator[FetchedPost]:
        """Platform-native browse via ``videos.list`` (Tier 2, Req 5.6).

        Enumerates videos *without* ``search.list``: by default the
        ``mostPopular`` chart (optionally for a ``videoCategoryId`` /
        ``regionCode`` passed through ``context.extras``), or an explicit set of
        ``video_ids`` supplied in ``context.extras``. Every enumerated video is
        fetched with a 1-unit ``videos.list`` page, keeping a browse pass at a
        fraction of a keyword search's cost. Records carry
        ``discovery_tier=browse``, an empty ``keyword_match``, and a
        ``sample_method`` describing the browse source.
        """
        budget = self._budget(context)
        extras = getattr(context, "extras", {}) or {}

        if extras.get("discovery") == "adaptive":
            # Adaptive mode replaces the generic mostPopular chart (off-topic for
            # an AI corpus) with a cheap crawl of channels known to cover AI.
            yield from self._crawl_channels(context, budget, extras)
            return

        explicit_ids = extras.get("video_ids")
        if explicit_ids:
            sample_method = str(extras.get("sample_method", "channel_browse"))
            items = self._videos_list(list(explicit_ids), budget)
        else:
            sample_method = str(extras.get("sample_method", "youtube_browse"))
            items = self._videos_list_chart(extras, budget)

        count = 0
        for item in items:
            if context.max_posts is not None and count >= context.max_posts:
                return
            raw_post = self._build_raw_post(item)
            if raw_post is None:
                continue
            raw_comments = list(
                self._fetch_comments_for_video(
                    str(raw_post["native_id"]), context, budget
                )
            )
            count += 1
            yield FetchedPost(
                raw_post=raw_post,
                raw_comments=raw_comments,
                discovery_tier=DiscoveryTier.BROWSE,
                sample_method=sample_method,
                keyword_match=[],
            )

    # -- adaptive discovery (cross-run state, planned searches, channel crawl) --

    def _search_posts_adaptive(
        self,
        keywords: list[str],
        context: AdapterContext,
        budget: QuotaBudget,
        extras: dict[str, Any],
    ) -> Iterator[FetchedPost]:
        """Run this run's planned searches; collect only videos never seen before.

        ``extras["state"]`` is the :class:`DiscoveryState` loaded by the caller
        (and saved by it after the run). Per search: reserve 100 units, drop every
        id already in ``state.seen``, fetch metadata and comments only for the new
        ones, and log the search's yield so the planner can refine productive
        windows and retire exhausted queries. Searches stop once the remaining
        quota would dip below ``crawl_reserve_units`` so the cheap channel crawl
        always has budget left.
        """
        state: DiscoveryState = extras["state"]
        queries = build_queries(
            keywords,
            extras.get("extra_queries") or [],
            use_catalog=bool(extras.get("use_catalog", True)),
        )
        year_start = int(extras.get("year_start", DEFAULT_START_YEAR))
        year_end = extras.get("year_end")
        windows = month_windows(year_start, int(year_end) if year_end else None)
        # Per-year balancing: a year holding ``year_cap`` collected videos is
        # closed (0 = no cap), and the study range starts at ``year_start``.
        year_cap = int(extras.get("year_cap", 0))
        year_min = int(extras.get("year_start", DEFAULT_START_YEAR))
        jobs = plan_search_jobs(
            queries,
            windows,
            extras.get("orders") or SEARCH_ORDERS,
            state,
            int(extras.get("searches_per_run", 12)),
            int(extras.get("sweep_offset", 0)),
            year_cap=year_cap,
            year_min=year_min,
        )
        # Hold back quota for the channel crawl, but never more than the crawl can
        # realistically spend (pages it will fetch x units per page). With a small
        # channel pool the unused reserve would otherwise starve the searches.
        crawl_pages = int(extras.get("channel_pages_per_run", 20))
        est_crawl = len(
            pick_channels(state, crawl_pages, int(extras.get("sweep_offset", 0)))
        ) * max(1, int(extras.get("pages_per_channel", 2))) * int(
            extras.get("crawl_units_per_page", 20)
        )
        reserve = min(int(extras.get("crawl_reserve_units", 0)), est_crawl)
        logger.info(
            "YouTube adaptive search: {n} planned job(s), {q} queries, "
            "{s} videos already seen.",
            n=len(jobs), q=len(queries), s=len(state.seen),
        )

        for job in jobs:
            if _time_up(extras, "deadline_ts") or _time_up(extras, "search_deadline_ts"):
                # Out of time (not quota): planned searches remain, so a
                # follow-up run is worthwhile.
                state.time_cutoff = True
                logger.info("YouTube search stopped: time budget used up.")
                return
            if budget.remaining < SEARCH_LIST_COST + reserve:
                logger.info(
                    "YouTube search stopped: {rem} units left, {res} reserved for "
                    "the channel crawl.",
                    rem=budget.remaining, res=reserve,
                )
                return
            budget.reserve(SEARCH_LIST_COST)
            try:
                ids = self._search_video_ids(
                    job.query, context,
                    published_after=job.after, published_before=job.before,
                    order=job.order,
                )
            except Exception as exc:  # noqa: BLE001
                if _is_quota_error(exc):
                    logger.warning("YouTube quotaExceeded during search; stopping.")
                    return
                raise
            new_ids = [v for v in dict.fromkeys(ids) if v not in state.seen]
            state.record_search(job, total=len(ids), new=len(new_ids))
            if not new_ids:
                continue
            for item in self._videos_list(new_ids, budget):
                if _time_up(extras, "deadline_ts"):
                    # Hard stop mid-batch. Unprocessed videos were never marked
                    # seen, so the next run picks them up again.
                    state.time_cutoff = True
                    return
                raw_post = self._build_raw_post(item)
                if raw_post is None:
                    continue
                video_id = str(raw_post["native_id"])
                if video_id in state.seen:
                    continue  # appeared twice in this run
                year = (raw_post.get("published_at") or "")[:4]
                if not state.year_open(year, cap=year_cap, year_min=year_min):
                    continue  # year already full (or out of range); not marked seen
                raw_comments = self._collect_comments(raw_post, context, budget, extras)
                state.mark_seen(video_id)
                state.count_video(year)
                state.count_comments(raw_comments)
                state.channel_hit(raw_post.get("author_id"))
                yield FetchedPost(
                    raw_post=raw_post,
                    raw_comments=raw_comments,
                    discovery_tier=DiscoveryTier.SEED,
                    sample_method=f"keyword_search:{job.label}",
                    keyword_match=[job.query],
                )

    def _crawl_channels(
        self,
        context: AdapterContext,
        budget: QuotaBudget,
        extras: dict[str, Any],
    ) -> Iterator[FetchedPost]:
        """Cheaply enumerate uploads of channels that keep producing AI videos.

        ``playlistItems.list`` on a channel's uploads playlist returns 50 video
        ids for 1 unit (search: 100 units for the same 50). Unseen ids are
        enriched with ``videos.list`` (1 unit per 50), filtered by
        :func:`is_relevant`, and only the relevant ones get comments. Each channel
        keeps a ``cursor`` in state so later runs go deeper into its history.
        Records are emitted as ``discovery_tier=browse`` with
        ``sample_method="channel_crawl"``.
        """
        state: DiscoveryState = extras["state"]
        page_cap = int(extras.get("channel_pages_per_run", 20))
        per_channel = max(1, int(extras.get("pages_per_channel", 2)))
        if page_cap <= 0:
            return
        picks = pick_channels(state, page_cap, int(extras.get("sweep_offset", 0)))
        logger.info(
            "YouTube channel crawl: {n} channel(s) picked, {p} page budget, "
            "{rem} units remain.",
            n=len(picks), p=page_cap, rem=budget.remaining,
        )

        year_cap = int(extras.get("year_cap", 0))
        year_min = int(extras.get("year_start", DEFAULT_START_YEAR))
        pages = 0
        for channel_id in picks:
            info = state.channels[channel_id]
            playlist_id = uploads_playlist_id(channel_id)
            # Pages this channel may use this run. A page whose relevant videos
            # were all skipped because their years are full is refunded, so the
            # crawl keeps paging toward older uploads instead of stalling on the
            # newest ones (bounded overall by ``page_cap``).
            allowance = per_channel
            while allowance > 0:
                if pages >= page_cap or info.get("done"):
                    break
                if _time_up(extras, "deadline_ts"):
                    state.time_cutoff = True
                    logger.info("YouTube channel crawl stopped: time budget used up.")
                    return
                if not budget.can_afford(PLAYLIST_ITEMS_COST + VIDEOS_LIST_COST):
                    logger.info("YouTube channel crawl stopped: quota exhausted.")
                    return
                allowance -= 1
                budget.reserve(PLAYLIST_ITEMS_COST)
                params: dict[str, Any] = {
                    "part": "contentDetails",
                    "playlistId": playlist_id,
                    "maxResults": 50,
                }
                if info.get("cursor"):
                    params["pageToken"] = info["cursor"]
                try:
                    response = self._client.playlistItems().list(**params).execute()
                except Exception as exc:  # noqa: BLE001
                    if _is_quota_error(exc):
                        logger.warning("YouTube quotaExceeded during crawl; stopping.")
                        return
                    # Deleted/terminated channel, private uploads, stale token...
                    info["done"] = True
                    info["error"] = str(exc)[:120]
                    break
                pages += 1
                ids = [
                    (it.get("contentDetails") or {}).get("videoId")
                    for it in response.get("items", [])
                ]
                ids = [v for v in dict.fromkeys(ids) if v]
                info["scanned"] = int(info.get("scanned", 0)) + len(ids)
                info["cursor"] = response.get("nextPageToken")
                if not info["cursor"]:
                    info["done"] = True

                unseen = [v for v in ids if v not in state.seen]
                if not unseen:
                    continue
                kept = year_blocked = 0
                for item in self._videos_list(unseen, budget):
                    if _time_up(extras, "deadline_ts"):
                        state.time_cutoff = True
                        return
                    if not is_relevant(item):
                        continue
                    raw_post = self._build_raw_post(item)
                    if raw_post is None:
                        continue
                    video_id = str(raw_post["native_id"])
                    if video_id in state.seen:
                        continue
                    year = (raw_post.get("published_at") or "")[:4]
                    if not state.year_open(year, cap=year_cap, year_min=year_min):
                        year_blocked += 1  # year full / out of range: skip
                        continue
                    # Comments cost >= 1 unit per video, versus ~0.04 units to find
                    # a video here, so they dominate the crawl's spend. With
                    # ``crawl_comments`` off, crawled videos are stored without
                    # comments (a far higher videos-per-unit rate).
                    raw_comments = (
                        self._collect_comments(raw_post, context, budget, extras)
                        if extras.get("crawl_comments", True) else []
                    )
                    state.mark_seen(video_id)
                    state.count_video(year)
                    state.count_comments(raw_comments)
                    info["rel"] = int(info.get("rel", 0)) + 1
                    kept += 1
                    yield FetchedPost(
                        raw_post=raw_post,
                        raw_comments=raw_comments,
                        discovery_tier=DiscoveryTier.BROWSE,
                        sample_method="channel_crawl",
                        keyword_match=[],
                    )
                if kept == 0 and year_blocked > 0:
                    allowance += 1  # nothing usable here only because years are full

    # -- comment threads ----------------------------------------------------

    def fetch_comments(
        self,
        post_ref: PostRef,
        *,
        context: AdapterContext,
    ) -> list[RawComment]:
        """Fetch the comment thread for one video (Requirement 1.7).

        ``post_ref`` may be a bare video id, a :class:`FetchedPost`, a
        :class:`RawPost`, or a dict carrying ``native_id`` / ``videoId``. See
        :meth:`_fetch_comments_for_video` for the quota-aware paging logic and
        the comments-disabled handling.
        """
        video_id = self._resolve_video_id(post_ref)
        if video_id is None:
            logger.warning("Could not resolve a YouTube video id from post_ref.")
            return []
        return list(
            self._fetch_comments_for_video(video_id, context, self._budget(context))
        )

    # -- internal: API calls (all injectable via self._client) --------------

    def _search_video_ids(
        self,
        keyword: str,
        context: AdapterContext,
        *,
        published_after: Optional[str] = None,
        published_before: Optional[str] = None,
        order: Optional[str] = None,
    ) -> list[str]:
        """Issue ``search.list`` for one keyword and return video ids.

        Units are already reserved by the caller. Returns at most
        ``context.max_posts`` ids (``search.list`` returns up to 50 per page;
        a single page is used -- more pages would cost another 100 units each).

        ``published_after`` / ``published_before`` (RFC 3339 timestamps) scope
        the search to a time window so discovery is spread across years, and
        ``order`` (e.g. ``"date"``) controls result ordering. All three are
        accepted by ``search.list`` at the same 100-unit cost.

        How many ids are kept is controlled by ``extras["posts_per_search"]``
        (default 50, the API page maximum) -- **not** by ``context.max_posts``.
        A ``search.list`` costs 100 units whether it yields 1 result or 50, and
        quota is the scarce resource, so every search harvests its full page of
        unique videos; the orchestrator's ``max_posts`` phase cap is applied
        later over the collected stream, not here. This is the key lever for
        "more unique posts per unit of quota".
        """
        extras = getattr(context, "extras", {}) or {}
        per_search = int(extras.get("posts_per_search", 50))
        max_results = max(1, min(50, per_search))
        params: dict[str, Any] = {
            "part": "id",
            "q": keyword,
            "type": "video",
            "maxResults": max_results,
        }
        if published_after:
            params["publishedAfter"] = published_after
        if published_before:
            params["publishedBefore"] = published_before
        if order:
            params["order"] = order
        language = extras.get("relevance_language")
        if language:
            params["relevanceLanguage"] = str(language)
        response = self._client.search().list(**params).execute()
        ids: list[str] = []
        for item in response.get("items", []):
            vid = (item.get("id") or {}).get("videoId")
            if vid:
                ids.append(vid)
        return ids[:max_results]

    def _videos_list(self, video_ids: list[str], budget: QuotaBudget) -> list[dict]:
        """Fetch metadata for ``video_ids`` via ``videos.list`` (1 unit).

        Reserves a single unit for the batch page. If the budget is fully
        exhausted the call is skipped and an empty list is returned, so an
        exhausted run winds down cleanly rather than raising.
        """
        if not video_ids:
            return []
        if not budget.can_afford(VIDEOS_LIST_COST):
            logger.info("Quota exhausted; skipping videos.list enrichment.")
            return []
        budget.reserve(VIDEOS_LIST_COST)
        response = (
            self._client.videos()
            .list(part="snippet,statistics", id=",".join(video_ids), maxResults=50)
            .execute()
        )
        return list(response.get("items", []))

    def _videos_list_chart(
        self, extras: dict[str, Any], budget: QuotaBudget
    ) -> list[dict]:
        """Enumerate browse videos via the ``videos.list`` chart (1 unit).

        Uses ``chart=mostPopular`` with optional ``videoCategoryId`` /
        ``regionCode`` from ``extras``. This is the Req 5.6 substitute for
        ``search.list``: 1 unit instead of 100.
        """
        if not budget.can_afford(VIDEOS_LIST_COST):
            logger.info("Quota exhausted; skipping browse videos.list chart.")
            return []
        budget.reserve(VIDEOS_LIST_COST)
        kwargs: dict[str, Any] = {
            "part": "snippet,statistics",
            "chart": extras.get("chart", "mostPopular"),
            "regionCode": extras.get("region_code", "US"),
            "maxResults": 50,
        }
        category_id = extras.get("video_category_id")
        if category_id is not None:
            kwargs["videoCategoryId"] = str(category_id)
        response = self._client.videos().list(**kwargs).execute()
        return list(response.get("items", []))

    def _collect_comments(
        self,
        raw_post: RawPost,
        context: AdapterContext,
        budget: QuotaBudget,
        extras: dict[str, Any],
    ) -> list[RawComment]:
        """Fetch a video's comments, skipping the call when it would be wasted.

        ``videos.list`` already reported the video's ``commentCount`` for free; a
        count of exactly 0 means the 1-unit ``commentThreads.list`` call can only
        return nothing. A *missing* count (e.g. comments disabled) is not skipped
        here, because absence is not proof there are no comments.
        Disable with ``extras["skip_empty_comments"] = False``.
        """
        if extras.get("skip_empty_comments", True) and raw_post.get("comment_count") == 0:
            return []
        return list(
            self._fetch_comments_for_video(str(raw_post["native_id"]), context, budget)
        )

    def _fetch_comments_for_video(
        self,
        video_id: str,
        context: AdapterContext,
        budget: QuotaBudget,
    ) -> Iterator[RawComment]:
        """Page ``commentThreads.list`` (and ``comments.list``) for one video.

        Each page costs 1 unit and is reserved just before it is issued, so
        comment fetching keeps going after ``search.list`` has been halted,
        right until the budget reaches zero (Req 5.4). Paging stops when
        ``context.max_comments`` is reached, pages run out, or the budget can no
        longer afford a 1-unit call. When ``context.comment_depth >= 1`` replies
        are fetched via ``comments.list``; depth 0 yields top-level threads only.

        If the video has comments disabled the API raises a 403
        ``commentsDisabled`` error; it is caught and treated as "no comments"
        (the design's comment_count-0 case) rather than propagated.
        """
        max_comments = context.max_comments
        depth = context.comment_depth or 0
        emitted = 0
        page_token: Optional[str] = None

        while True:
            if max_comments is not None and emitted >= max_comments:
                return
            if not budget.can_afford(COMMENT_THREADS_LIST_COST):
                logger.info(
                    "Quota reached zero; stopping comment fetch for video {vid}.",
                    vid=video_id,
                )
                return
            budget.reserve(COMMENT_THREADS_LIST_COST)
            try:
                response = self._comment_threads_page(
                    video_id, page_token,
                    order=(getattr(context, "extras", {}) or {}).get("comment_order"),
                )
            except Exception as exc:  # noqa: BLE001 - classify then re-raise
                if _is_comments_disabled_error(exc):
                    logger.info(
                        "Comments disabled for video {vid}; returning none.",
                        vid=video_id,
                    )
                    return
                raise

            for thread in response.get("items", []):
                top = (
                    thread.get("snippet", {})
                    .get("topLevelComment", {})
                )
                top_raw = self._build_raw_comment(top, parent_comment_id=None, depth=0)
                if top_raw is not None:
                    yield top_raw
                    emitted += 1
                    if max_comments is not None and emitted >= max_comments:
                        return

                if depth >= 1:
                    for reply_raw in self._fetch_replies(
                        thread, context, budget, emitted, max_comments
                    ):
                        yield reply_raw
                        emitted += 1
                        if max_comments is not None and emitted >= max_comments:
                            return

            page_token = response.get("nextPageToken")
            if not page_token:
                return

    def _fetch_replies(
        self,
        thread: dict,
        context: AdapterContext,
        budget: QuotaBudget,
        already_emitted: int,
        max_comments: Optional[int],
    ) -> Iterator[RawComment]:
        """Yield reply comments for one thread (depth >= 1).

        Replies embedded in the thread payload are used first (free); if the
        thread reports more replies than were embedded, one ``comments.list``
        page (1 unit) is fetched when the budget allows. The parent id links
        each reply back to its top-level comment, and replies are emitted at
        ``depth=1``.
        """
        parent = (thread.get("snippet", {}).get("topLevelComment", {}))
        parent_id = parent.get("id")
        embedded = (thread.get("replies", {}) or {}).get("comments", [])

        seen_ids: set[str] = set()
        for reply in embedded:
            raw = self._build_raw_comment(reply, parent_comment_id=parent_id, depth=1)
            if raw is not None:
                seen_ids.add(str(raw["native_id"]))
                yield raw

        total = thread.get("snippet", {}).get("totalReplyCount", 0) or 0
        # ``fetch_extra_replies`` (default True = legacy behaviour) gates the extra
        # 1-unit comments.list call per thread. Adaptive runs turn it off: replies
        # embedded in the thread are still kept for free, but a 100-comment page
        # would otherwise cost up to 100 additional units per video.
        extra_replies = bool(
            (getattr(context, "extras", {}) or {}).get("fetch_extra_replies", True)
        )
        if extra_replies and total > len(embedded) and parent_id and budget.can_afford(
            COMMENTS_LIST_COST
        ):
            budget.reserve(COMMENTS_LIST_COST)
            try:
                response = (
                    self._client.comments()
                    .list(part="snippet", parentId=parent_id, maxResults=100)
                    .execute()
                )
            except Exception as exc:  # noqa: BLE001
                if _is_comments_disabled_error(exc):
                    return
                raise
            for reply in response.get("items", []):
                raw = self._build_raw_comment(
                    reply, parent_comment_id=parent_id, depth=1
                )
                if raw is not None and str(raw["native_id"]) not in seen_ids:
                    yield raw

    def _comment_threads_page(
        self,
        video_id: str,
        page_token: Optional[str],
        order: Optional[str] = None,
    ) -> dict:
        """Issue one ``commentThreads.list`` page request.

        ``order`` is ``"relevance"`` (top comments first) or ``"time"`` (newest
        first). ``None`` omits the parameter and keeps the API default (newest
        first), so callers that never set it behave exactly as before. Both
        orderings cost the same 1 unit per page.
        """
        kwargs: dict[str, Any] = {
            "part": "snippet,replies",
            "videoId": video_id,
            "maxResults": 100,
            "textFormat": "plainText",
        }
        if order in ("relevance", "time"):
            kwargs["order"] = order
        if page_token:
            kwargs["pageToken"] = page_token
        return self._client.commentThreads().list(**kwargs).execute()

    # -- internal: raw-record construction ----------------------------------

    @staticmethod
    def _resolve_video_id(post_ref: PostRef) -> Optional[str]:
        """Extract a YouTube video id from the various accepted ``post_ref`` forms."""
        if isinstance(post_ref, FetchedPost):
            native = post_ref.raw_post.get("native_id")
            return str(native) if native is not None else None
        if isinstance(post_ref, (str, int)):
            return str(post_ref)
        if isinstance(post_ref, dict):
            for key in ("native_id", "videoId", "video_id", "id"):
                value = post_ref.get(key)
                if value:
                    return str(value)
        return None

    @staticmethod
    def _build_raw_post(item: dict) -> Optional[RawPost]:
        """Build a :class:`RawPost` from a ``videos.list`` item.

        Maps snippet/statistics fields into the adapter-agnostic shape the
        normalization mappers consume. The untouched item is preserved in
        ``raw`` (Requirement 3.5); ``body`` is the raw description (cleaning is
        normalization's job). Returns ``None`` if the item carries no video id.
        """
        video_id = item.get("id")
        if not video_id:
            return None
        snippet = item.get("snippet", {}) or {}
        stats = item.get("statistics", {}) or {}

        def _int(value: Any) -> Optional[int]:
            try:
                return int(value)
            except (TypeError, ValueError):
                return None

        comment_count = _int(stats.get("commentCount"))
        raw_post: RawPost = {
            "native_id": str(video_id),
            "url": f"https://www.youtube.com/watch?v={video_id}",
            "title": snippet.get("title"),
            "body": snippet.get("description"),
            "author_name": snippet.get("channelTitle") or "",
            "author_id": snippet.get("channelId"),
            "published_at": snippet.get("publishedAt"),
            "engagement": {
                "views": _int(stats.get("viewCount")),
                "likes": _int(stats.get("likeCount")),
                "replies": comment_count,
            },
            "comment_count": comment_count,
            "language": snippet.get("defaultAudioLanguage")
            or snippet.get("defaultLanguage"),
            "raw": item,
        }
        return raw_post

    @staticmethod
    def _build_raw_comment(
        comment: dict,
        *,
        parent_comment_id: Optional[str],
        depth: int,
    ) -> Optional[RawComment]:
        """Build a :class:`RawComment` from a comment / topLevelComment resource.

        Accepts either a bare comment resource or a ``topLevelComment`` wrapper
        (both expose a ``snippet``). ``body`` is the raw ``textOriginal`` -- no
        cleaning here. Returns ``None`` when the comment carries no id.
        """
        comment_id = comment.get("id")
        if not comment_id:
            return None
        snippet = comment.get("snippet", {}) or {}

        def _int(value: Any) -> Optional[int]:
            try:
                return int(value)
            except (TypeError, ValueError):
                return None

        raw_comment: RawComment = {
            "native_id": str(comment_id),
            "parent_comment_id": parent_comment_id,
            "depth": depth,
            "body": snippet.get("textOriginal"),
            "author_name": snippet.get("authorDisplayName") or "",
            "author_id": (snippet.get("authorChannelId") or {}).get("value")
            if isinstance(snippet.get("authorChannelId"), dict)
            else snippet.get("authorChannelId"),
            "published_at": snippet.get("publishedAt"),
            "engagement": {"likes": _int(snippet.get("likeCount"))},
            "raw": comment,
        }
        return raw_comment



