"""Hacker News adapter (task 6.2).

Fetches story metadata and full comment trees from Hacker News via the public
**Algolia HN Search API** (``https://hn.algolia.com/api/v1``), which requires
no authentication (Requirement 1.4). It satisfies the shared adapter contract
in :mod:`.base`: keyword-driven discovery (Tier 1 / Tier 3) via
:meth:`HackerNewsAdapter.search_posts`, platform-native browse (Tier 2) via
:meth:`HackerNewsAdapter.browse_posts`, and comment-thread retrieval via
:meth:`HackerNewsAdapter.fetch_comments` (Requirement 1.7).

Two Algolia endpoints are used
------------------------------
* **Search** -- ``GET /search`` (relevance-ranked) and ``GET /search_by_date``
  (newest-first). ``tags`` scopes the result set: ``story`` for all stories,
  ``ask_hn`` for Ask HN posts, ``front_page`` for the current front page. A
  ``query`` parameter adds a full-text keyword filter (omitted for Tier 2
  browse). Each hit carries ``objectID``, ``title``, ``url``, ``author``,
  ``points``, ``num_comments`` and ``created_at`` / ``created_at_i``.
* **Item tree** -- ``GET /items/{objectID}`` returns the story with a nested,
  recursive ``children`` array. Each comment child has ``id``, ``author``,
  ``text`` (HTML), ``created_at`` / ``created_at_i``, ``parent_id`` and its own
  ``children``. :meth:`fetch_comments` walks this tree breadth-first, assigning
  ``depth`` (the story's direct children are depth ``0`` top-level comments,
  their replies depth ``1``, and so on) and ``parent_comment_id``.

Division of responsibility
---------------------------
This adapter only *fetches* and shapes raw records into
:class:`~ai_sentiment_scraper.normalization.RawPost` /
:class:`~ai_sentiment_scraper.normalization.RawComment` ``TypedDict`` values,
bundled in :class:`~ai_sentiment_scraper.adapters.FetchedPost`. It performs no
HTML cleaning, PII redaction or timestamp formatting -- HN comment ``text`` is
HTML and is passed through verbatim as the ``body`` so the normalization layer
(:func:`~ai_sentiment_scraper.normalization.clean_body`) can strip it. Raw
timestamps (epoch ``created_at_i`` preferred, ISO ``created_at`` fallback) are
passed through as-is because
:func:`~ai_sentiment_scraper.normalization.to_iso8601_utc` accepts both.

Caps and depth come from the :class:`~ai_sentiment_scraper.adapters.AdapterContext`:
``max_posts`` bounds stories per keyword / browse feed, ``max_comments`` caps
the total comments pulled per story, and ``comment_depth`` is the deepest reply
level retained (``0`` = top-level only). Real per-adapter rate limiting is owned
by the orchestrator (task 9.2); if a ``rate_limiter`` handle is present this
adapter calls it best-effort before each HTTP request but never hard-depends on
its interface.

Network access is injectable: :class:`HackerNewsAdapter` accepts an optional
:class:`requests.Session` so tests (task 6.3) can supply canned Algolia JSON
without any live calls.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Iterable, Iterator, Optional

import requests

from ..models import DiscoveryTier, Platform
from ..normalization import RawComment, RawPost
from .base import AdapterContext, BaseAdapter, FetchedPost, PostRef

__all__ = ["HackerNewsAdapter"]


#: Base URL for the public, unauthenticated Algolia HN Search API.
HN_API_BASE = "https://hn.algolia.com/api/v1"

#: Default descriptive User-Agent so HN can identify the traffic.
DEFAULT_USER_AGENT = "ai-sentiment-scraper/0.1 (research; +https://news.ycombinator.com)"

#: Default per-request timeout (connect, read) in seconds.
DEFAULT_TIMEOUT = 15.0

#: Earliest year swept for keyword discovery. 2013 predates the modern AI boom
#: so the full "before vs after" arc of AI/data-center discourse is captured.
HN_DEFAULT_START_YEAR = 2013


def _hn_month_windows(extras: dict) -> list[tuple[str, int, int]]:
    """Enumerate ``(label, after_epoch, before_epoch)`` month windows for HN.

    Mirrors the YouTube adapter's month-level slicing so both platforms sweep
    time the same way. Each tuple is a half-open UTC month ``[after, before)``
    expressed in epoch seconds, the unit the Algolia ``numericFilters`` on
    ``created_at_i`` expects. ``year_start`` / ``year_end`` in ``extras`` bound
    the range (defaults: :data:`HN_DEFAULT_START_YEAR` .. current UTC year);
    windows are oldest-first and never extend into the future.
    """
    import calendar as _cal

    now = datetime.now(timezone.utc)
    start_year = int(extras.get("year_start", HN_DEFAULT_START_YEAR))
    end_year = int(extras.get("year_end", now.year))

    windows: list[tuple[str, int, int]] = []
    for year in range(start_year, end_year + 1):
        for month in range(1, 13):
            if year > now.year or (year == now.year and month > now.month):
                break
            after = int(datetime(year, month, 1, tzinfo=timezone.utc).timestamp())
            if month == 12:
                before = int(datetime(year + 1, 1, 1, tzinfo=timezone.utc).timestamp())
            else:
                before = int(datetime(year, month + 1, 1, tzinfo=timezone.utc).timestamp())
            windows.append((f"{year}-{month:02d}", after, before))

    if not windows:
        windows.append(("all", 0, int(now.timestamp()) + 1))
    return windows


def _hn_resolve_sweep(extras: dict) -> list[tuple[str, int, int, int]]:
    """Pick this run's rotating ``(label, after, before, page)`` search jobs.

    Stateless coverage rotation, matching the YouTube adapter: partition the
    full month-window space and hand each run a different, non-overlapping slice
    driven by an integer ``sweep_offset`` the caller advances every run. HN has
    no API quota, so instead of rotating result *orderings* this rotates the
    Algolia result **page**: once the offset has walked every month once, the
    next pass over the same months fetches the *next* page (deeper, older
    stories) rather than repeating page 0. The combination keeps successive runs
    landing on fresh stories without ever consulting what is already stored.

    ``extras`` knobs (all optional): ``sweep_offset`` (default 0),
    ``windows_per_run`` (how many month-windows one keyword searches per run,
    default 12 -- HN is free so we can afford a wide sweep), and
    ``year_start`` / ``year_end`` (forwarded to :func:`_hn_month_windows`).
    """
    windows = _hn_month_windows(extras)
    offset = int(extras.get("sweep_offset", 0))
    per_run = max(1, int(extras.get("windows_per_run", 12)))

    n = len(windows)
    jobs: list[tuple[str, int, int, int]] = []
    for i in range(per_run):
        flat = offset * per_run + i
        idx = flat % n
        page = (flat // n)  # advance to a deeper result page on each full pass
        label, after, before = windows[idx]
        jobs.append((f"{label}:p{page}", after, before, page))
    return jobs

#: The `tags` value requested for each supported Tier 2 browse feed, in the
#: order they are collected. ``extras["hn_browse"]`` overrides this list.
_BROWSE_FEEDS: dict[str, str] = {
    "front_page": "front_page",
    "ask_hn": "ask_hn",
    "newstories": "story",  # newest-first stories, via /search_by_date
}

#: sample_method tag emitted per browse feed (Requirement 2.8).
_BROWSE_SAMPLE_METHODS: dict[str, str] = {
    "front_page": "hn_frontpage",
    "ask_hn": "hn_ask",
    "newstories": "hn_newest",
}


class HackerNewsAdapter(BaseAdapter):
    """Fetch HN stories and comment trees via the Algolia HN Search API.

    No authentication is required. Construct with an optional pre-built
    :class:`requests.Session` (e.g. in tests) and/or overrides for the base URL,
    timeout and User-Agent::

        adapter = HackerNewsAdapter()
        ctx = AdapterContext(max_posts=10, max_comments=200, comment_depth=3)
        for fetched in adapter.search_posts(["OpenAI"], context=ctx):
            ...
    """

    platform_value = Platform.HACKERNEWS

    def __init__(
        self,
        *,
        session: Optional[requests.Session] = None,
        base_url: str = HN_API_BASE,
        timeout: float = DEFAULT_TIMEOUT,
        user_agent: str = DEFAULT_USER_AGENT,
    ) -> None:
        super().__init__(Platform.HACKERNEWS)
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        if session is None:
            session = requests.Session()
            session.headers.update({"User-Agent": user_agent})
        self._session = session

    # ------------------------------------------------------------------
    # Public adapter contract
    # ------------------------------------------------------------------

    def search_posts(
        self,
        keywords: list[str],
        *,
        context: AdapterContext,
    ) -> Iterator[FetchedPost]:
        """Keyword search for stories (Tier 1 / Tier 3), each with its comments.

        For every keyword, sweeps a rotating slice of month-windows across the
        configured year range (2013..now by default) instead of issuing one
        relevance-ranked query. Each window is a date-bounded
        ``/search_by_date`` call (``tags=story`` + ``numericFilters`` on
        ``created_at_i``, oldest-first within the window via newest-first paging)
        so discovery is spread evenly across time rather than skewed to whatever
        relevance returns -- and because the slice (and result page) rotates per
        run via ``sweep_offset``, successive runs pull *different, deeper*
        stories instead of re-fetching the same first page (duplicate
        avoidance). Each yielded :class:`FetchedPost` carries
        ``discovery_tier="seed"``, ``keyword_match=[keyword]`` and a
        ``sample_method`` of ``keyword_search:<year-month>:p<page>`` so coverage
        stays traceable (Requirement 2.9). A blank keyword is skipped.
        """
        extras = getattr(context, "extras", {}) or {}
        sweep = _hn_resolve_sweep(extras)
        # Stories harvested per window. Algolia defaults to only 20 hits/page,
        # which starved HN relative to YouTube; request a full page (default
        # 50, bounded to Algolia's 1000 max) so each date-window yields many
        # more unique stories. Tunable via extras["hits_per_page"].
        hits_per_page = max(1, min(1000, int(extras.get("hits_per_page", 50))))
        for keyword in keywords:
            if keyword is None or not str(keyword).strip():
                continue
            term = str(keyword).strip()
            for (win_label, after, before, page) in sweep:
                payload = self._get(
                    "/search_by_date",
                    params={
                        "query": term,
                        "tags": "story",
                        "numericFilters": f"created_at_i>={after},created_at_i<{before}",
                        "page": page,
                        "hitsPerPage": hits_per_page,
                    },
                    context=context,
                )
                hits = payload.get("hits") or []
                for hit in self._apply_limit(hits, context.max_posts):
                    raw_post = self._story_hit_to_raw_post(hit)
                    if raw_post is None:
                        continue
                    raw_comments = list(
                        self.fetch_comments(hit.get("objectID"), context=context)
                    )
                    yield FetchedPost(
                        raw_post=raw_post,
                        raw_comments=raw_comments,
                        discovery_tier=DiscoveryTier.SEED,
                        sample_method=f"keyword_search:{win_label}",
                        keyword_match=[term],
                    )

    def browse_posts(
        self,
        *,
        context: AdapterContext,
    ) -> Iterator[FetchedPost]:
        """Platform-native browse (Tier 2) -- no keyword filter applied.

        Collects from HN's community-curated feeds: the front page by default,
        plus optionally Ask HN and newest stories. Which feeds to pull is driven
        by ``context.extras["hn_browse"]`` (a list of feed names from
        ``front_page`` / ``ask_hn`` / ``newstories``); when absent, only
        ``front_page`` is collected. Each yielded record carries
        ``discovery_tier="browse"``, an empty ``keyword_match`` (Requirement
        2.10) and a feed-specific ``sample_method`` such as ``"hn_frontpage"``.
        """
        for feed in self._browse_feeds(context):
            tag = _BROWSE_FEEDS[feed]
            sample_method = _BROWSE_SAMPLE_METHODS[feed]
            # Front page / ask are relevance endpoints; "newest" uses the
            # date-sorted endpoint so Tier 2 browse reflects recency.
            endpoint = "/search_by_date" if feed == "newstories" else "/search"
            payload = self._get(
                endpoint,
                params={"tags": tag},
                context=context,
            )
            hits = payload.get("hits") or []
            for hit in self._apply_limit(hits, context.max_posts):
                raw_post = self._story_hit_to_raw_post(hit)
                if raw_post is None:
                    continue
                raw_comments = list(
                    self.fetch_comments(hit.get("objectID"), context=context)
                )
                yield FetchedPost(
                    raw_post=raw_post,
                    raw_comments=raw_comments,
                    discovery_tier=DiscoveryTier.BROWSE,
                    sample_method=sample_method,
                    keyword_match=[],
                )

    def fetch_comments(
        self,
        post_ref: PostRef,
        *,
        context: AdapterContext,
    ) -> Iterator[RawComment]:
        """Fetch and flatten one story's comment tree (Requirement 1.7).

        ``post_ref`` may be a bare story id (``str`` / ``int``), a
        :class:`~ai_sentiment_scraper.normalization.RawPost` dict (its
        ``native_id`` is used), or a :class:`FetchedPost` (its post's
        ``native_id`` is used). The ``/items/{objectID}`` tree is walked
        breadth-first; the story's direct children are depth ``0`` top-level
        comments, their replies depth ``1``, and so on.

        Retention is bounded by ``context.comment_depth`` (comments deeper than
        it are not emitted, and their subtrees are not descended into) and
        ``context.max_comments`` (a cap on the total number emitted). Dead or
        deleted comments (missing ``text``) are skipped. HTML ``text`` is passed
        through unchanged as ``body`` for the normalization layer to clean.
        Returns nothing when the story has no comments.
        """
        object_id = self._resolve_object_id(post_ref)
        if object_id is None:
            return

        item = self._get(f"/items/{object_id}", context=context)
        if not isinstance(item, dict):
            return

        max_depth = context.comment_depth
        max_comments = context.max_comments
        emitted = 0

        # Depth-first pre-order walk so comments come out in thread order (a
        # comment immediately followed by its own replies), which preserves
        # conversational locality for downstream consumers. The root item is the
        # story itself; its direct children are depth-0 top-level comments.
        #
        # The stack holds nodes paired with their depth. To emit children in
        # their natural order under pre-order DFS, a node's children are pushed
        # in reverse so the first child is popped first.
        stack: list[tuple[dict[str, Any], int]] = []
        top_children = [c for c in (item.get("children") or []) if isinstance(c, dict)]
        for child in reversed(top_children):
            stack.append((child, 0))

        while stack:
            if max_comments is not None and emitted >= max_comments:
                return
            node, depth = stack.pop()

            # Skip nodes deeper than the configured bound and do not descend.
            if max_depth is not None and depth > max_depth:
                continue

            raw_comment = self._comment_node_to_raw(node, depth)
            if raw_comment is not None:
                yield raw_comment
                emitted += 1
                if max_comments is not None and emitted >= max_comments:
                    return

            # Push replies one level deeper (reversed for natural order), unless
            # the depth bound is already reached.
            if max_depth is None or depth < max_depth:
                children = [
                    c for c in (node.get("children") or []) if isinstance(c, dict)
                ]
                for child in reversed(children):
                    stack.append((child, depth + 1))

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _browse_feeds(self, context: AdapterContext) -> list[str]:
        """Resolve which browse feeds to collect, defaulting to front page only."""
        requested = context.extras.get("hn_browse")
        if not requested:
            return ["front_page"]
        feeds: list[str] = []
        for name in requested:
            key = str(name).strip().lower()
            if key in _BROWSE_FEEDS and key not in feeds:
                feeds.append(key)
        return feeds or ["front_page"]

    def _get(
        self,
        path: str,
        *,
        params: Optional[dict[str, Any]] = None,
        context: Optional[AdapterContext] = None,
    ) -> dict[str, Any]:
        """Issue a GET against the Algolia API and return the parsed JSON dict.

        Honors a best-effort rate-limiter handle when the context supplies one
        (the orchestrator owns real rate limiting). Returns an empty dict when
        the response body is not a JSON object so callers can treat a malformed
        payload as "no results" rather than crashing.
        """
        if context is not None:
            self._maybe_rate_limit(context.rate_limiter)
        url = f"{self.base_url}{path}"
        response = self._session.get(url, params=params, timeout=self.timeout)
        response.raise_for_status()
        data = response.json()
        return data if isinstance(data, dict) else {}

    @staticmethod
    def _maybe_rate_limit(rate_limiter: Any) -> None:
        """Best-effort call into an orchestrator-provided rate limiter.

        The limiter's interface is intentionally not fixed here (task 9.2 owns
        it). We try the common shapes -- a callable, an ``acquire()`` or a
        ``wait()`` method -- and silently ignore anything else so this adapter
        never hard-depends on a limiter being present or shaped a certain way.
        """
        if rate_limiter is None:
            return
        try:
            if callable(rate_limiter):
                rate_limiter()
            elif hasattr(rate_limiter, "acquire"):
                rate_limiter.acquire()
            elif hasattr(rate_limiter, "wait"):
                rate_limiter.wait()
        except Exception:  # noqa: BLE001 - rate limiting is best-effort here
            pass

    @staticmethod
    def _now_utc() -> datetime:
        """Current time as a tz-aware UTC datetime for ``collected_at``."""
        return datetime.now(timezone.utc)

    def _story_hit_to_raw_post(self, hit: Any) -> Optional[RawPost]:
        """Shape one Algolia story hit into a :class:`RawPost`.

        Returns ``None`` for a hit with no ``objectID`` (nothing to key on); the
        normalization layer will additionally skip any post it cannot map.
        ``url`` falls back to the canonical HN item URL for text posts (Ask HN,
        self posts) that carry no external link.
        """
        if not isinstance(hit, dict):
            return None
        object_id = hit.get("objectID")
        if object_id in (None, ""):
            return None

        item_url = f"https://news.ycombinator.com/item?id={object_id}"
        raw_post: RawPost = {
            "native_id": str(object_id),
            "url": hit.get("url") or item_url,
            "title": hit.get("title"),
            # Ask HN / text stories carry their body in story_text (HTML).
            "body": hit.get("story_text") or hit.get("text"),
            "author_name": hit.get("author") or "",
            "author_id": hit.get("author"),
            "published_at": self._pick_timestamp(hit),
            "collected_at": self._now_utc(),
            "engagement": {
                "score": hit.get("points"),
                "replies": hit.get("num_comments"),
            },
            "comment_count": hit.get("num_comments"),
            "raw": hit,
        }
        return raw_post

    def _comment_node_to_raw(
        self, node: dict[str, Any], depth: int
    ) -> Optional[RawComment]:
        """Shape one comment-tree node into a :class:`RawComment`.

        Returns ``None`` for dead/deleted comments (missing ``text``) and for
        nodes with no ``id``. ``text`` is HTML and is passed through verbatim as
        ``body`` -- cleaning happens in the normalization layer.
        """
        comment_id = node.get("id")
        if comment_id in (None, ""):
            return None
        text = node.get("text")
        if text is None:  # dead/deleted comment -> skip
            return None

        parent_id = node.get("parent_id")
        raw_comment: RawComment = {
            "native_id": str(comment_id),
            "parent_comment_id": None if parent_id is None else str(parent_id),
            "depth": depth,
            "body": text,
            "author_name": node.get("author") or "",
            "author_id": node.get("author"),
            "published_at": self._pick_timestamp(node),
            "collected_at": self._now_utc(),
            "engagement": {},
            "raw": node,
        }
        return raw_comment

    @staticmethod
    def _pick_timestamp(node: dict[str, Any]) -> Any:
        """Pick the best available timestamp from an HN node.

        Prefers the epoch ``created_at_i`` (unambiguous), falling back to the
        ISO ``created_at`` string. Both are accepted by
        :func:`~ai_sentiment_scraper.normalization.to_iso8601_utc`.
        """
        epoch = node.get("created_at_i")
        if epoch is not None:
            return epoch
        return node.get("created_at")

    @staticmethod
    def _resolve_object_id(post_ref: PostRef) -> Optional[str]:
        """Extract the HN story ``objectID`` from any accepted ``post_ref``.

        Accepts a bare id (``str`` / ``int``), a :class:`RawPost` /
        ``dict`` carrying ``native_id`` (or ``objectID``), or a
        :class:`FetchedPost` (its post's ``native_id``). Returns ``None`` when
        no id can be resolved.
        """
        if post_ref is None:
            return None
        if isinstance(post_ref, FetchedPost):
            native = post_ref.raw_post.get("native_id")
            return None if native in (None, "") else str(native)
        if isinstance(post_ref, dict):
            native = post_ref.get("native_id") or post_ref.get("objectID")
            return None if native in (None, "") else str(native)
        # Bare id (str / int).
        text = str(post_ref).strip()
        return text or None
