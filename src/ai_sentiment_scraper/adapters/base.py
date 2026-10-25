"""Common platform-adapter contract (task 6.1).

Every platform adapter -- YouTube, Reddit, Hacker News, X/Twitter, and the
optional LinkedIn stub -- fetches raw data from one source and hands it to the
normalization layer. The *shape* of that contract is identical across
platforms even though the fetch mechanics differ wildly (quota-budgeted REST
for YouTube, PRAW for Reddit, an unauthenticated Algolia endpoint for HN, a
bearer-token v2 API for X). This module defines that shared contract so the
orchestrator (task group 9) can dispatch to any adapter uniformly and the
sampling layer (task group 8) can tag every record consistently.

Where this sits in the data flow
---------------------------------
The design's collection flow is::

    for each keyword:               # Tier 1 seed / Tier 3 snowball
        posts = adapter.search_posts(keyword, ...)
        for post in posts:
            comments = adapter.fetch_comments(post, ...)

    # Tier 2 (no keyword filter)
    posts = adapter.browse_posts(...)
    for post in posts:
        comments = adapter.fetch_comments(post, ...)

Adapters do **not** build :class:`~ai_sentiment_scraper.models.Post` /
:class:`~ai_sentiment_scraper.models.Comment` models themselves. They populate
the intermediate :class:`~ai_sentiment_scraper.normalization.RawPost` /
:class:`~ai_sentiment_scraper.normalization.RawComment` ``TypedDict`` shapes and
yield them inside a :class:`FetchedPost` container, which also carries the
discovery metadata (``discovery_tier`` / ``sample_method`` / ``keyword_match``)
the sampling + normalization layers stamp onto each record. The normalization
mappers (:func:`~ai_sentiment_scraper.normalization.map_post` /
:func:`~ai_sentiment_scraper.normalization.map_comment`) then turn those raws
into validated models (Requirement 1.7: retrieve both post metadata *and* its
comment threads).

What this module is (and is not)
--------------------------------
This is an *interface-definition* task. It provides:

* :class:`AdapterContext` -- the lightweight quota/rate context an adapter
  receives (JobConfig-derived caps plus opaque budget handles the orchestrator
  and the YouTube quota logic populate).
* :class:`FetchedPost` -- the yield type pairing a raw post with its raw
  comments and discovery metadata.
* :class:`PlatformAdapter` -- a structural :class:`typing.Protocol` describing
  the methods every adapter exposes.
* :class:`BaseAdapter` -- an optional :class:`abc.ABC` base with shared,
  non-platform-specific helpers and abstract stubs that raise
  ``NotImplementedError``.

It contains **no** concrete platform fetch logic. Rate limiting is owned by the
orchestrator (task 9.2) and quota budgeting lives inside the YouTube adapter
(task 6.6); this module only defines the shape they plug into.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional, Protocol, Union, runtime_checkable

from ..models import DiscoveryTier, JobConfig, Platform
from ..normalization import RawComment, RawPost

__all__ = [
    "PostRef",
    "AdapterContext",
    "FetchedPost",
    "PlatformAdapter",
    "BaseAdapter",
]


# A reference to a post an adapter can fetch comments for. Adapters generally
# only need the platform-native id (a string or int) to pull a comment thread,
# but a richer object (e.g. a whole RawPost or a platform-specific handle) is
# also accepted so adapters that need extra context -- X needs the tweet's
# ``conversation_id``, YouTube needs the video id -- are not forced to round-trip
# through a bare id.
PostRef = Union[str, int, RawPost, "FetchedPost", dict[str, Any]]


@dataclass
class AdapterContext:
    """Quota / rate context handed to an adapter on every fetch call.

    This is the small, documented envelope the orchestrator passes into each
    adapter method. It carries two kinds of thing:

    * **Caps copied from :class:`~ai_sentiment_scraper.models.JobConfig`** --
      the per-call bounds an adapter should respect while fetching
      (``max_posts_per_keyword``, ``max_comments_per_post``, ``comment_depth``).
      These mirror the JobConfig fields so an adapter does not have to carry the
      whole config around; the orchestrator (task 9.1) is still the component
      that *enforces* the aggregate caps.
    * **Opaque budget / rate handles** -- ``rate_limiter`` and ``quota_budget``
      are intentionally typed ``Any`` here. The orchestrator owns per-adapter
      rate limiting (task 9.2) and the YouTube adapter owns the ``search.list``
      quota budget (task 6.6); this interface task only reserves the slots they
      populate. An adapter that does not need a handle simply ignores it.

    ``extras`` is a free-form bag for platform-specific directives that do not
    belong in the shared schema (e.g. the list of curated subreddits for a
    Reddit Tier 2 browse, or the YouTube category id to enumerate). Keeping it
    here avoids widening every method signature per platform.
    """

    #: Per-keyword cap on posts to fetch (mirrors JobConfig.max_posts_per_keyword).
    max_posts: Optional[int] = None
    #: Per-post cap on comments to fetch (mirrors JobConfig.max_comments_per_post).
    max_comments: Optional[int] = None
    #: Deepest reply level to retain; 0 = top-level only (mirrors JobConfig.comment_depth).
    comment_depth: Optional[int] = None
    #: Orchestrator-owned per-adapter rate limiter (task 9.2). Opaque here.
    rate_limiter: Any = None
    #: YouTube-owned search.list quota budget (task 6.6). Opaque here.
    quota_budget: Any = None
    #: Platform-specific browse directives / miscellaneous knobs.
    extras: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_job_config(
        cls,
        config: JobConfig,
        *,
        rate_limiter: Any = None,
        quota_budget: Any = None,
        extras: Optional[dict[str, Any]] = None,
    ) -> "AdapterContext":
        """Build a context from a :class:`JobConfig` plus runtime handles.

        Copies the three per-call caps out of ``config`` and attaches whatever
        rate-limit / quota handles the orchestrator has constructed for this
        adapter. This keeps the JobConfig -> adapter wiring in one place so task
        9 does not have to restate the field mapping at every dispatch site.
        """
        return cls(
            max_posts=config.max_posts_per_keyword,
            max_comments=config.max_comments_per_post,
            comment_depth=config.comment_depth,
            rate_limiter=rate_limiter,
            quota_budget=quota_budget,
            extras=dict(extras or {}),
        )


@dataclass
class FetchedPost:
    """One fetched post paired with its fetched comment thread and metadata.

    This is the unit an adapter yields. It bundles the three things the
    normalization + sampling layers need together so the orchestrator can map a
    post and its comments as a coherent group (Requirement 1.7):

    * ``raw_post`` -- the :class:`~ai_sentiment_scraper.normalization.RawPost`
      the adapter populated, ready for
      :func:`~ai_sentiment_scraper.normalization.map_post`.
    * ``raw_comments`` -- the list of
      :class:`~ai_sentiment_scraper.normalization.RawComment` for this post,
      ready for :func:`~ai_sentiment_scraper.normalization.map_comments`. Empty
      when the post has no comments or comments are disabled (the design's
      "comments disabled -> comment_count 0, skip comment fetch" case).

    Discovery metadata the sampling layer (task 8) stamps onto records:

    * ``discovery_tier`` -- ``seed`` / ``browse`` / ``snowball`` (Requirement
      2.7). Defaults to ``browse`` to match the normalization mapper default.
    * ``sample_method`` -- the specific collection method that produced the
      record, e.g. ``"keyword_search"``, ``"subreddit_hot"``,
      ``"hn_frontpage"`` (Requirement 2.8).
    * ``keyword_match`` -- the seed/snowball terms this record matched; empty
      for browse-tier records (Requirement 2.10 / 11.6).

    These defaults let an adapter yield a ``FetchedPost`` with only
    ``raw_post`` + ``raw_comments`` set during early development; the sampling
    layer fills in accurate tier/method/match values when it wires in.
    """

    raw_post: RawPost
    raw_comments: list[RawComment] = field(default_factory=list)
    discovery_tier: DiscoveryTier = DiscoveryTier.BROWSE
    sample_method: str = "unknown"
    keyword_match: list[str] = field(default_factory=list)


@runtime_checkable
class PlatformAdapter(Protocol):
    """Structural contract every platform adapter satisfies.

    Declared as a :class:`typing.Protocol` so concrete adapters do **not** need
    to inherit from anything -- a class with matching attributes/methods is an
    adapter by structure. (:class:`BaseAdapter` is offered as a convenience base
    with shared helpers, but inheriting it is optional.) ``@runtime_checkable``
    allows ``isinstance(obj, PlatformAdapter)`` smoke checks, though that only
    verifies method *names* exist, not their signatures.

    Concrete implementations (later tasks):

    * YouTube (task 6.6) -- Data API v3, quota-budgeted ``search.list``.
    * Reddit (task 6.4) -- PRAW, keyword search + hot/top subreddit browse.
    * Hacker News (task 6.2) -- Algolia HN Search API, no auth.
    * X / Twitter (task 6.8) -- API v2, replies by ``conversation_id``.
    * LinkedIn (task 6.10) -- disabled-by-default stub.
    """

    @property
    def platform(self) -> Platform:
        """The :class:`Platform` enum value this adapter serves."""
        ...

    def search_posts(
        self,
        keywords: list[str],
        *,
        context: AdapterContext,
    ) -> Iterable[FetchedPost]:
        """Fetch posts (with comments) matching ``keywords`` -- Tier 1 / Tier 3.

        Used for keyword-driven discovery: seed terms (Tier 1) and
        human-approved snowball terms (Tier 3). Yields a :class:`FetchedPost`
        per post, each carrying its comment thread, honoring the caps in
        ``context`` (``max_posts`` posts, ``max_comments`` per post bounded by
        ``comment_depth``). Records should carry ``keyword_match`` set to the
        matched terms (Requirement 2.9).
        """
        ...

    def browse_posts(
        self,
        *,
        context: AdapterContext,
    ) -> Iterable[FetchedPost]:
        """Fetch posts (with comments) from platform-native browse -- Tier 2.

        No keyword filter is applied (Requirement 2.2): YouTube category/channel
        browse via ``videos.list``, Reddit hot/top on curated subreddits, HN
        front page / ask, X recent search. Yielded records carry an empty
        ``keyword_match`` and ``discovery_tier="browse"``. Browse directives
        (which subreddits, which category) travel in ``context.extras``.
        """
        ...

    def fetch_comments(
        self,
        post_ref: PostRef,
        *,
        context: AdapterContext,
    ) -> Iterable[RawComment]:
        """Fetch the comment thread for one post (Requirement 1.7).

        ``post_ref`` identifies the post -- commonly its native id, but a whole
        :class:`FetchedPost` / :class:`RawPost` is accepted for adapters that
        need extra context (X needs ``conversation_id``). Retrieval is bounded
        by ``context.max_comments`` and ``context.comment_depth`` (0 = top-level
        only). Returns an empty iterable when the post has no comments or
        comments are disabled, rather than raising.

        ``search_posts`` / ``browse_posts`` already embed comments in the
        ``FetchedPost`` they yield; this method exists for adapters that fetch
        posts and comments in separate API calls, and for re-fetching a thread.
        """
        ...


class BaseAdapter(ABC):
    """Optional ABC base for adapters, with shared non-platform helpers.

    Inheriting this is **not** required -- any class matching
    :class:`PlatformAdapter` structurally is a valid adapter. This base exists
    only to remove boilerplate for concrete adapters that want it: it stores the
    :class:`Platform` value, exposes it as the ``platform`` property the Protocol
    requires, and leaves the three fetch methods abstract so a subclass is forced
    to implement them (each raises ``NotImplementedError`` until it does).

    Genuinely common, platform-agnostic helpers live here too (e.g.
    :meth:`_apply_limit`). Anything platform-specific -- auth, pagination, quota
    accounting -- belongs in the concrete adapter, not here.
    """

    #: Subclasses set this (class attribute or via ``__init__``) to their platform.
    platform_value: Platform

    def __init__(self, platform: Optional[Platform] = None) -> None:
        if platform is not None:
            self.platform_value = platform
        if not hasattr(self, "platform_value"):
            raise TypeError(
                f"{type(self).__name__} must set 'platform_value' as a class "
                "attribute or pass 'platform' to BaseAdapter.__init__."
            )

    @property
    def platform(self) -> Platform:
        """The :class:`Platform` enum value this adapter serves."""
        return self.platform_value

    @abstractmethod
    def search_posts(
        self,
        keywords: list[str],
        *,
        context: AdapterContext,
    ) -> Iterable[FetchedPost]:
        """Keyword-driven fetch (Tier 1 / Tier 3). See :class:`PlatformAdapter`."""
        raise NotImplementedError

    @abstractmethod
    def browse_posts(
        self,
        *,
        context: AdapterContext,
    ) -> Iterable[FetchedPost]:
        """Platform-native browse fetch (Tier 2). See :class:`PlatformAdapter`."""
        raise NotImplementedError

    @abstractmethod
    def fetch_comments(
        self,
        post_ref: PostRef,
        *,
        context: AdapterContext,
    ) -> Iterable[RawComment]:
        """Comment-thread fetch for one post. See :class:`PlatformAdapter`."""
        raise NotImplementedError

    @staticmethod
    def _apply_limit(items: Iterable[Any], limit: Optional[int]) -> Iterable[Any]:
        """Yield at most ``limit`` items from ``items`` (all when ``limit`` is None).

        A small shared convenience for honoring ``context.max_posts`` /
        ``context.max_comments`` without each adapter re-implementing a counter.
        A ``limit`` of 0 yields nothing; a negative limit is treated as 0.
        """
        if limit is None:
            yield from items
            return
        if limit <= 0:
            return
        count = 0
        for item in items:
            yield item
            count += 1
            if count >= limit:
                return
