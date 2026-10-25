"""Tier 1 (seed) and Tier 2 (browse) collection + discovery tagging (task 8.1).

This module is the sampling layer's authority over the three discovery-metadata
fields every normalized record carries -- ``discovery_tier``, ``sample_method``,
and ``keyword_match`` (Requirement 2). It drives an adapter through one of its
two keyword-vs-browse collection paths and turns the raw
:class:`~ai_sentiment_scraper.adapters.FetchedPost` groups it yields into
validated :class:`~ai_sentiment_scraper.models.Post` + list-of-
:class:`~ai_sentiment_scraper.models.Comment` groups with the correct metadata
stamped on each :class:`Post`.

Where this sits
---------------
The adapter layer (task group 6) already yields ``FetchedPost`` objects with
sensible discovery metadata set (e.g. HN's ``search_posts`` tags ``SEED`` +
``"keyword_search"`` + ``[keyword]`` and its ``browse_posts`` tags ``BROWSE`` +
``"hn_frontpage"`` + ``[]``). This layer does **not** trust those defaults
blindly: it *re-stamps* the tier/match invariants so they hold regardless of
what an adapter did, while *preserving* the adapter's ``sample_method`` because
only the adapter knows the specific collection method it used.

The invariants enforced here (independent of adapter behavior):

* **Tier 1 (seed)** -> ``discovery_tier=SEED`` and ``keyword_match`` non-empty.
  The match list is taken from the ``FetchedPost`` when the adapter populated
  it, else it falls back to the seed ``keywords`` passed in, so the
  keyword-match-traceability invariant (Requirement 2.9 / 11.6, Property 7)
  never breaks -- a seed record always has at least one matched term.
* **Tier 2 (browse)** -> ``discovery_tier=BROWSE`` and ``keyword_match=[]``
  (Requirement 2.2 / 2.10). Browse records legitimately match no keyword;
  traceability holds via the non-seed tier instead.
* **Every record** carries a non-empty ``sample_method`` (Requirement 2.8),
  preferring the adapter-supplied value and falling back to a tier-appropriate
  default when the adapter left it blank.

Comments inherit their parent post's discovery context implicitly: the
:class:`Comment` model does not carry ``discovery_tier`` / ``keyword_match`` /
``sample_method`` (only :class:`Post` does), so comments are simply mapped under
their parent post via
:func:`~ai_sentiment_scraper.normalization.map_comments`. The result is a
coherent :class:`CollectedPost` grouping the orchestrator (task 9) and storage
layer can consume as a unit.

Scope
-----
Tier 1 + Tier 2 only. Tier 3 snowball (task 8.2) and the cross-platform
orchestrator fan-out (task 9) are deliberately out of scope here. These helpers
are adapter-agnostic: they accept any
:class:`~ai_sentiment_scraper.adapters.PlatformAdapter`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Iterator, Optional

from ..adapters import AdapterContext, FetchedPost, PlatformAdapter
from ..models import Comment, DiscoveryTier, Post
from ..normalization import map_comments, map_post

__all__ = [
    "CollectedPost",
    "DEFAULT_SEED_SAMPLE_METHOD",
    "DEFAULT_BROWSE_SAMPLE_METHOD",
    "collect_seed",
    "collect_browse",
]


#: Fallback ``sample_method`` for a seed-tier record when the adapter supplied
#: none. Seed collection is keyword-driven, so "keyword_search" is the generic
#: method name (Requirement 2.8); adapters normally override with their own.
DEFAULT_SEED_SAMPLE_METHOD = "keyword_search"

#: Fallback ``sample_method`` for a browse-tier record when the adapter supplied
#: none. "browse" is the generic platform-native-browse method name; adapters
#: normally override with something specific (``hn_frontpage``,
#: ``subreddit_hot``, ``channel_browse``, ...).
DEFAULT_BROWSE_SAMPLE_METHOD = "browse"

#: Values an adapter leaves as the "not set" placeholder for ``sample_method``.
#: ``FetchedPost.sample_method`` defaults to ``"unknown"``; an empty / whitespace
#: string is also treated as unset.
_UNSET_SAMPLE_METHODS = frozenset({"", "unknown"})


@dataclass
class CollectedPost:
    """A normalized post paired with its normalized comment thread.

    This is the unit the Tier 1 / Tier 2 collectors yield: a fully validated
    :class:`~ai_sentiment_scraper.models.Post` (with correct discovery metadata
    stamped on it) together with the :class:`~ai_sentiment_scraper.models.Comment`
    records belonging to it. Keeping the post and its comments together lets the
    orchestrator / storage layer consume a post and its thread as one coherent
    group and preserves the parent -> child linkage established during mapping
    (``Comment.post_record_id == Post.record_id``).
    """

    post: Post
    comments: list[Comment] = field(default_factory=list)


def _resolve_sample_method(fetched: FetchedPost, default: str) -> str:
    """Prefer the adapter-supplied ``sample_method``; else fall back.

    Adapters know the specific method they used (``hn_frontpage``,
    ``subreddit_hot``, ...), so that value wins. Only when the adapter left the
    field at its unset placeholder (``""`` / ``"unknown"``) do we substitute a
    tier-appropriate default, guaranteeing every record carries a non-empty
    ``sample_method`` (Requirement 2.8).
    """
    candidate = (fetched.sample_method or "").strip()
    if candidate.lower() in _UNSET_SAMPLE_METHODS:
        return default
    return candidate


def _resolve_seed_keyword_match(
    fetched: FetchedPost,
    keywords: list[str],
) -> list[str]:
    """Resolve the non-empty ``keyword_match`` for a seed-tier record.

    Uses the adapter-populated ``fetched.keyword_match`` when present (it is the
    most precise: the exact terms this post matched). If the adapter left it
    empty, falls back to the full seed ``keywords`` list so the record still has
    a non-empty match and stays traceable (Requirement 2.9 / 11.6, Property 7).
    """
    if fetched.keyword_match:
        return list(fetched.keyword_match)
    return list(keywords)


def _normalize_group(
    fetched: FetchedPost,
    adapter: PlatformAdapter,
    *,
    discovery_tier: DiscoveryTier,
    sample_method: str,
    keyword_match: list[str],
) -> Optional[CollectedPost]:
    """Map one ``FetchedPost`` into a :class:`CollectedPost`, or ``None``.

    Stamps the resolved discovery metadata onto the :class:`Post` via
    :func:`map_post`, then maps the post's raw comments under it via
    :func:`map_comments` (comments inherit the parent's discovery context
    implicitly). Returns ``None`` when the post itself is unmappable -- the
    mapping layer logs a warning and skips it (Requirement 3.8) -- so one bad
    post never aborts a collection run.
    """
    post = map_post(
        fetched.raw_post,
        adapter.platform,
        discovery_tier=discovery_tier,
        sample_method=sample_method,
        keyword_match=keyword_match,
    )
    if post is None:
        return None

    comments = map_comments(fetched.raw_comments, adapter.platform, post)
    return CollectedPost(post=post, comments=comments)


def collect_seed(
    adapter: PlatformAdapter,
    keywords: list[str],
    *,
    context: AdapterContext,
) -> Iterator[CollectedPost]:
    """Tier 1 seed collection: keyword-driven, tagged ``discovery_tier="seed"``.

    Drives ``adapter.search_posts(keywords, context=context)`` and, for each
    :class:`FetchedPost` it yields, produces a normalized :class:`CollectedPost`
    with:

    * ``discovery_tier=SEED`` forced on the post (Requirement 2.1),
    * ``keyword_match`` set to the matched seed terms -- the adapter's per-post
      match when available, else the full ``keywords`` list -- guaranteed
      non-empty so seed records stay traceable (Requirement 2.9 / 11.6),
    * ``sample_method`` taken from the adapter, falling back to
      ``"keyword_search"`` when unset (Requirement 2.8).

    Yields lazily so large collections stream through without materializing
    every post at once. Unmappable posts are skipped (Requirement 3.8).
    """
    fetched_posts: Iterable[FetchedPost] = adapter.search_posts(
        keywords, context=context
    )
    for fetched in fetched_posts:
        group = _normalize_group(
            fetched,
            adapter,
            discovery_tier=DiscoveryTier.SEED,
            sample_method=_resolve_sample_method(
                fetched, DEFAULT_SEED_SAMPLE_METHOD
            ),
            keyword_match=_resolve_seed_keyword_match(fetched, keywords),
        )
        if group is not None:
            yield group


def collect_browse(
    adapter: PlatformAdapter,
    *,
    context: AdapterContext,
) -> Iterator[CollectedPost]:
    """Tier 2 browse collection: no keyword filter, tagged ``discovery_tier="browse"``.

    Drives ``adapter.browse_posts(context=context)`` and, for each
    :class:`FetchedPost` it yields, produces a normalized :class:`CollectedPost`
    with:

    * ``discovery_tier=BROWSE`` forced on the post (Requirement 2.2),
    * ``keyword_match=[]`` -- browse records match no keyword (Requirement
      2.10); the adapter's match list, if any, is deliberately discarded,
    * ``sample_method`` taken from the adapter, falling back to ``"browse"``
      when unset (Requirement 2.8).

    Yields lazily; unmappable posts are skipped (Requirement 3.8).
    """
    fetched_posts: Iterable[FetchedPost] = adapter.browse_posts(context=context)
    for fetched in fetched_posts:
        group = _normalize_group(
            fetched,
            adapter,
            discovery_tier=DiscoveryTier.BROWSE,
            sample_method=_resolve_sample_method(
                fetched, DEFAULT_BROWSE_SAMPLE_METHOD
            ),
            keyword_match=[],
        )
        if group is not None:
            yield group
