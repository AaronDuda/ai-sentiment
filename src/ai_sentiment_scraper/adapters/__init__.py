"""Per-platform data-fetching adapters.

Each adapter accepts keywords / browse directives and a quota-rate context
and yields raw platform-specific objects for the normalization layer.

The common contract every adapter satisfies lives in :mod:`.base`:

* :class:`PlatformAdapter` -- the structural ``Protocol`` describing an adapter.
* :class:`BaseAdapter` -- an optional ABC base with shared helpers.
* :class:`AdapterContext` -- the quota / rate context an adapter receives.
* :class:`FetchedPost` -- the yield type (a raw post plus its raw comments and
  discovery metadata) handed to the normalization mappers.
"""

from .base import (
    AdapterContext,
    BaseAdapter,
    FetchedPost,
    PlatformAdapter,
    PostRef,
)
from .hackernews import HackerNewsAdapter
from .linkedin import (
    OUTCOME_SUCCESS,
    OUTCOME_UNAVAILABLE,
    LinkedInAdapter,
    LinkedInDisabledError,
)
from .reddit import DEFAULT_SUBREDDITS, RedditAdapter
from .reddit_json import REDDIT_BASE, RedditJsonAdapter
from .twitter import TwitterAdapter, build_twitter_client
from .youtube import QuotaBudget, QuotaExceededError, YouTubeAdapter, build_client

__all__ = [
    "AdapterContext",
    "BaseAdapter",
    "FetchedPost",
    "PlatformAdapter",
    "PostRef",
    # Hacker News adapter (task 6.2)
    "HackerNewsAdapter",
    # LinkedIn stub (task 6.10)
    "LinkedInAdapter",
    "LinkedInDisabledError",
    "OUTCOME_SUCCESS",
    "OUTCOME_UNAVAILABLE",
    # Reddit adapter (task 6.4) -- PRAW / OAuth
    "RedditAdapter",
    "DEFAULT_SUBREDDITS",
    # Reddit adapter -- public .json endpoints, no credentials
    "RedditJsonAdapter",
    "REDDIT_BASE",
    # X / Twitter adapter (task 6.8)
    "TwitterAdapter",
    "build_twitter_client",
    # YouTube adapter (task 6.6)
    "YouTubeAdapter",
    "QuotaBudget",
    "QuotaExceededError",
    "build_client",
]
