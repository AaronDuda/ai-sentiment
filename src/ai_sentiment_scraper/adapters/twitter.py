"""X / Twitter adapter -- API v2 via tweepy (task 6.8).

Collects tweets and their replies from X using the v2 API and maps them into
the adapter-agnostic :class:`~ai_sentiment_scraper.normalization.RawPost` /
:class:`~ai_sentiment_scraper.normalization.RawComment` shapes the
normalization layer consumes. It satisfies Requirement 1.2 (collect tweet
content and author metadata via X API v2, replies associated by
``conversation_id``) and Requirement 1.7 (retrieve both post metadata *and* the
comment thread for each collected post).

How X v2 shapes this adapter
----------------------------
X API v2 is app-only (bearer token) and, crucially, has **no direct
"get replies" endpoint**. The design's answer -- mirrored here -- is:

* **Posts (Tier 1 / Tier 3)**: ``search_recent_tweets(query=<keyword>)`` on the
  recent-search endpoint (7-day window on the Basic tier). We request the
  ``tweet.fields`` we need (``author_id``, ``created_at``, ``conversation_id``,
  ``public_metrics``) plus an ``author_id`` expansion with ``user.fields`` so we
  can resolve each tweet's author ``username`` / ``name`` instead of showing a
  bare numeric id.

* **Replies**: there is no reply endpoint, so a tweet's thread is found by
  searching ``conversation_id:<id>`` on that same recent-search endpoint. Every
  tweet sharing a ``conversation_id`` is part of the same thread, so this
  recovers the replies (:meth:`fetch_comments`).

* **Browse (Tier 2)**: the Basic tier has no good *no-keyword* browse feed, so
  :meth:`browse_posts` returns nothing by default rather than faking a feed. The
  design compensates for X's thin Tier 2 with Tier 3 snowball expansion. An
  operator may still point it at specific accounts by putting user ids in
  ``context.extras["user_ids"]`` (uses ``get_users_tweets``); absent that, it is
  honestly empty.

Dependency injection
--------------------
The underlying :class:`tweepy.Client` is **injected** (constructor arg) so the
unit tests (task 6.9) can pass a fake client returning canned v2 response
objects -- no live API calls, ever, in tests or verification. :meth:`from_config`
builds a real client from the ``X_BEARER_TOKEN`` credential resolved by the
config loader (:mod:`ai_sentiment_scraper.config`); the token is never
hardcoded here.

This module performs **no** text cleaning or PII redaction -- that is the
normalization layer's job. It only extracts fields and fills the raw shapes.
"""

from __future__ import annotations

from typing import Any, Iterable, Optional

from loguru import logger

from ..models import DiscoveryTier, Platform
from ..normalization import RawComment, RawPost
from .base import AdapterContext, BaseAdapter, FetchedPost, PostRef

__all__ = [
    "TwitterAdapter",
    "build_twitter_client",
]


#: ``tweet.fields`` requested on every search so posts/replies carry the author,
#: timestamp, conversation linkage, reply-chain refs, and engagement counters.
_TWEET_FIELDS = [
    "author_id",
    "created_at",
    "conversation_id",
    "public_metrics",
    "referenced_tweets",
    "in_reply_to_user_id",
    "lang",
]

#: ``user.fields`` requested via the ``author_id`` expansion so we can resolve a
#: human-readable author name rather than a bare numeric id.
_USER_FIELDS = ["username", "name"]

#: The author_id -> user expansion we ask for on every search call.
_EXPANSIONS = ["author_id"]

#: X v2 recent-search caps ``max_results`` at 100 per page; we request a single
#: page bounded by this and by the caller's ``max_posts`` / ``max_comments``.
_MAX_RESULTS_CAP = 100


def build_twitter_client(bearer_token: str) -> Any:
    """Build a real :class:`tweepy.Client` from a bearer token (app-only auth).

    Imported lazily so merely importing this module -- or injecting a fake
    client in tests -- does not require ``tweepy`` to be importable at import
    time. The ``bearer_token`` must come from the config loader
    (``X_BEARER_TOKEN``); it is never read from a source literal here.
    """
    import tweepy  # local import: keep module import cheap and test-friendly

    return tweepy.Client(bearer_token=bearer_token)


class TwitterAdapter(BaseAdapter):
    """X / Twitter adapter over API v2 (Requirements 1.2, 1.7).

    Wraps an injected v2 client (real :class:`tweepy.Client` in production, a
    fake in tests). Keyword search drives Tier 1 / Tier 3 discovery; replies are
    recovered by searching ``conversation_id``; Tier 2 browse is intentionally
    empty by default (see the module docstring).
    """

    platform_value = Platform.TWITTER

    def __init__(self, client: Any) -> None:
        """Store the injected v2 client.

        Args:
            client: A ``tweepy.Client``-compatible object exposing
                ``search_recent_tweets`` and (optionally) ``get_users_tweets``.
                Injected so tests can supply a fake returning canned responses.
        """
        super().__init__()
        self._client = client

    @classmethod
    def from_config(cls, config: Any) -> "TwitterAdapter":
        """Build an adapter with a real client from an :class:`AppConfig`.

        Resolves the ``X_BEARER_TOKEN`` credential via
        :meth:`AppConfig.get_credential` (never a hardcoded value) and
        constructs a live :class:`tweepy.Client`.
        """
        bearer_token = config.get_credential("X_BEARER_TOKEN")
        return cls(build_twitter_client(bearer_token))

    # -- public contract -------------------------------------------------

    def search_posts(
        self,
        keywords: list[str],
        *,
        context: AdapterContext,
    ) -> Iterable[FetchedPost]:
        """Fetch tweets matching each keyword, with their replies (Tier 1/3).

        For every keyword, runs one recent-search page (bounded by
        ``context.max_posts``), builds a :class:`RawPost` per tweet, and then
        fetches that tweet's replies via :meth:`fetch_comments` using its
        ``conversation_id``. Yields one :class:`FetchedPost` per tweet tagged
        ``sample_method="keyword_search"`` with ``keyword_match=[keyword]``.
        """
        for keyword in keywords:
            response = self._client.search_recent_tweets(
                query=keyword,
                tweet_fields=_TWEET_FIELDS,
                expansions=_EXPANSIONS,
                user_fields=_USER_FIELDS,
                max_results=self._page_size(context.max_posts),
            )
            tweets = _response_data(response)
            users = _users_by_id(response)
            for tweet in self._apply_limit(tweets, context.max_posts):
                raw_post = self._build_raw_post(tweet, users)
                conversation_id = _attr(tweet, "conversation_id") or _attr(
                    tweet, "id"
                )
                raw_comments = list(
                    self.fetch_comments(
                        {"conversation_id": conversation_id},
                        context=context,
                    )
                )
                yield FetchedPost(
                    raw_post=raw_post,
                    raw_comments=raw_comments,
                    discovery_tier=DiscoveryTier.SEED,
                    sample_method="keyword_search",
                    keyword_match=[keyword],
                )

    def browse_posts(
        self,
        *,
        context: AdapterContext,
    ) -> Iterable[FetchedPost]:
        """Tier 2 browse -- empty by default for X (no no-keyword feed).

        The Basic tier exposes no useful keyword-free browse feed, so this
        honestly yields nothing rather than faking one; the design compensates
        with Tier 3 snowball expansion for X. If ``context.extras["user_ids"]``
        is supplied, recent tweets for those accounts are browsed via
        ``get_users_tweets`` (best effort), each paired with its replies.
        """
        user_ids = context.extras.get("user_ids") if context.extras else None
        if not user_ids:
            logger.debug(
                "X/Twitter browse (Tier 2) is empty by default; no user_ids "
                "provided in context.extras. Tier 3 snowball compensates."
            )
            return
        get_users_tweets = getattr(self._client, "get_users_tweets", None)
        if get_users_tweets is None:
            logger.warning(
                "X/Twitter client has no get_users_tweets; skipping browse."
            )
            return
        for user_id in user_ids:
            response = get_users_tweets(
                user_id,
                tweet_fields=_TWEET_FIELDS,
                expansions=_EXPANSIONS,
                user_fields=_USER_FIELDS,
                max_results=self._page_size(context.max_posts),
            )
            tweets = _response_data(response)
            users = _users_by_id(response)
            for tweet in self._apply_limit(tweets, context.max_posts):
                raw_post = self._build_raw_post(tweet, users)
                conversation_id = _attr(tweet, "conversation_id") or _attr(
                    tweet, "id"
                )
                raw_comments = list(
                    self.fetch_comments(
                        {"conversation_id": conversation_id},
                        context=context,
                    )
                )
                yield FetchedPost(
                    raw_post=raw_post,
                    raw_comments=raw_comments,
                    discovery_tier=DiscoveryTier.BROWSE,
                    sample_method="user_timeline",
                    keyword_match=[],
                )

    def fetch_comments(
        self,
        post_ref: PostRef,
        *,
        context: AdapterContext,
    ) -> Iterable[RawComment]:
        """Fetch the replies for one tweet by searching its ``conversation_id``.

        X v2 has no reply endpoint, so the thread is recovered via
        ``search_recent_tweets(query="conversation_id:<id>")`` (Requirement
        1.2). ``post_ref`` may be the conversation/tweet id itself, or a
        :class:`RawPost` / :class:`FetchedPost` / dict whose ``raw`` carries a
        ``conversation_id`` -- see :func:`_resolve_conversation_id`. Bounded by
        ``context.max_comments``. The original seed tweet (the one whose
        ``id == conversation_id``) is excluded so only replies are returned.
        """
        conversation_id = _resolve_conversation_id(post_ref)
        if conversation_id in (None, ""):
            logger.warning(
                "X/Twitter fetch_comments: could not resolve a conversation_id "
                "from post_ref {ref!r}; returning no replies.",
                ref=post_ref,
            )
            return
        response = self._client.search_recent_tweets(
            query=f"conversation_id:{conversation_id}",
            tweet_fields=_TWEET_FIELDS,
            expansions=_EXPANSIONS,
            user_fields=_USER_FIELDS,
            max_results=self._page_size(context.max_comments),
        )
        replies = _response_data(response)
        users = _users_by_id(response)
        cid = str(conversation_id)
        kept = 0
        limit = context.max_comments
        for reply in replies:
            # The root tweet shares its own conversation_id; it is the post, not
            # a reply, so skip it.
            if str(_attr(reply, "id")) == cid:
                continue
            yield self._build_raw_comment(reply, users, conversation_id)
            kept += 1
            if limit is not None and kept >= limit:
                return

    # -- field extraction ------------------------------------------------

    def _build_raw_post(self, tweet: Any, users: dict[str, Any]) -> RawPost:
        """Map a v2 tweet object into a :class:`RawPost`.

        Tweets have no title, so ``title`` is ``None`` and the tweet text is the
        ``body``. The author name is resolved from the ``author_id`` expansion
        (``username`` preferred, then ``name``), falling back to the bare
        ``author_id`` when the expansion is absent. Engagement is mapped from
        ``public_metrics`` and ``comment_count`` from the reply count. The
        untouched tweet (incl. ``conversation_id``) is preserved in ``raw`` so a
        downstream re-fetch can recover the thread.
        """
        tweet_id = _attr(tweet, "id")
        author_id = _attr(tweet, "author_id")
        metrics = _attr(tweet, "public_metrics") or {}
        conversation_id = _attr(tweet, "conversation_id")
        author_name, resolved_id = _resolve_author(author_id, users)

        raw_post: RawPost = {
            "native_id": tweet_id,
            "url": f"https://twitter.com/i/web/status/{tweet_id}",
            "title": None,
            "body": _attr(tweet, "text"),
            "author_name": author_name,
            "author_id": resolved_id,
            "published_at": _attr(tweet, "created_at"),
            "engagement": {
                "likes": metrics.get("like_count"),
                "shares": metrics.get("retweet_count"),
                "replies": metrics.get("reply_count"),
            },
            "comment_count": metrics.get("reply_count"),
            "language": _attr(tweet, "lang"),
            "raw": {
                "id": _str_or_none(tweet_id),
                "text": _attr(tweet, "text"),
                "author_id": _str_or_none(author_id),
                "conversation_id": _str_or_none(conversation_id),
                "created_at": _iso_or_passthrough(_attr(tweet, "created_at")),
                "public_metrics": dict(metrics) if metrics else {},
                "lang": _attr(tweet, "lang"),
            },
        }
        return raw_post

    def _build_raw_comment(
        self,
        reply: Any,
        users: dict[str, Any],
        conversation_id: Any,
    ) -> RawComment:
        """Map a v2 reply tweet into a :class:`RawComment`.

        ``parent_comment_id`` is taken from the first ``referenced_tweets`` entry
        of type ``replied_to`` when available (the tweet this reply answers),
        else from ``in_reply_to_user_id`` as a best-effort fallback. ``depth``
        defaults to ``0`` -- v2 conversation search returns a flat-ish set of
        replies without reliable nesting, so top-level is the honest default and
        normalization/analysis can refine threading later if needed.
        """
        reply_id = _attr(reply, "id")
        author_id = _attr(reply, "author_id")
        metrics = _attr(reply, "public_metrics") or {}
        author_name, resolved_id = _resolve_author(author_id, users)
        parent_comment_id = _reply_parent_id(reply)

        raw_comment: RawComment = {
            "native_id": reply_id,
            "parent_comment_id": parent_comment_id,
            "depth": 0,
            "body": _attr(reply, "text"),
            "author_name": author_name,
            "author_id": resolved_id,
            "published_at": _attr(reply, "created_at"),
            "engagement": {
                "likes": metrics.get("like_count"),
                "shares": metrics.get("retweet_count"),
                "replies": metrics.get("reply_count"),
            },
            "raw": {
                "id": _str_or_none(reply_id),
                "text": _attr(reply, "text"),
                "author_id": _str_or_none(author_id),
                "conversation_id": _str_or_none(conversation_id),
                "in_reply_to_user_id": _str_or_none(
                    _attr(reply, "in_reply_to_user_id")
                ),
                "created_at": _iso_or_passthrough(_attr(reply, "created_at")),
                "public_metrics": dict(metrics) if metrics else {},
                "lang": _attr(reply, "lang"),
            },
        }
        return raw_comment

    # -- small helpers ---------------------------------------------------

    @staticmethod
    def _page_size(limit: Optional[int]) -> int:
        """Pick a v2 ``max_results`` page size honoring the caller's limit.

        X v2 recent-search requires ``max_results`` in the 10..100 range. We use
        the caller's cap when it fits, clamp to 100 above that, and floor to the
        API minimum of 10 (the per-call ``_apply_limit`` still enforces the true
        smaller cap, so over-fetching a few rows is harmless).
        """
        if limit is None or limit >= _MAX_RESULTS_CAP:
            return _MAX_RESULTS_CAP
        return max(10, limit)


# ---------------------------------------------------------------------------
# Module-level response helpers (duck-typed so a fake client works in tests)
# ---------------------------------------------------------------------------


def _attr(obj: Any, name: str) -> Any:
    """Read ``name`` from a tweepy object (attribute) or a plain dict (key)."""
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(name)
    return getattr(obj, name, None)


def _response_data(response: Any) -> list[Any]:
    """Return the ``.data`` list of a v2 Response, or ``[]`` when absent.

    tweepy returns a ``Response`` with a ``.data`` attribute that is ``None``
    when no results match; normalize both that and a plain-dict shape to a list.
    """
    data = _attr(response, "data")
    if data is None:
        return []
    if isinstance(data, list):
        return data
    return [data]


def _users_by_id(response: Any) -> dict[str, Any]:
    """Build an ``author_id -> user`` map from a Response's ``includes.users``.

    The v2 ``author_id`` expansion returns the referenced users under
    ``includes["users"]``. Returns an empty map when the expansion is absent so
    author resolution can fall back to the bare id.
    """
    includes = _attr(response, "includes")
    if not includes:
        return {}
    users = includes.get("users") if isinstance(includes, dict) else _attr(
        includes, "users"
    )
    if not users:
        return {}
    return {str(_attr(u, "id")): u for u in users if _attr(u, "id") is not None}


def _resolve_author(author_id: Any, users: dict[str, Any]) -> tuple[str, Optional[str]]:
    """Resolve ``(author_name, author_id)`` from the user expansion map.

    Prefers ``username``, then ``name``; falls back to the stringified
    ``author_id`` when the expansion is missing, and to ``"unknown"`` when there
    is no id at all (``author_name`` is schema-required downstream).
    """
    author_id_str = _str_or_none(author_id)
    user = users.get(author_id_str) if author_id_str is not None else None
    if user is not None:
        name = _attr(user, "username") or _attr(user, "name")
        if name:
            return str(name), author_id_str
    if author_id_str is not None:
        return author_id_str, author_id_str
    return "unknown", None


def _reply_parent_id(reply: Any) -> Optional[str]:
    """Best-effort parent id for a reply from ``referenced_tweets``.

    Returns the id of the first ``replied_to`` reference (the tweet this reply
    answers). Falls back to ``in_reply_to_user_id`` when no reference is present.
    """
    referenced = _attr(reply, "referenced_tweets")
    if referenced:
        for ref in referenced:
            if _attr(ref, "type") == "replied_to":
                ref_id = _attr(ref, "id")
                if ref_id is not None:
                    return str(ref_id)
    return _str_or_none(_attr(reply, "in_reply_to_user_id"))


def _resolve_conversation_id(post_ref: PostRef) -> Optional[str]:
    """Extract a conversation id from the many accepted ``post_ref`` shapes.

    Accepts: a bare id (str/int), a dict with ``conversation_id`` (top-level or
    nested under ``raw``), a :class:`RawPost`-like dict (uses its ``raw``'s
    ``conversation_id`` or its ``native_id``), or a :class:`FetchedPost` (reads
    its ``raw_post``). Returns ``None`` when nothing resolvable is found.
    """
    if post_ref is None:
        return None
    # FetchedPost -> recurse into its raw_post.
    raw_post = getattr(post_ref, "raw_post", None)
    if raw_post is not None:
        return _resolve_conversation_id(raw_post)
    if isinstance(post_ref, dict):
        if post_ref.get("conversation_id") not in (None, ""):
            return str(post_ref["conversation_id"])
        nested = post_ref.get("raw")
        if isinstance(nested, dict) and nested.get("conversation_id") not in (
            None,
            "",
        ):
            return str(nested["conversation_id"])
        if post_ref.get("native_id") not in (None, ""):
            return str(post_ref["native_id"])
        return None
    if isinstance(post_ref, (str, int)):
        return str(post_ref)
    return None


def _str_or_none(value: Any) -> Optional[str]:
    """Stringify ``value`` unless it is ``None``."""
    return None if value is None else str(value)


def _iso_or_passthrough(value: Any) -> Any:
    """Return an ISO string for a ``datetime``; otherwise pass the value through.

    Keeps the preserved ``raw`` JSON-friendly without pulling in normalization
    logic (which owns canonical timestamp handling for the mapped records).
    """
    isoformat = getattr(value, "isoformat", None)
    if callable(isoformat):
        return isoformat()
    return value
