"""Reddit platform adapter (task 6.4).

Fetches Reddit submissions and their comment trees via `PRAW
<https://praw.readthedocs.io/>`_ and hands them to the normalization layer as
:class:`~ai_sentiment_scraper.adapters.FetchedPost` containers. This is the
concrete Reddit implementation of the shared adapter contract defined in
:mod:`ai_sentiment_scraper.adapters.base`.

What this adapter does
----------------------
* **Keyword search (Tier 1 / Tier 3)** -- :meth:`RedditAdapter.search_posts`
  runs a Reddit search (``r/all`` by default, or a configured subreddit
  multireddit) for each keyword, up to ``context.max_posts`` submissions per
  keyword, tagging results ``sample_method="keyword_search"`` and
  ``keyword_match=[keyword]`` (Requirements 1.3, 2.9).
* **Curated-subreddit browse (Tier 2)** -- :meth:`RedditAdapter.browse_posts`
  pulls ``hot`` / ``top`` listings from a curated list of AI-adjacent
  subreddits with **no keyword filter** (Requirement 2.2), tagging results
  ``discovery_tier="browse"``, ``sample_method="subreddit_hot"`` /
  ``"subreddit_top"`` and an empty ``keyword_match`` (Requirement 2.10).
* **Comment trees (Requirement 1.7)** -- :meth:`RedditAdapter.fetch_comments`
  walks a submission's comment forest, honoring the configurable comment depth
  (``context.comment_depth``; 0 = top-level only) and per-post comment cap
  (``context.max_comments``).

Credentials & dependency injection
----------------------------------
Reddit uses OAuth2 client credentials (a "script" app): ``REDDIT_CLIENT_ID``,
``REDDIT_CLIENT_SECRET``, ``REDDIT_USER_AGENT`` (Requirement 8, design
credential table). This adapter **never** hardcodes them. The constructor takes
a ``praw.Reddit`` client by dependency injection so tests can pass a fake
duck-typed client and the orchestrator can share one authenticated client; the
:meth:`RedditAdapter.from_credentials` / :meth:`RedditAdapter.from_config`
factories build a real ``praw.Reddit`` from explicit args or from the
:mod:`ai_sentiment_scraper.config` loader respectively.

This adapter performs **no** normalization: it populates the
:class:`~ai_sentiment_scraper.normalization.RawPost` /
:class:`~ai_sentiment_scraper.normalization.RawComment` ``TypedDict`` shapes
(leaving markdown bodies untouched for the cleaning layer) and lets
:func:`~ai_sentiment_scraper.normalization.map_post` /
:func:`~ai_sentiment_scraper.normalization.map_comment` build validated models.
"""

from __future__ import annotations

from typing import Any, Iterable, Iterator, Optional

from loguru import logger

from ..models import DiscoveryTier, Platform
from ..normalization import RawComment, RawPost
from .base import AdapterContext, BaseAdapter, FetchedPost, PostRef

__all__ = [
    "RedditAdapter",
    "DEFAULT_SUBREDDITS",
]


# Curated AI-adjacent subreddits used for Tier 2 browse when the caller does
# not override the list via ``context.extras["subreddits"]`` (design: "Tier 2
# browse of curated subreddits sorted by hot/top").
DEFAULT_SUBREDDITS: tuple[str, ...] = (
    "artificial",
    "MachineLearning",
    "singularity",
    "technology",
    "datascience",
    "LocalLLaMA",
)


def _author_name(author: Any) -> Optional[str]:
    """Return a submission/comment author's name, or ``None`` if unavailable.

    PRAW represents a deleted or removed account as ``None`` (the ``author``
    attribute is ``None``), so ``str(None)`` would otherwise silently become the
    string ``"None"``. We map that to ``None`` here and let the caller decide
    how to handle it, keeping deleted-author handling graceful.
    """
    if author is None:
        return None
    name = getattr(author, "name", None)
    if name is None:
        return str(author)
    return str(name)


def _strip_thing_prefix(raw_id: Optional[str]) -> Optional[str]:
    """Drop Reddit's ``t1_`` / ``t3_`` fullname prefix from a parent id.

    A top-level comment's ``parent_id`` is the submission fullname (``t3_...``);
    a nested comment's is another comment's fullname (``t1_...``). The caller
    only links comment-to-comment parents, so this normalizes a ``t1_``/``t3_``
    fullname to a bare id; a value without a recognized prefix is returned as-is.
    """
    if raw_id is None:
        return None
    text = str(raw_id)
    for prefix in ("t1_", "t3_"):
        if text.startswith(prefix):
            return text[len(prefix) :]
    return text


class RedditAdapter(BaseAdapter):
    """PRAW-backed adapter for Reddit submissions and comment trees.

    See the module docstring for the full behavior. The ``reddit`` argument is a
    ``praw.Reddit`` client (or any duck-typed stand-in exposing ``subreddit``);
    it is injected so the adapter never constructs network clients implicitly
    and tests can supply a fake. Use :meth:`from_credentials` /
    :meth:`from_config` to build an authenticated client from credentials.
    """

    platform_value = Platform.REDDIT

    def __init__(self, reddit: Any) -> None:
        super().__init__(Platform.REDDIT)
        if reddit is None:
            raise ValueError(
                "RedditAdapter requires a praw.Reddit client. Build one with "
                "RedditAdapter.from_credentials(...) / from_config(...), or "
                "inject a fake in tests."
            )
        self._reddit = reddit

    # ------------------------------------------------------------------
    # Factories -- build an authenticated praw.Reddit without hardcoding creds
    # ------------------------------------------------------------------

    @classmethod
    def from_credentials(
        cls,
        *,
        client_id: str,
        client_secret: str,
        user_agent: str,
        **praw_kwargs: Any,
    ) -> "RedditAdapter":
        """Build an adapter around a fresh read-only ``praw.Reddit`` client.

        Credentials are passed in explicitly (sourced from the environment by
        the caller, e.g. via :func:`ai_sentiment_scraper.config.load_config`),
        never read from source literals. ``praw`` is imported lazily so merely
        importing this module -- or injecting a fake client in tests -- does not
        require ``praw`` to be installed.
        """
        import praw  # local import: avoid a hard import-time praw dependency

        reddit = praw.Reddit(
            client_id=client_id,
            client_secret=client_secret,
            user_agent=user_agent,
            **praw_kwargs,
        )
        # OAuth2 client-credentials ("script" app) collection is read-only.
        try:
            reddit.read_only = True
        except Exception:  # noqa: BLE001 - some fakes/clients lack the setter
            pass
        return cls(reddit)

    @classmethod
    def from_config(cls, config: Any, **praw_kwargs: Any) -> "RedditAdapter":
        """Build an adapter from a loaded :class:`AppConfig`.

        Reads ``REDDIT_CLIENT_ID`` / ``REDDIT_CLIENT_SECRET`` /
        ``REDDIT_USER_AGENT`` from the config's resolved credentials (which the
        loader took from the environment), so credentials still never live in
        source.
        """
        return cls.from_credentials(
            client_id=config.get_credential("REDDIT_CLIENT_ID"),
            client_secret=config.get_credential("REDDIT_CLIENT_SECRET"),
            user_agent=config.get_credential("REDDIT_USER_AGENT"),
            **praw_kwargs,
        )

    # ------------------------------------------------------------------
    # PlatformAdapter implementation
    # ------------------------------------------------------------------

    def search_posts(
        self,
        keywords: list[str],
        *,
        context: AdapterContext,
    ) -> Iterator[FetchedPost]:
        """Keyword search over ``r/all`` (or a configured scope) -- Tier 1 / 3.

        For each keyword, runs a Reddit search bounded by ``context.max_posts``
        submissions and yields one :class:`FetchedPost` per submission with its
        comment thread attached (Requirement 1.7). ``context.extras`` knobs:

        * ``"search_subreddit"`` -- scope the search to a subreddit/multireddit
          (e.g. ``"artificial+MachineLearning"``) instead of ``"all"``.
        * ``"search_sort"`` -- Reddit search sort (``relevance`` default).
        * ``"search_time_filter"`` -- time window (``all`` default).

        Records carry ``discovery_tier="seed"``, ``sample_method="keyword_search"``
        and ``keyword_match=[keyword]`` (Requirement 2.9). The sampling layer may
        retag ``discovery_tier`` to ``snowball`` for Tier 3 terms.
        """
        scope = str(context.extras.get("search_subreddit", "all"))
        sort = str(context.extras.get("search_sort", "relevance"))
        time_filter = str(context.extras.get("search_time_filter", "all"))

        for keyword in keywords:
            try:
                subreddit = self._reddit.subreddit(scope)
                submissions = subreddit.search(
                    keyword,
                    sort=sort,
                    time_filter=time_filter,
                    limit=context.max_posts,
                )
            except Exception as exc:  # noqa: BLE001 - one bad keyword shouldn't abort
                logger.warning(
                    "Reddit search for keyword {kw!r} failed: {err}",
                    kw=keyword,
                    err=exc,
                )
                continue

            for submission in self._apply_limit(submissions, context.max_posts):
                yield self._build_fetched_post(
                    submission,
                    context=context,
                    discovery_tier=DiscoveryTier.SEED,
                    sample_method="keyword_search",
                    keyword_match=[keyword],
                )

    def browse_posts(
        self,
        *,
        context: AdapterContext,
    ) -> Iterator[FetchedPost]:
        """Hot/top browse of curated subreddits with no keyword filter -- Tier 2.

        Iterates the curated subreddit list (``DEFAULT_SUBREDDITS`` unless
        overridden via ``context.extras["subreddits"]``) and pulls one listing
        per subreddit, bounded by ``context.max_posts`` submissions each. No
        keyword filter is applied (Requirement 2.2). ``context.extras`` knobs:

        * ``"subreddits"`` -- override the curated list.
        * ``"sort"`` -- ``"hot"`` (default) or ``"top"``.
        * ``"time_filter"`` -- for ``"top"``, the window (``"day"`` default).

        Records carry ``discovery_tier="browse"``,
        ``sample_method="subreddit_hot"`` / ``"subreddit_top"`` and an empty
        ``keyword_match`` (Requirement 2.10).
        """
        subreddits = context.extras.get("subreddits") or DEFAULT_SUBREDDITS
        sort = str(context.extras.get("sort", "hot")).lower()
        time_filter = str(context.extras.get("time_filter", "day"))

        if sort == "top":
            sample_method = "subreddit_top"
        else:
            sample_method = "subreddit_hot"

        for name in subreddits:
            try:
                subreddit = self._reddit.subreddit(str(name))
                if sort == "top":
                    submissions = subreddit.top(
                        time_filter=time_filter, limit=context.max_posts
                    )
                else:
                    submissions = subreddit.hot(limit=context.max_posts)
            except Exception as exc:  # noqa: BLE001 - one bad subreddit shouldn't abort
                logger.warning(
                    "Reddit browse of r/{sub} ({sort}) failed: {err}",
                    sub=name,
                    sort=sort,
                    err=exc,
                )
                continue

            for submission in self._apply_limit(submissions, context.max_posts):
                yield self._build_fetched_post(
                    submission,
                    context=context,
                    discovery_tier=DiscoveryTier.BROWSE,
                    sample_method=sample_method,
                    keyword_match=[],
                )

    def fetch_comments(
        self,
        post_ref: PostRef,
        *,
        context: AdapterContext,
    ) -> list[RawComment]:
        """Walk a submission's comment forest into :class:`RawComment` records.

        ``post_ref`` may be a submission id/str, a :class:`RawPost` /
        :class:`FetchedPost` / plain dict (its ``native_id`` is used), or a PRAW
        ``Submission`` object directly. ``MoreComments`` placeholders are
        dropped via ``replace_more(limit=0)`` and the forest is walked
        breadth-first. Retention is bounded by ``context.comment_depth``
        (0 = top-level only) and ``context.max_comments`` (Requirement 1.7).

        Deleted/removed authors are tolerated: such comments are still emitted
        with ``author_name=None`` (the normalization layer decides what to do).
        Returns an empty list when the submission has no comments or cannot be
        resolved, rather than raising.
        """
        submission = self._resolve_submission(post_ref)
        if submission is None:
            return []

        try:
            comment_forest = submission.comments
            replace_more = getattr(comment_forest, "replace_more", None)
            if callable(replace_more):
                replace_more(limit=0)
            top_level = list(comment_forest)
        except Exception as exc:  # noqa: BLE001 - a broken thread shouldn't abort the post
            logger.warning(
                "Reddit comment fetch failed for submission {sid}: {err}",
                sid=getattr(submission, "id", "?"),
                err=exc,
            )
            return []

        max_depth = context.comment_depth
        max_comments = context.max_comments

        comments: list[RawComment] = []
        # Breadth-first walk so ``max_comments`` truncates deterministically by
        # shallowest-first, keeping top-level context before deep replies.
        queue: list[tuple[Any, int]] = [(c, 0) for c in top_level]
        while queue:
            if max_comments is not None and len(comments) >= max_comments:
                break
            comment, depth = queue.pop(0)

            comments.append(self._build_raw_comment(comment, depth))

            # Only descend when the next level is still within the configured
            # depth (comment_depth None => unbounded; 0 => top-level only).
            if max_depth is None or depth < max_depth:
                replies = getattr(comment, "replies", None) or []
                for child in replies:
                    queue.append((child, depth + 1))

        if max_comments is not None and len(comments) > max_comments:
            comments = comments[:max_comments]
        return comments

    # ------------------------------------------------------------------
    # Internal builders
    # ------------------------------------------------------------------

    def _build_fetched_post(
        self,
        submission: Any,
        *,
        context: AdapterContext,
        discovery_tier: DiscoveryTier,
        sample_method: str,
        keyword_match: list[str],
    ) -> FetchedPost:
        """Build a :class:`FetchedPost` (post + comments + metadata) from a submission."""
        raw_post = self._build_raw_post(submission)
        raw_comments = self.fetch_comments(submission, context=context)
        return FetchedPost(
            raw_post=raw_post,
            raw_comments=list(raw_comments),
            discovery_tier=discovery_tier,
            sample_method=sample_method,
            keyword_match=list(keyword_match),
        )

    def _build_raw_post(self, submission: Any) -> RawPost:
        """Extract a :class:`RawPost` from a PRAW submission.

        ``url`` prefers the submission's ``url`` (external link posts) and falls
        back to the ``permalink`` (self posts); ``body`` is the raw selftext
        markdown, left untouched for the cleaning layer. ``raw`` keeps a minimal
        dict of exactly the fields read, so normalization can preserve them in
        ``raw_platform_data`` without serializing a whole live PRAW object.
        """
        native_id = getattr(submission, "id", None)
        title = getattr(submission, "title", None)
        selftext = getattr(submission, "selftext", None)
        score = getattr(submission, "score", None)
        num_comments = getattr(submission, "num_comments", None)
        created_utc = getattr(submission, "created_utc", None)
        author = _author_name(getattr(submission, "author", None))

        url = getattr(submission, "url", None)
        permalink = getattr(submission, "permalink", None)
        if not url and permalink:
            url = f"https://www.reddit.com{permalink}"

        raw_post: RawPost = {
            "native_id": native_id,
            "url": url,
            "title": title,
            "body": selftext,
            "author_name": author if author is not None else "[deleted]",
            "published_at": created_utc,
            "engagement": {"score": score, "replies": num_comments},
            "comment_count": num_comments,
            "raw": {
                "id": native_id,
                "title": title,
                "selftext": selftext,
                "url": url,
                "permalink": permalink,
                "author": author,
                "score": score,
                "num_comments": num_comments,
                "created_utc": created_utc,
                "subreddit": str(getattr(submission, "subreddit", "") or "") or None,
            },
        }
        return raw_post

    def _build_raw_comment(self, comment: Any, depth: int) -> RawComment:
        """Extract a :class:`RawComment` from a PRAW comment at ``depth``.

        ``parent_comment_id`` is ``None`` for a top-level comment (``depth`` 0),
        otherwise the parent comment's id with its ``t1_`` fullname prefix
        stripped. ``body`` is raw markdown, left for the cleaning layer.
        """
        native_id = getattr(comment, "id", None)
        body = getattr(comment, "body", None)
        score = getattr(comment, "score", None)
        created_utc = getattr(comment, "created_utc", None)
        author = _author_name(getattr(comment, "author", None))

        if depth == 0:
            parent_comment_id: Optional[str] = None
        else:
            parent_comment_id = _strip_thing_prefix(getattr(comment, "parent_id", None))

        raw_comment: RawComment = {
            "native_id": native_id,
            "parent_comment_id": parent_comment_id,
            "depth": depth,
            "body": body,
            "author_name": author if author is not None else "[deleted]",
            "published_at": created_utc,
            "engagement": {"score": score},
            "raw": {
                "id": native_id,
                "parent_id": getattr(comment, "parent_id", None),
                "body": body,
                "author": author,
                "score": score,
                "created_utc": created_utc,
                "depth": depth,
            },
        }
        return raw_comment

    def _resolve_submission(self, post_ref: PostRef) -> Any:
        """Resolve ``post_ref`` to a PRAW submission object.

        Accepts a bare id/str, a :class:`FetchedPost` / :class:`RawPost` / plain
        dict (its ``native_id`` is looked up), or an already-resolved submission
        (anything exposing a ``comments`` attribute). Returns ``None`` when no id
        can be determined so the caller can skip gracefully.
        """
        # Already a submission-like object (has a comment forest).
        if hasattr(post_ref, "comments"):
            return post_ref

        native_id: Any = None
        if isinstance(post_ref, FetchedPost):
            native_id = post_ref.raw_post.get("native_id")
        elif isinstance(post_ref, dict):
            native_id = post_ref.get("native_id")
        elif isinstance(post_ref, (str, int)):
            native_id = post_ref

        if native_id in (None, ""):
            logger.warning(
                "Reddit fetch_comments could not resolve a submission id from "
                "post_ref of type {t}",
                t=type(post_ref).__name__,
            )
            return None

        try:
            return self._reddit.submission(id=str(native_id))
        except Exception as exc:  # noqa: BLE001 - unresolvable id shouldn't raise
            logger.warning(
                "Reddit could not load submission id={sid!r}: {err}",
                sid=native_id,
                err=exc,
            )
            return None
