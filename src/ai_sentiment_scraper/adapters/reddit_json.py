"""Reddit adapter over the public ``.json`` endpoints (no credentials).

An alternative to :class:`~ai_sentiment_scraper.adapters.reddit.RedditAdapter`
(PRAW) that needs **no API key, no OAuth, no ticket** -- it reads Reddit''s
public ``.json`` views that back the normal website. Append ``.json`` to any
listing or post URL and Reddit returns the same data as JSON::

    https://www.reddit.com/r/artificial/hot.json
    https://www.reddit.com/r/all/search.json?q=<keyword>&restrict_sr=0
    https://www.reddit.com/r/<sub>/comments/<id>.json   (post + comment tree)

This is the zero-setup fallback for when the official API key is unavailable.
It satisfies the same :class:`~ai_sentiment_scraper.adapters.PlatformAdapter`
contract as every other adapter, so the orchestrator treats it identically.

Caveats (documented so callers go in with eyes open):

* **Unofficial rate limits.** These endpoints are not a stable contract and are
  throttled more aggressively than the OAuth API. A descriptive ``User-Agent``
  is required or Reddit returns 429 / blocks you, and the orchestrator''s rate
  limiter should be used. Fine for research-scale collection, not high volume.
* **Listing caps.** A single ``.json`` listing returns up to ~100 items; this
  adapter does one page per listing/keyword (bounded by ``max_posts``), which
  is plenty for seed/browse sampling.
* **No auth = public data only**, which is exactly the scope of this project.

Like the other adapters, this one performs *no* normalization: it fills the
:class:`~ai_sentiment_scraper.normalization.RawPost` /
:class:`~ai_sentiment_scraper.normalization.RawComment` shapes (leaving raw
markdown bodies for the cleaning layer) and yields
:class:`~ai_sentiment_scraper.adapters.FetchedPost` groups. The HTTP session is
injectable so tests supply canned JSON with no live calls.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Iterator, Optional

import requests

from ..models import DiscoveryTier, Platform
from ..normalization import RawComment, RawPost
from .base import AdapterContext, BaseAdapter, FetchedPost, PostRef
from .reddit import DEFAULT_SUBREDDITS

__all__ = ["RedditJsonAdapter", "REDDIT_BASE"]

#: Base URL for Reddit''s public JSON views.
REDDIT_BASE = "https://www.reddit.com"

#: Default descriptive User-Agent. Reddit throttles/blocks blank or generic
#: agents, so a specific one is required (set your username via the ctor).
DEFAULT_USER_AGENT = "ai-sentiment-scraper/0.1 (research; public json endpoints)"

DEFAULT_TIMEOUT = 20.0


class RedditJsonAdapter(BaseAdapter):
    """Fetch Reddit posts + comment trees via the public ``.json`` endpoints.

    No credentials required. Construct with an optional :class:`requests.Session`
    (for tests) and a descriptive ``user_agent`` (Reddit requires one)::

        adapter = RedditJsonAdapter(user_agent="ai-sentiment-scraper/0.1 by u/me")
        ctx = AdapterContext(max_posts=10, max_comments=200, comment_depth=3)
        for fetched in adapter.search_posts(["AI data center"], context=ctx):
            ...
    """

    platform_value = Platform.REDDIT

    def __init__(
        self,
        *,
        session: Optional[requests.Session] = None,
        user_agent: str = DEFAULT_USER_AGENT,
        base_url: str = REDDIT_BASE,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> None:
        super().__init__(Platform.REDDIT)
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        if session is None:
            session = requests.Session()
            session.headers.update({"User-Agent": user_agent})
        self._session = session

    # ------------------------------------------------------------------
    # Public contract
    # ------------------------------------------------------------------

    def search_posts(
        self,
        keywords: list[str],
        *,
        context: AdapterContext,
    ) -> Iterator[FetchedPost]:
        """Keyword search via ``/search.json`` (Tier 1 / Tier 3).

        Searches ``r/all`` by default (override the scope with
        ``context.extras["search_subreddit"]``). Up to ``context.max_posts``
        posts per keyword, each paired with its comment tree. Records tagged
        ``discovery_tier=SEED``, ``sample_method="reddit_json_search"``,
        ``keyword_match=[keyword]``.
        """
        scope = str(context.extras.get("search_subreddit", "all"))
        for keyword in keywords:
            if not str(keyword).strip():
                continue
            params = {
                "q": keyword,
                "limit": context.max_posts or 25,
                "restrict_sr": "1" if scope != "all" else "0",
                "sort": context.extras.get("search_sort", "relevance"),
                "t": context.extras.get("search_time_filter", "all"),
                "raw_json": "1",
            }
            payload = self._get(f"/r/{scope}/search.json", params=params, context=context)
            for child in self._listing_children(payload, context.max_posts):
                fetched = self._post_child_to_fetched(
                    child,
                    context=context,
                    discovery_tier=DiscoveryTier.SEED,
                    sample_method="reddit_json_search",
                    keyword_match=[str(keyword)],
                )
                if fetched is not None:
                    yield fetched

    def browse_posts(
        self,
        *,
        context: AdapterContext,
    ) -> Iterator[FetchedPost]:
        """Hot/top browse of curated subreddits with no keyword filter (Tier 2).

        Iterates ``DEFAULT_SUBREDDITS`` (override via
        ``context.extras["subreddits"]``), fetching one ``{sort}.json`` listing
        per subreddit (``sort`` = ``hot`` default or ``top``). Records tagged
        ``discovery_tier=BROWSE``, empty ``keyword_match``, and
        ``sample_method="subreddit_hot"`` / ``"subreddit_top"``.
        """
        subreddits = context.extras.get("subreddits") or DEFAULT_SUBREDDITS
        sort = str(context.extras.get("sort", "hot")).lower()
        sample_method = "subreddit_top" if sort == "top" else "subreddit_hot"
        params: dict[str, Any] = {"limit": context.max_posts or 25, "raw_json": "1"}
        if sort == "top":
            params["t"] = str(context.extras.get("time_filter", "day"))

        for name in subreddits:
            payload = self._get(f"/r/{name}/{sort}.json", params=params, context=context)
            for child in self._listing_children(payload, context.max_posts):
                fetched = self._post_child_to_fetched(
                    child,
                    context=context,
                    discovery_tier=DiscoveryTier.BROWSE,
                    sample_method=sample_method,
                    keyword_match=[],
                )
                if fetched is not None:
                    yield fetched

    def fetch_comments(
        self,
        post_ref: PostRef,
        *,
        context: AdapterContext,
    ) -> list[RawComment]:
        """Fetch a post''s comment tree via ``/comments/<id>.json``.

        ``post_ref`` may be a bare post id, a permalink, a RawPost dict (uses its
        ``raw.permalink``/``native_id``), or a FetchedPost. Reddit returns a
        two-element array: ``[post_listing, comments_listing]``; this walks the
        comment listing''s nested ``replies`` honoring ``context.comment_depth``
        (0 = top-level only) and ``context.max_comments``. ``more`` placeholders
        are skipped. Returns ``[]`` when the thread can''t be resolved.
        """
        path = self._resolve_comments_path(post_ref)
        if path is None:
            return []
        payload = self._get(path, params={"raw_json": "1"}, context=context)
        if not isinstance(payload, list) or len(payload) < 2:
            return []
        comment_listing = payload[1]
        children = (
            comment_listing.get("data", {}).get("children", [])
            if isinstance(comment_listing, dict) else []
        )

        max_depth = context.comment_depth
        max_comments = context.max_comments
        out: list[RawComment] = []

        # Breadth-first so max_comments truncates shallowest-first.
        queue: list[tuple[dict, int]] = [(c, 0) for c in children]
        while queue:
            if max_comments is not None and len(out) >= max_comments:
                break
            child, depth = queue.pop(0)
            if not isinstance(child, dict) or child.get("kind") != "t1":
                continue  # skip "more" and non-comment nodes
            data = child.get("data", {})
            rc = self._comment_data_to_raw(data, depth)
            if rc is not None:
                out.append(rc)
            if max_depth is None or depth < max_depth:
                replies = data.get("replies")
                if isinstance(replies, dict):
                    for rchild in replies.get("data", {}).get("children", []):
                        queue.append((rchild, depth + 1))
        if max_comments is not None:
            out = out[:max_comments]
        return out

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _get(self, path: str, *, params: Optional[dict] = None,
             context: Optional[AdapterContext] = None) -> Any:
        if context is not None:
            self._maybe_rate_limit(context.rate_limiter)
        url = f"{self.base_url}{path}"
        resp = self._session.get(url, params=params, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    @staticmethod
    def _maybe_rate_limit(rate_limiter: Any) -> None:
        if rate_limiter is None:
            return
        try:
            if callable(rate_limiter):
                rate_limiter()
            elif hasattr(rate_limiter, "acquire"):
                rate_limiter.acquire()
            elif hasattr(rate_limiter, "wait"):
                rate_limiter.wait()
        except Exception:  # noqa: BLE001 - rate limiting is best-effort
            pass

    @staticmethod
    def _now_utc() -> datetime:
        return datetime.now(timezone.utc)

    @staticmethod
    def _listing_children(payload: Any, limit: Optional[int]) -> list[dict]:
        """Extract post children (kind ``t3``) from a listing payload."""
        if not isinstance(payload, dict):
            return []
        children = payload.get("data", {}).get("children", [])
        posts = [c for c in children if isinstance(c, dict) and c.get("kind") == "t3"]
        if limit is not None:
            posts = posts[:limit]
        return posts

    def _post_child_to_fetched(
        self,
        child: dict,
        *,
        context: AdapterContext,
        discovery_tier: DiscoveryTier,
        sample_method: str,
        keyword_match: list[str],
    ) -> Optional[FetchedPost]:
        data = child.get("data", {}) if isinstance(child, dict) else {}
        post_id = data.get("id")
        if not post_id:
            return None
        permalink = data.get("permalink")
        url = data.get("url") or (f"{self.base_url}{permalink}" if permalink else None)
        raw_post: RawPost = {
            "native_id": str(post_id),
            "url": url or f"{self.base_url}/comments/{post_id}",
            "title": data.get("title"),
            "body": data.get("selftext") or None,
            "author_name": data.get("author") or "[deleted]",
            "author_id": data.get("author"),
            "published_at": data.get("created_utc"),
            "collected_at": self._now_utc(),
            "engagement": {"score": data.get("score"), "replies": data.get("num_comments")},
            "comment_count": data.get("num_comments"),
            "raw": {
                "id": post_id, "title": data.get("title"),
                "selftext": data.get("selftext"), "url": url,
                "permalink": permalink, "author": data.get("author"),
                "score": data.get("score"), "num_comments": data.get("num_comments"),
                "created_utc": data.get("created_utc"),
                "subreddit": data.get("subreddit"),
            },
        }
        raw_comments = self.fetch_comments(
            {"native_id": str(post_id), "raw": {"permalink": permalink}},
            context=context,
        )
        return FetchedPost(
            raw_post=raw_post,
            raw_comments=raw_comments,
            discovery_tier=discovery_tier,
            sample_method=sample_method,
            keyword_match=keyword_match,
        )

    def _comment_data_to_raw(self, data: dict, depth: int) -> Optional[RawComment]:
        cid = data.get("id")
        if not cid:
            return None
        body = data.get("body")
        if body is None:  # deleted/removed
            return None
        parent = data.get("parent_id")  # t1_xxx / t3_xxx
        parent_id = None
        if depth > 0 and isinstance(parent, str):
            parent_id = parent.split("_", 1)[-1]
        return {
            "native_id": str(cid),
            "parent_comment_id": parent_id,
            "depth": depth,
            "body": body,
            "author_name": data.get("author") or "[deleted]",
            "author_id": data.get("author"),
            "published_at": data.get("created_utc"),
            "collected_at": self._now_utc(),
            "engagement": {"score": data.get("score")},
            "raw": {"id": cid, "parent_id": parent, "body": body,
                    "author": data.get("author"), "score": data.get("score"),
                    "created_utc": data.get("created_utc"), "depth": depth},
        }

    def _resolve_comments_path(self, post_ref: PostRef) -> Optional[str]:
        """Build the ``/comments/<id>.json`` path from any accepted post_ref."""
        permalink = None
        native_id = None
        if isinstance(post_ref, FetchedPost):
            native_id = post_ref.raw_post.get("native_id")
            permalink = (post_ref.raw_post.get("raw") or {}).get("permalink")
        elif isinstance(post_ref, dict):
            native_id = post_ref.get("native_id")
            permalink = (post_ref.get("raw") or {}).get("permalink") or post_ref.get("permalink")
        elif isinstance(post_ref, (str, int)):
            native_id = post_ref
        if permalink:
            p = str(permalink).rstrip("/")
            return f"{p}.json"
        if native_id not in (None, ""):
            return f"/comments/{native_id}.json"
        return None
