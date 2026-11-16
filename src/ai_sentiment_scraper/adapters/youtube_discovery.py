"""Adaptive YouTube discovery: query catalog, relevance filter, cross-run state, planner.

Why this module exists
----------------------
``search.list`` costs 100 quota units for at most 50 videos, and the old sweep
had three structural problems:

1. **No memory across runs.** Every run re-searched windows that earlier runs had
   already harvested, then paid again to fetch comments for videos it already had
   (~18% of collected rows were repeats).
2. **One keyword ate the whole day.** The loop was keyword-major with 40 windows
   per keyword, so the first keyword spent the entire 10,000-unit daily quota
   (3,817 of 3,866 unique videos came from "artificial intelligence").
3. **Search is the most expensive way to find videos.** Listing a channel's
   uploads playlist (``playlistItems.list``) costs 1 unit for 50 video ids, about
   100x cheaper per video than search.

This module supplies the pure, API-free pieces the adapter uses to fix all three:

* :data:`QUERY_CATALOG` / :func:`build_queries` -- facet-based search phrases
  (jobs, energy/data centers, regulation, safety, creative industries, ...)
  interleaved so consecutive searches cover different angles.
* :class:`DiscoveryState` -- the persisted registry: every video id already
  collected, a ledger of which (query, window, order) searches were run and how
  productive they were, and per-channel crawl cursors.
* :func:`plan_search_jobs` -- picks each run's searches: round-robin over queries,
  never repeats a finished search, splits saturated month windows into weeks, and
  retires queries that stop yielding new videos.
* :func:`pick_channels` / :func:`uploads_playlist_id` -- the cheap second discovery
  channel: crawl uploads playlists of channels that keep producing relevant videos.
* :func:`is_relevant` -- deterministic title/tag/description filter so channel
  crawling keeps AI-related videos only.

Nothing here touches the network; state (de)serialization is plain JSON so the
Lambda handler can keep it in S3.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

__all__ = [
    "QUERY_CATALOG",
    "SEARCH_ORDERS",
    "Query",
    "SearchJob",
    "DiscoveryState",
    "build_queries",
    "month_windows",
    "split_window",
    "plan_search_jobs",
    "pick_channels",
    "uploads_playlist_id",
    "is_relevant",
]

#: search.list orderings; the same (query, window) returns different videos per order.
SEARCH_ORDERS = ("relevance", "date", "viewCount", "rating")

# --------------------------------------------------------------------------- #
# Query catalog (the "nuanced search terms")
# --------------------------------------------------------------------------- #

#: Facet -> search phrases. Facets cover the topics people actually argue about,
#: and include opinion-bearing phrasings from both sides (hype vs. danger) so the
#: sample is not tilted toward one stance. Plain phrases only: search.list
#: operator syntax is unreliable, and phrases are easy to audit.
QUERY_CATALOG: dict[str, list[str]] = {
    "core": [
        "artificial intelligence", "AI explained", "generative AI",
        "large language model", "ChatGPT", "OpenAI", "Anthropic Claude",
        "Google Gemini", "machine learning", "deep learning", "neural network",
    ],
    "jobs_economy": [
        "AI taking jobs", "AI layoffs", "will AI replace programmers",
        "AI and the future of work", "AI bubble", "AI stocks", "AI productivity",
    ],
    "infrastructure_energy": [
        "AI data center", "data center water usage", "AI energy consumption",
        "AI power grid", "Nvidia GPU shortage", "GPU cluster",
        "data center backlash", "nuclear power for AI",
    ],
    "regulation_policy": [
        "AI regulation", "AI safety bill", "EU AI Act", "AI copyright lawsuit",
        "AI ethics", "AI governance",
    ],
    "safety_risk": [
        "AI existential risk", "AI alignment", "AI doomers", "AGI timeline",
        "superintelligence", "AI safety",
    ],
    "creative_media": [
        "AI art", "AI generated music", "AI actors Hollywood", "Midjourney",
        "deepfakes", "AI slop", "AI video generation Sora",
    ],
    "education_health": [
        "AI in education", "students using ChatGPT", "AI cheating school",
        "AI in healthcare", "AI doctors", "AI diagnosis",
    ],
    "society_opinion": [
        "AI hype", "is AI overrated", "AI is dangerous", "AI is amazing",
        "AI benefits", "AI pros and cons", "AI debate", "I hate AI",
        "AI privacy surveillance", "AI misinformation", "AI chatbot relationship",
    ],
    "products_tools": [
        "Copilot", "AI coding assistant", "AI agents", "AI search Google",
        "AI customer service",
    ],
    "military_geopolitics": [
        "AI military drones", "AI China US race", "AI warfare",
    ],
}


@dataclass(frozen=True)
class Query:
    """One search phrase and the facet it belongs to."""

    text: str
    facet: str


def _clean(text: Any) -> str:
    return " ".join(str(text).split())


def build_queries(
    core_keywords: Iterable[str] = (),
    extra_queries: Iterable[Any] = (),
    *,
    use_catalog: bool = True,
) -> list[Query]:
    """Build the de-duplicated, facet-interleaved query list.

    ``core_keywords`` are the operator's configured ``KEYWORDS`` (facet
    ``keyword``). ``extra_queries`` are human-approved additions (e.g. snowball
    output); each item is a string or ``{"q": ..., "facet": ...}``. The result is
    interleaved across facets so that a round-robin over it never runs several
    searches from the same facet back to back.
    """
    groups: dict[str, list[Query]] = {}
    seen: set[str] = set()

    def add(text: Any, facet: str) -> None:
        t = _clean(text)
        key = t.lower()
        if t and key not in seen:
            seen.add(key)
            groups.setdefault(facet, []).append(Query(t, facet))

    for kw in core_keywords:
        add(kw, "keyword")
    if use_catalog:
        for facet, phrases in QUERY_CATALOG.items():
            for phrase in phrases:
                add(phrase, facet)
    for item in extra_queries:
        if isinstance(item, dict):
            add(item.get("q") or item.get("query") or "", str(item.get("facet") or "extra"))
        else:
            add(item, "extra")

    out: list[Query] = []
    lists = [list(v) for v in groups.values()]
    while any(lists):
        for lst in lists:
            if lst:
                out.append(lst.pop(0))
    return out


# --------------------------------------------------------------------------- #
# Time windows
# --------------------------------------------------------------------------- #

def month_windows(
    year_start: int,
    year_end: Optional[int] = None,
    *,
    now: Optional[_dt.datetime] = None,
) -> list[tuple[str, str, str]]:
    """Calendar-month windows ``(label, publishedAfter, publishedBefore)``, oldest first."""
    now = now or _dt.datetime.now(_dt.timezone.utc)
    end_year = year_end if year_end is not None else now.year
    out: list[tuple[str, str, str]] = []
    for year in range(year_start, end_year + 1):
        for month in range(1, 13):
            if year > now.year or (year == now.year and month > now.month):
                break
            ny, nm = (year + 1, 1) if month == 12 else (year, month + 1)
            out.append((
                f"{year}-{month:02d}",
                f"{year}-{month:02d}-01T00:00:00Z",
                f"{ny}-{nm:02d}-01T00:00:00Z",
            ))
    return out


def _parse(ts: str) -> _dt.datetime:
    return _dt.datetime.fromisoformat(ts.replace("Z", "+00:00"))


def _fmt(dt: _dt.datetime) -> str:
    return dt.astimezone(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def split_window(label: str, after: str, before: str) -> list[tuple[str, str, str]]:
    """Split a window into four week-sized sub-windows (used when a month saturates)."""
    start, end = _parse(after), _parse(before)
    edges = [start + _dt.timedelta(days=7 * i) for i in range(4)] + [end]
    return [
        (f"{label}-w{i + 1}", _fmt(edges[i]), _fmt(edges[i + 1]))
        for i in range(4)
        if edges[i] < edges[i + 1]
    ]


# --------------------------------------------------------------------------- #
# Persisted state
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class SearchJob:
    """One planned ``search.list`` call."""

    query: str
    facet: str
    label: str
    after: str
    before: str
    order: str

    @property
    def key(self) -> str:
        return f"{self.query}|{self.label}|{self.order}"


@dataclass
class DiscoveryState:
    """Everything remembered between runs (kept as JSON blobs in S3).

    * ``seen`` -- ids of videos already collected; they are never fetched again.
    * ``searches`` -- ledger of executed searches, keyed by ``SearchJob.key``.
    * ``queries`` -- per-query totals used to retire queries that stop yielding.
    * ``channels`` -- per-channel crawl state: ``hits`` (videos found via search or
      seeded), ``rel`` (relevant videos found by crawling), ``scanned`` (uploads
      examined), ``cursor`` (next playlist page token), ``done``.
    """

    seen: set[str] = field(default_factory=set)
    searches: dict[str, dict[str, Any]] = field(default_factory=dict)
    queries: dict[str, dict[str, Any]] = field(default_factory=dict)
    channels: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: Videos collected per *publish* year (drives the per-year cap).
    years: dict[str, int] = field(default_factory=dict)
    #: Comments collected per *comment* year (diagnostic: comment-year spread is
    #: what the analysis plots, and it differs from the video-year spread).
    comment_years: dict[str, int] = field(default_factory=dict)
    seen_added: int = 0
    #: Runtime-only (never persisted): set when a run stopped because it ran out
    #: of time, i.e. planned work remains and a follow-up run is worthwhile.
    time_cutoff: bool = False

    # -- (de)serialization ---------------------------------------------------
    @classmethod
    def from_blobs(
        cls,
        seen_blob: Optional[dict] = None,
        search_blob: Optional[dict] = None,
        channels_blob: Optional[dict] = None,
    ) -> "DiscoveryState":
        seen_blob = seen_blob or {}
        search_blob = search_blob or {}
        channels_blob = channels_blob or {}
        return cls(
            seen={str(v) for v in seen_blob.get("ids", [])},
            searches=dict(search_blob.get("searches", {})),
            queries=dict(search_blob.get("queries", {})),
            channels=dict(channels_blob.get("channels", {})),
            years={str(k): int(v) for k, v in (search_blob.get("years") or {}).items()},
            comment_years={
                str(k): int(v) for k, v in (search_blob.get("comment_years") or {}).items()
            },
        )

    def seen_blob(self) -> dict:
        return {"version": 1, "count": len(self.seen), "ids": sorted(self.seen)}

    def search_blob(self) -> dict:
        return {
            "version": 2,
            "searches": self.searches,
            "queries": self.queries,
            "years": self.years,
            "comment_years": self.comment_years,
        }

    def channels_blob(self) -> dict:
        return {"version": 1, "channels": self.channels}

    # -- mutation ------------------------------------------------------------
    def mark_seen(self, video_id: str) -> bool:
        """Record a collected video; return True if it was new."""
        if video_id in self.seen:
            return False
        self.seen.add(video_id)
        self.seen_added += 1
        return True

    # -- per-year balancing --------------------------------------------------
    def year_open(self, year: Optional[str], *, cap: int = 0, year_min: int = 0) -> bool:
        """May a video published in ``year`` still be collected?

        False when the year is before ``year_min`` (outside the study range) or
        has already reached ``cap`` collected videos (``cap <= 0`` = no cap). An
        unknown year (no usable ``publishedAt``) is allowed.
        """
        if not year or not str(year).isdigit():
            return True
        if year_min and int(year) < year_min:
            return False
        return cap <= 0 or self.years.get(str(year), 0) < cap

    def count_video(self, year: Optional[str]) -> None:
        if year and str(year).isdigit():
            self.years[str(year)] = self.years.get(str(year), 0) + 1

    def count_comments(self, comments: Iterable[dict]) -> None:
        for comment in comments:
            y = (comment.get("published_at") or "")[:4]
            if y.isdigit():
                self.comment_years[y] = self.comment_years.get(y, 0) + 1

    def _channel(self, channel_id: str) -> dict[str, Any]:
        return self.channels.setdefault(
            channel_id,
            {"hits": 0, "rel": 0, "scanned": 0, "cursor": None, "done": False},
        )

    def channel_hit(self, channel_id: Optional[str]) -> None:
        if channel_id:
            self._channel(channel_id)["hits"] += 1

    def record_search(self, job: SearchJob, total: int, new: int) -> None:
        """Log a finished search. A month window returning a full page of mostly
        new videos is marked ``saturated`` so it can be split into weeks later."""
        entry = self.searches.setdefault(job.key, {
            "q": job.query, "facet": job.facet, "label": job.label,
            "after": job.after, "before": job.before, "order": job.order,
            "runs": 0, "total": 0, "new": 0,
        })
        entry["runs"] += 1
        entry["total"] += total
        entry["new"] += new
        is_month = "-w" not in job.label
        entry["saturated"] = bool(
            is_month and total >= 45 and total > 0 and new / total >= 0.8
        )
        q = self.queries.setdefault(job.query, {"runs": 0, "total": 0, "new": 0})
        q["runs"] += 1
        q["total"] += total
        q["new"] += new


# --------------------------------------------------------------------------- #
# Planner
# --------------------------------------------------------------------------- #

def _h(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def query_is_retired(
    state: DiscoveryState,
    text: str,
    *,
    min_runs: int = 6,
    below: float = 0.08,
) -> bool:
    """A query is retired once it has run enough times with a tiny new-video rate."""
    q = state.queries.get(text)
    if not q or q.get("runs", 0) < min_runs or not q.get("total"):
        return False
    return q["new"] / q["total"] < below


def plan_search_jobs(
    queries: list[Query],
    windows: list[tuple[str, str, str]],
    orders: Iterable[str],
    state: DiscoveryState,
    n: int,
    offset: int = 0,
    *,
    refine_share: float = 0.3,
    year_cap: int = 0,
    year_min: int = 0,
) -> list[SearchJob]:
    """Choose up to ``n`` new searches for this run.

    Per-year balancing (``year_cap`` > 0): years that already hold ``year_cap``
    collected videos get no more searches, and each planned search goes to the
    year with the fewest collected videos (counting searches already planned this
    run), so the sample fills evenly instead of following wherever search results
    happen to be dense.

    1. Up to ``refine_share`` of the run goes to week-sized sub-windows of month
       windows that returned a full page of mostly-new videos (more videos exist
       there than one page could show).
    2. The rest round-robins over active (non-retired) queries starting at a
       rotating position, taking each query's next *unexplored* (window, order)
       in a stable pseudo-random order, so a finished search is never repeated and
       time coverage spreads evenly.

    Mutates ``state.searches`` only to flag refined windows.
    """
    orders = tuple(orders)
    chosen: list[SearchJob] = []
    keys: set[str] = set()

    def take(job: SearchJob) -> bool:
        if job.key in state.searches or job.key in keys:
            return False
        chosen.append(job)
        keys.add(job.key)
        return True

    planned: dict[str, int] = {}

    def is_open(year: str) -> bool:
        return state.year_open(year, cap=year_cap, year_min=year_min)

    # 1) refinement of saturated month windows (only in years still open)
    refine_cap = int(n * refine_share)
    for key in sorted(state.searches):
        if len(chosen) >= refine_cap:
            break
        info = state.searches[key]
        if (info.get("saturated") and not info.get("refined") and info.get("after")
                and is_open(str(info.get("label", ""))[:4])):
            for label, after, before in split_window(info["label"], info["after"], info["before"]):
                if take(SearchJob(info["q"], info.get("facet", ""), label, after, before, info["order"])):
                    planned[label[:4]] = planned.get(label[:4], 0) + 1
            info["refined"] = True

    # 2) round-robin over active queries
    active = [q for q in queries if not query_is_retired(state, q.text)]
    if active and windows and orders:
        cands: dict[str, list[SearchJob]] = {}

        def next_unexplored(q: Query, year: str, open_years: set[str]) -> Optional[SearchJob]:
            lst = cands.get(q.text)
            if lst is None:
                lst = sorted(
                    (SearchJob(q.text, q.facet, lb, af, bf, od)
                     for (lb, af, bf) in windows for od in orders),
                    key=lambda j: _h(j.key),
                )
                cands[q.text] = lst
            fallback: Optional[SearchJob] = None
            for job in lst:
                if job.key in state.searches or job.key in keys:
                    continue
                y = job.label[:4]
                if y == year:
                    return job  # the preferred (least-filled) year
                if fallback is None and y in open_years:
                    fallback = job
            return fallback  # this query has nothing left in the preferred year

        start = (offset * max(1, n)) % len(active)
        for step in range(len(active) * 2):
            if len(chosen) >= n:
                break
            open_years = {lb[:4] for (lb, _a, _b) in windows if is_open(lb[:4])}
            if not open_years:
                break  # every year is at its cap
            year = min(
                open_years,
                key=lambda y: (state.years.get(y, 0) + 25 * planned.get(y, 0), y),
            )
            job = next_unexplored(active[(start + step) % len(active)], year, open_years)
            if job is not None and take(job):
                planned[job.label[:4]] = planned.get(job.label[:4], 0) + 1
    return chosen[:n]


# --------------------------------------------------------------------------- #
# Channel crawl helpers
# --------------------------------------------------------------------------- #

def uploads_playlist_id(channel_id: str) -> Optional[str]:
    """A channel's uploads playlist id is its channel id with ``UC`` -> ``UU``."""
    if channel_id and channel_id.startswith("UC") and len(channel_id) > 2:
        return "UU" + channel_id[2:]
    return None


def pick_channels(state: DiscoveryState, k: int, offset: int = 0) -> list[str]:
    """Pick up to ``k`` channels to crawl, best expected yield first.

    ``score = (rel + hits + 1) / (scanned + 10)``: an unscanned channel that already
    produced a few relevant videos beats a heavily scanned one whose uploads are
    mostly unrelated. Ties break by a per-run hash so the same channels are not
    always first.
    """
    live = [
        (cid, info) for cid, info in state.channels.items()
        if not info.get("done") and uploads_playlist_id(cid)
    ]

    def score(item: tuple[str, dict]) -> tuple[float, str]:
        cid, info = item
        s = (info.get("rel", 0) + info.get("hits", 0) + 1) / (info.get("scanned", 0) + 10)
        return (-s, _h(f"{cid}:{offset}"))

    live.sort(key=score)
    return [cid for cid, _ in live[: max(0, k)]]


# --------------------------------------------------------------------------- #
# Relevance filter
# --------------------------------------------------------------------------- #

# "AI"/"AGI" must be upper-case (the scoped (?-i:...) group) so words like "said"
# or "ai" in other languages do not match.
_RELEVANCE_RE = re.compile(
    r"(?-i:\bAI\b)|(?-i:\bAGI\b)|artificial intelligence|machine learning|deep learning|"
    r"neural net|chat ?gpt|\bgpt-?\d|openai|anthropic|\bclaude\b|\bgemini\b|\bllms?\b|"
    r"large language model|generative|copilot|midjourney|stable diffusion|deepfake|"
    r"\bnvidia\b|\bgpus?\b|data ?cent(?:er|re)s?|superintelligence|\bsora\b",
    re.IGNORECASE,
)


def is_relevant(item: dict) -> bool:
    """True when a ``videos.list`` item's title, tags or description opening mention AI."""
    snippet = item.get("snippet") or {}
    text = " ".join((
        snippet.get("title") or "",
        " ".join(snippet.get("tags") or []),
        (snippet.get("description") or "")[:300],
    ))
    return bool(_RELEVANCE_RE.search(text))
