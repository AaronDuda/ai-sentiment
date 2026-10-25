"""Platform-agnostic mapping of raw platform objects into the shared schema.

This module sits one level above :mod:`identity` and :mod:`cleaning`: those
provide the field-level primitives (timestamp normalization, ``record_id``
generation, body sanitization), and this module assembles them into fully
validated :class:`~ai_sentiment_scraper.models.Post` and
:class:`~ai_sentiment_scraper.models.Comment` records.

Adapter-agnostic contract
--------------------------
Each platform adapter (YouTube, Reddit, HN, X, ...) knows how to pull fields
out of its own API responses, but the *normalization* step that turns those
extracted fields into a validated model is identical across platforms. To keep
that step generic, adapters populate a small intermediate shape -- :class:`RawPost`
and :class:`RawComment` (``TypedDict``) -- and hand it to :func:`map_post` /
:func:`map_comment`. This module performs **no** platform-specific extraction;
that lives in the adapter layer (task group 6). Here we only:

* standardize field names into the shared schema,
* normalize timestamps via :func:`~.identity.to_iso8601_utc`,
* build ``record_id`` via :func:`~.identity.make_record_id`,
* sanitize body text via :func:`~.cleaning.clean_body` (strip markup + redact PII),
* retain the untouched original response in ``raw_platform_data`` (Requirement 3.5),
* link a ``Comment`` to its parent ``Post`` via ``post_record_id`` (Requirement 3.6),
* default ``depth`` to ``0`` for top-level comments (Requirement 3.7).

Sampling placeholders
----------------------
``discovery_tier``, ``sample_method``, and ``keyword_match`` are properties of
*how a record was discovered*, which the sampling layer (task group 8) owns.
The mappers accept them as arguments with sensible defaults
(``discovery_tier="browse"``, ``sample_method="unknown"``, ``keyword_match=[]``)
so normalization can run before sampling is wired. ``browse`` is the neutral
default because a browse-tier record legitimately carries an empty
``keyword_match`` (Requirement 2.10 / 11.6); a ``seed`` default would require a
non-empty match to stay traceable.

Skip-on-unmappable
------------------
A raw object missing a schema-required field (``native_id``, timestamps, body,
author, ...) or otherwise failing pydantic validation does **not** raise. The
single-object mappers log a warning identifying the object and return ``None``;
the batch mappers drop such objects and keep going, so one bad record never
aborts a batch (Requirement 3.8, mirrored by the design's error-handling table:
"Malformed JSON from API -> log warning, skip record, continue pipeline").
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Iterable, Optional, TypedDict

from loguru import logger

from ..models import (
    Comment,
    DiscoveryTier,
    EngagementMetrics,
    GateResult,
    GateStatus,
    Platform,
    Post,
)
from .cleaning import clean_body
from .identity import make_record_id, to_iso8601_utc

__all__ = [
    "RawPost",
    "RawComment",
    "map_post",
    "map_comment",
    "map_posts",
    "map_comments",
]


# ---------------------------------------------------------------------------
# Adapter-agnostic raw-record contract
# ---------------------------------------------------------------------------


class RawPost(TypedDict, total=False):
    """The shape a platform adapter populates for a top-level content record.

    Only ``native_id``, ``url``, ``published_at``, and ``author_name`` are
    required; everything else is optional and falls back to a schema default.
    ``raw`` carries the untouched original API response so it can be preserved
    verbatim in ``Post.raw_platform_data`` (Requirement 3.5). ``engagement`` is
    a plain dict of the :class:`~ai_sentiment_scraper.models.EngagementMetrics`
    counters (any subset; missing counters stay ``None``).

    Timestamp fields accept any type :func:`~.identity.to_iso8601_utc` handles
    (``datetime`` / ISO string / epoch seconds). ``collected_at`` may be omitted,
    in which case the current UTC time is used.
    """

    native_id: str | int
    url: str
    title: Optional[str]
    body: Optional[str]
    author_name: str
    author_id: Optional[str]
    published_at: datetime | str | int | float
    collected_at: datetime | str | int | float
    engagement: dict[str, Any]
    comment_count: Optional[int]
    language: Optional[str]
    raw: dict[str, Any]


class RawComment(TypedDict, total=False):
    """The shape a platform adapter populates for a reply/comment record.

    Required fields are ``native_id``, ``body``, ``author_name``, and
    ``published_at``. ``parent_comment_id`` and ``depth`` describe the thread
    position; ``depth`` defaults to ``0`` (top-level) when omitted. The parent
    ``Post`` is supplied separately to :func:`map_comment` so ``post_record_id``
    can be linked to it (Requirement 3.6), so it is not part of this shape.
    """

    native_id: str | int
    parent_comment_id: Optional[str]
    depth: int
    body: Optional[str]
    author_name: str
    author_id: Optional[str]
    published_at: datetime | str | int | float
    collected_at: datetime | str | int | float
    engagement: dict[str, Any]
    raw: dict[str, Any]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _now_utc_iso() -> str:
    """Return the current time as a canonical ISO 8601 UTC string."""
    return to_iso8601_utc(datetime.now(timezone.utc))


def _build_engagement(raw_engagement: Any) -> EngagementMetrics:
    """Build :class:`EngagementMetrics` from an adapter-supplied mapping.

    A missing or non-mapping value yields an all-``None`` metrics object; only
    the recognized counter keys are read, so stray keys are ignored.
    """
    if not isinstance(raw_engagement, dict):
        return EngagementMetrics()
    allowed = {"likes", "dislikes", "replies", "shares", "views", "score"}
    fields = {k: v for k, v in raw_engagement.items() if k in allowed}
    return EngagementMetrics(**fields)


def _identify(raw: Any, native_id: Any) -> str:
    """Produce a short, log-safe identifier for an unmappable raw object.

    Prefers the native id when present; otherwise falls back to a truncated
    ``repr`` so the warning still points at the offending object without
    dumping an entire API payload into the log.
    """
    if native_id not in (None, ""):
        return f"native_id={native_id!r}"
    text = repr(raw)
    if len(text) > 120:
        text = text[:117] + "..."
    return text


# ---------------------------------------------------------------------------
# Single-object mappers
# ---------------------------------------------------------------------------


def map_post(
    raw: RawPost | dict[str, Any],
    platform: Platform | str,
    *,
    discovery_tier: DiscoveryTier | str = DiscoveryTier.BROWSE,
    sample_method: str = "unknown",
    keyword_match: Optional[list[str]] = None,
) -> Optional[Post]:
    """Map a single raw post into a validated :class:`Post`, or ``None``.

    The ``record_id`` is ``"{platform}_{native_id}"``; ``body`` is run through
    :func:`clean_body` (markup stripped, PII redacted); timestamps are
    normalized to ISO 8601 UTC; and the untouched original is preserved in
    ``raw_platform_data`` (Requirement 3.5). ``discovery_tier``,
    ``sample_method``, and ``keyword_match`` are sampling placeholders the
    sampling layer overrides later.

    On any missing required field or validation failure the object is skipped:
    a warning identifying it is logged and ``None`` is returned (Requirement
    3.8). The caller continues with the next object.
    """
    native_id = raw.get("native_id")
    try:
        if native_id in (None, ""):
            raise ValueError("missing required field 'native_id'")

        collected_at = raw.get("collected_at")
        post = Post(
            record_id=make_record_id(platform, native_id),
            platform=platform,
            native_id=str(native_id),
            url=raw["url"],
            title=raw.get("title"),
            body=clean_body(raw.get("body")),
            author_name=raw["author_name"],
            author_id=raw.get("author_id"),
            published_at=to_iso8601_utc(raw["published_at"]),
            collected_at=(
                to_iso8601_utc(collected_at)
                if collected_at is not None
                else _now_utc_iso()
            ),
            keyword_match=list(keyword_match) if keyword_match else [],
            discovery_tier=discovery_tier,
            sample_method=sample_method,
            engagement=_build_engagement(raw.get("engagement")),
            comment_count=raw.get("comment_count"),
            language=raw.get("language"),
            raw_platform_data=dict(raw.get("raw") or {}),
        )
    except Exception as exc:  # noqa: BLE001 - skip-and-continue by design
        logger.warning(
            "Skipping unmappable post ({identifier}) on platform {platform}: {error}",
            identifier=_identify(raw, native_id),
            platform=platform.value if isinstance(platform, Platform) else platform,
            error=exc,
        )
        return None
    return post


def map_comment(
    raw: RawComment | dict[str, Any],
    platform: Platform | str,
    parent_post: Post,
    *,
    gate: Optional[GateResult] = None,
) -> Optional[Comment]:
    """Map a single raw comment into a validated :class:`Comment`, or ``None``.

    ``post_record_id`` is linked to ``parent_post.record_id`` (Requirement 3.6)
    and ``platform`` is taken from the argument so the comment always matches
    its post's platform. ``depth`` defaults to ``0`` (top-level) when the raw
    object omits it (Requirement 3.7); ``body`` is sanitized via
    :func:`clean_body`; and the original response is retained in
    ``raw_platform_data`` (Requirement 3.5).

    A :class:`GateResult` is required by the schema; since the Phase 0 gate has
    not run at normalization time, a placeholder ``error`` status (meaning
    "retained, not yet gated") is attached unless the caller supplies one. The
    gate layer (task group 11) replaces it with the real decision.

    On missing required fields or validation failure the object is skipped with
    a warning and ``None`` is returned (Requirement 3.8).
    """
    native_id = raw.get("native_id")
    try:
        if native_id in (None, ""):
            raise ValueError("missing required field 'native_id'")

        collected_at = raw.get("collected_at")
        comment = Comment(
            record_id=make_record_id(platform, native_id),
            platform=platform,
            native_id=str(native_id),
            post_record_id=parent_post.record_id,
            parent_comment_id=raw.get("parent_comment_id"),
            depth=raw.get("depth", 0),
            body=clean_body(raw.get("body")) or "",
            author_name=raw["author_name"],
            author_id=raw.get("author_id"),
            published_at=to_iso8601_utc(raw["published_at"]),
            collected_at=(
                to_iso8601_utc(collected_at)
                if collected_at is not None
                else _now_utc_iso()
            ),
            engagement=_build_engagement(raw.get("engagement")),
            gate=gate if gate is not None else GateResult(status=GateStatus.ERROR),
            raw_platform_data=dict(raw.get("raw") or {}),
        )
    except Exception as exc:  # noqa: BLE001 - skip-and-continue by design
        logger.warning(
            "Skipping unmappable comment ({identifier}) on platform {platform} "
            "under post {post}: {error}",
            identifier=_identify(raw, native_id),
            platform=platform.value if isinstance(platform, Platform) else platform,
            post=parent_post.record_id,
            error=exc,
        )
        return None
    return comment


# ---------------------------------------------------------------------------
# Batch mappers (skip-on-unmappable across a list)
# ---------------------------------------------------------------------------


def map_posts(
    raws: Iterable[RawPost | dict[str, Any]],
    platform: Platform | str,
    *,
    discovery_tier: DiscoveryTier | str = DiscoveryTier.BROWSE,
    sample_method: str = "unknown",
    keyword_match: Optional[list[str]] = None,
) -> list[Post]:
    """Map a sequence of raw posts, dropping any that cannot be mapped.

    Applies :func:`map_post` to each item and omits the ``None`` results, so a
    single malformed object never aborts the batch (Requirement 3.8). Each skip
    is logged by :func:`map_post`.
    """
    mapped: list[Post] = []
    for raw in raws:
        post = map_post(
            raw,
            platform,
            discovery_tier=discovery_tier,
            sample_method=sample_method,
            keyword_match=keyword_match,
        )
        if post is not None:
            mapped.append(post)
    return mapped


def map_comments(
    raws: Iterable[RawComment | dict[str, Any]],
    platform: Platform | str,
    parent_post: Post,
    *,
    gate: Optional[GateResult] = None,
) -> list[Comment]:
    """Map a sequence of raw comments under one parent post, dropping failures.

    Applies :func:`map_comment` to each item -- linking every result to
    ``parent_post`` (Requirement 3.6) -- and omits the ``None`` results so one
    malformed comment never aborts the batch (Requirement 3.8). Each skip is
    logged by :func:`map_comment`.
    """
    mapped: list[Comment] = []
    for raw in raws:
        comment = map_comment(raw, platform, parent_post, gate=gate)
        if comment is not None:
            mapped.append(comment)
    return mapped
