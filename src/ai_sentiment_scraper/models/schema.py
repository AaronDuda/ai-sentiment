"""Shared pydantic schema for the AI Sentiment Scraper.

These models are the normalized representation every platform adapter maps
into. Field lists, nullability, and enums follow the "Data Models" section
of the design document.

Pydantic v2 idioms are used throughout: :class:`~pydantic.BaseModel`,
``Field`` constraints (e.g. ``ge=0``), and string ``Enum`` members for
closed value sets. Cross-field ``JobConfig`` validation (date ordering, etc.)
is intentionally out of scope here; see task 2.2.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Optional

from pydantic import BaseModel, Field, model_validator

from ..config import ConfigError
from .enums import (
    DiscoveryTier,
    GateStatus,
    OutputFormat,
    Platform,
    StageDropped,
    Stance,
)


class EngagementMetrics(BaseModel):
    """Platform-agnostic engagement counters.

    Every field is nullable because not all platforms expose every metric
    (e.g. YouTube no longer surfaces public dislikes, HN has no shares).
    """

    likes: Optional[int] = None
    dislikes: Optional[int] = None
    replies: Optional[int] = None
    shares: Optional[int] = None
    views: Optional[int] = None
    score: Optional[int] = None


class EvidenceItem(BaseModel):
    """A single reason extracted from a comment by the LLM gate."""

    verbatim_span: str
    normalized_claim: str
    stance: Stance


class GateResult(BaseModel):
    """Phase 0 relevance / opinion gate output attached to each comment."""

    status: GateStatus
    # null when the comment is kept.
    stage_dropped: Optional[StageDropped] = None
    # heuristic name or LLM rationale; null when kept with no reason recorded.
    drop_reason: Optional[str] = None
    is_opinion: bool = False
    # null until/unless the LLM assigns a stance.
    stance: Optional[Stance] = None
    # empty unless is_opinion is True.
    evidence: list[EvidenceItem] = Field(default_factory=list)
    # model name + prompt version; null for comments never seen by the LLM.
    gate_model: Optional[str] = None
    gate_confidence: Optional[float] = None


class AspectSentiment(BaseModel):
    """A single (aspect, opinion-word) pair extracted in Phase 2 ABSA."""

    aspect_term: str
    aspect_category: str
    opinion_word: str
    polarity: float
    negated: bool = False
    sentence_span: str


class Analysis(BaseModel):
    """Deterministic NLP analysis block (Phases 1-2).

    Populated only for comments whose gate status is ``kept``; otherwise the
    owning :class:`Comment` leaves ``analysis`` as ``None``.
    """

    # VADER lexicon scores.
    vader_compound: float
    vader_positive: float
    vader_negative: float
    vader_neutral: float
    # Phase 2 aspect-based sentiment pairs.
    aspect_sentiments: list[AspectSentiment] = Field(default_factory=list)
    # spaCy NER tags (ORG / PRODUCT / GPE / LAW / EVENT).
    entities: list[str] = Field(default_factory=list)
    # TF-IDF/HDBSCAN (and LDA) cluster/topic memberships for this comment.
    topic_memberships: list[str] = Field(default_factory=list)


class Post(BaseModel):
    """A normalized top-level content record (video, tweet, submission, story)."""

    record_id: str
    platform: Platform
    native_id: str
    url: str
    title: Optional[str] = None
    body: Optional[str] = None
    author_name: str
    author_id: Optional[str] = None
    published_at: datetime
    collected_at: datetime
    keyword_match: list[str] = Field(default_factory=list)
    discovery_tier: DiscoveryTier
    sample_method: str
    engagement: EngagementMetrics
    comment_count: Optional[int] = None
    language: Optional[str] = None
    raw_platform_data: dict[str, Any] = Field(default_factory=dict)


class Comment(BaseModel):
    """A normalized reply/comment record associated with a :class:`Post`."""

    record_id: str
    platform: Platform
    native_id: str
    post_record_id: str
    parent_comment_id: Optional[str] = None
    # 0 denotes a top-level comment; never negative.
    depth: int = Field(ge=0)
    body: str
    author_name: str
    author_id: Optional[str] = None
    published_at: datetime
    collected_at: datetime
    engagement: EngagementMetrics
    gate: GateResult
    # populated iff gate.status == kept.
    analysis: Optional[Analysis] = None
    raw_platform_data: dict[str, Any] = Field(default_factory=dict)


class JobConfig(BaseModel):
    """Configuration describing a single collection job (Requirement 4.1).

    Validation enforced here, so an invalid job never begins collection
    (Requirement 4.9):

    * ``max_posts_per_keyword``, ``max_comments_per_post``, ``comment_depth``,
      and ``max_searches`` must be non-negative integers -- enforced by the
      ``Field(ge=0)`` constraints below.
    * ``output_formats`` must be a subset of ``{json, csv, sqlite}`` and
      ``platforms`` a subset of the platform enum -- enforced by the
      ``list[OutputFormat]`` / ``list[Platform]`` field types, which reject any
      value outside the enum during parsing.
    * ``date_from`` must be less than or equal to ``date_to`` -- a cross-field
      rule that pydantic cannot express as a single-field constraint, so it is
      checked by :meth:`_validate_date_range` below.

    All constraint violations surface as a :class:`ConfigError` (reused from
    the config loader so configuration errors are reported consistently) that
    names the invalid field, allowing the orchestrator to abort before any
    collection call is issued.
    """

    keywords: list[str] = Field(default_factory=list)
    platforms: list[Platform] = Field(default_factory=list)
    max_posts_per_keyword: int = Field(ge=0)
    max_comments_per_post: int = Field(ge=0)
    comment_depth: int = Field(ge=0)
    max_searches: int = Field(ge=0)
    date_from: Optional[date] = None
    date_to: Optional[date] = None
    language_filter: Optional[str] = None
    output_formats: list[OutputFormat] = Field(default_factory=list)
    output_dir: str

    @model_validator(mode="after")
    def _validate_date_range(self) -> "JobConfig":
        """Reject an inverted date range (Requirement 4.9).

        When both bounds are supplied, ``date_from`` must not be later than
        ``date_to``. A ``None`` on either side means that bound is open, so
        there is no ordering to enforce (Requirement 4.11). Raising here, from
        an ``after`` model validator, guarantees the error fires only once the
        individual fields have already parsed as dates.
        """
        if (
            self.date_from is not None
            and self.date_to is not None
            and self.date_from > self.date_to
        ):
            raise ConfigError(
                "Invalid JobConfig date range: 'date_from' "
                f"({self.date_from.isoformat()}) must be less than or equal to "
                f"'date_to' ({self.date_to.isoformat()})."
            )
        return self
