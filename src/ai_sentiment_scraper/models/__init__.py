"""Shared pydantic data models for the normalized schema.

Defines Post, Comment, EngagementMetrics, EvidenceItem, GateResult,
Analysis, and JobConfig along with their enums and validation rules.
"""

from .enums import (
    DiscoveryTier,
    GateStatus,
    OutputFormat,
    Platform,
    StageDropped,
    Stance,
)
from .schema import (
    Analysis,
    AspectSentiment,
    Comment,
    EngagementMetrics,
    EvidenceItem,
    GateResult,
    JobConfig,
    Post,
)

__all__ = [
    # enums
    "DiscoveryTier",
    "GateStatus",
    "OutputFormat",
    "Platform",
    "StageDropped",
    "Stance",
    # models
    "Analysis",
    "AspectSentiment",
    "Comment",
    "EngagementMetrics",
    "EvidenceItem",
    "GateResult",
    "JobConfig",
    "Post",
]
