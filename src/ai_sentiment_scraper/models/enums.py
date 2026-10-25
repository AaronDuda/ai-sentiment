"""Enumerations used across the shared schema.

All string enums so they serialize to human-readable values in JSON/CSV
output and validate cleanly through pydantic.
"""

from __future__ import annotations

from enum import Enum


class Platform(str, Enum):
    """Supported collection platforms."""

    YOUTUBE = "youtube"
    TWITTER = "twitter"
    REDDIT = "reddit"
    HACKERNEWS = "hackernews"
    LINKEDIN = "linkedin"


class DiscoveryTier(str, Enum):
    """Sampling tier that produced a record."""

    SEED = "seed"
    BROWSE = "browse"
    SNOWBALL = "snowball"


class GateStatus(str, Enum):
    """Retention outcome of the Phase 0 opinion gate for a comment."""

    KEPT = "kept"
    DROPPED_PREFILTER = "dropped_prefilter"
    DROPPED_LLM = "dropped_llm"
    ERROR = "error"


class StageDropped(str, Enum):
    """Gate stage at which a comment was dropped (null when kept)."""

    PREFILTER = "prefilter"
    LLM = "llm"


class Stance(str, Enum):
    """Opinion stance expressed toward AI / AI data centers."""

    POSITIVE = "positive"
    NEGATIVE = "negative"
    IN_BETWEEN = "in-between"


class OutputFormat(str, Enum):
    """Serialization formats the storage layer can emit."""

    JSON = "json"
    CSV = "csv"
    SQLITE = "sqlite"
