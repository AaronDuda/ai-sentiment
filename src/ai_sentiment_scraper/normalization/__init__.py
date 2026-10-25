"""Normalization layer.

Maps raw platform objects into the shared Post / Comment schema:
standardizes field names, normalizes timestamps to ISO 8601 UTC,
strips HTML/markdown, redacts PII, and assigns record_id values.
"""

from .identity import make_record_id, to_iso8601_utc
from .cleaning import (
    EMAIL_PLACEHOLDER,
    PHONE_PLACEHOLDER,
    clean_body,
    redact_pii,
    strip_html,
    strip_markdown,
    strip_markup,
)
from .mapping import (
    RawComment,
    RawPost,
    map_comment,
    map_comments,
    map_post,
    map_posts,
)

__all__ = [
    # identity
    "make_record_id",
    "to_iso8601_utc",
    # cleaning
    "EMAIL_PLACEHOLDER",
    "PHONE_PLACEHOLDER",
    "clean_body",
    "redact_pii",
    "strip_html",
    "strip_markdown",
    "strip_markup",
    # mapping
    "RawPost",
    "RawComment",
    "map_post",
    "map_comment",
    "map_posts",
    "map_comments",
]
