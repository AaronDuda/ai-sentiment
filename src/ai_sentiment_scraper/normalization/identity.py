"""Timestamp normalization and record_id generation utilities.

These are the lowest-level normalization helpers used by the platform
adapters when mapping raw objects into the shared schema:

* :func:`to_iso8601_utc` converts the many timestamp shapes platforms
  hand us (``datetime`` objects, ISO 8601 / RFC 3339 strings, and Unix
  epoch seconds as ``int`` / ``float`` / ``str``) into a single canonical
  ISO 8601 UTC string ending in ``Z``.
* :func:`make_record_id` builds the globally unique ``"{platform}_{native_id}"``
  identifier from a :class:`~ai_sentiment_scraper.models.Platform` (or raw
  string) and a native id.

Requirements: 3.2 (ISO 8601 UTC timestamps), 3.3 (record_id format).
"""

from __future__ import annotations

from datetime import datetime, timezone

from ..models import Platform

__all__ = ["to_iso8601_utc", "make_record_id"]


def to_iso8601_utc(value: datetime | str | int | float) -> str:
    """Normalize a platform timestamp to a canonical ISO 8601 UTC string.

    The returned string always ends in ``Z`` and is expressed in UTC,
    matching the ``YYYY-MM-DDThh:mm:ss(.ffffff)?Z`` shape expected by the
    design's Property 2 (timestamp validity).

    Accepted inputs:

    * ``datetime`` -- naive datetimes are **assumed to be UTC** (platforms
      that hand back naive values report in UTC); tz-aware datetimes are
      converted to UTC.
    * ``int`` / ``float`` -- treated as Unix epoch **seconds** (Hacker News
      and Reddit report ``created_utc`` this way).
    * ``str`` -- either an all-digits (optionally signed / fractional) epoch
      seconds value, or an ISO 8601 / RFC 3339 string. A trailing ``Z`` is
      accepted. Strings with an explicit offset are converted to UTC;
      strings with no offset are assumed to be UTC.

    Args:
        value: The platform-specific timestamp to normalize.

    Returns:
        A canonical ISO 8601 UTC string ending in ``Z``.

    Raises:
        TypeError: If ``value`` is not a supported type.
        ValueError: If a string cannot be parsed as epoch or ISO 8601.
    """
    if isinstance(value, bool):  # bool is an int subclass; reject it explicitly
        raise TypeError(f"Unsupported timestamp type: {type(value).__name__}")

    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, (int, float)):
        dt = datetime.fromtimestamp(value, tz=timezone.utc)
    elif isinstance(value, str):
        dt = _parse_str(value)
    else:
        raise TypeError(f"Unsupported timestamp type: {type(value).__name__}")

    # Naive -> assume UTC; aware -> convert to UTC.
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)

    return _format(dt)


def _parse_str(value: str) -> datetime:
    """Parse a string timestamp as epoch seconds or an ISO 8601 string."""
    s = value.strip()
    if not s:
        raise ValueError("Cannot parse empty timestamp string")

    # Epoch seconds expressed as a string, e.g. "1700000000" or "1700000000.5".
    if _looks_like_epoch(s):
        return datetime.fromtimestamp(float(s), tz=timezone.utc)

    # ISO 8601 / RFC 3339. datetime.fromisoformat does not accept a trailing
    # 'Z' before Python 3.11; normalize it to +00:00 for portability.
    iso = s
    if iso.endswith(("Z", "z")):
        iso = iso[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(iso)
    except ValueError as exc:
        raise ValueError(f"Cannot parse timestamp string: {value!r}") from exc


def _looks_like_epoch(s: str) -> bool:
    """Return True if the string is a bare (optionally signed/fractional) number.

    An ISO 8601 timestamp always contains a ``-`` separating date components
    (after any leading sign) or a ``T``/``:``; a bare epoch value does not.
    """
    body = s[1:] if s[:1] in "+-" else s
    if not body:
        return False
    if body.count(".") > 1:
        return False
    return body.replace(".", "", 1).isdigit()


def _format(dt: datetime) -> str:
    """Render a UTC-aware datetime as an ISO 8601 string ending in 'Z'.

    Drops microseconds when zero so the output stays compact, matching the
    optional ``(.ffffff)?`` fraction in Property 2's regex.
    """
    if dt.microsecond:
        return dt.strftime("%Y-%m-%dT%H:%M:%S.%f") + "Z"
    return dt.strftime("%Y-%m-%dT%H:%M:%S") + "Z"


def make_record_id(platform: Platform | str, native_id: str | int) -> str:
    """Build a globally unique record id as ``"{platform}_{native_id}"``.

    Args:
        platform: A :class:`~ai_sentiment_scraper.models.Platform` enum member
            or its string value (e.g. ``"youtube"``).
        native_id: The platform's native identifier for the record.

    Returns:
        The ``"{platform_value}_{native_id}"`` record id.
    """
    platform_value = platform.value if isinstance(platform, Platform) else str(platform)
    return f"{platform_value}_{native_id}"
