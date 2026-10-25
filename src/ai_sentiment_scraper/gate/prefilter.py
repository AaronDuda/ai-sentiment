"""Stage 1 of the Phase 0 opinion gate: deterministic pre-filter.

A cheap, LLM-free, fully deterministic first pass that drops obvious noise
before any comment reaches the (expensive) Stage 2 LLM classifier. Because the
pipeline must be reproducible, every decision here is a pure function of the
comment body text: the same input always yields the same outcome, and nothing
in this module performs I/O or calls a model.

Authoritative drop conditions (Requirement 6.1). A comment is dropped when it
matches *at least one* of the following observable conditions, checked in this
order:

1. ``too_short`` -- the body, after trimming surrounding whitespace, is fewer
   than 3 characters long.
2. ``no_alpha`` -- the body contains no alphabetic character at all (e.g. it is
   only digits, punctuation, or emoji).
3. ``url_or_mention_only`` -- the body, split on whitespace, consists *solely*
   of URL tokens and/or ``@``-mention tokens, with at least one such token and
   no other words. A comment that mixes a URL/mention with a real word (e.g.
   ``"check https://x.com out"``) passes, because it carries words of its own.

When a comment is dropped, Stage 1 records the stable identifier of the first
condition that fired in ``GateResult.drop_reason`` (Requirement 6.2) and sets
``status = dropped_prefilter`` with ``stage_dropped = prefilter``. When a
comment survives Stage 1 the gate is intentionally *not* finalized here: the
caller forwards it to Stage 2, which decides kept vs. dropped_llm.

Edge-case notes:

* The three checks are ordered so the cheapest/most general fires first. A
  2-character comment is always ``too_short`` even if it would also match a
  later rule. ``"123 456"`` is ``no_alpha`` (digits only). ``"@user"`` and
  ``"https://example.com"`` are ``url_or_mention_only``.
* ``too_short`` measures the *trimmed* length, so ``"  a  "`` (one real
  character) is too short while ``"abc"`` is not.
* ``no_alpha`` uses :meth:`str.isalpha` per character, so any Unicode letter
  (not just ASCII) counts as alphabetic.
"""

from __future__ import annotations

import re
from enum import Enum
from typing import Optional

from ..models import Comment, GateResult, GateStatus, StageDropped

__all__ = ["PrefilterReason", "evaluate_prefilter", "apply_prefilter"]

# Minimum trimmed body length (characters) a comment must have to survive the
# ``too_short`` check. Fewer than this many characters is dropped.
_MIN_LENGTH = 3

# A URL token: http(s):// scheme or a bare www. host. Anchored to the whole
# token so partial matches inside a longer word do not count. Case-insensitive.
_URL_RE = re.compile(r"^(?:https?://|www\.)\S+$", re.IGNORECASE)

# An @-mention token: a leading @ followed by one or more handle characters
# (letters, digits, underscore, dot, or hyphen as commonly allowed by handles).
_MENTION_RE = re.compile(r"^@[\w.\-]+$")


class PrefilterReason(str, Enum):
    """Stable identifier of the Stage 1 heuristic that dropped a comment.

    The string values are deliberately stable and human-readable: they are
    written verbatim into ``GateResult.drop_reason`` and surface in the gate
    report's drop-reason frequency table (Requirement 6.8), so they must not
    change casually.
    """

    #: Trimmed body length is fewer than ``_MIN_LENGTH`` characters.
    TOO_SHORT = "too_short"
    #: Body contains no alphabetic character.
    NO_ALPHA = "no_alpha"
    #: Body is solely URL(s) and/or @-mention(s), no other words.
    URL_OR_MENTION_ONLY = "url_or_mention_only"


def _is_url_or_mention(token: str) -> bool:
    """Return True if a single whitespace-delimited token is a URL or mention."""
    return bool(_URL_RE.match(token) or _MENTION_RE.match(token))


def evaluate_prefilter(body: str) -> Optional[PrefilterReason]:
    """Evaluate the Stage 1 heuristics against a comment body.

    This is the pure predicate at the heart of Stage 1. It is deterministic
    (same ``body`` -> same result) and performs no I/O.

    Args:
        body: The (already normalized) comment body text.

    Returns:
        The first :class:`PrefilterReason` that matches, with checks evaluated
        in the order ``TOO_SHORT`` -> ``NO_ALPHA`` -> ``URL_OR_MENTION_ONLY``;
        or ``None`` when the comment passes Stage 1 and should proceed to the
        Stage 2 LLM gate.
    """
    trimmed = body.strip()

    # 1. too_short: fewer than _MIN_LENGTH characters after trimming.
    if len(trimmed) < _MIN_LENGTH:
        return PrefilterReason.TOO_SHORT

    # 2. no_alpha: not a single alphabetic character anywhere.
    if not any(ch.isalpha() for ch in trimmed):
        return PrefilterReason.NO_ALPHA

    # 3. url_or_mention_only: every whitespace token is a URL or @-mention,
    #    and there is at least one token (guaranteed since trimmed is non-empty).
    tokens = trimmed.split()
    if tokens and all(_is_url_or_mention(tok) for tok in tokens):
        return PrefilterReason.URL_OR_MENTION_ONLY

    # Survived Stage 1.
    return None


def apply_prefilter(comment: Comment) -> Optional[GateResult]:
    """Apply Stage 1 to a comment and build a drop :class:`GateResult`, if any.

    Contract:

    * If a heuristic fires, return a finalized drop ``GateResult`` with
      ``status = DROPPED_PREFILTER``, ``stage_dropped = PREFILTER``,
      ``drop_reason`` set to the fired :class:`PrefilterReason` value, and
      ``is_opinion = False`` (Requirement 6.2).
    * If the comment survives Stage 1, return ``None``. ``None`` means
      "survived the pre-filter, forward to Stage 2" -- Stage 1 deliberately
      does *not* finalize the comment as ``kept``; that is the LLM stage's job.

    Args:
        comment: The comment whose ``body`` is evaluated.

    Returns:
        A drop :class:`GateResult` when a heuristic fires, otherwise ``None``.
    """
    reason = evaluate_prefilter(comment.body)
    if reason is None:
        return None

    return GateResult(
        status=GateStatus.DROPPED_PREFILTER,
        stage_dropped=StageDropped.PREFILTER,
        drop_reason=reason.value,
        is_opinion=False,
    )
