"""Analysis pipeline orchestration (Phases 1-2 over kept comments).

Ties Phase 1 topic discovery and Phase 2 sentiment scoring together and
enforces the invariant that a comment carries an ``analysis`` block if and only
if its gate status is ``kept`` (Requirement 7.1, 7.2, 7.3 / Property 9).
"""

from __future__ import annotations

from typing import Iterable

from ..models import Analysis, Comment, GateStatus
from .sentiment import score_vader, score_afinn, extract_aspect_sentiments
from .topics import discover_topics, extract_entities

__all__ = ["analyze_comments", "run_analysis_pipeline"]


def analyze_comments(comments: Iterable[Comment], *, nlp=None) -> None:
    """Populate each kept comment''s ``analysis`` block in place (Phase 2).

    Only comments with ``gate.status == KEPT`` are analyzed; all others are left
    with ``analysis = None`` (Requirement 7.2 / Property 9). Uses VADER + AFINN
    and spaCy ABSA (lazy-imported). Mutates the comments in place.
    """
    for c in comments:
        if c.gate is None or c.gate.status is not GateStatus.KEPT:
            c.analysis = None
            continue
        v = score_vader(c.body)
        aspects = extract_aspect_sentiments(c.body, nlp=nlp)
        entities = extract_entities(c.body, nlp=nlp)
        c.analysis = Analysis(
            vader_compound=v.compound, vader_positive=v.positive,
            vader_negative=v.negative, vader_neutral=v.neutral,
            aspect_sentiments=aspects, entities=entities, topic_memberships=[],
        )


def run_analysis_pipeline(comments: Iterable[Comment], *, nlp=None):
    """Run Phase 1 (topics) + Phase 2 (sentiment) over kept comments.

    Returns the list of discovered :class:`TopicBucket`; comment ``analysis``
    blocks are set in place. Topic memberships are back-filled onto each
    comment from the buckets it appears in.
    """
    comments = list(comments)
    analyze_comments(comments, nlp=nlp)
    buckets = discover_topics(comments)
    membership: dict[str, list[str]] = {}
    for b in buckets:
        for cid in b.comment_ids:
            membership.setdefault(cid, []).append(b.bucket_id)
    for c in comments:
        if c.analysis is not None and c.record_id in membership:
            c.analysis.topic_memberships = membership[c.record_id]
    return buckets
