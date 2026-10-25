"""Gate Report + non-destructive retention (task 11.4).

The Phase 0 gate never deletes a comment: every collected comment is retained
and tagged with a ``gate.status`` (kept / dropped_prefilter / dropped_llm /
error) (Requirement 6.7, Property 8). Retention is therefore *data*: this module
runs the full gate over a batch, keeps every comment, and produces a
:class:`GateReport` summarizing kept-vs-dropped rates segmented by platform,
subreddit/channel, discovery_tier, and sample_method (Requirement 6.8).

To segment drop rates by platform / discovery_tier / sample_method, a comment
must be associated with its parent post (which carries that metadata). The gate
operates on :class:`~ai_sentiment_scraper.sampling.CollectedPost` groups so each
comment''s post context is available.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Iterable, Optional

from ..models import Comment, GateStatus, Post
from ..sampling import CollectedPost
from .llm import GateLLMProvider, classify_comment
from .prefilter import apply_prefilter

__all__ = ["GateReport", "run_gate_over_batch"]


def _channel(post: Post) -> str:
    """Best-effort subreddit/channel label from a post''s raw platform data."""
    raw = post.raw_platform_data or {}
    for key in ("subreddit", "channel", "channel_id", "channelTitle"):
        val = raw.get(key) if isinstance(raw, dict) else None
        if val:
            return str(val)
    return "(none)"


@dataclass
class GateReport:
    """Per-job retention report (Requirement 6.8). All comments are retained."""

    total: int = 0
    kept: int = 0
    dropped_prefilter: int = 0
    dropped_llm: int = 0
    error: int = 0
    #: status -> count (the breakdown by stage_dropped is implicit in the names)
    by_status: dict[str, int] = field(default_factory=dict)
    #: drop-rate segments: each maps a segment value -> {"total","dropped","rate"}
    by_platform: dict[str, dict] = field(default_factory=dict)
    by_channel: dict[str, dict] = field(default_factory=dict)
    by_discovery_tier: dict[str, dict] = field(default_factory=dict)
    by_sample_method: dict[str, dict] = field(default_factory=dict)
    #: drop_reason -> frequency (prefilter heuristic names + llm/error markers)
    drop_reason_frequency: dict[str, int] = field(default_factory=dict)

    @property
    def kept_rate(self) -> float:
        return self.kept / self.total if self.total else 0.0

    @property
    def dropped_rate(self) -> float:
        return (self.total - self.kept) / self.total if self.total else 0.0


def _seg(acc: dict[str, dict], key: str, dropped: bool) -> None:
    bucket = acc.setdefault(key, {"total": 0, "dropped": 0, "rate": 0.0})
    bucket["total"] += 1
    if dropped:
        bucket["dropped"] += 1
    bucket["rate"] = bucket["dropped"] / bucket["total"]


def run_gate_over_batch(
    groups: Iterable[CollectedPost],
    provider: GateLLMProvider,
    *,
    max_attempts: int = 3,
) -> tuple[list[CollectedPost], GateReport]:
    """Run the full gate (Stage 1 + Stage 2) over a batch, retaining everything.

    For every comment: apply the deterministic pre-filter; survivors go to the
    LLM classifier. Each comment''s ``gate`` is set in place (nothing dropped),
    and a :class:`GateReport` accumulates kept/dropped counts segmented by
    platform, subreddit/channel, discovery_tier, and sample_method, plus a
    drop-reason frequency table (Requirements 6.7, 6.8, Property 8).
    """
    report = GateReport()
    status_counter: Counter = Counter()
    reason_counter: Counter = Counter()
    out: list[CollectedPost] = []

    for group in groups:
        post = group.post
        platform = post.platform.value
        channel = _channel(post)
        tier = post.discovery_tier.value
        method = post.sample_method

        new_comments: list[Comment] = []
        for comment in group.comments:
            result = apply_prefilter(comment)
            if result is None:
                result = classify_comment(comment, provider, max_attempts=max_attempts)

            # Retain the comment with its gate decision set in place.
            comment.gate = result
            new_comments.append(comment)

            dropped = result.status is not GateStatus.KEPT
            report.total += 1
            status_counter[result.status.value] += 1
            if result.status is GateStatus.KEPT:
                report.kept += 1
            elif result.status is GateStatus.DROPPED_PREFILTER:
                report.dropped_prefilter += 1
            elif result.status is GateStatus.DROPPED_LLM:
                report.dropped_llm += 1
            elif result.status is GateStatus.ERROR:
                report.error += 1

            if result.drop_reason:
                reason_counter[result.drop_reason] += 1
            elif dropped:
                reason_counter[result.status.value] += 1

            _seg(report.by_platform, platform, dropped)
            _seg(report.by_channel, channel, dropped)
            _seg(report.by_discovery_tier, tier, dropped)
            _seg(report.by_sample_method, method, dropped)

        out.append(CollectedPost(post=post, comments=new_comments))

    report.by_status = dict(status_counter)
    report.drop_reason_frequency = dict(reason_counter)
    return out, report
