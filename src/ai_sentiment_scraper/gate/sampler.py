"""Stage 3 of the Phase 0 opinion gate: human-review sampler (task 11.3).

Stage 3 does not make gate decisions. It selects a representative sample of
decisions already made by Stages 1 and 2 so a human can label them and measure
the gate''s precision/recall over time (Requirement 6.6). The sample is
*stratified* across the ``gate.status`` outcomes (kept / dropped_prefilter /
dropped_llm) and across platform, so no single outcome or platform dominates
the review set.

Determinism: selection is seeded so the same batch + seed yields the same
sample, keeping the pipeline reproducible.
"""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Iterable, Optional

from ..models import Comment

__all__ = ["ReviewSample", "build_review_sample", "DEFAULT_SAMPLE_SIZE"]

#: Minimum decisions to sample when enough exist (Requirement 6.6); when fewer
#: than this many comments exist, all of them are sampled.
DEFAULT_SAMPLE_SIZE = 100


@dataclass
class ReviewSample:
    """A stratified sample of gate decisions for human labeling (Req 6.6)."""

    comments: list[Comment] = field(default_factory=list)
    #: Count sampled per (status, platform) stratum, for transparency.
    stratum_counts: dict[str, int] = field(default_factory=dict)

    @property
    def size(self) -> int:
        return len(self.comments)


def _stratum_key(comment: Comment) -> str:
    """Stratify by gate status + platform."""
    status = comment.gate.status.value if comment.gate else "unknown"
    return f"{status}|{comment.platform.value}"


def build_review_sample(
    comments: Iterable[Comment],
    *,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    seed: int = 0,
) -> ReviewSample:
    """Build a stratified random sample of gate decisions for human review.

    Partitions comments by (gate.status, platform), then draws proportionally
    from each stratum so the sample spans every outcome and platform present.
    When the batch has fewer than ``sample_size`` comments, all are returned.
    Selection is seeded for reproducibility (Requirement 6.6).
    """
    pool = list(comments)
    if sample_size <= 0:
        return ReviewSample()
    if len(pool) <= sample_size:
        counts: dict[str, int] = defaultdict(int)
        for c in pool:
            counts[_stratum_key(c)] += 1
        return ReviewSample(comments=pool, stratum_counts=dict(counts))

    rng = random.Random(seed)
    strata: dict[str, list[Comment]] = defaultdict(list)
    for c in pool:
        strata[_stratum_key(c)].append(c)

    # Deterministic stratum order; shuffle within each stratum by seed.
    ordered = sorted(strata.items())
    for _key, items in ordered:
        rng.shuffle(items)

    # Proportional allocation across strata, at least 1 per non-empty stratum.
    total = len(pool)
    selected: list[Comment] = []
    chosen_counts: dict[str, int] = {}
    for key, items in ordered:
        share = max(1, round(sample_size * len(items) / total))
        take = min(share, len(items))
        selected.extend(items[:take])
        chosen_counts[key] = take

    # Trim or top up to hit sample_size exactly, deterministically.
    if len(selected) > sample_size:
        selected = selected[:sample_size]
    elif len(selected) < sample_size:
        remaining = [c for key, items in ordered for c in items[chosen_counts.get(key, 0):]]
        rng.shuffle(remaining)
        selected.extend(remaining[: sample_size - len(selected)])

    recomputed: dict[str, int] = defaultdict(int)
    for c in selected:
        recomputed[_stratum_key(c)] += 1
    return ReviewSample(comments=selected, stratum_counts=dict(recomputed))
