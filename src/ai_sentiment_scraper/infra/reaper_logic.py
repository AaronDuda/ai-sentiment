"""Self-destruct threshold evaluation (task 14.4, pure logic).

Factored out of the Reaper Lambda handler so it can be reasoned about and
tested without boto3/CDK. Implements Requirement 14.5/14.6/14.9: self-destruct
fires when EITHER the data-volume threshold (primary) OR the elapsed-days
threshold (backstop) is reached -- whichever comes first (Property 11).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

__all__ = ["ReaperDecision", "should_self_destruct"]


@dataclass(frozen=True)
class ReaperDecision:
    trigger: bool
    reason: Optional[str] = None  # "max_data_bytes" | "max_records" | "max_days" | None


def should_self_destruct(
    *,
    volume_bytes: int,
    record_count: int,
    elapsed_days: float,
    max_data_bytes: Optional[int],
    max_records: Optional[int],
    max_days: Optional[int],
) -> ReaperDecision:
    """Return whether to halt collection, and which threshold fired first.

    Data-volume thresholds are primary (checked first); the days threshold is
    the backstop. Any unset threshold is treated as not-binding.
    """
    if max_data_bytes is not None and volume_bytes >= max_data_bytes:
        return ReaperDecision(True, "max_data_bytes")
    if max_records is not None and record_count >= max_records:
        return ReaperDecision(True, "max_records")
    if max_days is not None and elapsed_days >= max_days:
        return ReaperDecision(True, "max_days")
    return ReaperDecision(False, None)
