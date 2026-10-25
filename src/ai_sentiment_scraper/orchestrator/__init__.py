"""Orchestrator.

Reads JobConfig, dispatches work to enabled adapters, enforces caps,
rate limits, retry/back-off, and graceful degradation, and coordinates
output writing.

Task 9.1 provides the JobConfig-driven fan-out + aggregate caps enforcement
entry point :func:`run_job` (see :mod:`.runner`). Later tasks layer rate
limiting (9.2), retry/degradation (9.3), and referential-integrity / orphan
reporting (9.4) onto the same seams.
"""

from .integrity import IntegrityReport, check_referential_integrity
from .ratelimit import RateLimiter
from .resilience import (
    AuthError,
    NetworkTimeoutError,
    PlatformOutcome,
    PlatformStatus,
    RateLimitError,
    ResilienceError,
    RetryConfig,
    TransientError,
    classify_exception,
    instant,
    retry_on_timeout,
    retry_rate_limited,
    run_with_resilience,
)
from .runner import (
    PlatformSummary,
    RunResult,
    SearchBudget,
    run_job,
)

__all__ = [
    "run_job",
    "RunResult",
    "PlatformSummary",
    "SearchBudget",
    "RateLimiter",
    # Resilience layer (task 9.3)
    "ResilienceError",
    "TransientError",
    "RateLimitError",
    "NetworkTimeoutError",
    "AuthError",
    "RetryConfig",
    "instant",
    "retry_rate_limited",
    "retry_on_timeout",
    "classify_exception",
    "PlatformStatus",
    "PlatformOutcome",
    "run_with_resilience",
    # Referential-integrity / orphan reporting (task 9.4)
    "IntegrityReport",
    "check_referential_integrity",
]
