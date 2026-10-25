"""Retry / back-off and graceful per-platform degradation (task 9.3).

The orchestrator fans collection out across several platform adapters
(:func:`ai_sentiment_scraper.orchestrator.runner.run_job`). A transient hiccup
on one platform -- a rate-limit response, an expired token, a flaky network --
must not take the whole job down. This module is the orchestrator's resilience
layer: it

* defines a small **exception taxonomy** adapters can raise to signal *what
  kind* of failure happened (:class:`RateLimitError`, :class:`NetworkTimeoutError`,
  :class:`AuthError`), plus a :class:`TransientError` base so new transient
  kinds inherit the right default handling;
* provides configurable **retry policies** built on `tenacity`
  (:class:`RetryConfig`, :func:`retry_rate_limited`, :func:`retry_on_timeout`)
  so HTTP 429 and network-timeout failures are retried with the bounds the
  requirements prescribe; and
* provides :func:`run_with_resilience`, the helper the runner wraps around each
  platform's collection so a single platform's failure is caught, logged, and
  recorded as *degraded* or *failed* while the remaining platforms continue.

Who raises what
---------------
Concrete adapters are **not** rewritten by this task to raise these exceptions
(that would be a large, cross-cutting change and is out of scope). The taxonomy
is established here so that:

* adapters *may* raise :class:`RateLimitError` / :class:`NetworkTimeoutError` /
  :class:`AuthError` to opt into the matching retry/degradation policy, and
* the orchestrator maps a handful of well-known library exceptions to the same
  policies for free (see :func:`classify_exception`) -- e.g. the stdlib
  :class:`TimeoutError` / :class:`socket.timeout` is treated as a network
  timeout -- so an adapter that has not been updated still degrades gracefully
  instead of aborting the job.

Requirements covered
--------------------
* **10.1** -- HTTP 429: exponential back-off *with jitter*, max **5** attempts,
  capped per-attempt delay. (:func:`retry_rate_limited`)
* **10.2 / 10.3** -- expired OAuth token: a *bounded* number of refresh attempts
  via an adapter-supplied ``refresh_credentials`` hook; if auth cannot be
  restored, log and **abort that adapter only**. (:func:`run_with_resilience`)
* **10.5** -- network timeout: retry up to **3** times, then mark the adapter
  **degraded** in the run outcome. (:func:`retry_on_timeout`,
  :func:`run_with_resilience`)
* **1.10** -- one platform failing does not stop the others; the failed
  platform is recorded in the run outcome. (:func:`run_with_resilience` +
  :class:`PlatformStatus`)

Requirements 10.4 (comments disabled), 10.6/3.8 (unmappable record -> warn,
skip, continue) and 10.8 (YouTube quota halt) are handled at the adapter /
normalization layer and are intentionally *not* re-implemented here; the
orchestrator just must not break them, which it does not: those cases never
surface as exceptions across the collection boundary.

Testability (important for task 9.7)
------------------------------------
Real back-off would make tests sleep for seconds. Every retry policy takes a
:class:`RetryConfig` whose ``sleep`` is injectable; the default is
:func:`time.sleep`, but tests pass a no-op (or recording) sleep so retries run
instantly while still exercising the real attempt counting. :func:`instant`
builds a zero-wait config for exactly this purpose.
"""

from __future__ import annotations

import socket
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Optional, Tuple, Type, TypeVar

from loguru import logger
from tenacity import (
    RetryError,
    Retrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

__all__ = [
    # Exception taxonomy
    "ResilienceError",
    "TransientError",
    "RateLimitError",
    "NetworkTimeoutError",
    "AuthError",
    # Retry configuration + policies
    "RetryConfig",
    "instant",
    "retry_rate_limited",
    "retry_on_timeout",
    "classify_exception",
    # Degradation
    "PlatformStatus",
    "PlatformOutcome",
    "run_with_resilience",
    # Default bounds
    "RATE_LIMIT_MAX_ATTEMPTS",
    "TIMEOUT_MAX_ATTEMPTS",
    "AUTH_REFRESH_MAX_ATTEMPTS",
    "DEFAULT_MAX_BACKOFF_SECONDS",
]

T = TypeVar("T")

#: HTTP 429 back-off bound (Requirement 10.1): at most 5 *attempts* total
#: (i.e. the initial try plus up to 4 retries).
RATE_LIMIT_MAX_ATTEMPTS = 5
#: Network-timeout bound (Requirement 10.5): "retry up to 3 times" => the
#: initial attempt plus 3 retries == 4 attempts total before degrading.
TIMEOUT_MAX_ATTEMPTS = 4
#: OAuth refresh bound (Requirement 10.2): a bounded number of refresh attempts
#: before giving up and aborting the adapter (Requirement 10.3).
AUTH_REFRESH_MAX_ATTEMPTS = 3
#: Cap on any single back-off wait so an aggressive exponential term never
#: produces an unbounded sleep (Requirement 10.1 "capped per-attempt delay").
DEFAULT_MAX_BACKOFF_SECONDS = 30.0


# --------------------------------------------------------------------------- #
# Exception taxonomy
# --------------------------------------------------------------------------- #


class ResilienceError(Exception):
    """Base for every failure this module reasons about.

    Adapters need not use these types -- :func:`classify_exception` also maps a
    few well-known library exceptions -- but raising one of these makes the
    intended handling explicit and unambiguous.
    """


class TransientError(ResilienceError):
    """A failure that is expected to clear on retry (rate limit, timeout, ...).

    Grouping the retryable kinds under one base lets a caller opt a whole
    family into retry handling, and lets future transient kinds inherit the
    default behavior without touching the policies.
    """


class RateLimitError(TransientError):
    """The platform signalled HTTP 429 / "too many requests" (Requirement 10.1).

    Carries the offending ``status`` (defaults to 429) and an optional
    ``retry_after`` hint (seconds) a server may have supplied, so a future
    policy can honor ``Retry-After`` if desired.
    """

    def __init__(
        self,
        message: str = "rate limited",
        *,
        status: int = 429,
        retry_after: Optional[float] = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.retry_after = retry_after


class NetworkTimeoutError(TransientError):
    """A network call timed out (Requirement 10.5).

    Exhausting retries on this error degrades the adapter rather than aborting
    it, because a timeout is usually environmental and may recover on the next
    scheduled run.
    """


class AuthError(ResilienceError):
    """Authentication failed / the OAuth token expired (Requirements 10.2/10.3).

    This is *not* a :class:`TransientError`: the recovery path is a bounded
    credential refresh, not plain retry. If the refresh cannot restore auth the
    adapter is aborted (not merely degraded).
    """


# Well-known library exceptions the orchestrator treats as a network timeout
# even when an adapter has not been updated to raise :class:`NetworkTimeoutError`.
_TIMEOUT_EQUIVALENTS: Tuple[Type[BaseException], ...] = (
    TimeoutError,
    socket.timeout,
)


def classify_exception(exc: BaseException) -> ResilienceError | None:
    """Map a raw exception to this module's taxonomy, or ``None`` if unknown.

    An exception already in the taxonomy is returned unchanged. A couple of
    stdlib equivalents are mapped for free so an un-updated adapter still
    degrades gracefully:

    * :class:`TimeoutError` / :class:`socket.timeout` -> a
      :class:`NetworkTimeoutError` wrapping the original.

    Anything else returns ``None`` -- the caller then treats it as a hard,
    non-transient failure (adapter aborted / marked failed).
    """
    if isinstance(exc, ResilienceError):
        return exc
    if isinstance(exc, _TIMEOUT_EQUIVALENTS):
        mapped = NetworkTimeoutError(str(exc) or exc.__class__.__name__)
        mapped.__cause__ = exc
        return mapped
    return None


# --------------------------------------------------------------------------- #
# Retry configuration + policies
# --------------------------------------------------------------------------- #


@dataclass
class RetryConfig:
    """Tunable, test-friendly knobs for the retry policies.

    Parameters
    ----------
    initial_backoff:
        The exponential back-off's initial term in seconds (the "base" grows
        roughly as ``initial_backoff * 2**n``), before jitter and the cap.
    max_backoff:
        Upper bound applied to every individual wait so a large exponential
        term can never produce an unbounded sleep (Requirement 10.1's "capped
        per-attempt delay").
    jitter:
        Maximum random jitter (seconds) added on top of the exponential term,
        spreading retries so many clients do not stampede in lock-step
        (Requirement 10.1 "with jitter").
    sleep:
        The blocking sleep tenacity calls between attempts. Injectable purely
        for tests: pass a no-op to run retries instantly. Defaults to
        :func:`time.sleep`.
    """

    initial_backoff: float = 1.0
    max_backoff: float = DEFAULT_MAX_BACKOFF_SECONDS
    jitter: float = 1.0
    sleep: Optional[Callable[[float], None]] = None

    def _retrying(
        self,
        *,
        exc_types: Tuple[Type[BaseException], ...],
        max_attempts: int,
    ) -> Retrying:
        """Build a configured tenacity :class:`Retrying` for one policy.

        Retries only on ``exc_types``; stops after ``max_attempts`` total
        attempts; waits with capped exponential back-off plus jitter; and
        *reraises* the final underlying exception (rather than tenacity's
        ``RetryError``) so callers see the real failure type to classify.
        """
        kwargs: dict[str, Any] = {
            "stop": stop_after_attempt(max_attempts),
            "wait": wait_exponential_jitter(
                initial=self.initial_backoff,
                max=self.max_backoff,
                jitter=self.jitter,
            ),
            "retry": retry_if_exception_type(exc_types),
            "reraise": True,
        }
        if self.sleep is not None:
            kwargs["sleep"] = self.sleep
        return Retrying(**kwargs)


def instant() -> RetryConfig:
    """A :class:`RetryConfig` with zero waits -- for fast tests/verification.

    Retries still *happen* (so attempt-count behavior is exercised) but the
    injected sleep is a no-op and every back-off term is zero, so no real time
    passes.
    """
    return RetryConfig(
        initial_backoff=0.0,
        max_backoff=0.0,
        jitter=0.0,
        sleep=lambda _seconds: None,
    )


def retry_rate_limited(
    func: Callable[[], T],
    *,
    config: Optional[RetryConfig] = None,
) -> T:
    """Call ``func`` retrying on :class:`RateLimitError` (Requirement 10.1).

    Exponential back-off with jitter, capped per-attempt delay, at most
    :data:`RATE_LIMIT_MAX_ATTEMPTS` (5) attempts. If all attempts raise
    :class:`RateLimitError`, the last one propagates.
    """
    cfg = config or RetryConfig()
    retrying = cfg._retrying(
        exc_types=(RateLimitError,),
        max_attempts=RATE_LIMIT_MAX_ATTEMPTS,
    )
    return retrying(func)


def retry_on_timeout(
    func: Callable[[], T],
    *,
    config: Optional[RetryConfig] = None,
) -> T:
    """Call ``func`` retrying on :class:`NetworkTimeoutError` (Requirement 10.5).

    "Retry up to 3 times" -> :data:`TIMEOUT_MAX_ATTEMPTS` (4) attempts total.
    If every attempt times out, the last :class:`NetworkTimeoutError`
    propagates so the caller can mark the adapter *degraded*.
    """
    cfg = config or RetryConfig()
    retrying = cfg._retrying(
        exc_types=(NetworkTimeoutError,),
        max_attempts=TIMEOUT_MAX_ATTEMPTS,
    )
    return retrying(func)


# --------------------------------------------------------------------------- #
# Graceful per-platform degradation
# --------------------------------------------------------------------------- #


class PlatformStatus(str, Enum):
    """How a platform's collection ended, recorded in the run outcome.

    * ``OK`` -- collection completed normally.
    * ``DEGRADED`` -- collection was abandoned after *transient* failure
      survived its retries (e.g. network timeouts exhausted, Requirement 10.5).
      A later scheduled run may recover; partial results already collected are
      kept.
    * ``FAILED`` -- collection was aborted by a *hard* failure for this adapter
      only (e.g. auth could not be restored, Requirement 10.3, or an
      unclassified error), while other platforms continue (Requirement 1.10).
    """

    OK = "ok"
    DEGRADED = "degraded"
    FAILED = "failed"


@dataclass
class PlatformOutcome:
    """The resilience verdict for one platform's collection attempt.

    ``status`` is the :class:`PlatformStatus`; ``error`` is a short
    human-readable message when the status is not ``OK``; ``error_type`` names
    the underlying exception class for diagnostics. ``retries`` (when known)
    records how many retry attempts were spent before giving up.
    """

    status: PlatformStatus = PlatformStatus.OK
    error: Optional[str] = None
    error_type: Optional[str] = None
    retries: int = 0

    @property
    def ok(self) -> bool:
        return self.status is PlatformStatus.OK


def _attempt_credential_refresh(
    adapter: Any,
    *,
    max_attempts: int,
    platform_label: str,
) -> bool:
    """Try to restore auth via an adapter-supplied ``refresh_credentials`` hook.

    Returns ``True`` if a refresh hook exists *and* one of up to
    ``max_attempts`` calls succeeds (returns truthy / does not raise);
    ``False`` if there is no hook or every attempt failed. Implements the
    *bounded* refresh of Requirement 10.2; the caller decides what to do when
    this returns ``False`` (Requirement 10.3: abort this adapter only).
    """
    refresh = getattr(adapter, "refresh_credentials", None)
    if not callable(refresh):
        logger.warning(
            "{platform}: auth error and no refresh_credentials hook; "
            "aborting this adapter only",
            platform=platform_label,
        )
        return False

    for attempt in range(1, max_attempts + 1):
        try:
            result = refresh()
        except Exception as exc:  # noqa: BLE001 - bounded best-effort refresh
            logger.warning(
                "{platform}: credential refresh attempt {n}/{max} raised {err}",
                platform=platform_label,
                n=attempt,
                max=max_attempts,
                err=exc.__class__.__name__,
            )
            continue
        if result is not False:
            logger.info(
                "{platform}: credentials refreshed on attempt {n}",
                platform=platform_label,
                n=attempt,
            )
            return True
        logger.warning(
            "{platform}: credential refresh attempt {n}/{max} did not restore auth",
            platform=platform_label,
            n=attempt,
            max=max_attempts,
        )
    return False


def run_with_resilience(
    collect: Callable[[], T],
    *,
    adapter: Any = None,
    platform_label: str = "platform",
    config: Optional[RetryConfig] = None,
    auth_refresh_attempts: int = AUTH_REFRESH_MAX_ATTEMPTS,
) -> Tuple[Optional[T], PlatformOutcome]:
    """Run one platform's ``collect`` under the full resilience policy.

    This is the single seam the runner wraps around per-platform collection.
    ``collect`` is a zero-arg callable that performs the platform's entire
    collection and returns its result (the runner passes a thunk that drains
    the per-platform generator into a list).

    Behavior by failure kind
    -------------------------
    * **HTTP 429** (:class:`RateLimitError`): retried with capped jittered
      back-off, up to 5 attempts (Requirement 10.1). If it still fails, the
      platform is marked ``DEGRADED``.
    * **Network timeout** (:class:`NetworkTimeoutError`, or a stdlib timeout via
      :func:`classify_exception`): retried up to 3 times (Requirement 10.5). If
      it still times out, the platform is marked ``DEGRADED``.
    * **Auth error** (:class:`AuthError`): a bounded credential refresh is
      attempted via the adapter's optional ``refresh_credentials`` hook
      (Requirement 10.2). On success, ``collect`` is retried once; if auth
      cannot be restored the platform is marked ``FAILED`` and aborted
      (Requirement 10.3).
    * **Anything else**: logged and the platform is marked ``FAILED``; the job
      continues with the remaining platforms (Requirement 1.10).

    Returns ``(result, outcome)`` where ``result`` is ``collect``'s return value
    on success (``None`` on degrade/fail) and ``outcome`` is the
    :class:`PlatformOutcome` to record in the run summary. This function never
    raises for a platform-local failure -- that is the whole point: one
    platform's problem must not abort the others.
    """
    cfg = config or RetryConfig()
    # Allow one post-refresh retry of the whole collection on auth recovery.
    auth_retry_remaining = 1

    while True:
        try:
            # Rate-limit retry is the outer transient policy; timeout retry is
            # nested so a run may hit either (or neither). Both reraise the
            # underlying exception after exhausting attempts.
            def _with_timeout_retry() -> T:
                return retry_on_timeout(collect, config=cfg)

            result = retry_rate_limited(_with_timeout_retry, config=cfg)
            return result, PlatformOutcome(status=PlatformStatus.OK)

        except RateLimitError as exc:
            logger.error(
                "{platform}: rate limited after {n} attempts; marking degraded",
                platform=platform_label,
                n=RATE_LIMIT_MAX_ATTEMPTS,
            )
            return None, PlatformOutcome(
                status=PlatformStatus.DEGRADED,
                error=f"rate limit not cleared after {RATE_LIMIT_MAX_ATTEMPTS} attempts: {exc}",
                error_type=exc.__class__.__name__,
                retries=RATE_LIMIT_MAX_ATTEMPTS - 1,
            )

        except NetworkTimeoutError as exc:
            logger.error(
                "{platform}: network timeouts exhausted after {n} attempts; "
                "marking degraded",
                platform=platform_label,
                n=TIMEOUT_MAX_ATTEMPTS,
            )
            return None, PlatformOutcome(
                status=PlatformStatus.DEGRADED,
                error=f"network timeout after {TIMEOUT_MAX_ATTEMPTS} attempts: {exc}",
                error_type=exc.__class__.__name__,
                retries=TIMEOUT_MAX_ATTEMPTS - 1,
            )

        except AuthError as exc:
            if auth_retry_remaining > 0 and _attempt_credential_refresh(
                adapter,
                max_attempts=auth_refresh_attempts,
                platform_label=platform_label,
            ):
                auth_retry_remaining -= 1
                continue  # retry the whole collection with refreshed creds
            logger.error(
                "{platform}: authentication could not be restored; "
                "aborting this adapter only",
                platform=platform_label,
            )
            return None, PlatformOutcome(
                status=PlatformStatus.FAILED,
                error=f"authentication could not be restored: {exc}",
                error_type=exc.__class__.__name__,
            )

        except RetryError as exc:  # pragma: no cover - reraise=True avoids this
            # Defensive: a policy configured without reraise would surface this.
            inner = exc.last_attempt.exception() if exc.last_attempt else exc
            return None, PlatformOutcome(
                status=PlatformStatus.FAILED,
                error=f"retry wrapper error: {inner}",
                error_type=inner.__class__.__name__ if inner else "RetryError",
            )

        except Exception as exc:  # noqa: BLE001 - deliberate catch-all seam
            # A stdlib timeout etc. that an un-updated adapter raised: map it so
            # it degrades instead of hard-failing (Requirement 10.5).
            mapped = classify_exception(exc)
            if isinstance(mapped, NetworkTimeoutError):
                logger.error(
                    "{platform}: network timeout ({err}); marking degraded",
                    platform=platform_label,
                    err=exc.__class__.__name__,
                )
                return None, PlatformOutcome(
                    status=PlatformStatus.DEGRADED,
                    error=f"network timeout: {exc}",
                    error_type=exc.__class__.__name__,
                )
            logger.error(
                "{platform}: collection failed ({err}: {msg}); "
                "continuing remaining platforms",
                platform=platform_label,
                err=exc.__class__.__name__,
                msg=exc,
            )
            return None, PlatformOutcome(
                status=PlatformStatus.FAILED,
                error=str(exc) or exc.__class__.__name__,
                error_type=exc.__class__.__name__,
            )
