"""Per-adapter rate limiting (task 9.2).

The orchestrator owns rate limiting (the adapters only call into an opaque
handle best-effort), so this module implements the limiter the orchestrator
constructs per adapter and threads into each :class:`AdapterContext`.

What Requirement 11 asks for
----------------------------
* **11.2** -- a *configurable per-adapter* maximum request rate, defaulting to
  no more than **1 request per second** *and* no more than **60 requests per
  60-second window** per adapter. Both bounds apply simultaneously.
* **11.3** -- if the next request would exceed the configured maximum, *delay*
  the request until the rate is back within the limit rather than issuing it
  immediately (and never silently dropping it).

Design: one limiter instance per adapter
-----------------------------------------
"Per-adapter" (11.2) means each platform adapter gets its *own* limiter, so one
chatty platform cannot steal another's budget. The orchestrator builds a fresh
:class:`RateLimiter` per dispatched platform (see
:func:`ai_sentiment_scraper.orchestrator.runner.run_job`); this class only owns
the single-adapter math.

Two bounds enforced together
----------------------------
:meth:`RateLimiter.acquire` blocks until *both* bounds permit the call:

* **Minimum interval** (``min_interval_seconds``, default ``1.0`` => <= 1 req/s):
  at least this many seconds must elapse since the previous granted request.
* **Rolling window** (``max_per_window`` requests per ``window_seconds``,
  default 60 per 60 s): the number of requests granted within the trailing
  ``window_seconds`` must stay at or below ``max_per_window``. Timestamps older
  than the window are pruned, so the window *slides* rather than resetting on a
  fixed boundary.

The required wait is ``max`` of the two individual waits, so one ``sleep``
satisfies whichever bound is currently tighter.

Duck-typed contract the adapters rely on
-----------------------------------------
Adapters call the limiter best-effort, trying (in order) ``callable(limiter)``,
then ``limiter.acquire()``, then ``limiter.wait()`` (see the HN adapter's
``_maybe_rate_limit``). :class:`RateLimiter` is **callable** -- ``__call__`` is
``acquire`` -- so the first, preferred path invokes it, and ``acquire`` is also
a real method for callers that probe for it.

Testability (important for task 9.7)
------------------------------------
Real wall-clock sleeping makes tests slow and flaky, so both the clock and the
sleep function are injectable:

* ``clock`` defaults to :func:`time.monotonic` (monotonic so it never goes
  backwards). Tests pass a fake clock they can advance by hand.
* ``sleep`` defaults to :func:`time.sleep`. Tests pass a recording stub; because
  the limiter computes the wait via the injected clock, a test can advance the
  fake clock inside its sleep stub and assert the exact computed delays *without
  real sleeping*. Every positive wait is also recorded on
  :attr:`RateLimiter.last_wait` / :attr:`RateLimiter.total_waited` for easy
  assertions.

Thread-safety
-------------
Adapters may be driven concurrently later, so the timestamp bookkeeping is
guarded by a lightweight :class:`threading.Lock`. The actual ``sleep`` happens
*outside* the lock so a waiting caller never blocks others from reading state.
"""

from __future__ import annotations

import threading
import time
from typing import Callable, List

__all__ = ["RateLimiter"]

#: Default minimum seconds between two granted requests (<= 1 req/s).
DEFAULT_MIN_INTERVAL_SECONDS = 1.0
#: Default cap on granted requests within one rolling window.
DEFAULT_MAX_PER_WINDOW = 60
#: Default length of the rolling window, in seconds.
DEFAULT_WINDOW_SECONDS = 60.0


class RateLimiter:
    """A single adapter's rate limiter enforcing an interval + rolling window.

    Enforces two bounds at once (Requirement 11.2) and blocks (delays) until the
    next request is permitted rather than issuing immediately (Requirement
    11.3). Instances are callable so they satisfy the adapters' preferred
    ``callable(rate_limiter)`` path, and :meth:`acquire` is available for callers
    that probe for it instead.

    Parameters
    ----------
    min_interval_seconds:
        Minimum seconds between two granted requests. ``1.0`` (the default)
        yields at most one request per second. ``0`` disables the interval
        bound.
    max_per_window:
        Maximum requests granted within any trailing ``window_seconds``.
        ``None`` disables the window bound; the default is ``60``.
    window_seconds:
        Length of the rolling window for ``max_per_window`` (default ``60``).
    clock:
        Monotonic time source returning seconds as a float. Injectable for
        tests; defaults to :func:`time.monotonic`.
    sleep:
        One-argument blocking sleep used to enforce a delay. Injectable for
        tests; defaults to :func:`time.sleep`. It is only called with a strictly
        positive number of seconds.
    """

    def __init__(
        self,
        min_interval_seconds: float = DEFAULT_MIN_INTERVAL_SECONDS,
        max_per_window: int | None = DEFAULT_MAX_PER_WINDOW,
        window_seconds: float = DEFAULT_WINDOW_SECONDS,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if min_interval_seconds < 0:
            raise ValueError("min_interval_seconds must be >= 0")
        if max_per_window is not None and max_per_window < 0:
            raise ValueError("max_per_window must be >= 0 or None")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be > 0")

        self.min_interval_seconds = float(min_interval_seconds)
        self.max_per_window = max_per_window
        self.window_seconds = float(window_seconds)
        self._clock = clock
        self._sleep = sleep

        self._lock = threading.Lock()
        #: Monotonic timestamps of granted requests within the current window.
        self._timestamps: List[float] = []

        #: Seconds the most recent :meth:`acquire` call waited (0.0 if none).
        self.last_wait: float = 0.0
        #: Cumulative seconds this limiter has delayed across all calls.
        self.total_waited: float = 0.0

    # -- duck-typed entry points ----------------------------------------

    def __call__(self) -> None:
        """Alias for :meth:`acquire` so ``callable(limiter)`` works."""
        self.acquire()

    def acquire(self) -> None:
        """Block until a request is permitted, then record it as granted.

        Computes the wait required to honor *both* the minimum-interval and the
        rolling-window bounds (the larger of the two), sleeps for it when
        positive, then records the grant timestamp. The record is stamped at the
        post-wait time so that back-to-back calls space out correctly.

        The bookkeeping (pruning old timestamps, computing the wait, recording
        the grant) is done under a lock; the actual ``sleep`` happens outside the
        lock so a delayed caller does not block others from inspecting state.
        """
        wait = self._reserve()
        if wait > 0:
            self.last_wait = wait
            self.total_waited += wait
            self._sleep(wait)
        else:
            self.last_wait = 0.0

    # -- internals ------------------------------------------------------

    def _reserve(self) -> float:
        """Compute the delay for the next request and record its grant time.

        Returns the number of seconds the caller must sleep before the request
        is within both bounds (``0.0`` when it may proceed immediately). The
        grant is recorded at ``now + wait`` so the rolling-window and interval
        accounting reflect when the request actually issues.
        """
        with self._lock:
            now = self._clock()
            self._prune(now)

            interval_wait = self._interval_wait(now)
            window_wait = self._window_wait(now)
            wait = max(0.0, interval_wait, window_wait)

            granted_at = now + wait
            self._timestamps.append(granted_at)
            return wait

    def _prune(self, now: float) -> None:
        """Drop grant timestamps that have fallen out of the rolling window."""
        cutoff = now - self.window_seconds
        if self._timestamps and self._timestamps[0] <= cutoff:
            self._timestamps = [t for t in self._timestamps if t > cutoff]

    def _interval_wait(self, now: float) -> float:
        """Seconds to wait to honor the minimum interval since the last grant."""
        if self.min_interval_seconds <= 0 or not self._timestamps:
            return 0.0
        last = self._timestamps[-1]
        elapsed = now - last
        return self.min_interval_seconds - elapsed

    def _window_wait(self, now: float) -> float:
        """Seconds to wait so the trailing window holds <= ``max_per_window``.

        When the window is already full, the next request may issue only once
        the oldest grant in the window ages out, i.e. ``window_seconds`` after
        that oldest grant. ``max_per_window`` of ``0`` means no request is ever
        permitted, which we surface as a very explicit error rather than an
        infinite wait.
        """
        if self.max_per_window is None:
            return 0.0
        if self.max_per_window == 0:
            raise ValueError(
                "max_per_window is 0: this limiter forbids all requests"
            )
        if len(self._timestamps) < self.max_per_window:
            return 0.0
        # Window is full: wait until the oldest in-window grant expires.
        oldest = self._timestamps[-self.max_per_window]
        return (oldest + self.window_seconds) - now
