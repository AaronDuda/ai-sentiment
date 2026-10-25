"""LinkedIn adapter -- disabled-by-default stub (task 6.10).

LinkedIn is the one platform the design flags as *optional and off by default*.
General scraping of LinkedIn is against its Terms of Service, and programmatic
access requires LinkedIn Partner approval that is not granted for this project
(design: "severe API restrictions; general scraping is against ToS"). So this
adapter ships as a deliberate stub with two jobs and no real data collection:

1. **Disabled by default** (Requirements 1.6, 11.7): the constructor defaults to
   ``enabled=False``. The orchestrator is responsible for excluding a disabled
   LinkedIn adapter from dispatched work (task 9.2 / Requirement 11.7); *this*
   module only owns the adapter's own behavior when it is nevertheless asked to
   fetch.

2. **Fail closed, never fetch, when disabled** (Requirement 11.8): if any of the
   three fetch methods is called while disabled, the adapter raises
   :class:`LinkedInDisabledError` -- whose message states the adapter is disabled
   pending Terms-of-Service review -- *before* touching the network. There is no
   network code here to touch, which makes the "without fetching any LinkedIn
   data" guarantee trivially true, but the guard is explicit so the contract is
   obvious and stays true if real fetch logic is ever added.

When explicitly enabled (``enabled=True``), the adapter still performs **no real
scraping**: no LinkedIn Partner integration is configured, so it records an
*unavailable* outcome (Requirement 1.5: "attempt LinkedIn collection and record
an outcome of success or unavailable"). Concretely it logs a warning and the
fetch methods yield nothing (an empty iterable). The outcome is observable via
:attr:`LinkedInAdapter.last_outcome` and the module-level :data:`OUTCOME_*`
constants so the orchestrator / manifest can record it without parsing logs.

This keeps the pipeline unblocked (Requirement 11.9: LinkedIn unavailable ->
skip without blocking) and does not violate LinkedIn's ToS.
"""

from __future__ import annotations

from typing import Iterable

from loguru import logger

from ..models import Platform
from ..normalization import RawComment
from .base import AdapterContext, BaseAdapter, FetchedPost, PostRef

__all__ = [
    "LinkedInDisabledError",
    "LinkedInAdapter",
    "OUTCOME_SUCCESS",
    "OUTCOME_UNAVAILABLE",
]


#: Outcome recorded when LinkedIn collection fully succeeds. Never produced by
#: this stub (no Partner integration exists), but named here so the orchestrator
#: has the full ``success | unavailable`` vocabulary of Requirement 1.5.
OUTCOME_SUCCESS = "success"

#: Outcome recorded when LinkedIn collection was attempted (adapter enabled) but
#: could not run because no Partner integration is configured (Requirement 1.5).
OUTCOME_UNAVAILABLE = "unavailable"


class LinkedInDisabledError(RuntimeError):
    """Raised when a fetch is requested on a disabled LinkedIn adapter.

    Signals that LinkedIn collection was requested while the adapter is disabled
    pending Terms-of-Service review (Requirement 11.8). It is a
    :class:`RuntimeError` subclass so callers that do not care about the specific
    type still catch it as a runtime failure, while the orchestrator (task 9.2)
    can catch this exact type to surface the ToS-review message.

    Being raised is itself the guarantee that *no* LinkedIn data was fetched: the
    adapter raises before any (hypothetical) network call.
    """

    #: Default human-readable message; also what the orchestrator surfaces.
    DEFAULT_MESSAGE = (
        "LinkedIn adapter is disabled pending Terms-of-Service review; "
        "no LinkedIn data was fetched. Enable it explicitly in JobConfig "
        "only after Partner access and ToS review are in place."
    )

    def __init__(self, message: str | None = None) -> None:
        super().__init__(message or self.DEFAULT_MESSAGE)


class LinkedInAdapter(BaseAdapter):
    """Disabled-by-default LinkedIn adapter stub.

    Implements the :class:`~ai_sentiment_scraper.adapters.PlatformAdapter`
    contract (via :class:`BaseAdapter`) so the orchestrator can treat it
    uniformly, but performs no real collection:

    * **Disabled (default)** -- every fetch method raises
      :class:`LinkedInDisabledError` without fetching (Requirements 1.6, 11.7,
      11.8).
    * **Enabled** -- every fetch method records an *unavailable* outcome
      (:data:`OUTCOME_UNAVAILABLE`), logs a warning that LinkedIn collection is
      enabled but no Partner integration is configured, and yields nothing
      (Requirement 1.5).

    The most recent outcome is exposed on :attr:`last_outcome` so callers can
    record it on the run manifest without scraping logs.
    """

    platform_value = Platform.LINKEDIN

    def __init__(self, enabled: bool = False) -> None:
        super().__init__()
        self.enabled = enabled
        #: Outcome of the most recent fetch attempt while enabled; ``None`` until
        #: a fetch method has been called on an enabled adapter.
        self.last_outcome: str | None = None

    # -- internal helpers ------------------------------------------------

    def _guard_enabled(self) -> None:
        """Reject the call when disabled, before any fetch work occurs.

        Raises :class:`LinkedInDisabledError` if the adapter is disabled
        (Requirement 11.8). No network access happens before this check.
        """
        if not self.enabled:
            raise LinkedInDisabledError()

    def _record_unavailable(self, method: str) -> None:
        """Record the enabled-but-unavailable outcome (Requirement 1.5)."""
        self.last_outcome = OUTCOME_UNAVAILABLE
        logger.warning(
            "LinkedIn adapter is enabled but no Partner integration is "
            "configured; recording '{outcome}' outcome for {method} and "
            "collecting nothing (ToS / Partner access required).",
            outcome=OUTCOME_UNAVAILABLE,
            method=method,
        )

    # -- PlatformAdapter contract ----------------------------------------

    def search_posts(
        self,
        keywords: list[str],
        *,
        context: AdapterContext,
    ) -> Iterable[FetchedPost]:
        """Keyword fetch (Tier 1 / Tier 3).

        Disabled: raises :class:`LinkedInDisabledError` without fetching.
        Enabled: records an *unavailable* outcome and yields nothing.
        """
        self._guard_enabled()
        self._record_unavailable("search_posts")
        return iter(())

    def browse_posts(
        self,
        *,
        context: AdapterContext,
    ) -> Iterable[FetchedPost]:
        """Browse fetch (Tier 2).

        Disabled: raises :class:`LinkedInDisabledError` without fetching.
        Enabled: records an *unavailable* outcome and yields nothing.
        """
        self._guard_enabled()
        self._record_unavailable("browse_posts")
        return iter(())

    def fetch_comments(
        self,
        post_ref: PostRef,
        *,
        context: AdapterContext,
    ) -> Iterable[RawComment]:
        """Comment-thread fetch for one post.

        Disabled: raises :class:`LinkedInDisabledError` without fetching.
        Enabled: records an *unavailable* outcome and yields nothing.
        """
        self._guard_enabled()
        self._record_unavailable("fetch_comments")
        return iter(())
