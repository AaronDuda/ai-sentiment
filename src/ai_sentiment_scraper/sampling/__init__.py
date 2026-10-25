"""Three-tier hybrid sampling.

Tags records with discovery_tier (seed / browse / snowball),
sample_method, and keyword_match, and coordinates the human-approval
gate for Tier 3 snowball vocabulary expansion.

Tier 1 (seed) and Tier 2 (browse) collection + tagging live in
:mod:`.tiers`; this layer is the authority over the discovery metadata
every normalized record carries (Requirement 2).
"""

from .tiers import (
    DEFAULT_BROWSE_SAMPLE_METHOD,
    DEFAULT_SEED_SAMPLE_METHOD,
    CollectedPost,
    collect_browse,
    collect_seed,
)
from .snowball import (
    DEFAULT_CANDIDATE_LIMIT,
    DEFAULT_SNOWBALL_SAMPLE_METHOD,
    STOPWORDS,
    ApprovalOutcome,
    Candidate,
    Reviewer,
    SnowballResult,
    approve_terms_reviewer,
    auto_approve_reviewer,
    collect_snowball,
    extract_candidates,
    reject_all_reviewer,
    review_candidates,
    run_snowball,
)

__all__ = [
    # Tier 1 + Tier 2 (task 8.1)
    "CollectedPost",
    "DEFAULT_SEED_SAMPLE_METHOD",
    "DEFAULT_BROWSE_SAMPLE_METHOD",
    "collect_seed",
    "collect_browse",
    # Tier 3 snowball + approval gate (task 8.2)
    "DEFAULT_SNOWBALL_SAMPLE_METHOD",
    "DEFAULT_CANDIDATE_LIMIT",
    "STOPWORDS",
    "Candidate",
    "ApprovalOutcome",
    "SnowballResult",
    "Reviewer",
    "extract_candidates",
    "review_candidates",
    "collect_snowball",
    "run_snowball",
    "reject_all_reviewer",
    "approve_terms_reviewer",
    "auto_approve_reviewer",
]
