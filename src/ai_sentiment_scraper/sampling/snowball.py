"""Tier 3 snowball vocabulary expansion with a human-approval gate (task 8.2).

Tier 3 widens the keyword vocabulary *beyond* the hand-picked seed terms by
mining the discourse already collected in the current job for emergent terms,
then -- and this is the whole point of the tier -- putting those candidates in
front of a human before a single Tier 3 collection call is issued. The design's
Tier 3 recipe is:

1. Run Tier 1 + Tier 2 to collect an initial batch.
2. Extract the top ~50-100 emergent non-seed terms via TF-IDF / frequency
   analysis (:func:`extract_candidates`).
3. A human reviews the candidates and removes any that introduce directional
   bias (:func:`review_candidates` + an injected :data:`Reviewer`).
4. Re-run collection with *only* the approved terms; records are tagged
   ``discovery_tier="snowball"`` (:func:`collect_snowball`).

Why the gate is an explicit, separate step
-------------------------------------------
Requirement 2.5 forbids issuing *any* Tier 3 collection call until the reviewer
has approved or rejected each candidate, and Requirement 2.6 requires that an
empty approval set skip Tier 3 and *continue the job without aborting*. This
module keeps candidate extraction, the approval decision, and the collection
call as three distinct functions so the "no collection before approval"
invariant is structural, not a matter of discipline: :func:`collect_snowball`
simply yields nothing when handed an empty ``approved_terms`` list, and the
high-level :func:`run_snowball` only reaches the collection step after the
reviewer has returned.

Determinism
-----------
The reproducible-pipeline requirement means the same collected records plus the
same seed list must always yield the same candidate ranking. Extraction is
therefore pure stdlib: tokenize, drop stopwords and seed terms, score by a
frequency / document-frequency heuristic (a lightweight TF-IDF-lite), and rank
with a **stable** key that tie-breaks on the term itself. ``scikit-learn`` is an
optional dependency (the ``analysis`` extra) and is *not* imported at module
load; a sklearn-backed scorer is available only via an explicit opt-in and lazy
import, and the stdlib path remains the deterministic default.

Scope
-----
Candidate extraction + approval gate + Tier 3 collection only. Wiring this into
the cross-platform run (deciding *when* to trigger Tier 3, surfacing candidates
to an operator CLI, threading the outcome into the run report) belongs to the
orchestrator (task 9) and is out of scope here.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Iterable, Iterator, Optional, Sequence

from ..adapters import AdapterContext, FetchedPost, PlatformAdapter
from ..models import Comment, DiscoveryTier, Post
from .tiers import CollectedPost, _normalize_group, _resolve_sample_method

__all__ = [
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


#: Fallback ``sample_method`` for a snowball-tier record when the adapter left
#: the field unset. Snowball collection is keyword-driven (the approved terms
#: are just human-vetted keywords), so the generic method name mirrors the seed
#: tier's ``"keyword_search"`` but is distinguished as snowball-sourced
#: (Requirement 2.8). Adapters normally override with their own specific value.
DEFAULT_SNOWBALL_SAMPLE_METHOD = "snowball_keyword_search"

#: Default cap on how many candidate terms extraction returns. The design calls
#: for "top 50-100 emergent non-seed terms"; 50 is the conservative default so a
#: reviewer is not drowned in low-signal terms. Callers raise it toward 100.
DEFAULT_CANDIDATE_LIMIT = 50

#: Minimum token length kept during extraction. One- and two-character tokens
#: are almost never useful expansion terms and inflate the candidate list.
_MIN_TOKEN_LENGTH = 3

#: Tokenizer: runs of word characters (letters/digits/underscore). Lowercased
#: downstream so ranking is case-insensitive and therefore deterministic
#: regardless of the casing a platform happened to use.
_TOKEN_RE = re.compile(r"[^\W\d_]+", re.UNICODE)

#: A deliberately small, fixed English stopword set. Kept inline (rather than
#: pulled from an optional NLP dependency) so extraction stays stdlib-only and
#: its output is stable across environments -- a term is dropped iff it is in
#: this frozen set, nothing environment-dependent. Covers high-frequency
#: function words that would otherwise dominate a pure frequency ranking.
STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "a", "an", "and", "or", "but", "if", "then", "else", "when",
        "while", "for", "to", "of", "in", "on", "at", "by", "with", "from",
        "as", "is", "are", "was", "were", "be", "been", "being", "am", "do",
        "does", "did", "doing", "have", "has", "had", "having", "will",
        "would", "shall", "should", "can", "could", "may", "might", "must",
        "this", "that", "these", "those", "it", "its", "it's", "they", "them",
        "their", "theirs", "he", "she", "him", "her", "his", "hers", "we",
        "us", "our", "ours", "you", "your", "yours", "i", "me", "my", "mine",
        "not", "no", "nor", "so", "than", "too", "very", "just", "only",
        "also", "about", "into", "over", "under", "again", "further", "once",
        "here", "there", "all", "any", "both", "each", "few", "more", "most",
        "other", "some", "such", "own", "same", "out", "up", "down", "off",
        "because", "until", "what", "which", "who", "whom", "whose", "how",
        "why", "where", "whether", "get", "got", "like", "really", "much",
        "many", "one", "two", "even", "well", "still", "now", "see", "make",
        "made", "going", "go", "goes", "want", "need", "know", "think",
        "thing", "things", "people", "lot", "way", "ways", "said", "says",
        "say", "yes", "yeah", "ok", "okay", "etc",
    }
)


# A reviewer is any callable that receives the ranked candidate list and returns
# the subset of candidate *terms* it approves. It is the injection point for the
# human-approval gate: a CLI prompt, a web form, a pre-recorded decision map in a
# test -- anything that turns "here are the candidates" into "these are
# approved". It MUST NOT be auto-approving in the real pipeline; the provided
# default (:func:`reject_all_reviewer`) rejects everything so an operator has to
# opt in explicitly. Terms returned that are not in the candidate list are
# ignored by :func:`review_candidates` (a reviewer cannot invent approvals).
Reviewer = Callable[[Sequence["Candidate"]], Iterable[str]]


@dataclass(frozen=True)
class Candidate:
    """One ranked candidate expansion term awaiting human review.

    Immutable so a candidate list can be presented, scored, and compared without
    any step mutating it. ``score`` is the TF-IDF-lite relevance weight used for
    ranking; ``document_frequency`` is the number of input records the term
    appeared in (how widespread it is) and ``total_count`` its raw occurrence
    count -- both are surfaced so a human reviewer has the signal to judge
    whether a term introduces directional bias, not just an opaque score.
    """

    term: str
    score: float
    document_frequency: int
    total_count: int


@dataclass(frozen=True)
class ApprovalOutcome:
    """The result of putting candidate terms through the human-approval gate.

    Captures what was offered and what the reviewer approved so the orchestrator
    can record a truthful audit trail (Requirement 2.6's "record an outcome
    indicating that no snowball terms were approved"). ``approved`` is the
    ordered, de-duplicated subset of candidate terms the reviewer accepted;
    ``any_approved`` is the convenience predicate the collection step gates on.
    """

    candidates: tuple[Candidate, ...]
    approved: tuple[str, ...]

    @property
    def any_approved(self) -> bool:
        """``True`` iff at least one candidate term was approved."""
        return len(self.approved) > 0

    @property
    def approved_terms(self) -> list[str]:
        """The approved terms as a fresh list (safe for the caller to mutate)."""
        return list(self.approved)


@dataclass
class SnowballResult:
    """End-to-end outcome of a Tier 3 snowball run, for run reporting.

    Bundles the three facts the orchestrator's run report needs about Tier 3:
    which candidates were considered, which terms the human approved, and
    whether Tier 3 collection actually ran. ``collected`` holds the snowball
    :class:`CollectedPost` groups (empty when no term was approved). ``ran`` is
    ``False`` in the none-approved case -- the signal that Tier 3 was skipped
    without aborting the job (Requirement 2.6).
    """

    candidates: list[Candidate] = field(default_factory=list)
    approved_terms: list[str] = field(default_factory=list)
    collected: list[CollectedPost] = field(default_factory=list)
    ran: bool = False

    @property
    def outcome_note(self) -> str:
        """A human-readable one-line summary of what Tier 3 did.

        Gives the run report a ready sentence for both the skipped case
        (Requirement 2.6) and the collected case without the report having to
        re-derive the state from the other fields.
        """
        if not self.approved_terms:
            return (
                "Tier 3 skipped: no snowball terms approved "
                f"({len(self.candidates)} candidate(s) reviewed)."
            )
        return (
            f"Tier 3 ran with {len(self.approved_terms)} approved term(s): "
            f"{', '.join(self.approved_terms)} "
            f"({len(self.collected)} post group(s) collected)."
        )


def _tokenize(text: Optional[str]) -> list[str]:
    """Lowercase word tokens of ``text``, length-filtered. Deterministic.

    Returns an empty list for ``None``/empty text. Tokens shorter than
    :data:`_MIN_TOKEN_LENGTH` are dropped here so both the per-record token set
    and the global counts see the same filtered stream.
    """
    if not text:
        return []
    return [
        token
        for match in _TOKEN_RE.finditer(text.lower())
        if len(token := match.group(0)) >= _MIN_TOKEN_LENGTH
    ]


def _record_texts(
    records: Iterable[CollectedPost],
    *,
    include_post_text: bool,
) -> Iterator[str]:
    """Yield one text string per *document* in ``records``.

    A document is a single comment body (the design's primary snowball signal is
    comment text) and, when ``include_post_text`` is set, each post's title +
    body as one additional document. Treating every comment as its own document
    is what makes ``document_frequency`` meaningful: a term that recurs across
    many separate comments is a stronger expansion signal than one repeated
    inside a single long comment.
    """
    for group in records:
        if include_post_text:
            post: Post = group.post
            parts = [p for p in (post.title, post.body) if p]
            if parts:
                yield " ".join(parts)
        for comment in group.comments:
            comment_obj: Comment = comment
            yield comment_obj.body


def extract_candidates(
    records: Iterable[CollectedPost],
    seed_keywords: Iterable[str],
    *,
    top_n: int = DEFAULT_CANDIDATE_LIMIT,
    include_post_text: bool = False,
    use_sklearn: bool = False,
) -> list[Candidate]:
    """Derive ranked candidate expansion terms from already-collected records.

    Mines the text of ``records`` (comment bodies, plus post title/body when
    ``include_post_text`` is set) for emergent terms, excludes anything already
    in ``seed_keywords`` (snowball expands *beyond* the seeds, Requirement 2.4),
    scores each surviving term, and returns the top ``top_n`` as :class:`Candidate`
    objects for human review -- *no collection is performed here*.

    Scoring (the deterministic default) is a TF-IDF-lite weight::

        score(term) = total_count(term) * log((1 + N) / (1 + df(term)))

    where ``N`` is the document count and ``df`` the term's document frequency.
    This rewards terms that are frequent overall yet not utterly ubiquitous,
    which is exactly the "emergent but widespread" signal Tier 3 wants, while
    staying pure-stdlib and reproducible. Ranking is a **stable** sort: by score
    descending, then document frequency descending, then the term ascending, so
    identical inputs always produce an identical ordering (tie-break on the term
    guarantees total determinism).

    ``use_sklearn`` opts into a scikit-learn ``TfidfVectorizer`` backend *iff*
    the optional ``analysis`` extra is installed; it is lazily imported so the
    base environment never needs sklearn, and the stdlib path is the default.
    When sklearn is requested but unavailable, extraction transparently falls
    back to the stdlib scorer rather than raising.

    Determinism / stdlib-only by default; excludes seed terms (Requirement 2.4).
    """
    if top_n <= 0:
        return []

    seed_set = {term.strip().lower() for term in seed_keywords if term.strip()}
    documents = [_tokenize(text) for text in _record_texts(
        records, include_post_text=include_post_text
    )]
    # Drop empty documents so they neither inflate N nor skew IDF.
    documents = [doc for doc in documents if doc]
    if not documents:
        return []

    if use_sklearn:
        candidates = _extract_candidates_sklearn(documents, seed_set)
        if candidates is not None:
            return _rank_and_cap(candidates, top_n)

    candidates = _extract_candidates_stdlib(documents, seed_set)
    return _rank_and_cap(candidates, top_n)


def _extract_candidates_stdlib(
    documents: list[list[str]],
    seed_set: set[str],
) -> list[Candidate]:
    """Stdlib TF-IDF-lite scorer (the deterministic default path).

    Counts total occurrences and document frequency per term across
    ``documents``, drops stopwords and seed terms, and assigns each surviving
    term the ``count * log((1+N)/(1+df))`` weight. Returns unranked candidates;
    :func:`_rank_and_cap` imposes the stable ordering.
    """
    n_docs = len(documents)
    total_counts: Counter[str] = Counter()
    doc_frequency: Counter[str] = Counter()

    for doc in documents:
        total_counts.update(doc)
        for term in set(doc):
            doc_frequency[term] += 1

    candidates: list[Candidate] = []
    for term, count in total_counts.items():
        if term in STOPWORDS or term in seed_set:
            continue
        df = doc_frequency[term]
        idf = math.log((1 + n_docs) / (1 + df))
        score = count * idf
        candidates.append(
            Candidate(
                term=term,
                score=score,
                document_frequency=df,
                total_count=count,
            )
        )
    return candidates


def _extract_candidates_sklearn(
    documents: list[list[str]],
    seed_set: set[str],
) -> Optional[list[Candidate]]:
    """scikit-learn TF-IDF scorer, lazily imported; ``None`` if unavailable.

    Opt-in only (``use_sklearn=True``). Imports ``sklearn`` *inside* the function
    so module import never depends on the optional ``analysis`` extra. Returns
    ``None`` -- signalling the caller to fall back to the stdlib scorer -- when
    sklearn is not installed, so requesting it in the base environment degrades
    gracefully instead of raising.
    """
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer  # type: ignore
    except Exception:
        return None

    joined = [" ".join(doc) for doc in documents]
    vectorizer = TfidfVectorizer(
        lowercase=False,
        token_pattern=r"\S+",
        stop_words=list(STOPWORDS),
    )
    matrix = vectorizer.fit_transform(joined)
    terms = vectorizer.get_feature_names_out()
    # Aggregate TF-IDF weight across documents as the relevance score.
    summed = matrix.sum(axis=0)
    binary = (matrix > 0).sum(axis=0)

    total_counts: Counter[str] = Counter()
    for doc in documents:
        total_counts.update(doc)

    candidates: list[Candidate] = []
    for idx, term in enumerate(terms):
        if term in seed_set:
            continue
        score = float(summed[0, idx])
        df = int(binary[0, idx])
        candidates.append(
            Candidate(
                term=str(term),
                score=score,
                document_frequency=df,
                total_count=int(total_counts.get(term, df)),
            )
        )
    return candidates


def _rank_and_cap(candidates: list[Candidate], top_n: int) -> list[Candidate]:
    """Stable-rank candidates and cap at ``top_n``.

    Sort key: score descending, then document frequency descending, then the
    term ascending. The final term tie-break makes the ordering a total order,
    so the same candidate set always ranks identically (determinism).
    """
    ranked = sorted(
        candidates,
        key=lambda c: (-c.score, -c.document_frequency, c.term),
    )
    return ranked[:top_n]


def review_candidates(
    candidates: Sequence[Candidate],
    reviewer: Reviewer,
) -> ApprovalOutcome:
    """Run the human-approval gate over ``candidates`` and record the outcome.

    Hands the ranked candidates to the injected ``reviewer`` (a CLI prompt, a
    test's pre-recorded decisions, ...) and collects the terms it approves. The
    reviewer's return is treated as a *decision over the presented candidates*:
    any returned term that is not actually a candidate is discarded (a reviewer
    cannot approve a term that was never offered), approvals are de-duplicated,
    and the result preserves the candidates' ranked order so downstream
    collection and reporting see a stable term order.

    This function is the explicit gate Requirement 2.5 demands: it returns an
    :class:`ApprovalOutcome` -- it never issues a collection call -- so the
    caller must take a separate step (:func:`collect_snowball`) to act on the
    approvals. An empty approval set yields ``any_approved is False`` rather than
    raising (Requirement 2.6).
    """
    candidate_terms = [c.term for c in candidates]
    candidate_lookup = set(candidate_terms)

    raw_approved = reviewer(candidates)
    approved_set = {
        term.strip()
        for term in (raw_approved or [])
        if term and term.strip() in candidate_lookup
    }
    # Preserve ranked order; de-duplicate implicitly via the set membership.
    ordered_approved = tuple(
        term for term in candidate_terms if term in approved_set
    )
    return ApprovalOutcome(
        candidates=tuple(candidates),
        approved=ordered_approved,
    )


def collect_snowball(
    adapter: PlatformAdapter,
    approved_terms: Sequence[str],
    *,
    context: AdapterContext,
) -> Iterator[CollectedPost]:
    """Tier 3 collection: keyword-driven over *human-approved* terms only.

    Drives ``adapter.search_posts(approved_terms, context=context)`` -- the same
    keyword path Tier 1 uses, because approved snowball terms are simply
    human-vetted keywords -- and yields a normalized :class:`CollectedPost` per
    post with:

    * ``discovery_tier=SNOWBALL`` forced on the post (Requirement 2.3),
    * ``keyword_match`` set to the matched approved terms, guaranteed non-empty
      so snowball records stay traceable (Requirement 2.9 / 11.6); the adapter's
      per-post match is used when present, else the full approved-term list,
    * ``sample_method`` taken from the adapter, falling back to
      ``"snowball_keyword_search"`` when unset (Requirement 2.8).

    **The approval gate is structural here**: when ``approved_terms`` is empty
    this function issues *no* collection call and yields nothing (Requirement
    2.5 / 2.6). Only a non-empty, human-approved list reaches
    ``adapter.search_posts``. Yields lazily; unmappable posts are skipped
    (Requirement 3.8).
    """
    normalized_terms = [t.strip() for t in approved_terms if t and t.strip()]
    if not normalized_terms:
        # No approved term -> no Tier 3 call. This is the enforcement point for
        # "no collection before approval" (2.5) and "none approved -> skip" (2.6).
        return

    fetched_posts: Iterable[FetchedPost] = adapter.search_posts(
        normalized_terms, context=context
    )
    for fetched in fetched_posts:
        group = _normalize_group(
            fetched,
            adapter,
            discovery_tier=DiscoveryTier.SNOWBALL,
            sample_method=_resolve_sample_method(
                fetched, DEFAULT_SNOWBALL_SAMPLE_METHOD
            ),
            keyword_match=_resolve_snowball_keyword_match(
                fetched, normalized_terms
            ),
        )
        if group is not None:
            yield group


def _resolve_snowball_keyword_match(
    fetched: FetchedPost,
    approved_terms: list[str],
) -> list[str]:
    """Resolve the non-empty ``keyword_match`` for a snowball-tier record.

    Mirrors the seed-tier resolution in :mod:`.tiers`: prefer the adapter's
    per-post match (the exact approved terms this post matched) and fall back to
    the full approved-term list so the record always carries a non-empty match
    and stays traceable (Requirement 2.9 / 11.6).
    """
    if fetched.keyword_match:
        return list(fetched.keyword_match)
    return list(approved_terms)


def run_snowball(
    adapter: PlatformAdapter,
    records: Iterable[CollectedPost],
    seed_keywords: Iterable[str],
    *,
    context: AdapterContext,
    reviewer: Reviewer = None,  # type: ignore[assignment]
    top_n: int = DEFAULT_CANDIDATE_LIMIT,
    include_post_text: bool = False,
    use_sklearn: bool = False,
) -> SnowballResult:
    """End-to-end Tier 3: extract -> human-approve -> collect, as one call.

    Orchestrates the three Tier 3 steps in the one order Requirement 2 allows:

    1. :func:`extract_candidates` over the already-collected ``records``
       (excluding ``seed_keywords``).
    2. :func:`review_candidates` through the injected ``reviewer`` -- the
       human-approval gate. When ``reviewer`` is omitted it defaults to
       :func:`reject_all_reviewer`, the safe default that approves nothing, so
       Tier 3 never runs implicitly.
    3. :func:`collect_snowball` **iff** the reviewer approved at least one term.

    Returns a :class:`SnowballResult` capturing the candidates considered, the
    approved terms, the collected post groups, and whether Tier 3 ran. In the
    none-approved case it returns a result with ``ran=False`` and empty
    ``collected`` -- Tier 3 is skipped and the caller continues without aborting
    (Requirement 2.6); it never raises on empty approval.

    ``records`` is materialized once (it is iterated only for extraction here),
    so a generator may be passed safely.
    """
    if reviewer is None:
        reviewer = reject_all_reviewer

    materialized = list(records)
    candidates = extract_candidates(
        materialized,
        seed_keywords,
        top_n=top_n,
        include_post_text=include_post_text,
        use_sklearn=use_sklearn,
    )
    outcome = review_candidates(candidates, reviewer)

    if not outcome.any_approved:
        return SnowballResult(
            candidates=list(candidates),
            approved_terms=[],
            collected=[],
            ran=False,
        )

    collected = list(
        collect_snowball(adapter, outcome.approved_terms, context=context)
    )
    return SnowballResult(
        candidates=list(candidates),
        approved_terms=outcome.approved_terms,
        collected=collected,
        ran=True,
    )


# --------------------------------------------------------------------------- #
# Reviewer helpers
# --------------------------------------------------------------------------- #
# The real pipeline injects a human-driven reviewer (CLI / web form). These
# helpers cover the safe default and the testing/scripted cases. NONE of them
# silently auto-approves in a real path: the default is reject-all, and the
# auto-approve helper is explicitly named so its use is a deliberate choice.


def reject_all_reviewer(candidates: Sequence[Candidate]) -> list[str]:
    """Safe default reviewer: approve nothing.

    Forces explicit human approval -- with this reviewer, Tier 3 is always
    skipped (Requirement 2.6 path), which is the correct conservative behavior
    when no real reviewer has been wired in. :func:`run_snowball` uses this when
    no ``reviewer`` is supplied.
    """
    return []


def approve_terms_reviewer(terms: Iterable[str]) -> Reviewer:
    """Build a reviewer that approves exactly the given ``terms`` (scripted).

    Useful for tests and for replaying a recorded human decision: the returned
    reviewer approves the intersection of ``terms`` with whatever candidates it
    is shown (:func:`review_candidates` discards any term that was not an actual
    candidate). This is an *explicit* approval of a known subset -- not blanket
    auto-approval.
    """
    wanted = {t.strip() for t in terms if t and t.strip()}

    def _reviewer(candidates: Sequence[Candidate]) -> list[str]:
        return [c.term for c in candidates if c.term in wanted]

    return _reviewer


def auto_approve_reviewer(candidates: Sequence[Candidate]) -> list[str]:
    """Testing-only reviewer that approves *every* candidate.

    Clearly named so its use is an obvious, deliberate choice. Do **not** wire
    this into a real collection path -- it defeats the human-approval gate. It
    exists purely to exercise the collection branch in tests.
    """
    return [c.term for c in candidates]
