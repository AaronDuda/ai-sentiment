"""Phase 2 of the analysis pipeline: deterministic sentiment reason scoring.

Scores already-kept comments with lexicon sentiment (VADER + AFINN) and
extracts aspect/opinion-word pairs via dependency parsing against a fixed
aspect taxonomy, flipping polarity on negation (Requirements 7.6, 7.9, 7.10,
7.11). Everything here is deterministic: same input -> same scores
(Requirement 7.14).

Optional dependencies (``analysis`` extra) are imported lazily so importing
this module never requires them. ``vaderSentiment`` and ``afinn`` back the
lexicon scores; ``spacy`` + ``en_core_web_sm`` back the ABSA dependency parse.
A clear error is raised only when a scorer that needs a missing package is
actually used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from ..models import AspectSentiment

__all__ = [
    "ASPECT_TAXONOMY",
    "VaderScores",
    "score_vader",
    "score_afinn",
    "extract_aspaverse_sentiments",
    "extract_aspect_sentiments",
]

#: Fixed aspect taxonomy (design Phase 2). aspect_category -> example terms.
ASPECT_TAXONOMY: dict[str, list[str]] = {
    "Energy & Environment": ["power consumption", "energy usage", "water usage",
                             "water", "energy", "power", "carbon footprint",
                             "emissions", "grid", "electricity"],
    "Labor & Economy": ["jobs", "workers", "automation", "unemployment",
                        "wages", "displacement", "layoffs"],
    "Safety & Alignment": ["safety", "alignment", "risk", "existential",
                           "control", "dangerous"],
    "Privacy & Surveillance": ["privacy", "surveillance", "data collection",
                              "tracking", "facial recognition"],
    "Creativity & Autonomy": ["art", "creativity", "writing", "original",
                             "replacement", "human expression"],
    "Regulation & Policy": ["regulation", "legislation", "law", "ban",
                           "oversight", "government"],
    "Infrastructure Cost": ["cost", "expensive", "investment", "billions",
                           "subsidy", "profit"],
}

#: Simple negation cues used by the fallback ABSA path.
_NEGATIONS = {"not", "no", "never", "n't", "without", "cannot", "can't", "don't"}


@dataclass(frozen=True)
class VaderScores:
    compound: float
    positive: float
    negative: float
    neutral: float


def score_vader(text: str) -> VaderScores:
    """Compute VADER sentiment (lazy import of vaderSentiment).

    Deterministic lexicon scoring tuned for social-media text (Requirement 7.6).
    """
    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "vaderSentiment is required for Phase 2 sentiment scoring; "
            "install the 'analysis' extra."
        ) from exc
    analyzer = SentimentIntensityAnalyzer()
    s = analyzer.polarity_scores(text or "")
    return VaderScores(compound=s["compound"], positive=s["pos"],
                       negative=s["neg"], neutral=s["neu"])


def score_afinn(text: str) -> float:
    """Compute an AFINN intensity score (lazy import of afinn)."""
    try:
        from afinn import Afinn
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "afinn is required for Phase 2 intensity scoring; install the "
            "'analysis' extra."
        ) from exc
    return float(Afinn().score(text or ""))


def _match_aspect(token_lemma: str) -> Optional[str]:
    """Return the aspect category a term belongs to, or None."""
    lemma = token_lemma.lower()
    for category, terms in ASPECT_TAXONOMY.items():
        for term in terms:
            if lemma == term or lemma in term.split():
                return category
    return None


def extract_aspect_sentiments(text: str, *, nlp=None) -> list[AspectSentiment]:
    """Extract (aspect, opinion-word) pairs via spaCy dependency parsing.

    Finds opinion adjectives/adverbs attached (``amod``/``advmod``/``nsubj``)
    to noun phrases matching :data:`ASPECT_TAXONOMY`; flips polarity when a
    ``neg`` dependency is present (Requirements 7.10, 7.11). Deterministic.
    ``nlp`` may be injected (a loaded spaCy pipeline) for tests; otherwise it is
    loaded lazily.
    """
    if nlp is None:
        try:
            import spacy
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "spaCy is required for aspect-based sentiment analysis; "
                "install the 'analysis' extra and the en_core_web_sm model."
            ) from exc
        nlp = spacy.load("en_core_web_sm")

    doc = nlp(text or "")
    results: list[AspectSentiment] = []
    for token in doc:
        category = _match_aspect(token.lemma_)
        if category is None:
            continue
        # Find an opinion word governing or modifying this aspect token.
        opinion = None
        for child in list(token.children) + [token.head]:
            if child.pos_ in ("ADJ", "ADV"):
                opinion = child
                break
        if opinion is None:
            continue
        negated = any(c.dep_ == "neg" for c in opinion.children) or any(
            c.dep_ == "neg" for c in token.children
        )
        # Base polarity from the opinion word via AFINN-like sign; use lexicon.
        base = score_afinn(opinion.text)
        polarity = -base if negated else base
        results.append(AspectSentiment(
            aspect_term=token.text,
            aspect_category=category,
            opinion_word=opinion.text,
            polarity=float(polarity),
            negated=bool(negated),
            sentence_span=token.sent.text if token.has_vector or token.sent else text,
        ))
    return results
