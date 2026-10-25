"""Deterministic post-collection NLP pipeline (Phases 1-3).

Topic/evidence discovery, sentiment reason scoring, and a CSV-based
human-review workflow. No LLM-generated categories are used here.

The heavy NLP dependencies (spaCy, scikit-learn, hdbscan, gensim,
vaderSentiment, afinn) live in the optional ``analysis`` extra and are
imported lazily inside the functions that need them, so importing this
package never requires them.
"""

from .topics import TopicBucket, discover_topics, extract_entities
from .sentiment import (
    ASPECT_TAXONOMY,
    VaderScores,
    extract_aspect_sentiments,
    score_afinn,
    score_vader,
)
from .review import REVIEW_COLUMNS, export_buckets_csv, import_annotations
from .pipeline import analyze_comments, run_analysis_pipeline

__all__ = [
    # Phase 1
    "TopicBucket",
    "discover_topics",
    "extract_entities",
    # Phase 2
    "ASPECT_TAXONOMY",
    "VaderScores",
    "score_vader",
    "score_afinn",
    "extract_aspect_sentiments",
    # Phase 3
    "REVIEW_COLUMNS",
    "export_buckets_csv",
    "import_annotations",
    # Orchestration
    "analyze_comments",
    "run_analysis_pipeline",
]
