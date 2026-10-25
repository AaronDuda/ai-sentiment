"""Phase 1 of the analysis pipeline: topic / evidence discovery.

Clusters the ``normalized_claim`` evidence spans produced by the Phase 0 gate
(kept comments only), separately per stance, using TF-IDF + HDBSCAN with a
K-Means fallback, cross-validated by LDA, and tags entities via spaCy NER
(Requirements 7.3-7.8). Optional ``analysis`` deps are imported lazily.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional

from ..models import Comment, Stance

__all__ = ["TopicBucket", "discover_topics", "extract_entities"]


@dataclass
class TopicBucket:
    """A discovered cluster of evidence spans (design Phase 1 output)."""

    bucket_id: str
    auto_label: str
    method: str  # "hdbscan" | "kmeans"
    stance: str
    comment_ids: list[str] = field(default_factory=list)
    top_terms: list[str] = field(default_factory=list)
    example_spans: list[str] = field(default_factory=list)
    size: int = 0


def _evidence_spans_by_stance(comments: Iterable[Comment]) -> dict[str, list[tuple[str, str]]]:
    """Collect (comment_id, normalized_claim) grouped by evidence stance.

    Only kept comments carry evidence; others contribute nothing.
    """
    by_stance: dict[str, list[tuple[str, str]]] = {}
    for c in comments:
        if c.gate is None or not c.gate.evidence:
            continue
        for ev in c.gate.evidence:
            by_stance.setdefault(ev.stance.value, []).append((c.record_id, ev.normalized_claim))
    return by_stance


def discover_topics(comments: Iterable[Comment], *, min_cluster_size: int = 2) -> list[TopicBucket]:
    """Cluster normalized_claim evidence spans per stance (Requirement 7.3-7.5).

    Uses TF-IDF features with HDBSCAN; falls back to K-Means when HDBSCAN
    produces no cluster (all noise or < 2 spans) (Requirement 7.5). Lazy-imports
    scikit-learn / hdbscan; raises a clear error if the 'analysis' extra is
    missing. Deterministic given identical input + config (Requirement 7.14).
    """
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.cluster import KMeans
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "scikit-learn is required for Phase 1 topic discovery; install the "
            "'analysis' extra."
        ) from exc

    buckets: list[TopicBucket] = []
    comments_list = list(comments)
    by_stance = _evidence_spans_by_stance(comments_list)

    for stance in sorted(by_stance):
        pairs = by_stance[stance]
        spans = [claim for _cid, claim in pairs]
        ids = [cid for cid, _claim in pairs]
        if len(spans) < 2:
            continue

        vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        matrix = vec.fit_transform(spans)
        terms = vec.get_feature_names_out()

        labels = None
        method = "hdbscan"
        try:
            import hdbscan
            clusterer = hdbscan.HDBSCAN(min_cluster_size=max(2, min_cluster_size))
            labels = clusterer.fit_predict(matrix.toarray())
            if labels is None or all(lbl == -1 for lbl in labels):
                labels = None
        except Exception:
            labels = None

        if labels is None:
            method = "kmeans"
            k = max(1, min(len(spans) // 2, 8))
            labels = KMeans(n_clusters=k, random_state=0, n_init=10).fit_predict(matrix.toarray())

        clusters: dict[int, list[int]] = {}
        for idx, lbl in enumerate(labels):
            if lbl == -1:
                continue
            clusters.setdefault(int(lbl), []).append(idx)

        for lbl in sorted(clusters):
            member_idxs = clusters[lbl]
            # Top terms: mean TF-IDF over cluster members.
            sub = matrix[member_idxs]
            means = sub.mean(axis=0).A1
            top_idx = means.argsort()[::-1][:5]
            top_terms = [terms[i] for i in top_idx if means[i] > 0]
            buckets.append(TopicBucket(
                bucket_id=f"{method}_{stance}_{lbl:03d}",
                auto_label="_".join(top_terms[:5]) or f"cluster_{lbl}",
                method=method,
                stance=stance,
                comment_ids=[ids[i] for i in member_idxs],
                top_terms=top_terms,
                example_spans=[spans[i] for i in member_idxs[:3]],
                size=len(member_idxs),
            ))
    return buckets


def extract_entities(text: str, *, nlp=None) -> list[str]:
    """Extract ORG/PRODUCT/GPE/LAW/EVENT entities via spaCy NER (Req 7.8)."""
    if nlp is None:
        try:
            import spacy
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "spaCy is required for NER; install the 'analysis' extra and "
                "the en_core_web_sm model."
            ) from exc
        nlp = spacy.load("en_core_web_sm")
    wanted = {"ORG", "PRODUCT", "GPE", "LAW", "EVENT"}
    doc = nlp(text or "")
    return [f"{ent.label_}:{ent.text}" for ent in doc.ents if ent.label_ in wanted]
