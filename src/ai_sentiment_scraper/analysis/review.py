"""Phase 3 of the analysis pipeline: human-review CSV workflow (Requirement 7.12).

Exports auto-discovered topic buckets to a CSV for a researcher to rename,
merge, or discard, then imports the annotated CSV and writes a
``bucket_annotations.json`` mapping each comment_id to its final approved
bucket label -- preserving the original auto-labels (non-destructive audit
trail). Stdlib-only (csv, json); no heavy deps.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterable

from .topics import TopicBucket

__all__ = ["export_buckets_csv", "import_annotations", "REVIEW_COLUMNS"]

#: CSV columns: the auto-generated facts plus annotator action columns.
REVIEW_COLUMNS = [
    "bucket_id", "auto_label", "method", "stance", "comment_count",
    "top_terms", "example_1", "example_2", "example_3",
    # annotator fills these:
    "approved_label", "merge_into", "notes",
]


def export_buckets_csv(buckets: Iterable[TopicBucket], path: str | Path) -> Path:
    """Write one row per candidate bucket for human annotation."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=REVIEW_COLUMNS)
        writer.writeheader()
        for b in buckets:
            ex = (b.example_spans + ["", "", ""])[:3]
            writer.writerow({
                "bucket_id": b.bucket_id, "auto_label": b.auto_label,
                "method": b.method, "stance": b.stance,
                "comment_count": b.size, "top_terms": "; ".join(b.top_terms),
                "example_1": ex[0], "example_2": ex[1], "example_3": ex[2],
                "approved_label": "", "merge_into": "", "notes": "",
            })
    return path


def import_annotations(
    annotated_csv: str | Path,
    buckets: Iterable[TopicBucket],
    out_json: str | Path,
    *,
    annotated_by: str = "unknown",
) -> Path:
    """Read annotator decisions and write bucket_annotations.json (Req 7.12).

    A blank ``approved_label`` discards the bucket; ``merge_into`` redirects a
    bucket''s comments to another bucket''s approved label. Original auto-labels
    are preserved in the output (non-destructive audit trail). Maps each
    comment_id to its final approved bucket label.
    """
    bucket_by_id = {b.bucket_id: b for b in buckets}
    decisions: dict[str, dict] = {}
    with Path(annotated_csv).open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            bid = row.get("bucket_id", "").strip()
            if bid:
                decisions[bid] = row

    # Resolve approved label per bucket, following merge_into one hop.
    def approved_label(bid: str) -> str | None:
        row = decisions.get(bid)
        if not row:
            return None
        merge = (row.get("merge_into") or "").strip()
        if merge and merge in decisions:
            return (decisions[merge].get("approved_label") or "").strip() or None
        return (row.get("approved_label") or "").strip() or None

    buckets_out = []
    comment_to_label: dict[str, str] = {}
    for bid, bucket in bucket_by_id.items():
        label = approved_label(bid)
        buckets_out.append({
            "bucket_id": bid,
            "auto_label": bucket.auto_label,  # preserved
            "approved_label": label,
            "stance": bucket.stance,
            "comment_ids": list(bucket.comment_ids),
        })
        if label:
            for cid in bucket.comment_ids:
                comment_to_label[cid] = label

    out_json = Path(out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({
        "version": 1,
        "annotated_by": annotated_by,
        "buckets": buckets_out,
        "comment_to_approved_label": comment_to_label,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_json
