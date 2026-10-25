"""Partitioned JSONL / CSV / SQLite writers for normalized records.

This module implements task 4.1 of the storage layer: given a batch of
:class:`~ai_sentiment_scraper.models.Post` and
:class:`~ai_sentiment_scraper.models.Comment` records and a
:class:`~ai_sentiment_scraper.models.JobConfig`, write each record to every
format listed in ``JobConfig.output_formats`` -- and only those formats --
beneath ``JobConfig.output_dir`` and nowhere else (Requirements 9.1, 4.8).

Partitioning (Requirement 9.4)
------------------------------
Records are grouped by a partition key of ``(platform, UTC-calendar-day)``
where the day is the ``YYYY-MM-DD`` portion of each record's ``collected_at``
timestamp. On disk this becomes::

    <output_dir>/<platform>/<YYYY-MM-DD>/posts.<ext>
    <output_dir>/<platform>/<YYYY-MM-DD>/comments.<ext>

Posts and comments are written to separate files within a partition so the
two record kinds stay independently queryable. SQLite keeps them in separate
``posts`` and ``comments`` tables inside a single ``records.db`` per partition.

Format details
--------------
* **JSON Lines** (``.jsonl``): one JSON object per line, serialized with
  pydantic's ``model_dump(mode="json")`` so nested models, enums, and
  datetimes serialize cleanly.
* **CSV** (``.csv``): a flattened, rectangular table built with pandas. Nested
  objects (``engagement``, ``gate``, ``analysis``) are flattened with
  dotted-path column names (e.g. ``engagement.likes``); lists and free-form
  dicts (``keyword_match``, ``raw_platform_data``, ``gate.evidence``, ...) are
  JSON-encoded into a single cell. The header is the stable union of all keys
  across the partition's records, so every data row has the same field count.
* **SQLite** (``.db``): stdlib :mod:`sqlite3`. One row per record; nested
  structures are stored as JSON text columns. Separate ``posts`` and
  ``comments`` tables.

Design for task 4.2
--------------------
The low-level primitive :func:`write_partition_file` takes an explicit list of
already-serialized record dicts plus a target path and format, and performs the
actual write. Task 4.2 (dedup by ``record_id``, run manifest, atomic
write / rollback, owner-only permissions) can call this primitive *after*
deduplicating and can wrap it with atomic-rename / permission logic without a
rewrite of the partitioning or serialization code here.
"""

from __future__ import annotations

import json
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence, Union

from ..models import Comment, JobConfig, OutputFormat, Post

__all__ = [
    "RecordKind",
    "FILE_EXTENSIONS",
    "partition_key",
    "partition_dir",
    "serialize_record",
    "flatten_record",
    "write_partition_file",
    "write_records",
]

Record = Union[Post, Comment]
RecordKind = str  # "posts" | "comments"

POSTS = "posts"
COMMENTS = "comments"

#: File extension used for each output format.
FILE_EXTENSIONS: dict[OutputFormat, str] = {
    OutputFormat.JSON: "jsonl",
    OutputFormat.CSV: "csv",
    OutputFormat.SQLITE: "db",
}

#: Single SQLite database filename per partition (holds both tables).
SQLITE_DB_NAME = "records.db"


def partition_key(record: Record) -> tuple[str, str]:
    """Return the ``(platform, YYYY-MM-DD)`` partition key for a record.

    The calendar day is taken from the UTC ``collected_at`` timestamp. The
    schema stores ``collected_at`` as a timezone-aware :class:`datetime`
    (pydantic parses the ISO 8601 UTC string on construction); we read its
    date component directly. ``platform`` uses the enum's string value.
    """
    platform_value = record.platform.value
    day = record.collected_at.date().isoformat()
    return platform_value, day


def partition_dir(output_dir: Path, platform: str, day: str) -> Path:
    """Build the partition directory ``<output_dir>/<platform>/<day>``."""
    return output_dir / platform / day


def serialize_record(record: Record) -> dict[str, Any]:
    """Serialize a record to a JSON-ready dict via pydantic.

    ``mode="json"`` renders nested models, enums, and datetimes to primitive,
    JSON-serializable values (enums to their ``str`` values, datetimes to ISO
    strings).
    """
    return record.model_dump(mode="json")


def _json_cell(value: Any) -> str:
    """JSON-encode a nested/compound value for a single tabular cell."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def flatten_record(data: Mapping[str, Any]) -> dict[str, Any]:
    """Flatten a serialized record into a rectangular, CSV-friendly row.

    Rules:

    * Nested dicts are flattened recursively with dotted-path keys
      (``engagement.likes``, ``gate.status``, ``analysis.vader_compound``).
    * Lists are JSON-encoded into a single cell (``keyword_match`` ->
      ``'["ai","llm"]'``). This keeps variable-length fields from exploding
      the column set while remaining losslessly parseable.
    * ``raw_platform_data`` is always JSON-encoded whole (never flattened) so
      arbitrary per-platform payloads cannot destabilize the CSV header.
    * Scalars (str / int / float / bool / None) pass through unchanged.
    """
    flat: dict[str, Any] = {}
    for key, value in data.items():
        if key == "raw_platform_data":
            flat[key] = _json_cell(value)
        elif isinstance(value, Mapping):
            for sub_key, sub_value in flatten_record(value).items():
                flat[f"{key}.{sub_key}"] = sub_value
        elif isinstance(value, (list, tuple)):
            flat[key] = _json_cell(list(value))
        else:
            flat[key] = value
    return flat


def _ensure_within(output_dir: Path, target: Path) -> None:
    """Guard: refuse to write anywhere outside ``output_dir`` (Req 4.8)."""
    out = output_dir.resolve()
    resolved = target.resolve()
    if out != resolved and out not in resolved.parents:
        raise ValueError(
            f"Refusing to write outside output_dir: {resolved} is not under {out}"
        )


def write_partition_file(
    path: Path,
    fmt: OutputFormat,
    records: Sequence[Mapping[str, Any]],
    *,
    kind: RecordKind,
) -> Path:
    """Write already-serialized ``records`` to ``path`` in ``fmt``.

    This is the low-level write primitive. It assumes the caller has already
    grouped records into the correct partition, serialized each to a plain
    dict (see :func:`serialize_record`), and chosen the destination path. It
    creates parent directories as needed and returns the path written.

    Task 4.2 wraps this primitive to add dedup, atomic-rename, rollback, and
    owner-only permissions; keeping the raw write isolated here means that
    layer can be added without touching serialization/partition logic.

    Args:
        path: Destination file path. For SQLite this is the database file; the
            table used is derived from ``kind``.
        fmt: The output format to emit.
        records: The serialized record dicts to write.
        kind: ``"posts"`` or ``"comments"`` -- selects the SQLite table name
            and is informational for the other formats.

    Returns:
        The path that was written.
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    if fmt is OutputFormat.JSON:
        _write_jsonl(path, records)
    elif fmt is OutputFormat.CSV:
        _write_csv(path, records)
    elif fmt is OutputFormat.SQLITE:
        _write_sqlite(path, records, table=kind)
    else:  # pragma: no cover - OutputFormat is a closed enum
        raise ValueError(f"Unsupported output format: {fmt!r}")

    return path


def _write_jsonl(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    """One JSON object per line, UTF-8, newline-terminated."""
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False))
            fh.write("\n")


def _write_csv(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    """Flattened, rectangular CSV via pandas with a stable union header."""
    import pandas as pd

    flattened = [flatten_record(record) for record in records]
    # Stable union of all columns across the partition so every row has the
    # same field count even when records vary (e.g. null analysis blocks).
    columns: list[str] = []
    seen: set[str] = set()
    for row in flattened:
        for col in row:
            if col not in seen:
                seen.add(col)
                columns.append(col)

    frame = pd.DataFrame(flattened, columns=columns or None)
    frame.to_csv(path, index=False)


def _write_sqlite(
    path: Path, records: Sequence[Mapping[str, Any]], *, table: str
) -> None:
    """Write records to ``table`` inside a SQLite DB at ``path``.

    Columns are the union of flattened keys across the records; nested/compound
    values are stored as JSON text. ``record_id`` is the primary key so the
    table stays queryable and keyed consistently with the schema.
    """
    flattened = [flatten_record(record) for record in records]

    columns: list[str] = []
    seen: set[str] = set()
    for row in flattened:
        for col in row:
            if col not in seen:
                seen.add(col)
                columns.append(col)

    # Always have a record_id column (it is present on every schema record).
    if "record_id" not in seen and flattened:
        columns.insert(0, "record_id")
        seen.add("record_id")

    conn = sqlite3.connect(path)
    try:
        quoted = ", ".join(f'"{c}"' for c in columns)
        pk = ' , PRIMARY KEY ("record_id")' if "record_id" in seen else ""
        col_defs = ", ".join(f'"{c}"' for c in columns)
        conn.execute(
            f'CREATE TABLE IF NOT EXISTS "{table}" ({col_defs}{pk})'
            if columns
            else f'CREATE TABLE IF NOT EXISTS "{table}" ("record_id")'
        )

        if columns and flattened:
            placeholders = ", ".join("?" for _ in columns)
            insert = f'INSERT OR REPLACE INTO "{table}" ({quoted}) VALUES ({placeholders})'
            rows = [tuple(row.get(col) for col in columns) for row in flattened]
            conn.executemany(insert, rows)

        conn.commit()
    finally:
        conn.close()


def _group_by_partition(
    records: Iterable[Record],
) -> dict[tuple[str, str], list[Record]]:
    """Group records by their ``(platform, day)`` partition key."""
    groups: dict[tuple[str, str], list[Record]] = defaultdict(list)
    for record in records:
        groups[partition_key(record)].append(record)
    return dict(groups)


def write_records(
    posts: Sequence[Post],
    comments: Sequence[Comment],
    job_config: JobConfig,
) -> list[Path]:
    """Write a batch of posts and comments to all configured formats.

    For every output format in ``job_config.output_formats``, and for every
    ``(platform, UTC-day)`` partition present in the batch, write a posts file
    and/or a comments file beneath ``job_config.output_dir`` (Requirements
    9.1, 9.4, 4.8). Only non-empty files are produced: a partition with no
    posts yields no posts file, and likewise for comments.

    Args:
        posts: The normalized posts to write.
        comments: The normalized comments to write.
        job_config: Supplies ``output_formats`` and ``output_dir``.

    Returns:
        The list of file paths written, in a deterministic order.
    """
    output_dir = Path(job_config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    post_partitions = _group_by_partition(posts)
    comment_partitions = _group_by_partition(comments)

    written: list[Path] = []

    for fmt in job_config.output_formats:
        for kind, partitions in ((POSTS, post_partitions), (COMMENTS, comment_partitions)):
            for (platform, day), group in sorted(partitions.items()):
                if not group:
                    continue
                pdir = partition_dir(output_dir, platform, day)
                if fmt is OutputFormat.SQLITE:
                    target = pdir / SQLITE_DB_NAME
                else:
                    target = pdir / f"{kind}.{FILE_EXTENSIONS[fmt]}"

                _ensure_within(output_dir, target)
                serialized = [serialize_record(r) for r in group]
                write_partition_file(target, fmt, serialized, kind=kind)
                written.append(target)

    # Deduplicate the written list (SQLite posts+comments share one db file)
    # while preserving order.
    seen_paths: set[Path] = set()
    unique: list[Path] = []
    for p in written:
        if p not in seen_paths:
            seen_paths.add(p)
            unique.append(p)
    return unique
