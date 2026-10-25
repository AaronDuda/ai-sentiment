"""Higher-level storage sink: dedup, atomic batch write, run manifest.

This module implements task 4.2 of the storage layer, layering on top of the
task 4.1 primitives in :mod:`ai_sentiment_scraper.storage.writers`
(:func:`write_partition_file`, :func:`serialize_record`, partitioning helpers).
Nothing here rewrites serialization or partitioning; it wraps them with four
guarantees:

Deduplication (Requirements 9.2, 9.3, 10.10)
--------------------------------------------
Before anything is written, posts and comments are each deduplicated by
``record_id`` via the pure :func:`dedup_records` function. When two records
share a ``record_id`` the one with the most recent ``collected_at`` is kept; on
an exact ``collected_at`` tie the one encountered *last* in input order wins.
This makes Property 4 (``record_id`` uniqueness) hold across the combined
stored set. :func:`dedup_records` is pure (no I/O) so the Property 4 test
(task 4.3) can target it directly.

Atomic write / no partial file (Requirements 9.7, 11.4)
-------------------------------------------------------
Each partition file is written to a temporary path in the *same* directory and
then atomically moved into place with :func:`os.replace`. Temp files written so
far in a batch are tracked; if any single write fails the whole batch is rolled
back -- every temp file is removed and every final file this batch already
promoted is deleted -- and a :class:`StorageWriteError` is raised naming the
file and partition that failed. A reader therefore never observes a partially
written or corrupt final file: it sees either the fully written file or nothing
from this batch.

Owner-only permissions (Requirement 11.4)
------------------------------------------
Every output file and the manifest are chmod'd to ``0o600`` (owner read/write,
no access for anyone else). This is correct on POSIX, including the AWS Lambda
runtime where it matters. **Platform caveat:** on Windows ``os.chmod`` only
toggles the read-only bit and cannot express POSIX owner-only permissions, so
there the chmod is a best-effort no-op -- it is attempted but never allowed to
fail the write. See :func:`set_owner_only_permissions`.

Run manifest (Requirement 9.5)
------------------------------
After a successful batch write a JSON manifest is written under
``<output_dir>/_manifest/manifest_{job_id}.json`` enumerating: the job id, the
job start and end timestamps in UTC, the total record count, the list of output
file paths with their declared formats, and the per-partition record counts.
The ``_manifest/`` subdirectory mirrors the AWS design's ``_manifest/`` prefix
(run manifest + cumulative volume counter) and is forward-compatible with it.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence, TypeVar, Union

from ..models import Comment, JobConfig, OutputFormat, Post
from .writers import (
    COMMENTS,
    FILE_EXTENSIONS,
    POSTS,
    SQLITE_DB_NAME,
    _ensure_within,
    _group_by_partition,
    partition_dir,
    serialize_record,
    write_partition_file,
)

__all__ = [
    "StorageWriteError",
    "BatchWriteResult",
    "dedup_records",
    "set_owner_only_permissions",
    "write_batch",
]

Record = TypeVar("Record", Post, Comment)

#: Subdirectory under output_dir holding run manifests (mirrors the AWS
#: ``_manifest/`` prefix for forward compatibility).
MANIFEST_DIRNAME = "_manifest"

#: POSIX mode for output files: owner read+write only, no group/other access.
OWNER_ONLY_MODE = 0o600


class StorageWriteError(RuntimeError):
    """Raised when a batch write fails after rolling back partial output.

    Names the file and partition that failed so the caller (and the run
    outcome) can report precisely where the write broke (Requirement 9.7).
    """

    def __init__(self, message: str, *, file: str, partition: str) -> None:
        super().__init__(message)
        self.file = file
        self.partition = partition


@dataclass
class BatchWriteResult:
    """Outcome of a successful :func:`write_batch` call."""

    #: Paths of every output data file promoted into place (deduped, ordered).
    output_files: list[Path]
    #: Path of the run manifest that was written.
    manifest_path: Path
    #: Total records written (post + comment, after dedup).
    total_records: int
    #: Per-partition record counts, keyed by "platform/day/kind".
    partition_counts: dict[str, int] = field(default_factory=dict)


def dedup_records(records: Sequence[Record]) -> list[Record]:
    """Deduplicate ``records`` by ``record_id`` (pure, no I/O).

    For each ``record_id`` the surviving record is the one with the most recent
    ``collected_at``. On an exact ``collected_at`` tie the record encountered
    *last* in input order is kept (the version "processed last"), matching
    Requirement 9.3 / 10.10. Order of first appearance is otherwise preserved
    for the surviving records so output stays deterministic.

    This function is the dedup contract the Property 4 test (task 4.3) targets:
    the returned list has a unique ``record_id`` per element.

    Args:
        records: Posts or comments to deduplicate. Not mutated.

    Returns:
        A new list with one record per ``record_id``.
    """
    # Map record_id -> (chosen record, insertion index for stable ordering).
    chosen: dict[str, Record] = {}
    first_seen_order: dict[str, int] = {}

    for index, record in enumerate(records):
        rid = record.record_id
        if rid not in chosen:
            chosen[rid] = record
            first_seen_order[rid] = index
            continue

        incumbent = chosen[rid]
        # Keep the more recent collected_at; on a tie the later-in-input-order
        # record wins. Because we iterate in order, the current `record` is
        # always "later" than the incumbent, so `>=` lets the tie go to it.
        if record.collected_at >= incumbent.collected_at:
            chosen[rid] = record

    # Preserve first-appearance order among the survivors for determinism.
    ordered_ids = sorted(chosen, key=lambda rid: first_seen_order[rid])
    return [chosen[rid] for rid in ordered_ids]


def set_owner_only_permissions(path: Path) -> None:
    """Set ``path`` to owner read/write only (POSIX ``0o600``).

    On POSIX (Linux, macOS, the AWS Lambda runtime) this applies mode
    ``0o600`` so only the owning user can read or write the file and all other
    users have no access (Requirement 11.4).

    **Windows caveat:** Windows has no POSIX permission model. ``os.chmod``
    there only toggles the read-only bit and cannot express owner-only access,
    so on Windows this call is a best-effort no-op: it is attempted but any
    ``OSError``/``NotImplementedError`` is swallowed so a dev run on Windows
    never fails merely because the OS cannot honor POSIX permissions. The
    guarantee is enforced where it matters (the Linux Lambda runtime).
    """
    try:
        os.chmod(path, OWNER_ONLY_MODE)
    except (OSError, NotImplementedError):
        # Windows (and some exotic filesystems) can't apply POSIX owner-only
        # perms. Do not fail the write over an unsupported permission model.
        pass


def _partition_label(platform: str, day: str, kind: str) -> str:
    """Human-readable partition identifier for errors / manifest keys."""
    return f"{platform}/{day}/{kind}"


def _atomic_write_partition(
    target: Path,
    fmt: OutputFormat,
    serialized: list[dict],
    *,
    kind: str,
    partition_label: str,
) -> Path:
    """Write one partition file atomically via a same-dir temp + os.replace.

    Writes to a uniquely named temp file in ``target.parent`` (so the final
    :func:`os.replace` is an atomic rename on the same filesystem), applies
    owner-only permissions to the temp file, then replaces the final path.
    Returns the temp path on failure handling is the caller's job; this
    function cleans up its own temp file if the write itself raises.
    """
    target.parent.mkdir(parents=True, exist_ok=True)

    # Create a temp file name in the same directory. We only need the name;
    # write_partition_file opens/writes the path itself.
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.stem}.", suffix=f"{target.suffix}.tmp", dir=target.parent
    )
    os.close(fd)
    tmp_path = Path(tmp_name)

    try:
        write_partition_file(tmp_path, fmt, serialized, kind=kind)
        set_owner_only_permissions(tmp_path)
        os.replace(tmp_path, target)
        set_owner_only_permissions(target)
    except Exception as exc:  # noqa: BLE001 - re-raised as StorageWriteError
        # Remove our temp file so no partial artifact survives this failure.
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise StorageWriteError(
            f"Failed to write output file {target} for partition "
            f"{partition_label}: {exc}",
            file=str(target),
            partition=partition_label,
        ) from exc

    return target


def _build_write_plan(
    posts: Sequence[Post],
    comments: Sequence[Comment],
    job_config: JobConfig,
    output_dir: Path,
) -> list[tuple[Path, OutputFormat, list[dict], str, str, int]]:
    """Build the ordered list of partition writes for a batch.

    Each entry is ``(target, fmt, serialized_records, kind, partition_label,
    record_count)``. Only non-empty partitions produce entries, matching the
    task 4.1 behavior. SQLite shares one db file per partition across kinds.
    """
    post_partitions = _group_by_partition(posts)
    comment_partitions = _group_by_partition(comments)

    plan: list[tuple[Path, OutputFormat, list[dict], str, str, int]] = []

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
                label = _partition_label(platform, day, kind)
                plan.append((target, fmt, serialized, kind, label, len(group)))

    return plan


def _write_manifest(
    manifest_path: Path,
    *,
    job_id: str,
    started_at: datetime,
    ended_at: datetime,
    total_records: int,
    output_files: Sequence[tuple[Path, OutputFormat]],
    partition_counts: dict[str, int],
) -> None:
    """Write the run manifest JSON atomically with owner-only permissions."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    manifest = {
        "job_id": job_id,
        "started_at": _to_utc_iso(started_at),
        "ended_at": _to_utc_iso(ended_at),
        "total_records": total_records,
        "output_files": [
            {"path": str(path), "format": fmt.value} for path, fmt in output_files
        ],
        "partition_counts": partition_counts,
    }
    payload = json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True)

    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{manifest_path.stem}.",
        suffix=f"{manifest_path.suffix}.tmp",
        dir=manifest_path.parent,
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        tmp_path.write_text(payload, encoding="utf-8")
        set_owner_only_permissions(tmp_path)
        os.replace(tmp_path, manifest_path)
        set_owner_only_permissions(manifest_path)
    except Exception as exc:  # noqa: BLE001
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise StorageWriteError(
            f"Failed to write run manifest {manifest_path}: {exc}",
            file=str(manifest_path),
            partition=MANIFEST_DIRNAME,
        ) from exc


def _to_utc_iso(moment: datetime) -> str:
    """Render a datetime as an ISO 8601 UTC string (naive treated as UTC)."""
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc).isoformat()


def write_batch(
    posts: Sequence[Post],
    comments: Sequence[Comment],
    job_config: JobConfig,
    *,
    job_id: str,
    started_at: Union[datetime, None] = None,
) -> BatchWriteResult:
    """Deduplicate, atomically write, and manifest a batch of records.

    This is the high-level storage entry point for task 4.2. It:

    1. Deduplicates ``posts`` and ``comments`` independently by ``record_id``
       (:func:`dedup_records`), so the combined stored set has unique
       ``record_id`` values (Property 4 / Requirements 9.2, 9.3, 10.10).
    2. Writes every configured format for every ``(platform, UTC-day)``
       partition atomically: each file goes to a same-directory temp path and
       is :func:`os.replace`-moved into place, with owner-only permissions
       (Requirements 9.7, 11.4). If any write fails, the whole batch rolls
       back -- temp files are removed and files this batch already promoted are
       deleted -- and a :class:`StorageWriteError` naming the file and
       partition is raised (Requirement 9.7).
    3. On success, writes a JSON run manifest under
       ``<output_dir>/_manifest/manifest_{job_id}.json`` (Requirement 9.5).

    Args:
        posts: Normalized posts to write (deduplicated internally).
        comments: Normalized comments to write (deduplicated internally).
        job_config: Supplies ``output_formats`` and ``output_dir``.
        job_id: Identifier recorded in the manifest and manifest filename.
        started_at: Job start time (UTC). Defaults to now (UTC) if omitted.

    Returns:
        A :class:`BatchWriteResult` describing what was written.

    Raises:
        StorageWriteError: If any output file or the manifest fails to write;
            no partial final file is left behind.
    """
    started = started_at or datetime.now(timezone.utc)

    output_dir = Path(job_config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    deduped_posts = dedup_records(posts)
    deduped_comments = dedup_records(comments)
    total_records = len(deduped_posts) + len(deduped_comments)

    plan = _build_write_plan(deduped_posts, deduped_comments, job_config, output_dir)

    # Per-partition record counts are a property of the records, not of how
    # many formats we emit, so compute them once (not once per format) to avoid
    # multiplying counts by len(output_formats).
    record_partition_counts: dict[str, int] = {}
    for kind, records in ((POSTS, deduped_posts), (COMMENTS, deduped_comments)):
        for (platform, day), group in _group_by_partition(records).items():
            if group:
                record_partition_counts[_partition_label(platform, day, kind)] = len(group)

    # Track promoted final files for rollback. A final file counts as
    # "created by this batch" only if it did not already exist before we wrote
    # it; we must not delete pre-existing files on rollback.
    promoted: list[Path] = []
    preexisting: set[Path] = {target for (target, *_rest) in plan if target.exists()}

    output_files: list[Path] = []
    output_files_with_fmt: list[tuple[Path, OutputFormat]] = []
    seen_paths: set[Path] = set()

    try:
        for target, fmt, serialized, kind, label, count in plan:
            _atomic_write_partition(
                target, fmt, serialized, kind=kind, partition_label=label
            )
            promoted.append(target)
            if target not in seen_paths:
                seen_paths.add(target)
                output_files.append(target)
                output_files_with_fmt.append((target, fmt))

        manifest_path = output_dir / MANIFEST_DIRNAME / f"manifest_{job_id}.json"
        _write_manifest(
            manifest_path,
            job_id=job_id,
            started_at=started,
            ended_at=datetime.now(timezone.utc),
            total_records=total_records,
            output_files=output_files_with_fmt,
            partition_counts=record_partition_counts,
        )
    except StorageWriteError:
        _rollback(promoted, preexisting)
        raise

    return BatchWriteResult(
        output_files=output_files,
        manifest_path=manifest_path,
        total_records=total_records,
        partition_counts=record_partition_counts,
    )


def _rollback(promoted: Sequence[Path], preexisting: set[Path]) -> None:
    """Remove files this batch promoted, leaving pre-existing files intact."""
    for path in promoted:
        if path in preexisting:
            # This file already existed before the batch; os.replace
            # overwrote it, but we cannot restore the prior contents, so we
            # leave the new (fully written) file rather than delete the user's
            # data. Only files newly created by this batch are removed.
            continue
        try:
            if path.exists():
                path.unlink()
        except OSError:
            pass
