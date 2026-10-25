"""Storage layer.

Serializes normalized records to JSON Lines, CSV, and/or SQLite;
deduplicates by record_id, partitions output by platform + UTC date,
and maintains a run manifest.

Task 4.1 provides the partitioned writers below. Dedup, the run manifest,
atomic-write/rollback, and owner-only file permissions are layered on in
task 4.2 around the :func:`write_partition_file` primitive.
"""

from .sink import (
    BatchWriteResult,
    StorageWriteError,
    dedup_records,
    set_owner_only_permissions,
    write_batch,
)
from .writers import (
    FILE_EXTENSIONS,
    RecordKind,
    flatten_record,
    partition_dir,
    partition_key,
    serialize_record,
    write_partition_file,
    write_records,
)

__all__ = [
    "FILE_EXTENSIONS",
    "RecordKind",
    "flatten_record",
    "partition_dir",
    "partition_key",
    "serialize_record",
    "write_partition_file",
    "write_records",
    # Task 4.2: dedup, atomic batch write, run manifest, owner-only perms.
    "BatchWriteResult",
    "StorageWriteError",
    "dedup_records",
    "set_owner_only_permissions",
    "write_batch",
]
