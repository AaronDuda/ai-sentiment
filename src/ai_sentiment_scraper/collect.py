"""End-to-end collection entry point (task 15.1).

Composes the whole collection path into one callable:

    JobConfig + adapters [+ optional gate provider]
        -> orchestrator.run_job (fan-out, caps, filters, resilience)
        -> gate.run_gate_over_batch (Phase 0, optional; non-destructive)
        -> storage.write_batch (dedup, partitioned output, run manifest)
        -> CollectionSummary

This is the seam the AWS Collector Lambda and a local CLI both call. It writes
output and returns a summary. The heavy Phase 1-3 NLP is a separate offline
step over the stored data.

The Phase 0 gate is **optional**: pass ``gate_provider=None`` to collect and
store raw comments now and run the gate later over the stored data. This is the
"collect first, LLM later" path. When a provider is supplied, the gate runs
inline and every comment is retained with its gate decision set.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional

from .gate.llm import GateLLMProvider
from .gate.report import GateReport, run_gate_over_batch
from .models import JobConfig, Platform
from .orchestrator import RunResult, run_job
from .orchestrator.resilience import RetryConfig
from .storage import BatchWriteResult, write_batch

__all__ = ["CollectionSummary", "run_collection"]


@dataclass
class CollectionSummary:
    """What one end-to-end collection run produced."""

    run: RunResult
    gate_report: Optional[GateReport] = None
    write_result: Optional[BatchWriteResult] = None
    posts_written: int = 0
    comments_written: int = 0


def run_collection(
    config: JobConfig,
    adapters: Mapping[Platform, object],
    gate_provider: Optional[GateLLMProvider] = None,
    *,
    job_id: str,
    retry_config: Optional[RetryConfig] = None,
    platform_extras: Optional[Mapping[Platform, dict[str, Any]]] = None,
    write: bool = True,
) -> CollectionSummary:
    """Run collection (optionally gate) and store, returning a summary.

    1. ``run_job`` fans out across the enabled platforms, enforcing caps,
       filters, rate limits and resilience, returning grouped records.
    2. If ``gate_provider`` is given, ``run_gate_over_batch`` runs the
       non-destructive Phase 0 gate over every collected comment (retaining all
       of them) and produces a Gate_Report. If ``gate_provider`` is ``None``
       the gate is skipped -- comments are stored raw for later offline gating.
    3. ``write_batch`` deduplicates and writes the posts + comments to the
       configured output formats with a run manifest (unless ``write=False``).

    ``platform_extras`` is forwarded to :func:`run_job` and travels into each
    adapter's :class:`AdapterContext`. It carries per-run, per-platform
    discovery parameters -- notably the YouTube ``sweep_offset`` that rotates
    which time-windows and orderings a run searches, so successive runs cover
    different slices of the catalog and discover new videos rather than
    re-fetching the same ones (quota efficiency).
    """
    run = run_job(
        config,
        adapters,
        retry_config=retry_config,
        platform_extras=platform_extras,
    )

    gate_report: Optional[GateReport] = None
    if gate_provider is not None:
        gated_groups, gate_report = run_gate_over_batch(run.collected, gate_provider)
    else:
        gated_groups = run.collected

    posts = [g.post for g in gated_groups]
    comments = [c for g in gated_groups for c in g.comments]

    write_result = None
    if write:
        write_result = write_batch(posts, comments, config, job_id=job_id)

    return CollectionSummary(
        run=run,
        gate_report=gate_report,
        write_result=write_result,
        posts_written=len(posts),
        comments_written=len(comments),
    )
