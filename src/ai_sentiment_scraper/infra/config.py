"""Deployment configuration for the AWS CDK stack (task 14.1).

Pure dataclass + environment loading; no CDK import so this is safe to read in
any environment (including tests). The CDK stack and the Lambdas consume a
:class:`DeploymentConfig`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

__all__ = ["DeploymentConfig", "load_deployment_config"]


@dataclass(frozen=True)
class DeploymentConfig:
    """All knobs for the scheduled serverless batch pipeline (design table)."""

    collect_schedule: str = "rate(4 hours)"      # COLLECT_SCHEDULE
    reaper_schedule: str = "rate(1 day)"          # REAPER_SCHEDULE
    max_data_bytes: Optional[int] = None          # MAX_DATA_BYTES (primary)
    max_records: Optional[int] = None             # MAX_RECORDS (primary)
    max_days: int = 30                            # MAX_DAYS (backstop)
    notify_email: Optional[str] = None            # NOTIFY_EMAIL
    s3_bucket_name: Optional[str] = None          # S3_BUCKET_NAME (retained)


def _int_or_none(v: Optional[str]) -> Optional[int]:
    if v is None or not str(v).strip():
        return None
    return int(v)


def load_deployment_config(env: Optional[dict] = None) -> DeploymentConfig:
    """Build a :class:`DeploymentConfig` from environment variables."""
    e = env if env is not None else os.environ
    return DeploymentConfig(
        collect_schedule=e.get("COLLECT_SCHEDULE", "rate(4 hours)"),
        reaper_schedule=e.get("REAPER_SCHEDULE", "rate(1 day)"),
        max_data_bytes=_int_or_none(e.get("MAX_DATA_BYTES")),
        max_records=_int_or_none(e.get("MAX_RECORDS")),
        max_days=int(e.get("MAX_DAYS", "30")),
        notify_email=e.get("NOTIFY_EMAIL") or None,
        s3_bucket_name=e.get("S3_BUCKET_NAME") or None,
    )
