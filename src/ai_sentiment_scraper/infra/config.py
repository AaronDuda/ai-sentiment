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

    collect_schedule: str = "cron(5 8 * * ? *)"   # COLLECT_SCHEDULE (daily, 5 min after the midnight-PT quota reset)
    reaper_schedule: str = "rate(1 day)"          # REAPER_SCHEDULE
    max_data_bytes: Optional[int] = None          # MAX_DATA_BYTES (primary)
    # Reaper record-count threshold. Defaults to 2,000,000 -- the production
    # value -- so a bare ``cdk deploy`` reproduces the running config instead of
    # resetting the cap. Override via the MAX_RECORDS env var.
    max_records: Optional[int] = 2_000_000        # MAX_RECORDS (primary)
    max_days: int = 30                            # MAX_DAYS (backstop)
    notify_email: Optional[str] = None            # NOTIFY_EMAIL
    s3_bucket_name: Optional[str] = None          # S3_BUCKET_NAME (retained)


def _int_or_none(v: Optional[str]) -> Optional[int]:
    if v is None or not str(v).strip():
        return None
    return int(v)


def load_deployment_config(env: Optional[dict] = None) -> DeploymentConfig:
    """Build a :class:`DeploymentConfig` from environment variables.

    An unset ``MAX_RECORDS`` falls back to the dataclass default (the
    production 2,000,000 cap) rather than ``None`` so a bare ``cdk deploy``
    reproduces the running threshold; set ``MAX_RECORDS`` to override it.
    """
    e = env if env is not None else os.environ
    defaults = DeploymentConfig()
    max_records = (
        _int_or_none(e["MAX_RECORDS"])
        if "MAX_RECORDS" in e and str(e.get("MAX_RECORDS")).strip()
        else defaults.max_records
    )
    return DeploymentConfig(
        collect_schedule=e.get("COLLECT_SCHEDULE", "cron(5 8 * * ? *)"),
        reaper_schedule=e.get("REAPER_SCHEDULE", "rate(1 day)"),
        max_data_bytes=_int_or_none(e.get("MAX_DATA_BYTES")),
        max_records=max_records,
        max_days=int(e.get("MAX_DAYS", "30")),
        notify_email=e.get("NOTIFY_EMAIL") or None,
        s3_bucket_name=e.get("S3_BUCKET_NAME") or None,
    )
