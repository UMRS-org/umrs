"""Availability rules for durable job values owned by optional extensions.

The enum remains the durable-data authority.  This module holds the small
error/grace vocabulary shared by REST, dispatch and reconciliation without
importing an extension package.  An unavailable persisted row is terminal only
after ``UMRS_EXTENSION_PENDING_TIMEOUT_SECONDS`` (default 300), measured from
its persisted state change (or creation for a legacy row).
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any

from .models import JobType

EXTENSION_JOB_TYPES = frozenset({JobType.COMPANION_WORKER, JobType.FRONTEND_SESSION})
EXTENSION_NOT_ENABLED = "extension_not_enabled"
EXTENSION_PENDING_TIMEOUT_ENV = "UMRS_EXTENSION_PENDING_TIMEOUT_SECONDS"
DEFAULT_EXTENSION_PENDING_TIMEOUT_SECONDS = 300.0


class ExtensionJobUnavailableError(RuntimeError):
    """Base class for an extension-owned lane that cannot dispatch here."""

    def __init__(self, job_type: JobType, detail: str) -> None:
        self.job_type = job_type
        self.code = EXTENSION_NOT_ENABLED
        super().__init__(detail)


class UnregisteredJobTypeError(ExtensionJobUnavailableError):
    """The job type has no registered extension lane in this process."""

    def __init__(self, job_type: JobType) -> None:
        super().__init__(
            job_type,
            f"{job_type.value} lane not configured on this server: "
            "extension_not_enabled (no registered extension lane)",
        )


class UnavailableJobTypeError(ExtensionJobUnavailableError):
    """A registered extension exists, but its lane did not construct."""

    def __init__(self, job_type: JobType, detail: str = "") -> None:
        suffix = f": {detail}" if detail else ""
        super().__init__(
            job_type,
            f"{job_type.value} lane not configured on this server: "
            f"extension_not_enabled (registered but unconstructible{suffix})",
        )


class ExtensionDrainRequired(RuntimeError):
    """Refuse generic recovery while live extension sandboxes need draining."""

    code = "extension_drain_required"

    def __init__(
        self, job_ids: list[str], *, session_ids: list[str] | None = None
    ) -> None:
        self.job_ids = tuple(job_ids)
        self.session_ids = tuple(session_ids or ())
        super().__init__(
            f"{self.code}: live frontend venue records require the R4 admin drain "
            "while the extension lane is enabled; generic restart recovery is "
            "refused (jobs: "
            + ", ".join(job_ids[:20])
            + "; sessions: "
            + ", ".join(self.session_ids[:20])
            + ")"
        )


def is_extension_job_type(job_type: JobType) -> bool:
    return job_type in EXTENSION_JOB_TYPES


def extension_pending_timeout_seconds(
    environ: Mapping[str, str] | None = None,
) -> float:
    """Read the non-negative grace limit, failing safe to the named default."""
    source = os.environ if environ is None else environ
    raw = source.get(EXTENSION_PENDING_TIMEOUT_ENV)
    try:
        value = (
            float(raw) if raw is not None else DEFAULT_EXTENSION_PENDING_TIMEOUT_SECONDS
        )
    except (TypeError, ValueError):
        return DEFAULT_EXTENSION_PENDING_TIMEOUT_SECONDS
    return max(0.0, value)


def extension_pending_expired(
    job: Any,
    *,
    now: datetime | None = None,
    environ: Mapping[str, str] | None = None,
) -> bool:
    """Whether an unavailable job has exhausted its persisted pending grace."""
    since = getattr(job, "last_state_change_at", None) or getattr(
        job, "created_at", None
    )
    if not isinstance(since, datetime):
        return False
    current = now or datetime.now(timezone.utc)
    if since.tzinfo is None:
        since = since.replace(tzinfo=timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    return (current - since).total_seconds() >= extension_pending_timeout_seconds(
        environ
    )


__all__ = [
    "DEFAULT_EXTENSION_PENDING_TIMEOUT_SECONDS",
    "EXTENSION_JOB_TYPES",
    "EXTENSION_NOT_ENABLED",
    "EXTENSION_PENDING_TIMEOUT_ENV",
    "ExtensionDrainRequired",
    "ExtensionJobUnavailableError",
    "UnavailableJobTypeError",
    "UnregisteredJobTypeError",
    "extension_pending_expired",
    "extension_pending_timeout_seconds",
    "is_extension_job_type",
]
