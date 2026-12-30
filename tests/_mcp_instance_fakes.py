"""Shared fakes of the MCP instance tests: a job store kept in memory (real
``Job`` and ``JobAttempt`` rows), a podman that only answers ``inspect``, a
registry, and gateway-signed headers."""

from __future__ import annotations

import json
import subprocess
import uuid
from datetime import datetime, timezone
from types import SimpleNamespace

from umrs.jobs.models import (
    ACTIVE_ATTEMPT_STATUSES,
    AttemptStatus,
    Job,
    JobAttempt,
    JobStatus,
    JobType,
)
from umrs.jobs.store import (
    AttemptNotFoundError,
    InvalidTransitionError,
    JobNotFoundError,
)

from umrs_protocol.errors import ERROR_CODE_HEADER
from umrs_protocol.handshake_hmac import sign_claims

SECRET = "mcp-instances-secret"
_ENDED = (JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED)


def headers(user: str, project: str, admin: bool = False) -> dict[str, str]:
    return {
        "X-User-ID": user,
        "X-Verified-Project-ID": project,
        "X-Verified-Is-Admin": "true" if admin else "false",
        "X-Verified-HMAC": sign_claims(SECRET, user, project, admin),
    }


def code(answer) -> tuple[int, str]:
    """(status, typed error code) of an HTTP answer."""
    return answer.status_code, answer.headers.get(ERROR_CODE_HEADER, "")


class FakeJobStore:
    """The part of ``JobStore`` the instance code reads and cancels through."""

    def __init__(self, site_name: str = "site-a") -> None:
        self.site_name = site_name
        self.jobs: dict[str, Job] = {}
        self.attempts: dict[str, JobAttempt] = {}
        self.cancelled: list[tuple[str, str]] = []
        self.retried: list[str] = []
        self.restarted: list[str] = []

    def list_jobs(
        self, project_id=None, status=None, job_type=None, limit=100, offset=0, **_kw
    ):
        found = [
            job
            for job in self.jobs.values()
            if (not project_id or job.project_id == project_id)
            and (status is None or job.status == status)
            and (job_type is None or job.job_type == job_type)
        ]
        return found[offset : offset + limit]

    def get_job(self, job_id: str) -> Job:
        if job_id not in self.jobs:
            raise JobNotFoundError(job_id)
        return self.jobs[job_id]

    def get_attempt(self, attempt_id: str) -> JobAttempt:
        if attempt_id not in self.attempts:
            raise AttemptNotFoundError(attempt_id)
        return self.attempts[attempt_id]

    def cancel_job(self, job_id: str, reason: str = "user_cancelled") -> list[Job]:
        job = self.get_job(job_id)
        if job.status in _ENDED:
            raise InvalidTransitionError(job_id)
        job.status = JobStatus.CANCELLED
        self.cancelled.append((job_id, reason))
        return [job]

    def retry_job(self, job_id: str) -> None:
        job = self.get_job(job_id)
        if job.status not in (JobStatus.FAILED, JobStatus.CANCELLED):
            raise InvalidTransitionError(job_id)
        job.status = JobStatus.QUEUED
        job.active_attempt_id = None
        for old_attempt in self.attempts.values():
            if old_attempt.job_id == job_id:
                old_attempt.metrics = {
                    **old_attempt.metrics,
                    "not_counted": "retried",
                }
        self.retried.append(job_id)

    def restart_mcp_job(self, job_id: str) -> None:
        """The store's atomic restart: supersede attempts and requeue once."""
        job = self.get_job(job_id)
        if job.job_type != JobType.MCP_SERVER:
            raise InvalidTransitionError(job_id)
        self.restarted.append(job_id)
        now = datetime.now(timezone.utc)
        for attempt in self.attempts.values():
            if attempt.job_id != job_id:
                continue
            attempt.metrics = {
                **(attempt.metrics or {}),
                "not_counted": "retried",
            }
            if attempt.status in ACTIVE_ATTEMPT_STATUSES:
                attempt.status = AttemptStatus.FAILED
                attempt.ended_at = now
                attempt.exit_reason = "cancelled: mcp_restart"
        job.status = JobStatus.QUEUED
        job.active_attempt_id = None
        job.next_run_at = now
        job.last_state_change_at = now

    def create_attempt(self, job_id: str, backend: str) -> str:
        """The scheduler's next attempt, after the retry has requeued the job."""
        job = self.get_job(job_id)
        if job.status != JobStatus.QUEUED:
            raise InvalidTransitionError(job_id)
        attempt_no = 1 + max(
            (a.attempt_no for a in self.attempts.values() if a.job_id == job_id),
            default=0,
        )
        new_attempt = self.attempt(
            job,
            41231,
            job.spec["server_id"],
            AttemptStatus.CREATED,
            attempt_no,
        )
        new_attempt.backend = backend
        job.status = JobStatus.RUNNING
        return new_attempt.attempt_id

    # ── building rows ─────────────────────────────────────────────────

    def add(
        self,
        project: str = "proj-a",
        *,
        port: int | None = 41231,
        server_id: str = "mcp-1",
        spec: dict | None = None,
        job_status: JobStatus = JobStatus.RUNNING,
        attempt_status: AttemptStatus = AttemptStatus.RUNNING,
        attempt_no: int = 1,
        venue: str = "site-a",
        user: str = "alice",
        job_type: JobType = JobType.MCP_SERVER,
        ref: str | None = None,
    ) -> Job:
        """One job with its active attempt; ``port`` None: not launched."""
        job_id = f"job-{uuid.uuid4().hex[:10]}"
        job = Job(
            job_id=job_id,
            project_id=project,
            user_id=user,
            job_type=job_type,
            spec=spec or {"server_id": server_id, "project_id": project},
            idempotency_key=job_id,
            status=job_status,
            venue=venue,
        )
        self.jobs[job_id] = job
        if port is not None or ref is not None:
            self.attempt(job, port, server_id, attempt_status, attempt_no, ref)
        return job

    def attempt(self, job, port, server_id, status, attempt_no, ref=None) -> JobAttempt:
        """A new active attempt of ``job``."""
        attempt = JobAttempt(
            attempt_id=f"att-{uuid.uuid4().hex[:10]}",
            job_id=job.job_id,
            attempt_no=attempt_no,
            backend="mcp_server",
            backend_ref=ref or f"mcp_server|id={server_id}|instance=127.0.0.1:{port}",
            status=status,
            started_at=datetime(2026, 12, 25, 9, 0, tzinfo=timezone.utc),
            status_detail="instance healthy (http 200)",
        )
        self.attempts[attempt.attempt_id] = attempt
        job.active_attempt_id = attempt.attempt_id
        return attempt


class InspectOnlyPodman:
    """Answers ``podman inspect`` from ``containers``; counts everything."""

    def __init__(self) -> None:
        self.containers: dict[str, dict] = {}
        self.calls: list[tuple[str, ...]] = []

    def __call__(self, *args: str, **_kwargs):
        self.calls.append(args)
        found = self.containers.get(args[-1]) if args[0] == "inspect" else None
        if found is None:
            return subprocess.CompletedProcess((), 125, "", "Error: no such container")
        return subprocess.CompletedProcess((), 0, json.dumps([found]), "")

    def runs(self, job: Job, port: int, attempt_id: str | None = None) -> None:
        """A running container of ``job``'s attempt, published on ``port``."""
        self.containers[f"mcp-{job.job_id}"] = {
            "Config": {"Labels": {"umrs.mcp.attempt": attempt_id or job.active_attempt_id}},
            "State": {"Running": True, "ExitCode": 0},
            "NetworkSettings": {
                "Ports": {"8000/tcp": [{"HostIp": "127.0.0.1", "HostPort": str(port)}]}
            },
        }


def server_row(**over):
    """A registry row; ``placement: frontend`` unless said otherwise."""
    row = {
        "server_id": "mcp-1",
        "name": "docs",
        "url": "https://docs.example.org",
        "transport": "http",
        "placement": "frontend",
        "trust_class": "front-end",
        "project_id": None,
        "auth_type": "none",
        "auth_config": {},
        "tools": [SimpleNamespace(name="search", description="", input_schema={})],
    }
    return SimpleNamespace(**{**row, **over})


class FakeRegistry:
    def __init__(self, *rows) -> None:
        self.rows = list(rows)

    def get_server(self, server_id: str):
        for row in self.rows:
            if row.server_id == server_id:
                return row
        raise LookupError(server_id)

    def get_server_for_tool(self, tool: str, **_filters):
        for row in self.rows:
            if any(t.name == tool for t in row.tools):
                return row
        return None
