"""NATIVE_BUILD durable job kind: one signed native build (ADR-141 slice 4).

A person signs a build message (gate v6, ``umrs-build-v1``) for a registered
workflow version; the build commit route hands it here with
:func:`enqueue_build`. The job reaches the cluster only through that
person's gate: the server stages the registered source tree, sends the
signed message with ``submit <wd> build`` and watches the gate's job. The
gate composes the job script; nothing here names a command of the build.

Ref grammar: ``native_build|wd=<workdir>|slurm=<job id>``.

The gate's side lives in :mod:`umrs.server.native_build_lane` (this package
does not import ``umrs.server``): that module registers itself here with
:func:`register_build_lane`. It is the gated step lane's transport and
verbs, not a second one.

One signature, one build. The job has one try: a build that failed is never
sent again. A server restart is not a try: the attempt it loses waited on
the gate's job (``jobs.tries``), and the next attempt finds that same job by
``lookup`` and goes on watching it. The gate's nonce refuses a second
submit of one message whatever the server does.

Every error text of a build is fixed words, a closed-set word and integers.
The job's log, a path, a host name or a gate's free text never enters it.
"""

from __future__ import annotations

import asyncio
import re
from typing import Any, NamedTuple

from .models import Job, JobAttempt, JobType, RestartPolicy
from .monitor import AttemptCheckResult, BackendStatusChecker
from .tries import BUILD_WAITING_DETAIL

BACKEND_NAME = "native_build"
#: What ``enqueue_build`` takes, exactly.
SPEC_KEYS = ("build_b64", "signature", "plan_id", "project", "principal")
#: Every failure of a build starts with this.
FAILED_PREFIX = "native_build_failed: "
#: The one status detail of a watched build (``jobs.tries`` reads it).
RUNNING_DETAIL = BUILD_WAITING_DETAIL
_REF = re.compile(r"native_build\|wd=([A-Za-z0-9._-]{1,200})\|slurm=([0-9]{1,18})")


class NativeBuildError(RuntimeError):
    """A build that cannot go on; its text is fixed words (module docstring)."""

    def __init__(self, words: str) -> None:
        super().__init__(FAILED_PREFIX + words)


class BuildRef(NamedTuple):
    """The gate's workdir and the Slurm job of one build."""

    wd: str
    slurm: str

    def __str__(self) -> str:
        return f"{BACKEND_NAME}|wd={self.wd}|slurm={self.slurm}"


def parse_ref(backend_ref: str | None) -> BuildRef | None:
    match = _REF.fullmatch(backend_ref or "")
    return BuildRef(match.group(1), match.group(2)) if match else None


def validate_build_spec(spec: Any) -> dict[str, str]:
    """*spec* with exactly :data:`SPEC_KEYS`, each a non-empty string."""
    if not isinstance(spec, dict) or set(spec) != set(SPEC_KEYS):
        raise ValueError(f"a native_build spec holds exactly {list(SPEC_KEYS)}")
    bad = [key for key in SPEC_KEYS if not isinstance(spec[key], str) or not spec[key]]
    if bad:
        raise ValueError(f"native_build spec: {bad[0]} must be a non-empty string")
    return {key: spec[key] for key in SPEC_KEYS}


# ── the gate's side, registered by umrs.server.native_build_lane ────────────

_lane: Any = None


def register_build_lane(lane: Any) -> None:
    """Install the object that reaches the gate (the server, at import)."""
    global _lane
    _lane = lane


def build_lane() -> Any:
    if _lane is None:
        raise RuntimeError(
            "native builds are unavailable: umrs.server has not registered "
            "its build lane (is the server booted?)"
        )
    return _lane


# ── what the build commit route calls ────────────────────────────────────────


def _existing(store: Any, job_id: str, principal: str) -> str:
    """The job a plan already has, when it is this person's."""
    if store.get_job(job_id).user_id != principal:
        raise ValueError("the plan id is in use")
    return job_id


def enqueue_build(spec: dict) -> str:
    """Create and queue the build's durable job; its job id.

    Idempotent on ``plan_id``, as a committed workflow run is on its plan:
    it is the job's idempotency key within the project, so a commit sent
    again answers the job the first one made and queues nothing."""
    from .store import DuplicateJobError

    checked = validate_build_spec(spec)
    store = build_lane().job_store()
    if store is None:
        raise RuntimeError("a build commit needs the durable job store")
    try:
        job_id = store.create_job(
            project_id=checked["project"],
            user_id=checked["principal"],
            job_type=JobType.NATIVE_BUILD,
            spec=checked,
            idempotency_key=checked["plan_id"],
            max_attempts=1,
            restart_policy=RestartPolicy.ON_CRASH,
        )
    except DuplicateJobError as exc:
        return _existing(store, exc.existing_job_id, checked["principal"])
    store.enqueue_job(job_id)
    return str(job_id)


# ── the durable job's two halves ─────────────────────────────────────────────


class NativeBuildBackend:
    """Hand the signed build to the person's gate, or find the job an
    earlier attempt of this build already has there."""

    @property
    def backend_name(self) -> str:
        return BACKEND_NAME

    async def submit_job(self, job: Job, attempt: JobAttempt) -> str:
        validate_build_spec(dict(job.spec or {}))
        ref = await asyncio.to_thread(build_lane().place, job, attempt)
        return str(ref)

    async def withdraw_job(self, backend_ref: str) -> None:
        """The durable job was cancelled while the build was handed over."""
        ref = parse_ref(backend_ref)
        if ref is not None:
            await asyncio.to_thread(build_lane().withdraw, ref)


class NativeBuildStatusChecker(BackendStatusChecker):
    """The gate's job state → the attempt's state; the end of the job is
    read, collected and recorded by the lane."""

    @property
    def job_type(self) -> JobType:
        return JobType.NATIVE_BUILD

    async def check_status(self, attempt: JobAttempt, job: Job) -> AttemptCheckResult:
        ref = parse_ref(attempt.backend_ref)
        if ref is None:
            return AttemptCheckResult.failed(
                FAILED_PREFIX + "the attempt holds no build reference"
            )
        return await asyncio.to_thread(build_lane().check, job, attempt, ref)


def build_native_build_services() -> dict[str, Any]:
    """Adapter-registry entry: the backend and its checker."""
    return {"backend": NativeBuildBackend(), "checker": NativeBuildStatusChecker()}


__all__ = [
    "BACKEND_NAME",
    "FAILED_PREFIX",
    "RUNNING_DETAIL",
    "SPEC_KEYS",
    "BuildRef",
    "NativeBuildBackend",
    "NativeBuildError",
    "NativeBuildStatusChecker",
    "build_lane",
    "build_native_build_services",
    "enqueue_build",
    "parse_ref",
    "register_build_lane",
    "validate_build_spec",
]
