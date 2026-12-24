"""Durable ``SOURCE_IMPORT`` job: one file from an external data source
(ADR-131 D-4, wave S-5).

``POST /umrs/sources/{id}/import`` makes a fan-out parent with one child per
file, so one failed file retries alone. This lane hands a child's attempt to
the transfer worker (``umrs.transfer``) and collects its result. The server
process never contacts the source and cannot open its credential.

Spec of a child: ``source_id``, ``path`` (on the source), ``bucket``, ``key``
and an optional ``batch_id``. Only that route makes such a job: the generic
submit paths refuse the type (``job_tracking_handler.spec_resource_refusal``).

The status checker does the handing over, not the submit:

* An attempt waits here until the worker has a free slot, so an outage or a
  restart of the worker costs a waiting file none of its tries.
* The owner's right to write the destination is checked at that moment, not
  only when the import was asked for: a share may have been revoked since, and
  an old job may be run again (``set_destination_check``). Only a definite
  "no" fails the file. A check that cannot be answered (no rule installed
  yet, a database or a project's storage binding that does not answer) leaves
  it waiting, and its owner's files in that project are not checked for a
  while; nobody's are when the fault looks shared (``_import_turns``).
* The free slots go to the waiting owners in turn (``_import_turns``), so the
  attempt handed over is not always the one that was asked about.
* One read of the worker answers for every attempt of a poll cycle, and after
  a worker that did not answer none is asked for a while: the monitor polls
  attempts one by one, so a hanging worker would hold up every other job.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections.abc import Callable
from typing import Any

from umrs.sources.worker_client import (
    TransferWorkerClient,
    WorkerRefused,
    WorkerUnavailable,
    configured_client,
)

from ._import_turns import Turns
from .models import Job, JobAttempt, JobType
from .monitor import AttemptCheckResult, BackendStatusChecker
from .scheduler import OrchestratorBackend

logger = logging.getLogger(__name__)

BACKEND_NAME = "source_import"
SPEC_FIELDS = ("source_id", "path", "bucket", "key")
#: How long one read of the worker answers for every attempt.
FRESH_SECONDS = 2.0
#: How long a worker that did not answer is left alone.
SILENT_SECONDS = 15.0
#: How long the files a check without an answer sets aside are not checked, the
#: first time.
UNSURE_SECONDS = 15.0
#: Times one attempt is handed over: a file that takes the worker down with it
#: must not do so for ever.
MAX_STARTS = 3

#: ``(bucket, key, user_id, project_id)`` -> why the user may not write there,
#: or None. It raises when it cannot tell. The API side installs it (this
#: package does not import ``api``).
DestinationCheck = Callable[[str, str, str, str], "str | None"]
_destination_check: DestinationCheck | None = None


def set_destination_check(check: DestinationCheck | None) -> None:
    """Install the rule for a destination; without one every import waits."""
    global _destination_check
    _destination_check = check


def validate_spec(spec: dict[str, Any]) -> None:
    """ValueError unless *spec* names a source, a path and a destination."""
    for name in SPEC_FIELDS:
        value = spec.get(name)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"source_import spec.{name} is required")


class DestinationUnknown(RuntimeError):
    """Nobody can say now whether the owner may write the destination."""


def _destination_refusal(job: Job) -> str | None:
    """Why the job's owner may not write its destination, or None;
    :class:`DestinationUnknown` when the check has no answer."""
    if _destination_check is None:
        raise DestinationUnknown("this process has no rule for destinations yet")
    spec = job.spec
    try:
        return _destination_check(
            spec["bucket"], spec["key"], job.user_id, job.project_id or ""
        )
    except Exception as exc:  # any fault of the lookup is "cannot tell"
        raise DestinationUnknown(type(exc).__name__) from exc


class _WorkerView:
    """The worker's attempts as last read, shared by every status check."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._until = 0.0
        self._attempts: dict[str, dict[str, Any]] | None = None
        self._free = 0
        self._starts: dict[str, int] = {}
        self._turns = Turns()

    def _read(self, client: TransferWorkerClient | None) -> None:
        self._attempts = None
        self._until = time.monotonic() + SILENT_SECONDS
        if client is None:
            return
        try:
            self._attempts, self._free = client.attempts()
            self._until = time.monotonic() + FRESH_SECONDS
            self._turns.forget_all_but(self._attempts)
        except (WorkerUnavailable, WorkerRefused) as exc:
            logger.warning("transfer worker: %s", exc)

    def _choose(self, known: dict[str, dict[str, Any]]) -> tuple[str, Job] | None:
        """The waiting attempt a free slot goes to, if there is one."""
        if self._free <= 0:
            return None
        running = [key for key, value in known.items() if value["state"] == "running"]
        return self._turns.choose(running, self._free + len(running))

    def _refusal(self, attempt_id: str, job: Job) -> str | None:
        """Why the attempt ends here instead of at the worker, or None."""
        if self._starts.get(attempt_id, 0) >= MAX_STARTS:
            return "lost: the worker stopped on it"
        refusal = _destination_refusal(job)
        return f"destination_refused: {refusal}" if refusal else None

    def _hand_over(
        self, client: TransferWorkerClient, known: dict[str, dict[str, Any]]
    ) -> None:
        """Hand over the attempt whose turn it is, or note why it never is:
        one check at most, so one status check never waits for many."""
        chosen = self._choose(known)
        if chosen is None:
            return
        attempt_id, job = chosen
        try:
            refusal = self._refusal(attempt_id, job)
        except DestinationUnknown as exc:
            logger.warning("import %s waits: %s", attempt_id, exc, exc_info=True)
            no_rule = _destination_check is None
            self._turns.unanswered(job, UNSURE_SECONDS, everybody=no_rule)
            return
        self._turns.answered(job)
        if refusal:
            self._turns.refuse(attempt_id, refusal)
            return
        client.start(job.job_id, attempt_id)
        self._starts[attempt_id] = self._starts.get(attempt_id, 0) + 1
        self._free -= 1
        self._turns.taken(attempt_id, job.user_id)
        known[attempt_id] = {
            "state": "running",
            "detail": "handed to the transfer worker",
        }

    def _answer(self, attempt_id: str, known: dict[str, dict[str, Any]]) -> dict:
        refusal = self._turns.tell_refusal(attempt_id)
        if refusal:
            return {"state": "failed", "reason": refusal}
        waiting = {"state": "running", "detail": "waiting for the transfer worker"}
        return known.get(attempt_id, waiting)

    def state(self, attempt_id: str, job: Job) -> dict[str, Any] | None:
        """How the attempt stands; one the worker does not have waits here
        for its turn. None when the worker does not answer."""
        with self._lock:
            client = configured_client()
            if time.monotonic() >= self._until:
                self._read(client)
            known = self._attempts
            if client is None or known is None:
                return None
            if attempt_id in known:
                self._turns.taken(attempt_id, job.user_id)
            else:
                self._turns.wait(attempt_id, job)
                try:
                    self._hand_over(client, known)
                except (WorkerUnavailable, WorkerRefused) as exc:
                    logger.warning("transfer worker: hand over: %s", exc)
                    self._attempts = None
                    self._until = time.monotonic() + SILENT_SECONDS
                    return None
            answer = self._answer(attempt_id, known)
            if answer["state"] != "running":
                self._starts.pop(attempt_id, None)
            return answer


_view = _WorkerView()


class SourceImportBackend(OrchestratorBackend):
    """Accepts the attempt; the status checker hands it over (module doc)."""

    @property
    def backend_name(self) -> str:
        return BACKEND_NAME

    async def submit_job(self, job: Job, attempt: JobAttempt) -> str:
        validate_spec(job.spec or {})
        return f"{BACKEND_NAME}|attempt={attempt.attempt_id}"


def _result(answer: dict[str, Any] | None) -> AttemptCheckResult:
    if answer is None:
        return AttemptCheckResult.unknown()
    if answer["state"] == "succeeded":
        return AttemptCheckResult.succeeded(metrics=dict(answer.get("metrics") or {}))
    if answer["state"] == "failed":
        return AttemptCheckResult.failed(f"source_import: {answer.get('reason')}")
    return AttemptCheckResult.running(str(answer.get("detail") or "importing"))


class SourceImportStatusChecker(BackendStatusChecker):
    """Hands an attempt to the worker and collects how it ended."""

    @property
    def job_type(self) -> JobType:
        return JobType.SOURCE_IMPORT

    async def check_status(self, attempt: JobAttempt, job: Job) -> AttemptCheckResult:
        return _result(await asyncio.to_thread(_view.state, attempt.attempt_id, job))


__all__ = [
    "BACKEND_NAME",
    "DestinationUnknown",
    "SourceImportBackend",
    "SourceImportStatusChecker",
    "set_destination_check",
    "validate_spec",
]
