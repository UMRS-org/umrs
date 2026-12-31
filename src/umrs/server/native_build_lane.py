"""The gate's side of a native build job (ADR-141 slice 4, gate v6).

:mod:`umrs.jobs.native_build` holds the durable job; this module reaches
the person's gate for it, over the gated step lane's own transport and
answers (:mod:`umrs.server.gated_step_lane`: ``transport_for``, ``_checked``,
``_add_sources``, the reaper's ``status`` / ``cancel`` / ``rmwd`` leg) and
the step lane's output collection (``step_staging.collect_out``). It holds
no second transport, job store or storage path.

One build:

1. ``lookup <build id> build``: a job an earlier attempt left is adopted
   (after a server restart, never a second submit); else
2. the output bucket is checked, the usage ledger gets its binding
   ``pending`` row (lane ``native_build``), then ``mkwd``, ``stage-in`` of
   the registered version's tree (each file checked against the signed
   manifest while it streams) and ``submit <wd> build`` with
   ``{"build": {"payload", "signature"}}``;
3. ``status`` every :data:`POLL_SECONDS` while the monitor asks;
4. at a terminal state, off the monitor's loop: ``usage`` settles the
   ledger; a COMPLETED job's report is read (``read-reply``) and checked,
   its log and artefact are collected into ``runs/<run_id>/build/`` of the
   output bucket and hashed here; any other state leaves no report and no
   outputs. The receipt is written to the attempt's metrics, then ``rmwd``.

A cancelled durable job is cancelled at the gate through the reaper's leg.
What this process keeps in memory (the poll clock, a running collection,
who placed which job) is only a cache: the job's spec and the gate's
``lookup`` rebuild all of it.
"""

from __future__ import annotations

import base64
import json
import logging
import tarfile
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import timezone
from types import SimpleNamespace
from typing import Any, BinaryIO

from umrs_protocol import hpc_gate

from umrs.jobs.monitor import AttemptCheckResult
from umrs.jobs.native_build import (
    FAILED_PREFIX,
    RUNNING_DETAIL,
    BuildRef,
    NativeBuildError,
    parse_ref,
    register_build_lane,
    validate_build_spec,
)

from . import build_receipt

logger = logging.getLogger(__name__)

STEP = hpc_gate.BUILD_STEP_NAME
#: Seconds between two ``status`` calls for one build.
POLL_SECONDS = 30.0
#: How often a read-only verb is asked again across a lost connection.
PATIENCE = 5
PATIENCE_SLEEP = 10.0
#: How often the end of a build is read again after a failure on the way.
FINISH_TRIES = 5
#: Past the signed window and run time by this, an unanswered build ends.
OVERDUE_GRACE = 24 * 3600
#: Refusal names an error text may carry: the gate's own and the lane's.
_NAMES = frozenset(hpc_gate.REFUSALS) | {
    "not_enrolled",
    "bad_answer",
    "submit_unknown",
}
_sleep = time.sleep
_GUARD = threading.Lock()
_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="native-build")
_STOPS = ThreadPoolExecutor(max_workers=1, thread_name_prefix="native-build-stop")
#: attempt id -> the running collection of its build's end.
_FINISHING: dict[str, Future] = {}
_FINISH_FAILURES: dict[str, int] = {}
#: attempt id -> when the gate was last asked, and when it was first seen.
_POLLED: dict[str, float] = {}
_FIRST_SEEN: dict[str, float] = {}
#: job id -> ``(job, ref)`` of the builds this process placed or watches.
_WATCHED: dict[str, tuple[Any, BuildRef]] = {}


def _gsl() -> Any:
    from . import gated_step_lane

    return gated_step_lane


# ── the build of a job ───────────────────────────────────────────────────────


@dataclass(frozen=True)
class _Build:
    """The signed message of a job, parsed, and whose gate it goes to."""

    venue: str
    username: str
    body: dict[str, Any]
    build_id: str
    b64: str
    signature: str

    @property
    def tag(self) -> str:
        return f"umrs-gated-{self.build_id[:16]}-{STEP}"

    def envelope(self) -> bytes:
        inner = {"payload": self.b64, "signature": self.signature}
        return json.dumps(
            {"build": inner}, sort_keys=True, separators=(",", ":")
        ).encode()


def _venue() -> str:
    from umrs.shared.hpc_user_work_access import current_site

    return str(getattr(current_site(), "name", "") or "")


def _build_of(job: Any) -> _Build:
    spec = validate_build_spec(dict(job.spec or {}))
    try:
        payload = base64.b64decode(spec["build_b64"], validate=True)
        body = hpc_gate.validate_build(hpc_gate.parse_strict(payload))
    except ValueError:
        raise NativeBuildError("the stored message is not a build message") from None
    venue = _venue()
    signed = (body["site"], body["principal"], body["project"])
    if signed != (venue, job.user_id, job.project_id):
        raise NativeBuildError(
            "the stored message is for another site, person or project"
        )
    build_id = hpc_gate.intent_id(payload)
    return _Build(
        venue, str(job.user_id), body, build_id, spec["build_b64"], spec["signature"]
    )


def _transport(build: _Build) -> Any:
    return _gsl().transport_for(build.venue, build.username, build.body["login"])


def _fixed(exc: Exception) -> Exception:
    """*exc* as an error whose text is fixed words (a ledger refusal is the
    server's own text and stays)."""
    from umrs.hpc_accounts.usage_ledger import LedgerRefused

    if isinstance(exc, (NativeBuildError, LedgerRefused)):
        return exc
    name = getattr(exc, "name", "")
    if isinstance(exc, _gsl().GateFailure) and name in _NAMES:
        return NativeBuildError(f"the gate refused the build ({name})")
    return NativeBuildError("the build could not be handed to the gate")


def _patient(transport: Any, verb: str, *args: str) -> Any:
    """A read-only verb, asked again across a lost connection."""
    for _ in range(PATIENCE - 1):
        proc = transport.call(verb, *args)
        if not _gsl()._transient(proc):
            return proc
        _sleep(PATIENCE_SLEEP)
    return transport.call(verb, *args)


# ── the usage ledger (lane native_build) ─────────────────────────────────────


def _unit(build: _Build, job: Any, attempt: Any) -> Any:
    from umrs.hpc_accounts.usage_ledger import LedgerUnit

    return LedgerUnit(
        venue=build.venue,
        attempt_id=str(attempt.attempt_id),
        person=build.username,
        lane="native_build",
        tag=build.tag,
        access_mode="user_account",
        method="gated_key",
        run_id=build.body["run_id"],
        step=STEP,
        job_id=str(job.job_id),
        project_id=build.body["project"],
        site_login=build.body["login"],
        slurm_account=build.body["account"],
        intent_id=build.build_id,
    )


def _build_partition(name: str) -> dict[str, Any]:
    """The published build partition, in the ledger's pricing shape."""
    from umrs.hpc_accounts.site_profile import published
    from umrs.shared.hpc_user_work_access import current_site

    try:
        part = published(current_site())[0]["build"]["partitions"][name]
        return {
            "exclusive": bool(part["exclusive"]),
            "max_cpus": int(part["max_cpus"]),
            "max_gpus": 0,
        }
    except Exception:  # noqa: BLE001 — any unreadable profile: nothing is sent
        raise NativeBuildError(
            "the site profile offers no such build partition"
        ) from None


def _pending(unit: Any, build: _Build) -> None:
    """The binding write: a refusal sends nothing."""
    from umrs.hpc_accounts.usage_ledger import estimate, write_pending

    wanted = build.body["resources"]
    part = _build_partition(wanted["partition"])
    write_pending(unit, estimate(int(wanted["cpus"]), 0, int(wanted["time"]), part))


def _submitted(unit: Any, ref: BuildRef, gate_log: Any) -> None:
    from umrs.hpc_accounts.usage_ledger import write_job_after

    seq = gate_log.get("n") if isinstance(gate_log, dict) else None
    write_job_after("submitted", unit, ref.slurm, seq if isinstance(seq, int) else None)


def _settle(unit: Any, ref: BuildRef, row: dict[str, Any]) -> None:
    from umrs.hpc_accounts.usage_ledger import usage_from_sacct, write_job_after

    usage = usage_from_sacct(row)
    if usage is not None:  # unmeasured: the ledger's sweep settles it later
        write_job_after("settled", unit, ref.slurm, usage, "gate_usage")


def _not_submitted(unit: Any, exc: Exception) -> None:
    from umrs.hpc_accounts.usage_ledger import write_after

    if getattr(exc, "name", "") != "submit_unknown":
        write_after("not_submitted", unit, "gate_usage")


# ── placing ──────────────────────────────────────────────────────────────────


def _s3(build: _Build) -> Any:
    """The store that holds the output bucket (the one bucket rule)."""
    from umrs.shared.storage.project_storage import resolve_bucket_store
    from umrs.shared.storage.s3_config import get_s3_config

    bucket, project = build.body["output_bucket"], build.body["project"]
    return resolve_bucket_store(bucket, project, default=get_s3_config()).get_client()


def _check_bucket(build: _Build, s3: Any) -> None:
    """The signature covers the bucket's name, not who may write it now."""
    from .step_executor import StepExecutionError
    from .step_staging import check_bucket_scope

    bucket, project = build.body["output_bucket"], build.body["project"]
    try:
        check_bucket_scope(bucket, build.username, [], project=project, s3_client=s3)
    except StepExecutionError:
        raise NativeBuildError(
            "the output bucket is not this person's to write"
        ) from None


def _source_dir(build: _Build) -> str:
    """The registered tree of the signed workflow version."""
    import os

    from .workflow_registry_handler import resolve_workflow_version

    body = build.body
    found = resolve_workflow_version(
        body["workflow"],
        build.username,
        caller_project=body["project"],
        version=body["version"],
    )
    path = str(found.entry.get("source_path") or "") if found else ""
    if not path or not os.path.isdir(path):
        raise NativeBuildError("the registered workflow version is not on this server")
    return path


def _feed(sink: BinaryIO, files: list[dict[str, Any]], source_dir: str) -> int:
    with tarfile.open(fileobj=sink, mode="w|", format=tarfile.PAX_FORMAT) as tar:
        _gsl()._add_sources(tar, files, source_dir)
    return len(files)


def _ref(wd: Any, job_id: Any) -> BuildRef:
    ref = parse_ref(str(BuildRef(str(wd or ""), str(job_id or ""))))
    if ref is None:
        raise _gsl().GateFailure("bad_answer", "no workdir or job id")
    return ref


def _adopt(transport: Any, build: _Build) -> BuildRef | None:
    """The job the gate already holds for this message, None without one."""
    gsl = _gsl()
    proc = _patient(transport, "lookup", build.build_id, STEP)
    if proc.returncode == gsl.EXIT_ABSENT:
        return None
    found = gsl._checked("lookup", proc)
    if not found.get("job_id"):
        raise gsl.GateFailure(
            "submit_unknown", "a submit whose job the gate cannot find"
        )
    return _ref(found.get("wd"), found["job_id"])


def _stage(transport: Any, wd: str, build: _Build) -> None:
    source = _source_dir(build)
    files = list(build.body["src_manifest"]["files"])
    result = transport.stream(
        "stage-in", wd, feed=lambda sink: _feed(sink, files, source)
    )
    if result.returncode == 0 and result.error is None:
        return
    transport.call("rmwd", wd)
    _gsl()._raise_refused("stage-in", result)
    raise NativeBuildError("the registered source could not be staged as signed")


def _submit(transport: Any, wd: str, build: _Build, unit: Any) -> BuildRef:
    gsl = _gsl()
    proc = transport.call("submit", wd, STEP, stdin=build.envelope())
    if proc.returncode == 0:
        answer = gsl._answer(proc)
        ref = _ref(answer.get("wd") or wd, answer.get("job_id"))
        _submitted(unit, ref, answer.get("log_head"))
        return ref
    adopted = _adopt(transport, build) if gsl._transient(proc) else None
    if adopted is None:
        transport.call("rmwd", wd)  # sealed and never submitted
        gsl._raise_refused("submit", proc)
        raise NativeBuildError("the gate did not take the build")
    _submitted(unit, adopted, None)
    return adopted


def _new(transport: Any, build: _Build, unit: Any) -> BuildRef:
    try:
        made = _gsl()._checked("mkwd", transport.call("mkwd", build.build_id, STEP))
        wd = str(made.get("wd") or "")
        _stage(transport, wd, build)
        return _submit(transport, wd, build, unit)
    except Exception as exc:
        _not_submitted(unit, exc)
        raise


def _place(build: _Build, job: Any, attempt: Any) -> BuildRef:
    transport = _transport(build)
    unit = _unit(build, job, attempt)
    ref = _adopt(transport, build)
    if ref is not None:
        logger.warning(
            "native build %s adopts job %s of its message", job.job_id, ref.slurm
        )
        _submitted(unit, ref, None)
        return ref
    _check_bucket(build, _s3(build))
    _pending(unit, build)
    return _new(transport, build, unit)


# ── the end of a build ───────────────────────────────────────────────────────


class _HashingReader:
    """Hashes and counts what the store reads of one output."""

    def __init__(self, raw: Any) -> None:
        import hashlib

        self._raw, self.digest, self.size = raw, hashlib.sha256(), 0

    def read(self, size: int = -1) -> bytes:
        chunk = self._raw.read(size)
        self.digest.update(chunk)
        self.size += len(chunk)
        return chunk

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return False


class _HashingStore:
    """The output store, recording the SHA-256 and size of every object as
    its bytes pass to the store: the server's own digest of what arrived."""

    def __init__(self, s3: Any) -> None:
        self._s3 = s3
        self.seen: dict[str, tuple[str, int]] = {}

    def upload_fileobj(
        self, fileobj: Any, bucket: str, key: str, **kwargs: Any
    ) -> None:
        reader = _HashingReader(fileobj)
        self._s3.upload_fileobj(reader, bucket, key, **kwargs)
        self.seen[key] = (reader.digest.hexdigest(), reader.size)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._s3, name)


def _steps(transport: Any, build: _Build) -> Any:
    """The gated step lane's own ``usage``, ``tail-log`` and ``rmwd`` calls."""
    return _gsl().GatedStepLane(SimpleNamespace(keep_workdir=False), build, transport)


def _record() -> Any:
    """The site's capability record, None when it cannot be read."""
    try:
        from .site_capability_store import get_site_capability_store

        store = get_site_capability_store()
        return store.get() if store is not None else None
    except Exception:
        logger.warning(
            "native build: the capability record is unreadable", exc_info=True
        )
        return None


def _gate_sha(transport: Any) -> str:
    proc = transport.call("hello")
    if proc.returncode != 0:
        return ""
    try:
        return str(_gsl()._answer(proc).get("gate_sha256") or "")
    except Exception:  # noqa: BLE001 — the receipt then names no gate digest
        return ""


def _report(transport: Any, ref: BuildRef, build: _Build, record: Any) -> dict | None:
    """The job's checked report; None when it is not a build report."""
    gsl = _gsl()
    proc = _patient(transport, "read-reply", ref.wd)
    if proc.returncode == gsl.EXIT_ABSENT:
        raise NativeBuildError("the build's workdir is gone at the gate")
    if proc.returncode != 0:
        gsl._raise_refused("read-reply", proc)
        raise RuntimeError(f"gate read-reply failed (rc={proc.returncode})")
    allowed = [*build.body["build"]["modules"], *build_receipt.record_modules(record)]
    try:
        return build_receipt.checked_build_report(bytes(proc.stdout), allowed)
    except build_receipt.BuildReportInvalid:
        return None


def _collect(transport: Any, ref: BuildRef, build: _Build) -> list[dict[str, Any]]:
    """The log and the artefact into ``runs/<run_id>/build/``, hashed here."""
    from .remote_slurm_step_executor import _json_object, _raise_stream_failure
    from .step_staging import DEFAULT_CAPS, collect_out

    body, store = build.body, _HashingStore(_s3(build))
    _check_bucket(build, store)
    result = transport.stream(
        "collect-out",
        ref.wd,
        drain=lambda source: collect_out(
            source, store, body["output_bucket"], body["run_id"], STEP, DEFAULT_CAPS
        ),
    )
    _gsl()._raise_refused("collect-out", result)
    _raise_stream_failure(result, "worker", "gate collect-out failed")
    mapping = dict(result.value or {})
    summary = _json_object(
        (result.stderr.strip().splitlines() or [b""])[-1], "collect-out"
    )
    if summary.get("files") != len(mapping) or set(mapping.values()) != set(store.seen):
        raise RuntimeError("collect-out: not every file the gate sent was stored")
    return [
        {
            "name": name,
            "key": key,
            "sha256": store.seen[key][0],
            "size": store.seen[key][1],
        }
        for name, key in sorted(mapping.items())
    ]


def _artifacts(bucket: str, outputs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The outputs in the shape the job receipt's ``outputs`` reads."""
    return [
        {
            "name": o["name"],
            "kind": "s3_uri",
            "source_ref": f"s3://{bucket}/{o['key']}",
            "content_hash": o["sha256"],
            "size_bytes": o["size"],
            "ingest": False,
        }
        for o in outputs
    ]


def _why(state: str, report: dict | None, fatal: str) -> str:
    """Fixed words, a closed-set word and an integer (never a log line)."""
    if report is not None:
        stage = report["stage"] or "unknown"
        return f"{FAILED_PREFIX}the build failed at stage {stage} with exit status {report['exit_status']}"
    if state == "COMPLETED":
        return (
            FAILED_PREFIX + "the job ended COMPLETED but its report could not be read"
        )
    why = f" ({fatal})" if fatal else ""
    return f"{FAILED_PREFIX}the build job ended {state}{why}; it left no report and no outputs"


def _ended(
    transport: Any, ref: BuildRef, build: _Build, state: str, record: Any
) -> tuple[Any, list, str]:
    """``(report, outputs, fatal)`` of a job at terminal *state*."""
    if state != "COMPLETED":
        tail = _steps(transport, build)._tail(SimpleNamespace(workdir=ref.wd))
        return None, [], build_receipt.fatal_word(tail)
    report = _report(transport, ref, build, record)
    outputs = _collect(transport, ref, build) if report is not None else []
    return report, outputs, ""


def _finish(job: Any, attempt: Any, ref: BuildRef, state: str) -> AttemptCheckResult:
    """Read, collect, record and remove a build whose job has ended."""
    build = _build_of(job)
    transport = _transport(build)
    steps = _steps(transport, build)
    usage = steps._usage_row(ref.slurm)
    _settle(_unit(build, job, attempt), ref, usage)
    record = _record()
    report, outputs, fatal = _ended(transport, ref, build, state, record)
    receipt = build_receipt.compose_receipt(
        build.body,
        build.build_id,
        job_id=str(job.job_id),
        slurm_job_id=ref.slurm,
        state=state,
        report=report,
        outputs=outputs,
        usage=usage,
        gate_sha256=_gate_sha(transport),
        record=record,
        fatal=fatal,
    )
    metrics = {
        "build_receipt": receipt,
        "artifacts": _artifacts(build.body["output_bucket"], outputs),
        "slurm_job_id": ref.slurm,
        "slurm_state": state,
    }
    _job_store().update_attempt_metrics(attempt.attempt_id, metrics)
    steps._rmwd(ref.wd)
    if build_receipt.report_built(report):
        return AttemptCheckResult.succeeded(metrics=metrics)
    return AttemptCheckResult.failed(_why(state, report, fatal))


# ── watching ─────────────────────────────────────────────────────────────────


def _job_store() -> Any:
    from .step_reaper import durable_job_store

    return durable_job_store()


def _running() -> AttemptCheckResult:
    return AttemptCheckResult.running(RUNNING_DETAIL)


def _forget(job: Any, key: str) -> None:
    with _GUARD:
        for table in (_FINISHING, _FINISH_FAILURES, _POLLED, _FIRST_SEEN):
            table.pop(key, None)
        _WATCHED.pop(str(job.job_id), None)


def _due(key: str) -> bool:
    now = time.monotonic()
    with _GUARD:
        last = _POLLED.get(key)
        if last is not None and now - last < POLL_SECONDS:
            return False
        _POLLED[key] = now
    return True


def _began(attempt: Any) -> float:
    started = getattr(attempt, "started_at", None)
    if started is None:
        with _GUARD:
            return _FIRST_SEEN.setdefault(str(attempt.attempt_id), time.time())
    if started.tzinfo is None:
        started = started.replace(tzinfo=timezone.utc)
    return float(started.timestamp())


def _overdue(attempt: Any, body: dict[str, Any]) -> bool:
    """No terminal state long after the job's signed window and run time."""
    allowed = body["expires"] - body["issued"] + body["max_run_seconds"] + OVERDUE_GRACE
    return time.time() > _began(attempt) + allowed


def _finished(job: Any, key: str, future: Future) -> AttemptCheckResult:
    if not future.done():
        return _running()
    try:
        result = future.result()
    except NativeBuildError as exc:
        _forget(job, key)
        return AttemptCheckResult.failed(str(exc))
    except Exception:
        logger.warning(
            "native build %s: its end was not recorded", job.job_id, exc_info=True
        )
        return _finish_again(job, key)
    _forget(job, key)
    return result


def _finish_again(job: Any, key: str) -> AttemptCheckResult:
    """A lost connection on the way: the next poll reads the end again (the
    gate's reads repeat); after :data:`FINISH_TRIES` the workdir is kept."""
    with _GUARD:
        failures = _FINISH_FAILURES[key] = _FINISH_FAILURES.get(key, 0) + 1
        _FINISHING.pop(key, None)
    if failures < FINISH_TRIES:
        return _running()
    _forget(job, key)
    return AttemptCheckResult.failed(
        FAILED_PREFIX
        + "the end of the build could not be read from the gate; its workdir is kept"
    )


def _state(build: _Build, job: Any, ref: BuildRef) -> str:
    """The job's state at the gate; '' while the gate cannot be asked."""
    try:
        return str(_gsl()._reap_state(_transport(build), ref.slurm))
    except Exception:
        logger.warning("native build %s: no state", job.job_id, exc_info=True)
        return ""


def _check(job: Any, attempt: Any, ref: BuildRef) -> AttemptCheckResult:
    from umrs.shared.slurm_accounting import TERMINAL_STATES

    key = str(attempt.attempt_id)
    try:
        build = _build_of(job)
    except NativeBuildError as exc:
        _forget(job, key)
        return AttemptCheckResult.failed(str(exc))
    state, body = _state(build, job, ref), build.body
    if state in TERMINAL_STATES:
        with _GUARD:
            _FINISHING[key] = _POOL.submit(_finish, job, attempt, ref, state)
        return _running()
    if state == _gsl().GONE or _overdue(attempt, body):
        _forget(job, key)
        return AttemptCheckResult.failed(
            FAILED_PREFIX + "the gate no longer answers for the build's job"
        )
    return _running()


# ── stopping ─────────────────────────────────────────────────────────────────


def _stop(job: Any, ref: BuildRef) -> None:
    """``status``, then ``cancel`` (or ``rmwd`` once ended): the reaper's leg."""
    try:
        facts = {"job_id": ref.slurm, "workdir": ref.wd}
        _gsl()._reap_with(_transport(_build_of(job)), facts, False)
    except Exception:
        logger.warning(
            "native build %s: not stopped at the gate", job.job_id, exc_info=True
        )


def _stored(job_id: str) -> tuple[Any, BuildRef] | None:
    """The build and its gate job as the job store holds them: what a
    process that neither placed nor polled the build knows of it."""
    store = _job_store()
    job = store.get_job(job_id)
    if str(getattr(job.job_type, "value", job.job_type)) != "native_build":
        return None
    attempts = sorted(store.get_attempts_for_job(job_id), key=lambda a: a.attempt_no)
    refs = [ref for ref in (parse_ref(a.backend_ref) for a in attempts) if ref]
    return (job, refs[-1]) if refs else None


def _stop_stored(job_id: str) -> None:
    """Stop a build this process does not watch (a cancel soon after a
    restart, or in another worker). Never raises: the job is cancelled in
    UMRS already, and the build's own time limit ends it at the latest."""
    try:
        found = _stored(job_id)
    except Exception:
        logger.warning("cancelled job %s: not read for its gate", job_id, exc_info=True)
        return
    if found is not None:
        _stop(*found)


def _on_cancel(job_id: str) -> None:
    """The durable cancel bus: a cancelled build is cancelled at its gate
    (off the caller's thread; a cancel never waits for a cluster)."""
    with _GUARD:
        watched = _WATCHED.get(str(job_id))
    if watched is not None:
        _STOPS.submit(_stop, *watched)
    else:
        _STOPS.submit(_stop_stored, str(job_id))


class BuildLane:
    """What :mod:`umrs.jobs.native_build` calls."""

    job_store = staticmethod(_job_store)

    def place(self, job: Any, attempt: Any) -> BuildRef:
        try:
            ref = _place(_build_of(job), job, attempt)
        except Exception as exc:
            logger.warning("native build %s not placed", job.job_id, exc_info=True)
            raise _fixed(exc) from None
        with _GUARD:
            _WATCHED[str(job.job_id)] = (job, ref)
        return ref

    def check(self, job: Any, attempt: Any, ref: BuildRef) -> AttemptCheckResult:
        key = str(attempt.attempt_id)
        with _GUARD:
            _WATCHED[str(job.job_id)] = (job, ref)
            future = _FINISHING.get(key)
        if future is not None:
            return _finished(job, key, future)
        if not _due(key):
            return _running()
        return _check(job, attempt, ref)

    def withdraw(self, ref: BuildRef) -> None:
        with _GUARD:
            watched = [pair for pair in _WATCHED.values() if pair[1] == ref]
        for job, placed in watched:
            _stop(job, placed)


def _register() -> None:
    from umrs.jobs.download_safety import register_cancel_listener

    register_build_lane(BuildLane())
    register_cancel_listener(_on_cancel)


_register()

__all__ = ["POLL_SECONDS", "STEP", "BuildLane"]
