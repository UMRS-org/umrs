"""``GET /umrs/workflows/executions/{execution_id}/manifest`` (ADR-128 D-3).

One versioned description of what a run produced, as references to the native
files (:mod:`umrs_protocol.result_manifest`). It is derived on every read: no
table, no cache, no copied file. The sources, all written before this module:

* the execution record: status, steps, declared outputs, routing log, and the
  in-memory outputs of a run without a bucket;
* the durable job and its attempt: ids, the pinned workflow version, and the
  outputs a finished run without a bucket stored in ``metrics["artifacts"]``;
* the run's own ``object_provenance`` rows: ETag, size, media type, SHA-256
  and its state. A row of another run never describes an output: the object
  may have been replaced since.

Nothing is listed or read in the object store. So an object that a step wrote
and nothing recorded is not in the manifest.

A step's model is the one the runner recorded as given to it. The router's
choice is never reported in its place: the step's own configuration wins over
it.

Status and access are those of the status and results routes: the same
functions decide both. The manifest carries no credential and no presigned
URL: a reference that looks like a URL is left out with a warning, and free
text (errors) is scrubbed.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, Depends, Query, Request
from umrs_protocol import result_manifest as rm

from ..data_catalog.provenance import ObjectProvenance, rows_of_execution_or_none
from ..jobs.manifest import without_host_name
from ..pipeline_sdk.staged_s3 import parse_stage_inputs, split_s3_ref
from ..security_watch.redaction import REDACTED, redact_model_summary
from ..server.step_reaper import step_jobs
from ..server.step_staging import physical_prefix
from .jobs import CallerIdentity, get_caller_identity
from .read_cursor import CursorError, decode_cursor, encode_cursor, scope_key
from .typed_errors import PlatformError, raise_typed
from .workflow_auth import (
    enforce_http_execution_access,
    execution_project_id,
    resolve_execution_context,
)

#: Outputs on one page: the default and the most a caller may ask for.
DEFAULT_OUTPUTS = 200
MAX_OUTPUTS = 1000
#: Rows in each other list; a longer one is cut and named in ``truncated``.
SECTION_LIMIT = 1000

#: A reference that is a URL or carries a signature: never an object key here.
_SIGNED_RE = re.compile(
    r"://|[?&](?:x-amz-|x-goog-|awsaccesskeyid=|sig=|signature=|token=)", re.IGNORECASE
)
_PRESIGNED_RE = re.compile(
    r"[?&](?:x-amz-|x-goog-|awsaccesskeyid=|sig=|signature=|token=)", re.IGNORECASE
)
_CAMEL_BOUNDARY_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_EXECUTION_SECRET_RE = re.compile(
    r"(?:^|[_\-.])(?:(?:[a-z0-9]+[_-])?key|api[_-]?key|access[_-]?key|secret(?:[_-]?key)?|"
    r"private[_-]?key|client[_-]?secret|password|passwd|pwd|"
    r"(?:access|refresh|id|auth|session|security)[_-]?token|tokens?|"
    r"credentials?|secrets?|passphrase|jwt|bearer|authorization|"
    r"(?:session|set)[_-]?cookie|cookie|signature|sig|headers)(?:$|[_\-.])",
    re.IGNORECASE,
)
_URL_QUERY_RE = re.compile(
    r"(\b[a-z][a-z0-9+.-]*://[^\s?\"'<>]+)\?[^\s\"'<>]*", re.IGNORECASE
)
_URL_USER_RE = re.compile(r"(\b[a-z][a-z0-9+.-]*://)[^\s/@]+@", re.IGNORECASE)

_Outputs = dict[tuple[str, str], rm.OutputEntry]


@dataclass(frozen=True)
class RunFacts:
    """Everything UMRS stores about one run, read once."""

    execution_id: str
    #: The execution payload of the status route.
    execution: dict[str, Any]
    record: Any = None
    job: Any = None
    attempt: Any = None
    #: The run's ``step_output`` rows; None when they could not be read.
    rows: list[ObjectProvenance] | None = None
    #: The pinned workflow.json; None when it could not be read.
    workflow: dict[str, Any] | None = None

    @property
    def params(self) -> dict[str, Any]:
        return dict(self.execution.get("params") or {})

    @property
    def results(self) -> dict[str, Any]:
        return getattr(self.record, "results", None) or {}


# ── text and references ─────────────────────────────────────────────────────


def _identity(value: Any) -> str | None:
    """A model or image name, without the parts of a URL that hold secrets."""
    text = str(value or "").strip()
    return _URL_USER_RE.sub(r"\1", _URL_QUERY_RE.sub(r"\1", text)) or None


def _free_text(value: Any) -> str | None:
    """An error message, scrubbed and capped."""
    text = _identity(value)
    return redact_model_summary(text) if text else None


def _execution_value(value: Any, key: str = "") -> Any:
    """Copy an execution manifest value without credentials or signed URLs."""
    normalized_key = _CAMEL_BOUNDARY_RE.sub("_", key)
    if _EXECUTION_SECRET_RE.search(normalized_key):
        return REDACTED
    if isinstance(value, Mapping):
        return {k: _execution_value(v, str(k)) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_execution_value(item) for item in value]
    if isinstance(value, str):
        return REDACTED if _PRESIGNED_RE.search(value) else redact_model_summary(value)
    return value


def _iso(epoch: Any) -> str | None:
    if not isinstance(epoch, (int, float)):
        return None
    return datetime.fromtimestamp(epoch, tz=timezone.utc).isoformat()


def _object_refs(
    value: Any, default_bucket: str | None, *, prefixes: bool = False
) -> list[tuple[str, str]]:
    """The ``(bucket, key)`` pairs *value* names: ``s3://`` URIs and, with a
    default bucket, bare keys. Anything else is skipped. A prefix may have an
    empty key: the whole bucket."""
    found = []
    for item in value if isinstance(value, list) else [value]:
        try:
            bucket, key = split_s3_ref(item, default_bucket, allow_empty_key=prefixes)
        except ValueError:
            continue
        if bucket and not _SIGNED_RE.search(key):
            found.append((bucket, key))
    return found


# ── inputs ──────────────────────────────────────────────────────────────────


def _stage_inputs(step: Mapping[str, Any]) -> dict[str, list[str]]:
    try:
        return parse_stage_inputs(step.get("stage_inputs"))
    except ValueError:
        return {}


def _step_inputs(
    step: Mapping[str, Any], params: Mapping[str, Any], bucket: str | None
) -> list[rm.InputReference]:
    """What one step declares in ``stage_inputs``."""
    declared, name = _stage_inputs(step), str(step.get("name") or "") or None
    found = [
        rm.InputReference(bucket=b, key=k, parameter=param, step=name)
        for param in declared.get("params", [])
        for b, k in _object_refs(params.get(param), bucket)
    ]
    for prefix in declared.get("prefixes", []):
        found.extend(
            rm.InputReference(bucket=b, prefix=k or None, step=name)
            for b, k in _object_refs(prefix, bucket, prefixes=True)
        )
    return found


def _declared_inputs(
    run: RunFacts, params: Mapping[str, Any], bucket: str | None
) -> list[rm.InputReference]:
    """What the steps of the pinned workflow declare."""
    steps = (run.workflow or {}).get("steps") or []
    return [
        ref
        for step in steps
        if isinstance(step, dict)
        for ref in _step_inputs(step, params, bucket)
    ]


def _inputs(run: RunFacts) -> list[rm.InputReference]:
    """The run's bucket, each step's declared inputs, and every other run
    parameter that is an ``s3://`` URI. The versions the steps read are not
    recorded, so they stay None."""
    params = run.params
    bucket = str(params.get("bucket") or "") or None
    found = [rm.InputReference(bucket=bucket, parameter="bucket")] if bucket else []
    found += _declared_inputs(run, params, bucket)
    named = {ref.parameter for ref in found}
    others = {name: value for name, value in params.items() if name not in named}
    found += [
        rm.InputReference(bucket=b, key=k, parameter=name)
        for name, value in others.items()
        for b, k in _object_refs(value, None)
    ]
    return found


# ── steps and models ────────────────────────────────────────────────────────


def _ran_in_container(step: Any) -> bool:
    """Whether an executor recorded a container job for *step*. The routing
    log names the platform image for in-process steps too."""
    result = (getattr(step, "extra", None) or {}).get("extra")
    facts = result if isinstance(result, dict) else {}
    return bool(step_jobs(step) or facts.get("slurm_job") or facts.get("podman_job"))


def _steps(run: RunFacts) -> list[rm.StepOutcome]:
    routing = run.results.get("_routing") or {}
    found = []
    for step in list((getattr(run.record, "steps", None) or {}).values()):
        route = routing.get(step.name) or {}
        found.append(
            rm.StepOutcome(
                name=step.name,
                status=step.status,
                error=_free_text(step.error),
                image=_identity(route.get("image"))
                if _ran_in_container(step)
                else None,
                model=_identity(route.get("given_model")),
            )
        )
    return found


def _model_unrecorded(route: Mapping[str, Any], step: Any) -> bool:
    """Whether a step seems to have used a model but what it was given is not
    in the log: a run from before ``given_model``, a staged step (it never
    gets the router's choice), or a template that fell back to its default.
    The router's choice and the step's own report are hints, not evidence."""
    result = (getattr(step, "extra", None) or {}).get("extra")
    reported = result.get("model") if isinstance(result, dict) else None
    hints = (route.get("model"), route.get("endpoint_id"), route.get("model_type"))
    return not route.get("given_model") and any((*hints, reported))


def _steps_without_model(run: RunFacts) -> list[str]:
    routing = run.results.get("_routing") or {}
    steps = list((getattr(run.record, "steps", None) or {}).values())
    return [s.name for s in steps if _model_unrecorded(routing.get(s.name) or {}, s)]


# ── outputs ─────────────────────────────────────────────────────────────────


def _held_refs(run: RunFacts) -> list[tuple[str, str]]:
    """The outputs UMRS holds in the run's record, in the order written."""
    blobs = dict(run.results.get("blobs") or {})
    return [(b, k) for b, _, k in (full_key.partition("/") for full_key in blobs)]


def _native_ref(
    run: RunFacts, ref: tuple[str, str], held: set[tuple[str, str]]
) -> tuple[str, str] | None:
    """Where a declared output is. A run whose outputs are held wrote to no
    bucket, also when its parameters name one (the server had no usable store
    settings): its own-bucket keys are under the in-memory bucket. A declared
    output in another bucket is already a native reference when the run's
    owner may read that bucket. None: not held or not readable, so not known
    to exist."""
    from ..server.step_staging import bucket_owned_by
    from .workflows import _run_buckets

    if not held or ref in held:
        return ref
    memory = (_run_buckets(None)[1], ref[1])
    own_bucket = ref[0] == _run_buckets(run.params)[1]
    if not own_bucket:
        # The route admits the run's owner (or an admin); a declaration must
        # not make an otherwise unreadable bucket visible in the manifest.
        owner = getattr(run.record, "user_id", None) or run.execution.get("user_id")
        return ref if bucket_owned_by(ref[0], str(owner or "")) else None
    return memory if own_bucket and memory in held else None


def _final_refs(run: RunFacts) -> set[tuple[str, str]]:
    """What the last step of a run that succeeded declared."""
    from .workflows import _output_ref, _run_buckets

    default = _run_buckets(run.params)[1]
    keys = (run.results.get("final") or {}).get("output_keys") or []
    return {ref for ref in (_output_ref(raw, default) for raw in keys) if ref}


def _add_declared(found: _Outputs, run: RunFacts) -> int:
    """The steps' ``output_keys``, as the outputs route reads them; how many
    of them are not known to exist and were left out."""
    from .workflows import declared_outputs

    if run.record is None:
        return 0
    held, final = set(_held_refs(run)), _final_refs(run)
    left_out = 0
    for out in declared_outputs(run.record):
        ref = _native_ref(run, (out.bucket, out.key), held)
        if ref is None:
            left_out += 1
            continue
        role = rm.ROLE_FINAL if (out.bucket, out.key) in final else rm.ROLE_STEP_OUTPUT
        found.setdefault(ref, rm.OutputEntry(*ref, step=out.step, role=role))
    return left_out


def _add_held(found: _Outputs, run: RunFacts) -> None:
    """The outputs of a run that wrote to no bucket: UMRS holds their bytes."""
    prefixes = {
        physical_prefix(run.execution_id, name): name
        for name in list(getattr(run.record, "steps", None) or {})
    }
    for full_key, body in dict(run.results.get("blobs") or {}).items():
        bucket, _, key = full_key.partition("/")
        step = next((n for p, n in prefixes.items() if key.startswith(p)), None)
        entry = found.get((bucket, key)) or rm.OutputEntry(bucket, key, step=step)
        found[(bucket, key)] = replace(
            entry, storage=rm.STORAGE_RUN_RECORD, size_bytes=len(body)
        )


def _stored_copies(attempt: Any) -> list[tuple[str, rm.OutputEntry]]:
    """``(output key, its bucket copy)`` for what the run's job stored at its
    end (``jobs.workflow_run``). UMRS hashed the bytes it sent and did not
    check the stored object, so each checksum is ``pending``."""
    items = (getattr(attempt, "metrics", None) or {}).get("artifacts") or []
    found = []
    for item in (entry for entry in items if isinstance(entry, dict)):
        digest = item.get("content_hash")
        found.extend(
            (
                str(item.get("name") or ""),
                rm.OutputEntry(
                    bucket,
                    key,
                    storage=rm.STORAGE_OBJECT_STORE,
                    size_bytes=item.get("size_bytes"),
                    checksum=rm.Checksum(str(digest), "pending") if digest else None,
                ),
            )
            for bucket, key in _object_refs(item.get("source_ref"), None)
        )
    return found


def _add_stored(found: _Outputs, run: RunFacts) -> None:
    """Each bucket copy takes the place, step and role of the held output.
    Copies are named without their bucket, so two held outputs with one key
    share one object: it holds the last one written, and the other one stays
    listed as held."""
    held = {ref[1]: ref for ref in _held_refs(run)}
    for name, copy in _stored_copies(run.attempt):
        ref = (copy.bucket, copy.key)
        old = found.pop(held.pop(name, ("", "")), None) or found.get(ref) or copy
        found[ref] = replace(copy, step=old.step, role=old.role)


def _add_rows(found: _Outputs, run: RunFacts) -> None:
    """The objects the run's staged steps stored, with what UMRS measured."""
    for row in run.rows or []:
        ref = (row.bucket, row.key)
        entry = found.get(ref) or rm.OutputEntry(*ref, step=row.step)
        found[ref] = replace(
            entry,
            storage=rm.STORAGE_OBJECT_STORE,
            etag=row.etag or None,
            size_bytes=row.size,
            media_type=row.content_type,
            checksum=rm.Checksum(row.sha256, row.sha256_state) if row.sha256 else None,
        )


def _partial(run: RunFacts, step: str | None) -> bool | None:
    if run.execution["status"] == "succeeded":
        return False
    known = (getattr(run.record, "steps", None) or {}).get(step)
    return None if known is None else known.status != "succeeded"


def _outputs(run: RunFacts) -> tuple[list[rm.OutputEntry], int]:
    """Every output once, ordered by bucket and key; and how many declared
    ones are not known to exist."""
    found: _Outputs = {}
    unknown = _add_declared(found, run)
    for add in (_add_held, _add_stored, _add_rows):
        add(found, run)
    outputs = [
        replace(entry, partial=_partial(run, entry.step))
        for _ref, entry in sorted(found.items(), key=lambda item: item[0])
    ]
    return outputs, unknown


# ── the page ────────────────────────────────────────────────────────────────


def _scope(execution_id: str) -> str:
    return scope_key({"op": "workflow_manifest", "execution_id": execution_id})


def _mark(entry: rm.OutputEntry) -> str:
    """The cursor's position: a digest, as a key may be longer than a cursor."""
    return hashlib.sha256(f"{entry.bucket}/{entry.key}".encode()).hexdigest()


def _start(outputs: list[rm.OutputEntry], execution_id: str, cursor: str | None) -> int:
    """The index after the output *cursor* names."""
    if not cursor:
        return 0
    mark = decode_cursor(cursor, _scope(execution_id)).get("o")
    for index, entry in enumerate(outputs):
        if _mark(entry) == mark:
            return index + 1
    raise CursorError("cursor names an output that moved; read from the first page")


def _page(
    outputs: list[rm.OutputEntry], execution_id: str, limit: int, cursor: str | None
) -> tuple[list[rm.OutputEntry], str | None]:
    start = _start(outputs, execution_id, cursor)
    page = outputs[start : start + limit]
    if start + limit >= len(outputs):
        return page, None
    return page, encode_cursor({"o": _mark(page[-1])}, _scope(execution_id))


# ── the manifest ────────────────────────────────────────────────────────────


_NO_ROWS = (
    "object provenance could not be read: outputs may be missing, and their "
    "ETag, size and checksum are unknown"
)
_NO_RECORD = "the run's record is gone: its steps and models are unknown"
_NO_DECLARED = (
    "the run's record is gone: only outputs with a provenance row or a stored "
    "copy are listed, and others may be missing"
)
_NO_DEFINITION = (
    "the workflow definition could not be read: only the bucket and s3:// "
    "parameters are listed"
)


def _named(names: list[str]) -> str:
    """The first names, and how many there are."""
    more = f" and {len(names) - 5} more" if len(names) > 5 else ""
    return ", ".join(names[:5]) + more


def _warnings(run: RunFacts, urls: int, unknown: int) -> list[rm.ManifestWarning]:
    unrecorded = _steps_without_model(run)
    checks = (
        # A run without a bucket has no rows to miss.
        (run.rows is None and bool(run.params.get("bucket")), "outputs", _NO_ROWS),
        (run.record is None, "outputs", _NO_DECLARED),
        (
            urls > 0,
            "outputs",
            f"{urls} output(s) are URLs, not object references, and are left out",
        ),
        (
            unknown > 0,
            "outputs",
            f"{unknown} declared output(s) are not known to exist and are left out",
        ),
        (run.record is None, "steps", _NO_RECORD),
        (
            bool(unrecorded),
            "models",
            f"the model these steps used is not recorded: {_named(unrecorded)}",
        ),
        (run.workflow is None, "inputs", _NO_DEFINITION),
    )
    return [
        rm.ManifestWarning(section, why) for failed, section, why in checks if failed
    ]


def _cut(sections: dict[str, list[Any]]) -> tuple[dict[str, list[Any]], list[str]]:
    """The sections at their cap, and the names of those that were longer."""
    truncated = [name for name, rows in sections.items() if len(rows) > SECTION_LIMIT]
    return {name: rows[:SECTION_LIMIT] for name, rows in sections.items()}, truncated


def _models(steps: Iterable[rm.StepOutcome]) -> list[rm.ModelIdentity]:
    return [rm.ModelIdentity(m) for m in dict.fromkeys(s.model for s in steps) if m]


def _error(run: RunFacts) -> str | None:
    """The run's error; the attempt's when only the job is left."""
    if run.execution.get("error") or run.execution["status"] != "failed":
        return _free_text(run.execution.get("error"))
    return _free_text(getattr(run.attempt, "exit_reason", None))


def build_manifest(
    run: RunFacts, *, limit: int = DEFAULT_OUTPUTS, cursor: str | None = None
) -> rm.ResultManifest:
    """The manifest of *run*, one page of outputs. Pure: no I/O. A cursor
    that cannot be used raises ``CursorError``."""
    everything, unknown = _outputs(run)
    outputs = [entry for entry in everything if not _SIGNED_RE.search(entry.key)]
    page, next_cursor = _page(outputs, run.execution_id, limit, cursor)
    steps = _steps(run)
    sections, truncated = _cut(
        {"models": _models(steps), "steps": steps, "inputs": _inputs(run)}
    )
    execution = run.execution
    return rm.ResultManifest(
        execution_id=run.execution_id,
        status=execution["status"],
        partial=execution["status"] != "succeeded",
        project_id=execution_project_id(record=run.record, job=run.job),
        job_id=execution.get("durable_job_id"),
        attempt_id=getattr(run.attempt, "attempt_id", None),
        attempt_no=getattr(run.attempt, "attempt_no", None),
        started_at=_iso(execution.get("started_at")),
        finished_at=_iso(execution.get("finished_at")),
        error=_error(run),
        # An older stored manifest holds the server's host name: not served.
        execution_manifest=_execution_value(
            without_host_name(
                (getattr(run.attempt, "metrics", None) or {}).get("manifest")
            )
        ),
        source=rm.SourceIdentity(
            name=execution.get("workflow_name"),
            version=execution.get("workflow_version"),
            sha256=execution.get("source_sha256"),
        ),
        outputs=page,
        outputs_total=len(outputs),
        next_cursor=next_cursor,
        truncated=truncated,
        warnings=_warnings(run, len(everything) - len(outputs), unknown),
        **sections,
    )


# ── reading the facts ───────────────────────────────────────────────────────


def _attempt(store: Any, job: Any) -> Any:
    """The attempt that counts: the committed one, else the newest."""
    if store is None or job is None:
        return None
    attempts = store.get_attempts_for_job(job.job_id)
    committed = [a for a in attempts if a.attempt_id == job.commit_attempt_id]
    return max(committed or attempts, key=lambda a: a.attempt_no, default=None)


def _workflow_of(job: Any) -> dict[str, Any] | None:
    """The workflow.json of the version the job pinned."""
    from .workflows import _read_entry_workflow_json

    source_path = (getattr(job, "spec", None) or {}).get("source_path")
    try:
        found = _read_entry_workflow_json({"source_path": source_path or ""})
    except (OSError, ValueError):
        return None
    return found if isinstance(found, dict) and found else None


def load_facts(
    execution_id: str, record: Any, job: Any, store: Any, pool: Any
) -> RunFacts:
    """Read what UMRS stores about a run the caller may see."""
    from . import workflows as wf

    if record is None:
        execution = wf._execution_payload_from_job(job)
    else:
        job = wf._get_job_for_record(store, record) if job is None else job
        execution = wf._execution_payload(record, job)
    buckets = wf._run_buckets(execution.get("params"))
    return RunFacts(
        execution_id=execution_id,
        execution=execution,
        record=record,
        job=job,
        attempt=_attempt(store, job),
        rows=rows_of_execution_or_none(pool, execution_id, list(buckets)),
        workflow=_workflow_of(job),
    )


def register(router: APIRouter) -> None:
    """Add the manifest route to ``api.workflows``' router, at that module's
    end (the ``job_receipt`` pattern: neither module imports the other while
    it loads)."""
    from . import workflows as wf

    @router.get(
        "/executions/{execution_id}/manifest",
        response_model=rm.ResultManifest,
        summary="What a run produced, as references to native files (ADR-128 D-3)",
        description=(
            "The run's status, steps, inputs and outputs: for each output its "
            "bucket, key, ETag, size, media type, role and checksum state. "
            "References only: no content, no credential, no presigned URL. "
            "Unknown values are null. A run that is still running or failed "
            "answers what it has so far, with `partial: true`. `next_cursor` "
            "is passed back as `cursor=` for more outputs."
        ),
    )
    def get_execution_manifest(
        execution_id: str,
        request: Request,
        limit: int = Query(
            DEFAULT_OUTPUTS, ge=1, le=MAX_OUTPUTS, description="Max outputs"
        ),
        cursor: str | None = Query(None, description="next_cursor of the last page"),
        identity: CallerIdentity = Depends(get_caller_identity),
    ) -> rm.ResultManifest:
        """The run's manifest; access as ``/results`` (403 or 404).
        # auth: edge-auth(nginx)
        """
        store = wf.get_optional_job_store()
        record, job = resolve_execution_context(execution_id, store=store)
        enforce_http_execution_access(
            identity, record=record, job=job, execution_id=execution_id
        )
        run = load_facts(execution_id, record, job, store, wf._provenance_pool(request))
        try:
            return build_manifest(run, limit=limit, cursor=cursor)
        except CursorError as exc:
            raise_typed(PlatformError.workflows("bad_request", str(exc)), cause=exc)
