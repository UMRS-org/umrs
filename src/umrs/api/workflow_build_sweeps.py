"""The routes of a toolchain sweep (ADR-141 D-6, slice 5).

- ``POST /umrs/workflows/{name}/build/sweep/plan``: 2 to 16 variants of one
  build, each resolved, checked and signed exactly as ``.../build/plan``
  does it (:mod:`umrs.api.workflow_builds`), plus one bound and one server
  signature over the set. One refused variant refuses the whole sweep.
  Nothing is written.
- ``.../build/proposal`` is the build route itself, once per member.
- ``POST /umrs/workflows/{name}/build/sweep/commit``: a person's act, as
  ``.../build/commit`` is. Every member passes the whole check of a build
  commit before any job is queued; then each is queued through the build
  commit's own seam and the sweep is recorded.
- ``GET /umrs/workflows/{name}/build/sweeps`` and
  ``GET /umrs/workflows/{name}/build/sweeps/{sweep_id}``: the caller's sweeps
  of that workflow, and one sweep with its table of results. Both resolve
  the caller and the workflow as the build routes do.

A sweep adds no rule about a build and no gate message: its members are
ordinary builds. The record holds ids only; a row of the table is read from
the member job and its stored build receipt at the time of the request.

Refusals reuse the build routes' codes. Each message is a fixed sentence
that names a variant or member by its index only, never by a value.
"""

from __future__ import annotations

import logging
import time
from typing import Any, NoReturn

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, Field

from ..server import build_proposal as bp
from ..server import build_sweep as bs
from . import workflow_builds as wb
from .jobs import CallerIdentity
from .typed_errors import PlatformError, raise_typed

logger = logging.getLogger(__name__)

_NOT_FOUND = "build sweep not found"
_JOBS_DOWN = "the job store cannot be read now; try again later"
_STORE_DOWN = "the build sweep store cannot be read now; try again later"
_NEEDS_STORE = "a sweep commit needs the build sweep store; nothing ran"
_NOT_THE_MEMBERS = "the members sent are not exactly the plans of this sweep"
_OTHER_USER = "the sweep was made for another user"


class SweepVariantRequest(wb._Strict):
    """One variant: a label and the toolchain keys it replaces, each whole."""

    label: str = Field(..., description="1 to 32 of [A-Za-z0-9._+-], unique")
    modules: list[str] | None = None
    compilers: dict[str, str] | None = None
    flags: dict[str, list[str]] | None = None
    defines: list[dict[str, str]] | None = None


class BuildSweepPlanRequest(wb.BuildPlanRequest):
    """``.../build/sweep/plan``: a build plan request for the base build, and
    2 to 16 variants of it."""

    variants: list[SweepVariantRequest]


class SweepMemberRequest(wb._Strict):
    """One member at commit: what ``.../build/commit`` takes for its build."""

    signed: dict[str, Any]
    digest: str = Field(..., pattern=wb._DIGEST)
    build: str = Field(..., description="base64 of the signed build message")
    signature: str = Field(..., description="The armored SSH signature")


class BuildSweepCommitRequest(wb._Strict):
    """``.../build/sweep/commit``: the sweep as planned, and every member's
    signed build."""

    sweep_signed: dict[str, Any]
    sweep_digest: str = Field(..., pattern=wb._DIGEST)
    members: list[SweepMemberRequest]
    auto: bool = Field(default=False, description="Always refused when true")
    grant_id: str | None = Field(default=None, description="Always refused")


class SweepPlanMember(BaseModel):
    label: str
    plan_id: str
    digest: str
    signed: dict[str, Any] = Field(
        ..., description="Send to .../build/proposal and back at the sweep commit"
    )
    record_measured_at: str = Field(
        "", description="When the site's record was measured; not signed"
    )


class BuildSweepPlanResponse(BaseModel):
    """A signed sweep; nothing was written."""

    status: str
    sweep_id: str
    expires_at: str
    workflow_name: str
    version: str
    bound: dict[str, int] = Field(
        ..., description="builds, cpus, seconds_each, cpu_seconds_total"
    )
    members: list[SweepPlanMember]
    sweep_signed: dict[str, Any] = Field(
        ..., description="Send back unchanged to .../build/sweep/commit"
    )
    sweep_digest: str


class SweepCommitMember(BaseModel):
    label: str
    job_id: str | None = Field(None, description="null: this build was not queued")
    plan_id: str
    build_id: str


class BuildSweepCommitResponse(BaseModel):
    status: str = Field(
        ..., description="'ok', or 'partial' when a build was not queued"
    )
    sweep_id: str
    existing_sweep: bool = Field(
        ..., description="True when the sweep was recorded before"
    )
    members: list[SweepCommitMember]
    not_enqueued: list[str] = Field(
        default_factory=list, description="Labels of the members without a job"
    )


class SweepRow(BaseModel):
    """One member's result. ``signed``, ``recorded_by_umrs`` and
    ``reported_by_job`` are the three classes of its build receipt."""

    label: str
    job_id: str | None = None
    status: str | None = None
    outcome: str | None = None
    signed: dict[str, Any] | None = None
    recorded_by_umrs: dict[str, Any] | None = None
    reported_by_job: dict[str, Any] | None = None


class SweepSummary(BaseModel):
    sweep_id: str
    workflow_name: str
    version: str
    project_id: str
    user_id: str
    created_at: str
    bound: dict[str, int]
    labels: list[str] = Field(default_factory=list)


class BuildSweepResponse(SweepSummary):
    note: str
    rows: list[SweepRow]


class BuildSweepListResponse(BaseModel):
    sweeps: list[SweepSummary]


# ── refusals ─────────────────────────────────────────────────────────────────


def _refuse(text: str, reason: str, cause: Exception, index: int | None) -> NoReturn:
    error = PlatformError.hpcaccess(
        "intent_invalid", text, reason=reason, variant=index
    )
    raise_typed(error, cause=cause)


def _refuse_variant(exc: bp.BuildRefused, index: int) -> NoReturn:
    """A build's own refusal, for the variant at *index*."""
    _refuse(bs.refusal_text(exc.reason, index), exc.reason, exc, index)


def _sweep_rule(call: Any) -> Any:
    """*call*'s answer; a sweep's own refusal as its typed error."""
    try:
        return call()
    except bs.SweepRefused as exc:
        _refuse(str(exc), exc.reason, exc, exc.index)


def _at_member(index: int, call: Any) -> Any:
    """*call*'s answer; its typed refusal with the member's index added."""
    try:
        return call()
    except HTTPException as exc:
        detail = f"{exc.detail} (member {index})"
        raise HTTPException(exc.status_code, detail, exc.headers) from exc


def _plan_refusal(name: str, status: int, message: str) -> NoReturn:
    wb._wf()._plan_refusal(name, status, message)


# ── plan ─────────────────────────────────────────────────────────────────────


def _variant_target(
    resolved: Any, identity: Any, build: dict[str, Any], resources: Any, index: int
) -> bp.BuildTarget:
    """The variant's build once every refusal of a build plan passed."""

    def checked() -> bp.BuildTarget:
        try:
            target = wb._target(resolved, identity, build, resources)
            bp.check_plannable(target)
        except bp.BuildRefused as exc:
            _refuse_variant(exc, index)
        return target

    return wb._typed(checked)


def _plan_answer(labels: list[str], targets: list[bp.BuildTarget]) -> dict[str, Any]:
    """Every member signed as a build plan at one time, and the sweep."""
    now = time.time()
    plans = [bp.sign_build_plan(bp.plan_fields(target), now=now) for target in targets]
    digests = [digest for _signed, digest, _plan_id in plans]
    _sweep_rule(lambda: bs.check_distinct(digests))
    fields = bs.sweep_fields(targets[0], labels, digests)
    sweep_signed, sweep_digest = bs.sign_sweep(fields, plans[0][0]["expires_at"])
    measured = str(targets[0].record.get("measured_at") or "")
    members = [
        {
            "label": label,
            "plan_id": plan_id,
            "digest": digest,
            "signed": signed,
            "record_measured_at": measured,
        }
        for label, (signed, digest, plan_id) in zip(labels, plans, strict=True)
    ]
    return {
        "status": "ok",
        "sweep_id": fields["sweep_id"],
        "expires_at": sweep_signed["expires_at"],
        "workflow_name": fields["workflow_name"],
        "version": fields["version"],
        "bound": fields["bound"],
        "members": members,
        "sweep_signed": sweep_signed,
        "sweep_digest": sweep_digest,
    }


def _plan(
    workflow_name: str, request: BuildSweepPlanRequest, caller: Any, http: Request
) -> dict[str, Any]:
    wb._refuse_unattended(request.grant_id)
    asked = request.model_dump(exclude_none=True)
    variants = asked.pop("variants")
    _sweep_rule(lambda: bs.check_variants(variants))
    resolved = wb._resolved(workflow_name, caller, asked, http)
    identity = wb._typed(lambda: wb._own_account(resolved))
    targets = [
        _variant_target(
            resolved,
            identity,
            bs.variant_build(asked["build"], variant),
            asked["resources"],
            index,
        )
        for index, variant in enumerate(variants)
    ]
    return _plan_answer([variant["label"] for variant in variants], targets)


# ── commit ───────────────────────────────────────────────────────────────────


def _verified_sweep(
    workflow_name: str, request: BuildSweepCommitRequest
) -> dict[str, Any]:
    """The signed sweep once its signature, expiry and workflow hold."""
    from ..workflow_plans import plan_expired

    signed = request.sweep_signed
    if not bs.verify_sweep(signed, request.sweep_digest):
        _plan_refusal("plan_invalid", 403, "sweep plan signature does not verify")
    if plan_expired(signed):
        _plan_refusal("plan_expired", 409, "the sweep plan has expired; plan again")
    if signed["workflow_name"] != wb._wf().split_version_ref(workflow_name)[0]:
        _plan_refusal("plan_mismatch", 403, "the sweep was made for another workflow")
    return signed


def _ordered(sweep: dict[str, Any], members: list[SweepMemberRequest]) -> list[Any]:
    """*members* in the sweep's own order; refused unless they are exactly
    the sweep's plans (each once, none missing, none added)."""
    if not bs.members_are(sweep, [member.digest for member in members]):
        _plan_refusal("plan_mismatch", 403, _NOT_THE_MEMBERS)
    sent = {member.digest: member for member in members}
    return [sent[planned["digest"]] for planned in sweep["members"]]


def _checked_member(
    workflow_name: str,
    member: SweepMemberRequest,
    caller: Any,
    http: Request,
    jobs: Any,
) -> tuple[bp.SignedBuild, bp.BuildTarget]:
    """The whole check of ``.../build/commit`` for one member; nothing is
    queued. The plan's job, when it has one, must be this person's."""
    from ..workflow_plans import plan_id_for

    _resolved, _identity, target = wb._planned(workflow_name, member, caller, http)
    signed = wb._signed_build(member, target)
    wb._existing_job(jobs, target.project, plan_id_for(member.digest), target.principal)
    return signed, target


def _sweep_store() -> Any:
    """The sweep store, or the typed refusal of a commit without one."""
    from ..server.build_sweep_store import get_build_sweep_store

    try:
        return get_build_sweep_store()
    except Exception as exc:  # noqa: BLE001 — the driver's own error, never quoted
        logger.warning("build sweep store unavailable: %s", type(exc).__name__)
        _plan_refusal("commit_unavailable", 503, _NEEDS_STORE)


def _stored(call: Any) -> Any:
    """*call* on the sweep store; its failure is the commit's typed refusal."""
    try:
        return call()
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001 — the driver's own error, never quoted
        logger.warning("build sweep store failed: %s", type(exc).__name__)
        _plan_refusal("commit_unavailable", 503, _NEEDS_STORE)


def _held(store: Any, sweep_id: str, principal: str) -> dict[str, Any] | None:
    """The sweep's record when it was committed before; another person's
    record under the id is a refusal that names nothing."""
    record = _stored(lambda: store.get(sweep_id))
    if record is not None and record["user_id"] != principal:
        _plan_refusal("plan_mismatch", 403, _OTHER_USER)
    return record


def _record(sweep: dict[str, Any], members: list[dict[str, Any]]) -> dict[str, Any]:
    kept = ("sweep_id", "project_id", "user_id", "workflow_name", "version", "bound")
    return {**{key: sweep[key] for key in kept}, "members": members}


def _planned_rows(
    sweep: dict[str, Any], checked: list[Any], held: dict[str, Any] | None
) -> list[dict[str, Any]]:
    """The members before any job is queued: the ids of the plan and the
    build, and the job id an earlier commit of the sweep recorded."""
    from ..workflow_plans import plan_id_for

    known = {m["plan_id"]: m["job_id"] for m in (held or {}).get("members", [])}
    return [
        {
            "label": planned["label"],
            "job_id": known.get(plan_id_for(planned["digest"])),
            "plan_id": plan_id_for(planned["digest"]),
            "build_id": signed.build_id,
        }
        for planned, (signed, _target) in zip(sweep["members"], checked, strict=True)
    ]


def _queue(
    rows: list[dict[str, Any]], sweep: dict[str, Any], checked: list[Any], jobs: Any
) -> None:
    """Queue each member that has no job yet, in order, through the build
    commit's own start, and write its job id into *rows*. The first member
    that cannot be queued stops the rest: their ``job_id`` stays None."""
    planned = [member["digest"] for member in sweep["members"]]
    waiting = [
        (row, digest, pair)
        for row, digest, pair in zip(rows, planned, checked, strict=True)
        if row["job_id"] is None
    ]
    for row, digest, (signed, target) in waiting:
        try:
            row["job_id"] = wb._start_build(digest, signed, target, jobs)["job_id"]
        except Exception as exc:  # noqa: BLE001 — reported by label, never quoted
            logger.warning(
                "build sweep: a member was not queued: %s", type(exc).__name__
            )
            return


def _commit_answer(record: dict[str, Any], existing: bool) -> dict[str, Any]:
    missing = [
        member["label"] for member in record["members"] if member["job_id"] is None
    ]
    return {
        "status": "partial" if missing else "ok",
        "sweep_id": record["sweep_id"],
        "existing_sweep": existing,
        "members": record["members"],
        "not_enqueued": missing,
    }


def _start(
    sweep: dict[str, Any], checked: list[Any], jobs: Any, store: Any
) -> dict[str, Any]:
    """Record the sweep, queue its members, record their job ids. A sweep
    whose record names a job for every member is answered as it is."""
    principal = checked[0][1].principal
    held = _held(store, sweep["sweep_id"], principal)
    if held is not None and _commit_answer(held, True)["status"] == "ok":
        return _commit_answer(held, True)
    rows = _planned_rows(sweep, checked, held)
    record = _record(sweep, rows)
    if held is None:
        _stored(lambda: store.put(record))
    _queue(rows, sweep, checked, jobs)
    _stored(lambda: store.put(record))
    return _commit_answer(record, held is not None)


def _commit(
    workflow_name: str, request: BuildSweepCommitRequest, caller: Any, http: Request
) -> dict[str, Any]:
    sweep = _verified_sweep(workflow_name, request)
    members = _ordered(sweep, request.members)
    jobs, store = wb._job_store(), _sweep_store()
    checked = [
        _at_member(
            index,
            lambda m=member: _checked_member(workflow_name, m, caller, http, jobs),
        )
        for index, member in enumerate(members)
    ]
    return _start(sweep, checked, jobs, store)


# ── the table ────────────────────────────────────────────────────────────────


def _read(call: Any) -> Any:
    """*call* on the sweep store for a read route."""
    try:
        return call()
    except Exception as exc:  # noqa: BLE001 — the driver's own error, never quoted
        logger.warning("build sweep store unreadable: %s", type(exc).__name__)
        raise_typed(PlatformError.jobs("unavailable", _STORE_DOWN), cause=exc)


def _table_jobs() -> Any:
    """The job store a table is read from."""
    jobs = wb._wf().get_optional_job_store()
    if jobs is None:
        raise_typed(PlatformError.jobs("unavailable", _JOBS_DOWN))
    return jobs


def _reader(
    workflow_name: str, caller: Any, http: Request
) -> tuple[str, CallerIdentity]:
    """``(the workflow's name, the caller)`` of a read route: the verified
    caller, their project and a workflow they may see, with the work-level
    check, exactly as the build routes resolve them."""
    resolved = wb._resolved(workflow_name, caller, {}, http)
    reader = CallerIdentity(
        user_id=resolved.user_id,
        project_id=str(resolved.verified_project or ""),
        is_admin=resolved.is_admin,
    )
    return resolved.name, reader


def _member_job(jobs: Any, caller: Any, job_id: str | None) -> Any:
    """The member's job when the caller may read it, else None."""
    from ..jobs.store import JobNotFoundError

    if job_id is None:
        return None
    try:
        job = jobs.get_job(job_id)
    except JobNotFoundError:
        return None
    return job if caller.can_access_job(job) else None


def _signed_build(job: Any) -> Any:
    """The typed build of the job's own signed message; None when the spec
    holds no build message."""
    spec = job.spec if isinstance(job.spec, dict) else {}
    try:
        message = bp.decode_signed_build(spec.get("build_b64"), spec.get("signature"))
    except bp.BuildRefused:
        return None
    return message.body["build"]


def _row(jobs: Any, caller: Any, member: dict[str, Any]) -> dict[str, Any]:
    from . import job_receipt as jr

    job = _member_job(jobs, caller, member["job_id"])
    if job is None:
        return bs.table_row(member, None, None)
    receipt = jr._build(jr._build_attempt(jobs, job))
    if receipt is not None:
        return bs.table_row(member, jr._status(job.status), receipt.model_dump())
    return bs.table_row(member, jr._status(job.status), None, _signed_build(job))


def _summary(record: dict[str, Any]) -> dict[str, Any]:
    kept = (
        "sweep_id",
        "workflow_name",
        "version",
        "project_id",
        "user_id",
        "created_at",
        "bound",
    )
    labels = [member["label"] for member in record["members"]]
    return {**{key: record[key] for key in kept}, "labels": labels}


def _may_read(caller: Any, workflow: str, record: dict[str, Any]) -> bool:
    """The rule of reading a job (``CallerIdentity.can_access_job``), for a
    sweep of *workflow* only."""
    if record["workflow_name"] != workflow:
        return False
    owner = (record["project_id"], record["user_id"])
    return caller.is_admin or owner == (caller.project_id, caller.user_id)


def _table(jobs: Any, caller: Any, record: dict[str, Any]) -> dict[str, Any]:
    rows = [_row(jobs, caller, member) for member in record["members"]]
    return {**_summary(record), "note": bs.TABLE_NOTE, "rows": rows}


def _listed(caller: Any, workflow: str, limit: int) -> list[dict[str, Any]]:
    """The caller's sweeps of *workflow* in their project; an admin sees
    every person's sweeps there (as the job list does)."""
    from ..server.build_sweep_store import get_build_sweep_store

    user = None if caller.is_admin else caller.user_id
    return _read(
        lambda: get_build_sweep_store().list_for(
            caller.project_id, user, workflow_name=workflow, limit=limit
        )
    )


def _one(caller: Any, workflow: str, sweep_id: str) -> dict[str, Any]:
    """The record the caller may read under this workflow; any other answers
    as an unknown id."""
    from ..server.build_sweep_store import get_build_sweep_store

    record = _read(lambda: get_build_sweep_store().get(sweep_id))
    if record is None or not _may_read(caller, workflow, record):
        raise_typed(PlatformError.workflows("not_found", _NOT_FOUND))
    return record


# ── routes ───────────────────────────────────────────────────────────────────


def register(workflow_router: APIRouter) -> None:
    """Add the sweep's four routes to ``api.workflows``' router, after the
    build routes (the ``workflow_builds`` pattern). ``build/sweeps`` (the
    reads) and ``build/sweep/...`` (plan, commit) differ in a whole path
    segment, so neither can match the other."""

    @workflow_router.post(
        "/{workflow_name}/build/sweep/plan",
        operation_id="workflow_build_sweep_plan",
        response_model=BuildSweepPlanResponse,
        summary="Plan several toolchain variants of one build as a sweep",
    )
    def workflow_build_sweep_plan(
        workflow_name: str,
        request: BuildSweepPlanRequest,
        scope_request: Request,
        caller: wb._Caller = Depends(wb._caller),
    ) -> dict[str, Any]:
        """Resolve and sign 2 to 16 variants of a build (ADR-141 D-6), each
        as a build plan, with one bound for the set. Nothing is written. One
        variant that cannot run refuses the sweep, by its index.
        # auth: verified
        """
        return _plan(workflow_name, request, caller, scope_request)

    @workflow_router.post(
        "/{workflow_name}/build/sweep/commit",
        operation_id="workflow_build_sweep_commit",
        response_model=BuildSweepCommitResponse,
        summary="Start the builds of a sweep you signed",
    )
    def workflow_build_sweep_commit(
        workflow_name: str,
        request: BuildSweepCommitRequest,
        scope_request: Request,
        caller: wb._Caller = Depends(wb._caller),
    ) -> dict[str, Any]:
        """Start every signed build of a verified sweep. Each member passes
        the whole check of a build commit before any is queued. A person's
        act: an agent's request, ``auto`` and any ``grant_id`` are refused.
        A second commit answers the recorded sweep.
        # auth: verified
        """
        from .request_headers import require_person

        wb._refuse_unattended(request.grant_id, request.auto)
        require_person(scope_request, PlatformError.workflows, "starting a sweep")
        return _commit(workflow_name, request, caller, scope_request)

    @workflow_router.get(
        "/{workflow_name}/build/sweeps",
        operation_id="workflow_build_sweep_list",
        response_model=BuildSweepListResponse,
        summary="Your toolchain sweeps of a workflow",
    )
    def workflow_build_sweep_list(
        workflow_name: str,
        scope_request: Request,
        limit: int = Query(50, ge=1, le=200),
        caller: wb._Caller = Depends(wb._caller),
    ) -> dict[str, Any]:
        """The caller's sweeps of this workflow in their project, newest
        first, without rows.
        # auth: verified
        """
        workflow, reader = _reader(workflow_name, caller, scope_request)
        records = _listed(reader, workflow, limit)
        return {"sweeps": [_summary(record) for record in records]}

    @workflow_router.get(
        "/{workflow_name}/build/sweeps/{sweep_id}",
        operation_id="workflow_build_sweep_get",
        response_model=BuildSweepResponse,
        summary="One sweep and its table of results",
    )
    def workflow_build_sweep_get(
        workflow_name: str,
        sweep_id: str,
        scope_request: Request,
        caller: wb._Caller = Depends(wb._caller),
    ) -> dict[str, Any]:
        """The sweep and one row per member, read from the member job and
        its stored build receipt now. Another user's sweep, and a sweep of
        another workflow, answer 404 like an unknown id.
        # auth: verified
        """
        workflow, reader = _reader(workflow_name, caller, scope_request)
        record = _one(reader, workflow, sweep_id)
        return _table(_table_jobs(), reader, record)


__all__ = [
    "BuildSweepCommitRequest",
    "BuildSweepPlanRequest",
    "register",
]
