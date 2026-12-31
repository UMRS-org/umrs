"""The three routes of a typed native build (ADR-141 slice 4, gate v6).

``POST /umrs/workflows/{name}/build/plan``, ``.../build/proposal`` and
``.../build/commit``. A build compiles the source tree of a registered
workflow version under the person's own HPC account; the person signs one
build message and their gate verifies it. The server never verifies that
signature.

Each route resolves the caller, the project and the version as the workflow
plan and commit routes do, then resolves the build again from what the site
publishes and measured now (:mod:`umrs.server.build_proposal`). A build is
refused for anything but the person's own account, for ``auto`` and for any
``grant_id``.

Refusal messages are fixed sentences (``build_proposal.REFUSALS`` and the
ones below). None quotes a module, a path, a signed value or anything a
cluster answered; a gate's refusal is passed on as its closed-set name only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NoReturn

from fastapi import APIRouter, Depends, Header, Request
from pydantic import BaseModel, ConfigDict, Field

from ..server import build_proposal as bp
from ._verified_headers import get_verified_memberships
from .typed_errors import PlatformError, raise_typed
from .workflow_models import (
    BuildCommitResponse,
    BuildPlanResponse,
    BuildProposalResponse,
)

_DIGEST = r"^[0-9a-f]{64}$"
_GATE_PROFILE = "this site publishes no usable gate profile for builds; nothing ran"
_GATE_REFUSED = "your gate refused or could not be reached ({name}); nothing ran"
_GATE_STALE = {
    "gate_stale": (
        "the installed gate is not this server's release: run 'r4 hpc add' again"
    ),
    "site_profile_stale": (
        "your gate's site profile is not the one this site publishes: "
        "run 'r4 hpc profile'"
    ),
}


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class BuildSpecRequest(_Strict):
    """The typed build a person asks for. Every value is checked by the
    gate's own schema (``hpc_gate.validate_build``) before a plan exists."""

    system: str = Field(..., description="'cmake' or 'make'")
    source_dir: str = Field(default=".", description="Directory of the tree to build")
    modules: list[str] = Field(
        default_factory=list, description="Modules to load, in order: <name>/<version>"
    )
    compilers: dict[str, str] = Field(
        default_factory=dict, description="c, cxx, fortran: a compiler or wrapper name"
    )
    flags: dict[str, list[str]] = Field(
        default_factory=dict,
        description="c, cxx, fortran, ld: flags of the allowed forms",
    )
    defines: list[dict[str, str]] = Field(
        default_factory=list, description="{name, value} rows, sorted by name"
    )
    targets: list[str] = Field(default_factory=list, description="Build targets")
    install: bool = Field(default=True, description="Run the install step")


class BuildResourcesRequest(_Strict):
    """Where the build runs. Without ``cpus`` / ``time`` the server proposes
    values within the build partition's limits."""

    partition: str = Field(..., description="A build partition of the site")
    cpus: int | None = Field(default=None, ge=1)
    mem: str | None = Field(default=None, description="Slurm --mem text, or empty")
    time: int | None = Field(default=None, ge=1, description="Seconds")


class BuildPlanRequest(_Strict):
    """``POST /umrs/workflows/{name}/build/plan``: nothing runs and nothing
    is stored."""

    user_id: str | None = Field(default=None, min_length=1, description="MVP mode only")
    project_id: str | None = Field(
        default=None, description="Project (strict uses the verified headers)"
    )
    version: str | None = Field(default=None, description="The version to build")
    build: BuildSpecRequest
    resources: BuildResourcesRequest
    grant_id: str | None = Field(
        default=None, description="Always refused: a build is never run under a grant"
    )


class BuildProposalRequest(_Strict):
    """``.../build/proposal``: a build plan's ``signed`` dict and ``digest``
    exactly as ``.../build/plan`` returned them."""

    signed: dict[str, Any]
    digest: str = Field(..., pattern=_DIGEST)
    grant_id: str | None = Field(default=None, description="Always refused")


class BuildCommitRequest(_Strict):
    """``.../build/commit``: the plan, and the build message the person
    signed (base64 of the proposal's bytes) with its armored SSH signature."""

    signed: dict[str, Any]
    digest: str = Field(..., pattern=_DIGEST)
    build: str = Field(..., description="base64 of the signed build message")
    signature: str = Field(..., description="The armored SSH signature")
    auto: bool = Field(default=False, description="Always refused when true")
    grant_id: str | None = Field(default=None, description="Always refused")


@dataclass(frozen=True)
class _Caller:
    """The gateway-verified identity headers and memberships of a request."""

    x_user_id: str | None
    x_verified_project_id: str | None
    x_verified_is_admin: str | None
    x_verified_hmac: str | None
    memberships: frozenset[str] | None


def _wf() -> Any:
    from . import workflows

    return workflows


def _caller(
    x_user_id: str | None = Header(None),
    x_verified_project_id: str | None = Header(None),
    x_verified_is_admin: str | None = Header(None),
    x_verified_hmac: str | None = Header(None),
    memberships: frozenset[str] = Depends(get_verified_memberships),
) -> _Caller:
    """The verified caller of a build route (the HMAC over the header tuple,
    as every workflow route checks it)."""
    from .workflows import require_verified_workflow_identity

    require_verified_workflow_identity(
        x_user_id, x_verified_project_id, x_verified_is_admin, x_verified_hmac
    )
    return _Caller(
        x_user_id,
        x_verified_project_id,
        x_verified_is_admin,
        x_verified_hmac,
        memberships,
    )


# ── refusals ─────────────────────────────────────────────────────────────────


def _refuse(reason: str, cause: Exception | None = None) -> NoReturn:
    """``hpcaccess.intent_invalid`` with a build reason and its fixed sentence."""
    text = f"{reason}: {bp.REFUSALS[reason]}"
    raise_typed(
        PlatformError.hpcaccess("intent_invalid", text, reason=reason), cause=cause
    )


def _gate_name(exc: Any) -> str:
    """The gate's refusal as one of its closed-set names, else ``refused``."""
    from umrs_protocol import hpc_gate

    name = str(getattr(exc, "name", "") or "")
    return (
        name
        if name in (*hpc_gate.REFUSALS, "unreachable", "not_enrolled")
        else "refused"
    )


def _gate_error(exc: Exception) -> PlatformError:
    """A gate that refused or cannot be reached: its name, never its text."""
    from ..server.gated_step_lane import GateFailure

    name = _gate_name(exc) if isinstance(exc, GateFailure) else "unreachable"
    code = "not_enrolled" if name == "not_enrolled" else "gate_refused"
    return PlatformError.hpcaccess(code, _GATE_REFUSED.format(name=name), gate=name)


def _typed(call: Any) -> Any:
    """*call*'s answer; every refusal of the build family as its typed error."""
    from ..hpc_accounts.site_profile import SiteProfileUnavailable
    from ..server.intent_proposal import GateStale
    from ..server.step_executor import StepExecutionError

    try:
        return call()
    except bp.BuildRefused as exc:
        _refuse(exc.reason, exc)
    except GateStale as exc:
        text = _GATE_STALE.get(exc.reason, _GATE_PROFILE)
        raise_typed(
            PlatformError.hpcaccess("gate_version", text, reason=exc.reason), cause=exc
        )
    except SiteProfileUnavailable as exc:
        error = PlatformError.hpcaccess(
            "gate_version", _GATE_PROFILE, reason="site_profile_unavailable"
        )
        raise_typed(error, cause=exc)
    except StepExecutionError as exc:
        raise_typed(_gate_error(exc), cause=exc)


def _refuse_unattended(grant_id: str | None, auto: bool = False) -> None:
    """A build is the person's one signed act: never a grant's, never auto."""
    if grant_id is not None:
        _refuse("grant_not_allowed")
    if auto:
        _refuse("auto_not_allowed")


# ── resolution ───────────────────────────────────────────────────────────────


def _resolved(
    workflow_name: str, caller: _Caller, asked: dict[str, Any], http_request: Request
) -> Any:
    """The verified caller, project and visible version, as the plan route
    resolves them, with the work-level check. A build takes no run
    parameters, so the version's parameter schema is not applied."""
    from . import workflows as wf
    from .workflows import _verified_workflow_params

    headers = wf._WorkflowHeaders(
        caller.x_user_id,
        caller.x_verified_project_id,
        caller.x_verified_is_admin,
        caller.x_verified_hmac,
    )
    user_id = wf._verified_workflow_user(asked.get("user_id") or "", caller.x_user_id)
    declared = {"project_id": asked["project_id"]} if asked.get("project_id") else {}
    params = _verified_workflow_params(
        declared,
        caller.x_verified_project_id,
        caller.memberships,
        caller.x_verified_is_admin,
    )
    entry = wf._resolve_visible(
        workflow_name,
        user_id,
        is_admin=headers.is_admin,
        caller_project=wf._header_str(caller.x_verified_project_id),
        version=asked.get("version"),
    ).entry
    try:
        wf.require_code(entry)
    except wf.WorkflowVersionError as exc:
        wf._raise_version_error(exc)
    resolved = wf._ResolvedTrigger(
        user_id, params, entry, headers.is_admin, headers.identity_verified()
    )
    wf._refuse_unscoped_trigger(http_request, resolved.name, resolved)
    return resolved


def _own_account(resolved: Any) -> Any:
    """The person's own-account identity at this site; ``not_user_account``
    for any other (a service-lane site, an admin's platform login)."""
    from ..orchestrator.hpc_identity import HpcAccessRefused, platform_error
    from ..server.hpc_user_work import is_user_account
    from ..shared.hpc_user_work_access import resolve_user_work

    try:
        identity = resolve_user_work(
            user_id=resolved.user_id, project_id=resolved.verified_project, gated=True
        )
    except HpcAccessRefused as refused:
        raise_typed(platform_error(refused), cause=refused)
    if not is_user_account(identity):
        _refuse("not_user_account")
    return identity


def _target(resolved: Any, identity: Any, build: Any, resources: Any) -> bp.BuildTarget:
    """The build as it resolves now: the published profile, the stored
    capability record and the completed request."""
    from ..hpc_accounts.site_profile import published
    from ..shared.hpc_user_work_access import current_site

    site = current_site()
    profile, _data, sha = published(site)
    resources = dict(resources) if isinstance(resources, dict) else {}
    part = bp.build_partition(profile, resources.get("partition"))
    entry = resolved.entry
    return bp.BuildTarget(
        workflow=resolved.name,
        version=str(resolved.version or ""),
        source_sha256=str(entry.get("source_sha256") or ""),
        source_path=str(entry.get("source_path") or ""),
        project=str(resolved.verified_project or ""),
        principal=resolved.user_id,
        login=identity.login,
        account=str(identity.slurm_account or ""),
        site=str(site.name),
        profile=profile,
        profile_sha256=sha,
        record=bp.site_record(),
        build=bp.complete_build(build if isinstance(build, dict) else {}),
        resources=bp.complete_resources(resources, part, site),
        surveyable=bp.site_surveys_compute(site),
    )


def _checked_target(
    resolved: Any, build: Any, resources: Any
) -> tuple[Any, bp.BuildTarget]:
    """``(identity, target)`` once every refusal of the build passed."""
    identity = _own_account(resolved)
    target = _target(resolved, identity, build, resources)
    bp.check_plannable(target)
    return identity, target


# ── the plan a proposal or commit carries ────────────────────────────────────


def _verified_plan(workflow_name: str, signed: Any, digest: str) -> dict[str, Any]:
    """The signed dict once its digest, expiry and workflow hold."""
    from ..workflow_plans import plan_expired

    wf = _wf()
    if not bp.verify_build_plan(signed, digest):
        wf._plan_refusal("plan_invalid", 403, "build plan signature does not verify")
    if plan_expired(signed):
        wf._plan_refusal("plan_expired", 409, "the build plan has expired; plan again")
    if signed.get("workflow_name") != wf.split_version_ref(workflow_name)[0]:
        wf._plan_refusal("plan_mismatch", 403, "the plan was made for another workflow")
    return signed


def _planned(
    workflow_name: str, body: Any, caller: _Caller, http_request: Request
) -> tuple[Any, Any, bp.BuildTarget]:
    """``(resolved, identity, target)`` of a verified build plan, resolved
    again now; ``plan_stale`` when any signed value resolves differently."""
    wf = _wf()
    signed = _verified_plan(workflow_name, body.signed, body.digest)
    project = signed.get("project_id")
    asked = {
        "user_id": signed.get("user_id"),
        "project_id": None if project in (None, "", "default") else project,
        "version": str(signed.get("version") or "") or None,
    }
    resolved = _resolved(workflow_name, caller, asked, http_request)
    wf._refuse_foreign_plan(signed, resolved)
    identity, target = _typed(
        lambda: _checked_target(resolved, signed.get("build"), signed.get("resources"))
    )
    changed = bp.stale_fields(signed, bp.plan_fields(target))
    if changed:
        names = ", ".join(changed)
        wf._plan_refusal(
            "plan_stale",
            409,
            f"the build plan no longer matches ({names} changed); plan again",
        )
    return resolved, identity, target


# ── the three answers ────────────────────────────────────────────────────────


def _plan_answer(target: bp.BuildTarget) -> dict[str, Any]:
    signed, digest, plan_id = bp.sign_build_plan(bp.plan_fields(target))
    return {
        "status": "ok",
        "plan_id": plan_id,
        "digest": digest,
        "expires_at": signed["expires_at"],
        "signed": signed,
        "workflow_name": target.workflow,
        "version": target.version,
        "source_sha256": target.source_sha256,
        "site": target.site,
        "login": target.login,
        "account": target.account,
        "build": target.build,
        "resources": target.resources,
        "record_digest": signed["record_digest"],
        "record_measured_at": str(target.record.get("measured_at") or ""),
        "site_profile_sha256": target.profile_sha256,
    }


def _propose(
    identity: Any, target: bp.BuildTarget, digest: str, entry: dict
) -> dict[str, Any]:
    from ..server.intent_proposal import require_current_gate

    require_current_gate(identity, target.profile_sha256)
    return bp.proposal_answer(bp.build_body(target, digest), entry)


def _signed_build(body: BuildCommitRequest, target: bp.BuildTarget) -> bp.SignedBuild:
    """The signed message once it is exactly this plan's build, resolved now."""
    wf = _wf()
    signed = _typed(lambda: bp.decode_signed_build(body.build, body.signature))
    if signed.body["plan_digest"] != body.digest:
        wf._plan_refusal("plan_mismatch", 403, "the signed build names another plan")
    differing = _typed(lambda: bp.differing_fields(signed, target, body.digest))
    if differing:
        names = ", ".join(differing)
        wf._plan_refusal(
            "plan_mismatch",
            403,
            f"the signed build is not the build this plan proposes ({names} differ)",
        )
    _typed(lambda: bp.check_not_expired(signed))
    return signed


def _enqueue(spec: dict[str, Any]) -> str:
    """The one seam to the build job (``jobs.native_build``, lane S2)."""
    from ..jobs.native_build import enqueue_build

    return enqueue_build(spec)


def _existing_job(store: Any, project: str, plan_id: str, principal: str) -> str | None:
    """The id of the job this plan already started (None: none). Another
    person's job under the key is a refusal that names nothing."""
    finder = getattr(store, "get_job_by_idempotency_key", None)
    job = finder(project, plan_id) if finder is not None else None
    if job is None:
        return None
    if getattr(job, "user_id", None) != principal:
        _wf()._plan_refusal("plan_mismatch", 403, "the plan was made for another user")
    return str(job.job_id)


def _job_store() -> Any:
    """The durable job store a build commit needs."""
    wf = _wf()
    store = wf.get_optional_job_store()
    if store is None:
        wf._plan_refusal(
            "commit_unavailable", 503, "a build commit needs the durable job store"
        )
    return store


def _start_build(
    digest: str, signed: bp.SignedBuild, target: bp.BuildTarget, store: Any
) -> dict[str, Any]:
    """Queue the checked build of the plan *digest*, or answer the job the
    plan already started. A sweep's commit starts each member here too."""
    from ..workflow_plans import plan_id_for

    plan_id = plan_id_for(digest)
    job_id = _existing_job(store, target.project, plan_id, target.principal)
    existing = job_id is not None
    if job_id is None:
        job_id = _enqueue(
            {
                "build_b64": signed.b64,
                "signature": signed.signature,
                "plan_id": plan_id,
                "project": target.project,
                "principal": target.principal,
            }
        )
    return {
        "status": "ok",
        "job_id": job_id,
        "plan_id": plan_id,
        "build_id": signed.build_id,
        "run_id": signed.body["run_id"],
        "existing_build": existing,
    }


def _commit(body: BuildCommitRequest, target: bp.BuildTarget) -> dict[str, Any]:
    signed = _signed_build(body, target)
    return _start_build(body.digest, signed, target, _job_store())


# ── routes ───────────────────────────────────────────────────────────────────


def register(router: APIRouter) -> None:
    """Add the build routes to ``api.workflows``' router, at that module's
    end (the ``job_receipt`` pattern: neither module imports the other while
    it loads). Plain ``def`` routes: they hash the source tree and call the
    gate, so FastAPI runs them in its threadpool."""

    @router.post(
        "/{workflow_name}/build/plan",
        operation_id="workflow_build_plan",
        response_model=BuildPlanResponse,
        response_model_exclude_unset=True,
        summary="Plan a build of a registered workflow version's source",
    )
    def workflow_build_plan(
        workflow_name: str,
        request: BuildPlanRequest,
        scope_request: Request,
        caller: _Caller = Depends(_caller),
    ) -> dict[str, Any]:
        """Resolve and sign a build plan (ADR-141). Nothing is written. A
        build that cannot run gets no plan: it is refused here by name.
        # auth: verified
        """
        _refuse_unattended(request.grant_id)
        asked = request.model_dump(exclude_none=True)
        resolved = _resolved(workflow_name, caller, asked, scope_request)
        _identity, target = _typed(
            lambda: _checked_target(resolved, asked["build"], asked["resources"])
        )
        return _plan_answer(target)

    @router.post(
        "/{workflow_name}/build/proposal",
        operation_id="workflow_build_proposal",
        response_model=BuildProposalResponse,
        response_model_exclude_unset=True,
        summary="The build message to sign for a build plan",
    )
    def workflow_build_proposal(
        workflow_name: str,
        request: BuildProposalRequest,
        scope_request: Request,
        caller: _Caller = Depends(_caller),
    ) -> dict[str, Any]:
        """The server's build message for a verified plan, after a live
        ``hello`` of your gate. Nothing runs and nothing is stored.
        # auth: verified
        """
        _refuse_unattended(request.grant_id)
        resolved, identity, target = _planned(
            workflow_name, request, caller, scope_request
        )
        return _typed(
            lambda: _propose(identity, target, request.digest, resolved.entry)
        )

    @router.post(
        "/{workflow_name}/build/commit",
        operation_id="workflow_build_commit",
        response_model=BuildCommitResponse,
        response_model_exclude_unset=True,
        summary="Start the build you signed",
    )
    def workflow_build_commit(
        workflow_name: str,
        request: BuildCommitRequest,
        scope_request: Request,
        caller: _Caller = Depends(_caller),
    ) -> dict[str, Any]:
        """Start the signed build of a verified plan. The server checks the
        message's shape and that it is exactly the build it would propose
        now; your gate verifies the signature. A person's act: an agent's
        request, ``auto`` and any ``grant_id`` are refused. A second commit
        of one plan answers the job already started.
        # auth: verified
        """
        from .request_headers import require_person

        _refuse_unattended(request.grant_id, request.auto)
        require_person(scope_request, PlatformError.workflows, "starting a build")
        _resolved_trigger, _identity, target = _planned(
            workflow_name, request, caller, scope_request
        )
        return _commit(request, target)


__all__ = [
    "BuildCommitRequest",
    "BuildPlanRequest",
    "BuildProposalRequest",
    "register",
]
