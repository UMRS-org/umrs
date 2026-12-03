"""UMRS Skill Registry REST API."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from fastapi import APIRouter, Depends, Query, Request, status
from pydantic import BaseModel, Field

from umrs.api._knowledge_mutation_guard import AGENT_ACTOR, request_actor
from umrs.api.typed_errors import PlatformError, raise_typed
from umrs.skills import (
    REVIEW_DECISIONS,
    RegisteredSkill,
    SkillManifest,
    SkillRegistry,
    SkillScope,
    SkillValidationError,
    is_pending_proposal,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/umrs/skills", tags=["skills"])

_registry: SkillRegistry | None = SkillRegistry()
_skill_store = None  # type: ignore


def set_skill_registry(registry: SkillRegistry | None) -> None:
    """Set the active skill registry, primarily for tests and sidecar init."""
    global _registry
    _registry = registry


def set_skill_store(pool: Any) -> None:
    """Wire the Postgres-backed ``skills`` table into the REST layer.

    Called at sidecar boot with the shared psycopg2 pool (H-10.1,
    2026-10-18). Until then nothing called it, so the REST layer served the
    in-memory registry: registrations died with the process, and the D-27
    skill proposals the knowledge jobs write into ``skills``
    (``jobs/knowledge_adapters._compile_skill_proposals``) never reached
    ``/pending`` or the review route. Passing *None* clears the store and
    falls back to the in-memory registry (tests, stand-alone dev).
    """
    global _skill_store
    _skill_store = None if pool is None else _SkillStoreAdapter(pool)


class _SkillStoreAdapter(SkillRegistry):
    """Adapts :class:`~umrs.skills.store.SkillStore` to the
    :class:`~umrs.skills.SkillRegistry` interface so the REST layer can
    use either backend interchangeably.

    Each call borrows a pool connection and commits before handing it back
    (``SkillStore.register_skill`` leaves the commit to its caller; never a
    boot lease, see ``http_sidecar._init_mcp_store``).
    """

    def __init__(self, pool: Any) -> None:
        self._pool = pool

    def _run(self, op: Callable[[Any], Any]) -> Any:
        from umrs.skills.store import SkillStore

        conn = self._pool.getconn()
        try:
            result = op(SkillStore(conn))
            conn.commit()
            return result
        except Exception:
            conn.rollback()
            raise
        finally:
            self._pool.putconn(conn)

    def register(  # type: ignore[override]
        self,
        manifest: SkillManifest,
        skill_md: str,
        scope: SkillScope = SkillScope.USER,
        owner_id: str = "",
        project_id: str | None = None,
    ) -> RegisteredSkill:
        errors = self.validate_manifest(manifest)
        if errors:  # same contract as the in-memory registry
            raise SkillValidationError("; ".join(errors))
        return self._run(
            lambda store: store.register_skill(
                name=manifest.name,
                version=manifest.version,
                scope=scope,
                owner_id=owner_id,
                project_id=project_id,
                skill_md=skill_md,
                manifest=manifest.to_dict(),
                enabled=True,
            )
        )

    def get(self, skill_id: str) -> RegisteredSkill | None:  # type: ignore[override]
        from umrs.skills.store import SkillNotFoundError

        try:
            return self._run(lambda store: store.get_skill(skill_id))
        except SkillNotFoundError:
            return None

    def list_skills(
        self,
        scope: SkillScope | None = None,
        owner_id: str | None = None,
        tag: str | None = None,
    ) -> list[RegisteredSkill]:
        rows = self._run(
            lambda store: store.list_skills(scope=scope, owner_id=owner_id)
        )
        # In-memory parity: disabled rows (pending proposals) are not listed.
        return [s for s in rows if s.enabled and (not tag or tag in s.manifest.tags)]

    def unregister(self, skill_id: str) -> bool:  # type: ignore[override]
        return self._run(lambda store: store.unregister_skill(skill_id))

    def list_pending(self) -> list[RegisteredSkill]:  # type: ignore[override]
        return self._run(lambda store: store.list_pending_reviews())

    def decide_review(  # type: ignore[override]
        self,
        skill_id: str,
        decision: str,
        *,
        reviewer: str,
        note: str = "",
        test_receipt: dict[str, Any] | None = None,
    ) -> RegisteredSkill | None:
        return self._run(
            lambda store: store.decide_review(
                skill_id,
                decision,
                reviewer=reviewer,
                note=note,
                test_receipt=test_receipt,
            )
        )

    def search(self, query: str, limit: int = 20) -> list[RegisteredSkill]:  # type: ignore[override]
        return self._run(lambda store: store.search(query, limit=limit))


def _get_registry() -> SkillRegistry:
    if _skill_store is not None:
        return _skill_store
    if _registry is None:
        raise_typed(
            PlatformError.skills("unavailable", "Skill registry unavailable"),
        )
    return _registry


class SkillRegisterRequest(BaseModel):
    """Request body for registering a skill bundle."""

    manifest: dict[str, Any] = Field(..., description="Skill manifest/config.json")
    skill_md: str = Field(default="", description="SKILL.md content")
    scope: str = Field(default="user", description="system, project, or user")
    project_id: str | None = Field(
        default=None, description="Owning project for project skills"
    )


class SkillResponse(BaseModel):
    """Skill registry response."""

    skill_id: str
    manifest: dict[str, Any]
    scope: str
    owner_id: str
    project_id: str | None = None
    skill_md: str = ""
    registered_at: str | None = None
    enabled: bool = True
    review_state: dict[str, Any] | None = None


class TestReceipt(BaseModel):
    """Merge-on-green receipt (D-27), caller-attested by the review client.

    The server records it durably with the decision; executing the suite
    server-side rides a future sandbox profile (named, not approximated).
    """

    runner: str = Field(default="r4 skill test")
    exit_code: int
    tests_present: bool
    tested_at: str = ""
    output_tail: str = ""


class SkillReviewRequest(BaseModel):
    """D-27 edit plane: the human review decision for a pending proposal."""

    decision: str
    note: str = ""
    test_receipt: TestReceipt | None = None


_GATE_MESSAGES: dict[str, str] = {
    "missing_receipt": (
        "Merge-on-green: an approve must carry the skill's green test "
        "receipt (run `r4 skill approve` — it runs the suite and attaches "
        "the receipt); reject instead if the proposal should not merge."
    ),
    "no_tests": (
        "Merge-on-green: the receipt reports no tests (tests_present="
        "false) — a suite must pass before a loop-proposed skill merges; "
        "add tests/run.sh to the skill and retry, or reject the proposal."
    ),
    "not_green": (
        "Merge-on-green: the suite exited non-zero — fix the skill (or its "
        "tests) and retry; a red suite never merges. Reject if it should "
        "not merge at all."
    ),
}


def _receipt_gate_failure(decision: str, receipt: TestReceipt | None) -> str | None:
    """Named gate failure for an approve, or None when it may merge.

    Design suggestion 8: loop-proposed skills merge only when tests pass.
    No tests = a named refusal (never a silent pass); reject needs no
    receipt.
    """
    if decision != "approved":
        return None
    if receipt is None:
        return "missing_receipt"
    if not receipt.tests_present:
        return "no_tests"
    if receipt.exit_code != 0:
        return "not_green"
    return None


def _refuse_agent_review(request: Request) -> None:
    """D-27: the proposal → merge decision is human-only (agents propose)."""
    if request_actor(request) == AGENT_ACTOR:
        raise_typed(
            PlatformError.skills(
                "forbidden",
                "Skill review (proposal → merged) is a human decision; "
                "agents propose, humans merge. Run `r4 skill approve` / "
                "`r4 skill reject` as the user.",
            ),
        )


def _require_pending_proposal(
    registry: SkillRegistry, skill_id: str, caller: _CallerIdentity
) -> RegisteredSkill:
    """Fetch the skill and pin it as a pending proposal (typed 404/409)."""
    skill = registry.get(skill_id)
    if skill is None or not _is_visible(skill, caller):
        raise_typed(
            PlatformError.skills("not_found", f"Skill not found: {skill_id}"),
        )
    if not is_pending_proposal(skill):
        decided = (skill.review_state or {}).get("status") or "no proposal"
        raise_typed(
            PlatformError.skills(
                "conflict",
                f"Skill {skill_id} is not a pending proposal (review state: {decided})",
            ),
        )
    return skill


class _CallerIdentity(BaseModel):
    user_id: str
    project_id: str
    is_admin: bool = False


def _caller_identity(request: Request) -> _CallerIdentity:
    """Canonical tier chain (R1) → skills identity dataclass.

    The gateway HMAC is checked (H-1, 2026-10-18): the tuple was trusted
    unsigned, so a direct sidecar caller could claim any user, project or
    admin. Strict mode answers 401 to an unsigned or forged tuple; mvp keeps
    the legacy ``X-Project-ID`` tier.
    """
    from ._identity import request_identity

    identity = request_identity(request, require_project=True, verify_hmac=True)
    return _CallerIdentity(
        user_id=identity.user_id,
        project_id=identity.project_id,
        is_admin=identity.is_admin,
    )


def _is_visible(skill: RegisteredSkill, caller: _CallerIdentity) -> bool:
    if caller.is_admin:
        return True
    if skill.scope == SkillScope.SYSTEM:
        return True
    if skill.scope == SkillScope.PROJECT:
        return skill.project_id == caller.project_id
    if skill.scope == SkillScope.USER:
        return bool(caller.user_id) and skill.owner_id == caller.user_id
    return False


def _skill_response(skill: RegisteredSkill) -> SkillResponse:
    return SkillResponse(
        skill_id=skill.skill_id,
        manifest=skill.manifest.to_dict(),
        scope=skill.scope.value,
        owner_id=skill.owner_id,
        project_id=skill.project_id,
        skill_md=skill.skill_md,
        registered_at=skill.registered_at.isoformat() if skill.registered_at else None,
        enabled=skill.enabled,
        review_state=skill.review_state,
    )


def _resolve_scope(value: str) -> SkillScope:
    try:
        return SkillScope(value)
    except ValueError:
        raise_typed(
            PlatformError.skills(
                "bad_request", "scope must be one of: system, project, user"
            ),
            cause=None,
        )


def _visible_skills(caller: _CallerIdentity) -> list[RegisteredSkill]:
    registry = _get_registry()
    return [skill for skill in registry.list_skills() if _is_visible(skill, caller)]


@router.get("", response_model=list[SkillResponse])
@router.get("/", response_model=list[SkillResponse])
async def list_skills(
    scope: str | None = Query(default=None),
    tag: str | None = Query(default=None),
    caller: _CallerIdentity = Depends(_caller_identity),
) -> list[SkillResponse]:
    """List skills visible to the authenticated caller."""
    scope_filter = _resolve_scope(scope) if scope else None
    skills = _visible_skills(caller)
    if scope_filter:
        skills = [skill for skill in skills if skill.scope == scope_filter]
    if tag:
        skills = [skill for skill in skills if tag in skill.manifest.tags]
    return [_skill_response(skill) for skill in skills]


@router.get("/search", response_model=list[SkillResponse])
async def search_skills(
    q: str = Query(..., min_length=1),
    limit: int = Query(default=20, ge=1, le=100),
    caller: _CallerIdentity = Depends(_caller_identity),
) -> list[SkillResponse]:
    """Search skills visible to the authenticated caller."""
    registry = _get_registry()
    matches = [
        skill for skill in registry.search(q, limit=limit) if _is_visible(skill, caller)
    ]
    return [_skill_response(skill) for skill in matches[:limit]]


def _writable_skill_project(requested: str | None, caller: _CallerIdentity) -> str:
    """A project-scope skill lands in a project the caller may write; the
    requested project was honoured unchecked (H-1, 2026-10-17)."""
    from umrs.knowledge.access_scope import CallerScope, writable_project_for

    scope = CallerScope(
        user_id=caller.user_id, project_id=caller.project_id, is_admin=caller.is_admin
    )
    project = writable_project_for(requested or "", scope)
    if project is None:
        raise_typed(
            PlatformError.skills(
                "forbidden", f"no write access to project {requested!r}"
            ),
        )
    return project


@router.post("", status_code=status.HTTP_201_CREATED, response_model=SkillResponse)
@router.post("/", status_code=status.HTTP_201_CREATED, response_model=SkillResponse)
async def register_skill(
    request: SkillRegisterRequest,
    caller: _CallerIdentity = Depends(_caller_identity),
) -> SkillResponse:
    """Register a skill bundle in the UMRS registry."""
    scope = _resolve_scope(request.scope)
    if scope == SkillScope.SYSTEM and not caller.is_admin:
        raise_typed(
            PlatformError.skills("forbidden", "admin required"),
        )
    if scope == SkillScope.PROJECT:
        project_id = _writable_skill_project(request.project_id, caller)
    elif scope == SkillScope.SYSTEM:
        project_id = request.project_id
    else:
        project_id = None

    manifest = SkillManifest.from_dict(request.manifest)
    # ADR-088 W0: telemetry only. Scan the raw request because the public DTO
    # omits fields such as egress. No finding changes admission or persistence;
    # scanner/audit failures are equally unable to block the registration.
    from umrs.security.scanner import SkillScanner

    try:
        SkillScanner().scan_skill(
            request.manifest,
            request.skill_md,
            actor=caller.user_id,
            project_id=caller.project_id,
        )
    except Exception:
        logger.warning(
            "Skill security scan failed; registration continues", exc_info=True
        )
    try:
        skill = _get_registry().register(
            manifest=manifest,
            skill_md=request.skill_md,
            scope=scope,
            owner_id=caller.user_id,
            project_id=project_id,
        )
    except SkillValidationError as exc:
        raise_typed(
            PlatformError.skills("bad_request", str(exc)),
            cause=exc,
        )
    return _skill_response(skill)


@router.get("/pending", response_model=list[SkillResponse])
async def list_pending_reviews(
    caller: _CallerIdentity = Depends(_caller_identity),
) -> list[SkillResponse]:
    """D-27 skill-edit plane: loop-proposed skills awaiting human review.

    Only pending proposals surface here (disabled, ``pending_review``);
    decisions live on the review route.
    """
    registry = _get_registry()
    pending = registry.list_pending()
    return [_skill_response(skill) for skill in pending if _is_visible(skill, caller)]


@router.post("/{skill_id}/review", response_model=SkillResponse)
async def review_skill(
    skill_id: str,
    request: Request,
    body: SkillReviewRequest,
    caller: _CallerIdentity = Depends(_caller_identity),
) -> SkillResponse:
    """Decide a pending skill proposal (D-27 merge-on-green).

    Human-only (agent actors refused by name). ``approved`` is the merge —
    it requires a green test receipt; ``rejected`` keeps the proposal
    disabled. Idempotence: re-reviewing a decided proposal is a typed
    conflict.
    """
    _refuse_agent_review(request)
    if body.decision not in REVIEW_DECISIONS:
        raise_typed(
            PlatformError.skills(
                "bad_request", "decision must be one of: approved, rejected"
            ),
        )
    registry = _get_registry()
    _require_pending_proposal(registry, skill_id, caller)
    gate = _receipt_gate_failure(body.decision, body.test_receipt)
    if gate is not None:
        raise_typed(
            PlatformError.skills("merge_not_green", _GATE_MESSAGES[gate], gate=gate),
        )
    receipt = body.test_receipt.model_dump() if body.test_receipt else None
    updated = registry.decide_review(
        skill_id,
        body.decision,
        reviewer=caller.user_id,
        note=body.note,
        test_receipt=receipt,
    )
    if updated is None:
        raise_typed(
            PlatformError.skills(
                "conflict",
                f"Skill {skill_id} was decided concurrently — re-fetch and "
                "retry only if still pending",
            ),
        )
    return _skill_response(updated)


@router.get("/{skill_id_or_name}", response_model=SkillResponse)
async def get_skill(
    skill_id_or_name: str,
    caller: _CallerIdentity = Depends(_caller_identity),
) -> SkillResponse:
    """Get a visible skill by ID or manifest name."""
    for skill in _visible_skills(caller):
        if (
            skill.skill_id == skill_id_or_name
            or skill.manifest.name == skill_id_or_name
        ):
            return _skill_response(skill)
    raise_typed(
        PlatformError.skills("not_found", f"Skill not found: {skill_id_or_name}"),
    )


@router.delete("/{skill_id_or_name}")
async def unregister_skill(
    skill_id_or_name: str,
    caller: _CallerIdentity = Depends(_caller_identity),
) -> dict[str, str]:
    """Unregister a skill by ID or manifest name."""
    target: RegisteredSkill | None = None
    for skill in _visible_skills(caller):
        if (
            skill.skill_id == skill_id_or_name
            or skill.manifest.name == skill_id_or_name
        ):
            target = skill
            break
    if target is None:
        raise_typed(
            PlatformError.skills("not_found", f"Skill not found: {skill_id_or_name}"),
        )
    if not caller.is_admin and target.owner_id != caller.user_id:
        raise_typed(
            PlatformError.skills("forbidden", "owner or admin required"),
        )
    _get_registry().unregister(target.skill_id)
    return {"status": "unregistered", "skill_id": target.skill_id}
