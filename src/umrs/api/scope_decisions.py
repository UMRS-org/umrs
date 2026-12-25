"""``POST /umrs/scopes/merge`` and ``/discard`` (ADR-108 D-5, S-W3c).

What a work level proposed moves to its parent when its branch is merged, or
is archived when the branch is dropped; the rules are in
:mod:`umrs.knowledge.scope_decisions`. A person decides, in person: refused
are an agent (either actor header) and a request made inside a work level
(either scope header).

The scope comes only from the signed token in the body. It must name the
caller's user and project, and the caller must own the scope's root
(``scope_owners``): any member can be issued a token for any path, and a
member's token must not decide about a colleague's work. A revoked token is
accepted: a level is revoked when it stops, which is before its owner decides.

``pending_jobs``: the jobs of the scope and beneath that may still write,
those that ended in the last two minutes with something left to record
included. Call again until it is 0.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field, field_validator

from umrs.knowledge.scope_decisions import (
    Level,
    OpenBeneath,
    Outcome,
    discard_scope,
    merge_scope,
)
from umrs.knowledge.scope_overlay import parent_scope
from umrs.scopes.store import store_for
from umrs.scopes.tokens import ScopeError, decode
from umrs.shared.compat_names import header_values, is_agent_request

from ._asyncpg_pool import knowledge_asyncpg_pool
from .audit_events import emit_audit
from .jobs import CallerIdentity, get_caller_identity
from .scope_tokens import _refuse, _secret
from .typed_errors import PlatformError, raise_typed

router = APIRouter(prefix="/umrs/scopes", tags=["scopes"])


class MergeBody(BaseModel):
    token: str = Field(..., min_length=1, max_length=4096)
    #: Take the proposals of the scopes beneath along.
    include_beneath: bool = False


class DiscardBody(BaseModel):
    token: str = Field(..., min_length=1, max_length=4096)
    reason: str = Field(..., max_length=500)

    @field_validator("reason")
    @classmethod
    def _says_something(cls, value: str) -> str:
        if len(value.strip()) < 3:
            raise ValueError("say why the work is discarded")
        return value.strip()


def _level(request: Request, identity: CallerIdentity, token: str) -> Level:
    """The scope the token names, when this person may decide about it."""
    user, project = identity.user_id or "", identity.project_id or ""
    try:
        if is_agent_request(request.headers) or any(
            header_values(request.headers, "scope")
        ):
            raise ScopeError(
                "forbidden", "a person decides about a scope, outside any work level"
            )
        claims = decode(token, _secret())
        if not user or (claims.user, claims.project) != (user, project):
            raise ScopeError(
                "forbidden", "the scope belongs to another user or project"
            )
        if store_for(request.app).owner(user, project, claims.path) != user:
            raise ScopeError(
                "forbidden", f"scope {claims.path} belongs to another user"
            )
    except ScopeError as exc:
        _refuse(exc)
    return Level(project, claims.path, user)


def _answer(action: str, level: Level, outcome: Outcome, **more: Any) -> dict[str, Any]:
    """The answer, which is also the audit record."""
    answer = {
        "scope": level.path,
        **more,
        "changed": outcome.changed,
        "pending_jobs": outcome.pending_jobs,
        "event_id": outcome.event_id,
    }
    emit_audit(
        f"scope.{action}",
        actor=level.user,
        project_id=level.project_id,
        details=answer,
    )
    return {"status": "ok", **answer}


@router.post("/merge")
async def merge(
    body: MergeBody,
    request: Request,
    identity: CallerIdentity = Depends(get_caller_identity),
) -> dict[str, Any]:
    """Move a scope's proposals to its parent (``to``; null: the top level).
    # auth: verified

    They stay proposed. 409 ``scopes.conflict``, with the paths in ``beneath``, while
    scopes beneath it hold proposals and ``include_beneath`` is false; nothing
    is changed then.
    """
    level = await run_in_threadpool(_level, request, identity, body.token)
    pool = await knowledge_asyncpg_pool(request)
    try:
        outcome = await merge_scope(pool, level, include_beneath=body.include_beneath)
    except OpenBeneath as exc:
        detail = {"error": "open_beneath", "beneath": exc.paths, "message": str(exc)}
        raise_typed(PlatformError.scopes("conflict", detail), cause=exc)
    return _answer("merged", level, outcome, to=parent_scope(level.path))


@router.post("/discard")
async def discard(
    body: DiscardBody,
    request: Request,
    identity: CallerIdentity = Depends(get_caller_identity),
) -> dict[str, Any]:
    """Archive the proposals of a scope and of every scope beneath it.
    # auth: verified

    No answer and no review list shows them again; nothing is deleted.
    """
    level = await run_in_threadpool(_level, request, identity, body.token)
    pool = await knowledge_asyncpg_pool(request)
    outcome = await discard_scope(pool, level, reason=body.reason)
    return _answer("discarded", level, outcome, reason=body.reason)


__all__ = ["router"]
