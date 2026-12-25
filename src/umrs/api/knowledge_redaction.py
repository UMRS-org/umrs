"""``POST /umrs/knowledge/redactions``: erase knowledge on request (ADR-118 D-6).

For an admin, in person. The rules and the inventory of what is reached are in
:mod:`umrs.knowledge.redaction`. Refused, in this order: an agent (either
actor header), a request with a work-level scope, and everyone who is not an
admin.

The target is in the body, never in the URL: an identifier must not reach an
access log. Without ``dry_run: false`` nothing changes. A real run needs
``confirm``, the digest of the dry run it confirms.
"""

from __future__ import annotations

import logging
from typing import Any, Literal, NoReturn

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field, field_validator

from umrs.knowledge.redaction import (
    BadIdentifier,
    FileStore,
    Outcome,
    Plan,
    PlanChanged,
    Redactor,
    StoredBundles,
    StoreUnavailable,
    Target,
    TargetNotFound,
    check_identifier,
)

from ._asyncpg_pool import knowledge_asyncpg_pool
from ._knowledge_mutation_guard import AGENT_ACTOR, request_actor
from ._scope_identity import request_caller_scope
from .admin_auth import _refuse_disabled
from .audit_events import emit_audit
from .knowledge_artifact_delete import S3ObjectStore, object_store
from .scope_tokens import verified_scope
from .typed_errors import PlatformError, raise_typed

router = APIRouter(prefix="/umrs/knowledge", tags=["knowledge"])
logger = logging.getLogger(__name__)


def file_stores(project_id: str) -> list[FileStore]:
    """Every store that may hold a file of the project: the server's, where
    uploads and ingest write, and the project's own (ADR-077), where a bundle
    import writes. Empty when the server's store does not answer."""
    from umrs.shared.storage.project_storage import project_s3_config

    default = object_store()
    if default is None:
        return []
    bound = project_s3_config(project_id)
    own = [S3ObjectStore(bound.get_client(), bound.bucket, "")] if bound else []
    return [default, *own]


class RedactionTarget(BaseModel):
    kind: Literal["artifact", "node", "person"]
    id: str = Field(min_length=1, max_length=512)


class RedactionRequest(BaseModel):
    project_id: str = Field(min_length=1, max_length=256)
    target: RedactionTarget
    #: Kept in the audit record: a case number, not the text to erase.
    reason: str = Field(min_length=3, max_length=500)
    dry_run: bool = True
    confirm: str = Field("", max_length=64)

    @field_validator("reason")
    @classmethod
    def _says_something(cls, value: str) -> str:
        if len(value.strip()) < 3:
            raise ValueError("give the reason, for example the case number")
        return value.strip()


def _refuse(name: str, message: str, cause: Exception | None = None) -> NoReturn:
    raise_typed(PlatformError.knowledge_guard(name, message), cause=cause)


def _admin(request: Request, project_id: str) -> str:
    """The user id of the admin who asks in person, or a refusal."""
    if request_actor(request) == AGENT_ACTOR:
        _refuse("forbidden", "agents cannot redact knowledge")
    if verified_scope(request, project=project_id) is not None:
        _refuse("forbidden", "a work-level scope cannot redact knowledge")
    caller = request_caller_scope(request)
    if caller.anonymous or not caller.user_id or not caller.is_admin:
        _refuse("forbidden", "only an admin can redact knowledge")
    _refuse_disabled(caller.user_id)
    return caller.user_id


def _check_person(body: RedactionRequest, actor: str) -> None:
    """A person's identifier that can be replaced, and that the record of this
    very redaction would not repeat."""
    if body.target.kind != "person":
        return
    try:
        check_identifier(body.target.id, body.project_id)
    except BadIdentifier as exc:
        raise_typed(PlatformError.knowledge2("bad_request", str(exc)), cause=exc)
    if body.target.id in body.reason or body.target.id == actor:
        raise_typed(
            PlatformError.knowledge2(
                "bad_request",
                "the audit record keeps the reason and the admin's user id: neither "
                "may name the person to erase",
            )
        )


def _audit(body: RedactionRequest, actor: str, plan: Plan, run: Outcome | None) -> None:
    """Who, what, why and how much. A person is named only by the marker."""
    failed = run is not None and bool(run.error)
    emit_audit(
        "knowledge.redacted" if run else "knowledge.redaction_planned",
        actor=actor,
        project_id=body.project_id,
        outcome="failure" if failed else "success",
        details={
            "target": {"kind": body.target.kind, "id": plan.shown_target},
            "reason": body.reason,
            "counts": dict(run.counts if run else plan.counts),
            "documents": plan.documents[:200],
            "digest": plan.digest,
            "redaction_id": run.redaction_id if run else "",
            "done": run is not None and run.remaining is None and not failed,
        },
    )


async def _perform(
    redactor: Redactor, body: RedactionRequest, actor: str
) -> tuple[Plan, Outcome | None]:
    target = Target(body.target.kind, body.target.id, body.project_id)
    try:
        if body.dry_run:
            return await redactor.plan(target), None
        run = await redactor.run(
            target, confirm=body.confirm, actor=actor, reason=body.reason
        )
        return run.plan, run
    except TargetNotFound as exc:
        _refuse("not_found", str(exc), exc)
    except PlanChanged as exc:
        _refuse("conflict", str(exc), exc)
    except StoreUnavailable as exc:
        _refuse("unavailable", str(exc), exc)


@router.post("/redactions")
async def redact_knowledge(body: RedactionRequest, request: Request) -> dict[str, Any]:
    """Show, or with ``dry_run: false`` make, the redaction of one target.
    # auth: admin

    The dry run answers the counts per kind, the documents concerned and a
    ``digest``; for a person also the nodes to be replaced and the other
    spellings that are left (``similar``). The real run takes that digest as
    ``confirm``; 409 when the target changed since, and nothing is erased.
    ``done: false`` means that rows are left: send the new ``digest`` to go on,
    or make a new dry run when it is empty. 404 when the project holds no such
    artifact or node; 503, with nothing changed, when the object store does not
    answer.
    """
    actor = _admin(request, body.project_id)
    _check_person(body, actor)
    pool = await knowledge_asyncpg_pool(request)
    redactor = Redactor(pool, file_stores, StoredBundles())
    plan, run = await _perform(redactor, body, actor)
    _audit(body, actor, plan, run)
    return {"dry_run": run is None, **(run or plan).to_dict()}


__all__ = ["redact_knowledge", "router"]
