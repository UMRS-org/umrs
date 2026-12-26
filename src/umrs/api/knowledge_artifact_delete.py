"""``DELETE /umrs/knowledge/artifacts/{artifact_id}`` (ADR-093 MD-16).

A user/CLI verb: one transaction over the artifact row and everything derived
from it (``umrs.knowledge.artifact_delete``), then the object-store bytes,
best-effort and reported. The rag facade's ``DELETE /umrs/rag/documents/{id}``
resolves its document id to an artifact and runs the same delete
(:func:`delete_rag_document`).

Gates, in order:

- agents never delete (``x-r4-actor: agent`` → 403): no recorded user
  decision covers a delete (``enforce_human_delete_authorization``);
- the project-writable gate (``access_scope.project_writable``) on the target
  project — the caller's verified project unless ``project_id`` names
  another, which only an admin may write; an anonymous caller never deletes;
- the artifact must belong to that project: a foreign, unknown or
  already-deleted id is 404 by name, never a cross-project delete and never a
  second "deleted";
- the caller must be able to read it: an artifact whose every contribution
  sits in a graph the caller may not read (another member's personal graph)
  is 404 like an unknown id. One with no contribution row (the backfill not
  yet run) is 404 too (fail closed). A graph readable only through a shared
  catalog does not count: that share grants read, not delete (ADR-118 D-3);
- the contributor and owner rule (ADR-118 D-4), applied inside the delete's
  transaction (``artifact_delete.contribution_graphs``): the project owner, an
  admin or the sole contributor deletes the artifact from every graph; another
  contributor removes only their own contribution (200, ``deleted: false``);
  anyone else is 403.
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Query, Request
from starlette.concurrency import run_in_threadpool

from umrs.knowledge.access_scope import personal_project, project_writable
from umrs.knowledge.artifact_delete import (
    ArtifactDeleteReport,
    ArtifactNotFound,
    AsyncpgTx,
    DeleteCaller,
    NotContributor,
    delete_artifact,
    resolve_document,
)

from ._asyncpg_pool import knowledge_asyncpg_pool
from ._knowledge_mutation_guard import enforce_human_delete_authorization
from ._scope_identity import request_caller_scope
from .typed_errors import PlatformError, raise_typed

router = APIRouter(prefix="/umrs/knowledge", tags=["knowledge"])
logger = logging.getLogger(__name__)


class S3ObjectStore:
    """The knowledge object store, resolved the way ingest resolves it."""

    def __init__(self, client: Any, content_bucket: str, staging_bucket: str) -> None:
        self._client = client
        self.content_bucket = content_bucket
        self.buckets = frozenset(b for b in (content_bucket, staging_bucket) if b)

    def delete(self, bucket: str, key: str) -> None:
        self._client.delete_object(Bucket=bucket, Key=key)

    def holds(self, bucket: str, key: str) -> bool:
        """Whether the object is there; raises when the store does not say."""
        from botocore.exceptions import ClientError

        try:
            self._client.head_object(Bucket=bucket, Key=key)
        except ClientError as exc:
            if exc.response["Error"]["Code"] in ("404", "NoSuchKey", "NotFound"):
                return False
            raise
        return True


def object_store(project_id: str | None = None) -> S3ObjectStore | None:
    """The project's ingest client and buckets, or the server default.

    A bound project uses its ADR-077 configuration for both content and
    staged uploads. An unreadable binding is allowed to raise so the delete
    runner reports the objects as not attempted instead of using the default
    store. With no binding, retain ingest's default-client fallback.
    """
    from umrs.jobs.knowledge_adapters import _build_s3_client
    from umrs.shared.storage.project_storage import project_s3_config
    from umrs.shared.storage.s3_config import get_s3_config

    if project_id:
        bound = project_s3_config(project_id)
        if bound is not None:
            client = bound.get_client()
            if client is None:
                return None
            return S3ObjectStore(client, bound.bucket, bound.bucket)
    client, bucket = _build_s3_client({})
    if client is None:
        return None
    return S3ObjectStore(client, bucket, get_s3_config().bucket)


def _target_project(request: Request, project_id: str | None) -> tuple[str, str]:
    """(target project, user id) once the project-writable gate passed."""
    caller = request_caller_scope(request)
    target = (project_id or "").strip() or caller.project_id
    if caller.anonymous or not target or not project_writable(target, caller):
        raise_typed(
            PlatformError.knowledge_guard(
                "forbidden", f"Access denied: no write scope for project {target!r}"
            )
        )
    return target, caller.user_id


async def require_readable(request: Request, artifact_id: str, project_id: str) -> None:
    """404 unless the caller can read the artifact (see the module docstring)."""
    from ._artifact_scope import readable_artifact_ids

    if artifact_id not in await readable_artifact_ids(
        request, project_id, [artifact_id], via_catalog=False
    ):
        missing = ArtifactNotFound(artifact_id, project_id)
        raise_typed(PlatformError.knowledge("not_found", str(missing)), cause=missing)


def _delete_caller(request: Request, project_id: str, user_id: str) -> DeleteCaller:
    """The caller as D-4 sees them: an admin, the project row's owner and the
    user of a personal project act on the whole artifact. A project row that
    is absent or unreadable names no owner (fail closed)."""
    from ._share_gate import project_share_facts

    if request_caller_scope(request).is_admin:
        return DeleteCaller(user_id, whole=True)
    if not user_id:
        return DeleteCaller()
    owner, _data_class = project_share_facts(request, project_id)
    return DeleteCaller(
        user_id, whole=user_id == owner or project_id == personal_project(user_id)
    )


async def run_delete(
    request: Request, artifact_id: str, project_id: str, user_id: str
) -> ArtifactDeleteReport:
    """The delete over the knowledge pool; 404 by name, 403 when the caller
    may not delete it, 500 = nothing deleted."""
    pool = await knowledge_asyncpg_pool(request)
    await require_readable(request, artifact_id, project_id)
    caller = await run_in_threadpool(_delete_caller, request, project_id, user_id)
    try:
        return await delete_artifact(
            pool,
            artifact_id,
            project_id,
            lambda: object_store(project_id),
            caller,
        )
    except NotContributor as exc:
        raise_typed(
            PlatformError.knowledge_guard(
                "forbidden", {"error": "delete_not_contributor", "message": str(exc)}
            ),
            cause=exc,
        )
    except ArtifactNotFound as exc:
        raise_typed(PlatformError.knowledge("not_found", str(exc)), cause=exc)
    except Exception as exc:  # the transaction rolled back: say so
        logger.exception("knowledge artifact delete failed: %s", artifact_id)
        raise_typed(
            PlatformError.knowledge(
                "failure",
                f"delete of artifact {artifact_id!r} failed; nothing was deleted: {exc}",
            ),
            cause=exc,
        )


def _audit(report: ArtifactDeleteReport, user_id: str, via: str, **extra: Any) -> None:
    """The deletion in the platform audit trail, beside the ``deleted`` event
    its transaction recorded in ``knowledge_events``."""
    from .audit_events import emit_audit

    emit_audit(
        "knowledge.artifact_deleted"
        if report.deleted
        else "knowledge.contribution_removed",
        actor=user_id,
        project_id=report.project_id,
        details={
            "artifact_id": report.artifact_id,
            "via": via,
            "counts": dict(report.counts),
            "objects": [(o["key"], o["outcome"]) for o in report.objects],
            **extra,
        },
    )


@router.delete("/artifacts/{artifact_id}")
async def delete_knowledge_artifact(
    artifact_id: str,
    request: Request,
    project_id: str | None = Query(
        None, description="Target project (default: the caller's verified project)"
    ),
) -> dict[str, Any]:
    """Delete one knowledge artifact and everything derived from it (MD-16).
    # auth: verified

    200 with the deleted rows per kind and one outcome per object. A
    contributor who shares the artifact with others removes only their own
    contribution: 200 with ``deleted: false`` (ADR-118 D-4). 404 when
    the project holds no artifact of that id (unknown, another project's, or
    already deleted). 403 for agents, for a project the caller may not
    write, and for a member who is neither a contributor nor the owner.
    """
    enforce_human_delete_authorization(request, operation="knowledge.artifact_delete")
    target, user_id = _target_project(request, project_id)
    report = await run_delete(request, artifact_id, target, user_id)
    _audit(report, user_id, "knowledge.artifacts")
    return report.to_dict()


# ── the rag facade's document delete ─────────────────────────────────────────


def ingest_job_artifacts(job_id: str, project_id: str) -> list[str]:
    """The artifacts a project's KNOWLEDGE_INGEST job stored (its committed
    attempt's ``metrics.artifacts``): the rag facade's central upload answers
    with the ingest job id as its document id."""
    from umrs.jobs.models import JobType

    from .jobs import get_optional_job_store

    store = get_optional_job_store()
    if store is None:
        return []
    try:
        job = store.get_job(job_id)
        if job.project_id != project_id or job.job_type != JobType.KNOWLEDGE_INGEST:
            return []
        attempts = store.get_attempts_for_job(job_id)
    except Exception:  # noqa: BLE001 — not a job of this project: not resolvable
        return []
    return _stored_artifact_ids(job, attempts)


def _stored_artifact_ids(job: Any, attempts: list[Any]) -> list[str]:
    """The artifact ids the committed attempt (else every attempt) recorded."""
    committed = [
        a for a in attempts if a.attempt_id == job.commit_attempt_id
    ] or attempts
    found = [
        d.get("artifact_id")
        for a in committed
        for d in (a.metrics or {}).get("artifacts", [])
    ]
    return list(dict.fromkeys(str(aid) for aid in found if aid))


async def _resolve(
    pool: Any, document_id: str, project_id: str
) -> tuple[str | None, str]:
    """(artifact id or None, why not) for a rag document id in the project."""
    async with pool.acquire() as conn:
        artifact_id = await resolve_document(AsyncpgTx(conn), document_id, project_id)
        if artifact_id:
            return artifact_id, ""
        from_job = await run_in_threadpool(
            ingest_job_artifacts, document_id, project_id
        )
        if len(from_job) == 1:
            return await resolve_document(AsyncpgTx(conn), from_job[0], project_id), ""
    if from_job:
        return None, (
            f"; it is an ingest job that stored {len(from_job)} artifacts "
            f"({', '.join(from_job)}): delete each with `r4 knowledge delete`"
        )
    return None, ""


async def delete_rag_document(
    request: Request, document_id: str, project_id: str, user_id: str
) -> dict[str, Any]:
    """Resolve a rag document id to its artifact and run the artifact delete.

    An id that resolves to no artifact of the project is 404 — never a
    "deleted" for something still retrievable.
    """
    pool = await knowledge_asyncpg_pool(request)
    artifact_id, why = await _resolve(pool, document_id, project_id)
    if not artifact_id:
        raise_typed(
            PlatformError.rag(
                "not_found",
                f"rag document {document_id!r} resolves to no knowledge artifact in "
                f"project {project_id!r}; nothing was deleted{why}",
            )
        )
    report = await run_delete(request, artifact_id, project_id, user_id)
    if report.deleted:  # a removed contribution leaves the document in place
        from .governance import record_resource_deleted

        record_resource_deleted("rag_documents", document_id, project_id=project_id)
    _audit(report, user_id, "rag.documents", document_id=document_id)
    return {"document_id": document_id, **report.to_dict()}


__all__ = [
    "S3ObjectStore",
    "delete_knowledge_artifact",
    "delete_rag_document",
    "ingest_job_artifacts",
    "object_store",
    "router",
    "run_delete",
]
