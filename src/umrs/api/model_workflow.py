"""``POST /umrs/models/{model_id}/workflow``: the workflow of a script model.

The server turns a science model entry into a one-step workflow, stores it as
a normal workflow version of the caller and names the exact version
(2026-12-18, plan step B2). The caller then starts that version with the usual
workflow requests. Nothing runs here.

:class:`UploadClaims` is the other half of the same rule: registering a script
is the same act as uploading a workflow, so the same site rule decides who may.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NoReturn

from botocore.exceptions import BotoCoreError, ClientError
from fastapi import APIRouter, Depends, Header, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from ..model_registry.models import ModelEntry, ModelRef
from ..model_registry.script_contract import ModelScript
from ..model_registry.script_workflow import build_script_workflow, script_and_folder
from ..model_registry.store import (
    AccessContext,
    ModelNotFoundError,
    ModelStore,
    PermissionDeniedError,
)
from ..server.file_handling import UploadOutcome, store_generated_workflow
from ..server.model_bucket import (
    check_folder_readable,
    unchanged_folder_state,
    with_folder_state,
)
from ..server.workflow_registry_handler import (
    ensure_catalog_layout,
    register_workflow,
    workflow_access_entries,
)
from ..server.workflow_versions import WorkflowVersionError
from . import workflows as wf
from .typed_errors import PlatformError, raise_typed


class ModelWorkflowResponse(BaseModel):
    """The workflow version that runs the model."""

    status: str = Field(description="ok: newly stored; unchanged: it was there")
    model_id: str
    workflow_name: str
    version: str = Field(description="Start exactly this version, never the highest")
    source_sha256: str = Field(description="Digest of the stored workflow")


@dataclass(frozen=True)
class UploadClaims:
    """The signed workflow-author claim of one request."""

    project_id: str
    author: str | None
    author_hmac: str | None

    def check_may_register(self, ctx: AccessContext, scope: str, *code: Any) -> None:
        """Refuse a person who may not upload a workflow on this site, when
        the request names *code*: a script block or the folder it is in."""
        if all(part is None for part in code):
            return
        wf._enforce_workflow_upload_role(
            scope=scope,
            actor=ctx.user_id,
            project_id=self.project_id,
            is_admin=ctx.is_admin,
            presented_author=self.author,
            presented_author_hmac=self.author_hmac,
        )


def upload_claims(
    x_verified_project_id: str | None = Header(None),
    x_verified_workflow_author: str | None = Header(None),
    x_verified_workflow_author_hmac: str | None = Header(None),
) -> UploadClaims:
    return UploadClaims(
        (x_verified_project_id or "").strip(),
        x_verified_workflow_author,
        x_verified_workflow_author_hmac,
    )


def folder_client(folder: ModelRef, project_id: str) -> Any:
    """The client of the store that holds *folder* for the caller's project:
    the rule of the run, so both read the same files."""
    from .files import bucket_store, get_s3_config

    return bucket_store(folder.bucket, project_id or None, get_s3_config()).get_client()


def _store_unavailable(exc: Exception) -> NoReturn:
    raise_typed(
        PlatformError.models("unavailable", "The model folder cannot be read now"),
        cause=exc,
    )


def folder_pool(request: Request) -> Any:
    """The database where the upload route records the SHA-256 of a file."""
    return wf._provenance_pool(request)


def recorded_folder(
    folder: ModelRef | None,
    script: ModelScript | None,
    caller: tuple[str, str],
    pool: Any,
    local_sha256: Any = None,
) -> ModelRef | None:
    """``with_folder_state`` for a request of *caller* (user id, project id)."""
    user_id, project_id = caller
    try:
        return with_folder_state(
            folder,
            script,
            lambda place: folder_client(place, project_id),
            user_id=user_id,
            pool=pool,
            local_sha256=local_sha256,
        )
    except (BotoCoreError, ClientError) as exc:
        _store_unavailable(exc)


def _build(entry: ModelEntry, user_id: str, project_id: str) -> dict[str, Any]:
    """The workflow of *entry*, if its folder still holds the registered files."""
    _script, folder = script_and_folder(entry)
    check_folder_readable(folder, user_id)
    try:
        state = unchanged_folder_state(folder_client(folder, project_id), folder)
    except (BotoCoreError, ClientError) as exc:
        _store_unavailable(exc)
    return build_script_workflow(entry, state)


def _store(
    workflow: dict[str, Any], user_id: str, project_id: str, model_id: str
) -> UploadOutcome:
    """Store and register *workflow* for the caller. Only a new version counts
    against the project's quota: this runs before every run of the model."""
    name, version = workflow["name"], workflow["version"]
    ensure_catalog_layout()
    rows = workflow_access_entries(name, user_id)
    is_new = version not in {row.get("version") for row in rows}
    if is_new:
        wf._check_workflow_quota(project_id)
    outcome = store_generated_workflow(user_id, workflow)
    if not outcome.ok:
        wf._refuse_upload(outcome)
    result = register_workflow(
        name,
        version,
        user_id,
        str(outcome.dest),
        workflow,
        description=workflow["description"],
        source_sha256=outcome.source_sha256,
    )
    if result["status"] != "ok":
        wf._raise_version_error(WorkflowVersionError(result["code"], result["message"]))
    if is_new:
        _record_new(outcome, name, user_id, project_id, model_id)
    return outcome


def _record_new(
    outcome: UploadOutcome, name: str, user_id: str, project_id: str, model_id: str
) -> None:
    from .audit_events import emit_audit
    from .governance import record_resource_created

    record_resource_created("workflows", name, user_id, project_id=project_id)
    emit_audit(
        "workflow_upload",
        actor=user_id,
        project_id=project_id,
        outcome="success",
        scope="user",
        details={
            "workflow": name,
            "version": outcome.version,
            "source_sha256": outcome.source_sha256,
            "model_id": model_id,
        },
    )


def _workflow_of(
    entry: ModelEntry, user_id: str, project_id: str
) -> ModelWorkflowResponse:
    workflow = _build(entry, user_id, project_id)
    outcome = _store(workflow, user_id, project_id, entry.model_id)
    return ModelWorkflowResponse(
        status="unchanged" if outcome.unchanged else "ok",
        model_id=entry.model_id,
        workflow_name=workflow["name"],
        version=outcome.version,
        source_sha256=outcome.source_sha256,
    )


def register(router: APIRouter) -> None:
    """Add the route to ``api.models``' router, at that module's end."""
    from .models import get_access_context, get_model_store

    @router.post("/{model_id}/workflow", response_model=ModelWorkflowResponse)
    async def make_model_workflow(
        model_id: str,
        ctx: AccessContext = Depends(get_access_context),
        store: ModelStore = Depends(get_model_store),
        claims: UploadClaims = Depends(upload_claims),
    ) -> ModelWorkflowResponse:
        """Make the workflow that runs the script of a science model.

        For anyone who may read the entry and its bucket; both are checked on
        each request. The folder must still list the files recorded when the
        model was registered; else the answer asks to register it again. The
        workflow is stored for the caller as ``model.<model name>``. The same
        entry gives the same version. Start exactly the version in the answer.
        """
        try:
            entry = store.get_model(model_id, ctx)
            return await run_in_threadpool(
                _workflow_of, entry, ctx.user_id, claims.project_id
            )
        except ModelNotFoundError:
            raise_typed(
                PlatformError.models("not_found", f"Model not found: {model_id}"),
                cause=None,
            )
        except PermissionDeniedError as e:
            raise_typed(PlatformError.models("forbidden", str(e)), cause=e)
        except ValueError as e:
            raise_typed(PlatformError.models("bad_request", str(e)), cause=e)
