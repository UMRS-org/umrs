"""Workflow Registry REST API.

Provides:
- GET /umrs/workflows - List registered workflows with optional filters
- GET /umrs/workflows/{workflow_name}/export - The registered source as a zip
- POST /umrs/workflows/{workflow_name}/trigger - Accept workflow execution

This router is intentionally thin. It bridges the HTTP sidecar to the
existing workflow registry command handlers used by the ZMQ server.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass, replace
from itertools import islice
from pathlib import Path
from typing import Any, NoReturn
from urllib.parse import quote

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    Header,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
    status,
)
from fastapi.responses import StreamingResponse
from jsonschema.exceptions import SchemaError, ValidationError
from jsonschema.validators import Draft202012Validator, validator_for
from pydantic import BaseModel, Field, model_validator
from referencing import Registry
from referencing.exceptions import Unresolvable
from umrs_protocol.endpoint_policy import ENDPOINT_OVERRIDES_KEY

from ..core.TaskCmdStatus import TaskCmd
from ..core.zmq_correlation import dumps_with_correlation_id
from ..jobs.models import JobStatus
from ..jobs.store import JobNotFoundError, JobStore
from ..knowledge.actors import AGENT_ACTOR, HUMAN_ACTOR
from ..knowledge.run_graph import (
    REFUSAL_CODES,
    RunGraphRefused,
    admitted_run_graph,
)
from ..server.file_handling import (
    MAX_UPLOAD_BYTES,
    UploadOutcome,
    upload_workflow_bundle,
    verified_users_may_upload,
    workflow_name_refusal,
)
from ..server.job_tracking_handler import DurableJobCommandBackend
from ..server.workflow_batch import with_chunks
from ..server.workflow_registry_handler import (
    ResolvedWorkflow,
    _iso_utc,
    _resolve_workflow_catalog_entry,
    _workflow_run_context,
    adopt_workflow,
    catalog_steps,
    commit_workflow_run,
    ensure_catalog_layout,
    handle_workflow_command,
    register_workflow,
    require_code,
    resolve_workflow_for_caller,
    resolve_workflow_version,
    set_trigger_version,
    set_workflow_access,
    unregister_workflow,
    workflow_access_entries,
)
from ..server.workflow_serving_view import job_only_serving, safe_serving
from ..server.workflow_versions import (
    ERROR_HTTP_STATUS,
    WorkflowVersionError,
    requested_version,
    sort_versions_desc,
    split_version_ref,
)
from ..shared.access_scopes import share_project
from . import workflow_selection as selection_api
from ._access import checked_access, resource_caller
from ._verified_headers import get_verified_memberships
from .job_plans import PlanApproval, verify_plan_approval
from .jobs import CallerIdentity, get_caller_identity, get_optional_job_store
from .read_shaping_models import WorkflowExecutionListResponse
from .request_headers import caller_actor, require_person, session_id_header
from .typed_errors import PlatformError, raise_typed
from .workflow_auth import (
    enforce_http_execution_access,
    execution_payload_from_job,
    find_workflow_job_by_execution_id,
    resolve_execution_context,
    strict_auth_mode,
    workflow_job_status,
)
from .workflow_execution_reads import (
    ExecutionListQuery,
    WorkflowErrorsResponse,
    execution_error_logs,
)
from .workflow_execution_reads import list_executions as _list_executions
from .workflow_export import ExportResult, ExportTooLarge, build_export_zip
from .workflow_models import (
    WorkflowCommitResponse,
    WorkflowDescribeResponse,
    WorkflowExecutionResponse,
    WorkflowListResponse,
    WorkflowLogsResponse,
    WorkflowPlanResponse,
    WorkflowResultsResponse,
    WorkflowTriggerResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/umrs/workflows", tags=["workflows"])


class WorkflowTriggerRequest(BaseModel):
    """Workflow trigger request body (UMRS + public Gateway contract)."""

    user_id: str | None = Field(
        default=None,
        min_length=1,
        description="Workflow owner or caller (MVP mode only)",
    )
    params: dict[str, Any] = Field(
        default_factory=dict,
        description="Legacy UMRS runtime parameters",
    )
    parameters: dict[str, Any] | None = Field(
        default=None,
        description="Public contract runtime parameters",
    )
    input_files: list[str] | None = Field(
        default=None,
        description="Optional input file keys",
    )
    project_id: str | None = Field(
        default=None,
        description="Project context (MVP mode only; strict uses verified headers)",
    )
    version: str | None = Field(
        default=None,
        description=(
            "The workflow version to run (ADR-113 D-3); the default version "
            "when absent. `name@X` in the path names one too."
        ),
    )
    graph_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=255,
        description=(
            "The knowledge graph (id or name) the run's outputs are added to; "
            "the project's default graph when absent. You must be able to "
            "write it, now and when the run ends"
        ),
    )
    intent: str | None = Field(
        default=None,
        description=(
            "ADR-112 B2: base64 of the signed intent payload (from "
            "POST .../intent-proposal), for a run under your own HPC account"
        ),
    )
    signature: str | None = Field(
        default=None, description="The intent's armored SSH signature"
    )
    grant_id: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{32}$",
        description=(
            "ADR-112 wave C: run under this standing grant of yours (without "
            "one, the single grant that covers the run is used)"
        ),
    )

    def resolved_params(self) -> dict[str, Any]:
        merged = dict(self.params)
        if isinstance(self.parameters, dict):
            merged.update(self.parameters)
        if self.input_files:
            merged["input_files"] = list(self.input_files)
        if self.project_id:
            merged.setdefault("project_id", self.project_id)
        return merged

    @model_validator(mode="before")
    @classmethod
    def _accept_legacy_aliases(cls, data: Any) -> Any:
        """Legacy 'params' alias for 'parameters' (R6.7a, deprecated 2026-08-23).

        No-op back-compat accept: emits a once-per-process deprecation
        warning; removal is scheduled for two releases out (R1 pattern).
        """
        from ._identity import warn_legacy_params_once

        warn_legacy_params_once("workflows.params_alias")
        if not isinstance(data, dict):
            return data
        if "parameters" not in data and isinstance(data.get("params"), dict):
            return data
        return data


class WorkflowPlanRequest(BaseModel):
    """``POST /umrs/workflows/{name}/plan`` body (ADR-105 D-4): the trigger's
    inputs; nothing runs and nothing is stored."""

    user_id: str | None = Field(
        default=None, min_length=1, description="Caller (MVP mode only)"
    )
    parameters: dict[str, Any] = Field(
        default_factory=dict, description="Runtime parameters"
    )
    input_files: list[str] | None = Field(
        default=None, description="Optional input file keys"
    )
    project_id: str | None = Field(
        default=None,
        description="Project context (MVP mode only; strict uses verified headers)",
    )
    version: str | None = Field(
        default=None, description="The workflow version to plan (ADR-113 D-3)"
    )
    graph_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=255,
        description=(
            "The knowledge graph (id or name) the run's outputs are added to; "
            "the project's default graph when absent. You must be able to "
            "write it, now and when the run ends"
        ),
    )

    def as_trigger(self) -> WorkflowTriggerRequest:
        return WorkflowTriggerRequest(
            user_id=self.user_id,
            parameters=dict(self.parameters),
            input_files=self.input_files,
            project_id=self.project_id,
            version=self.version,
            graph_id=self.graph_id,
        )


class IntentProposalRequest(BaseModel):
    """``POST /umrs/workflows/{name}/intent-proposal`` (ADR-112 B2, plan §5
    B2.0 §10.3): the run to sign; nothing runs and nothing is stored."""

    user_id: str | None = Field(
        default=None, min_length=1, description="Caller (MVP mode only)"
    )
    project_id: str | None = Field(
        default=None, description="Project (strict uses the verified headers)"
    )
    version: str | None = Field(default=None, description="The version (ADR-113 D-3)")
    params: dict[str, Any] = Field(
        default_factory=dict, description="Runtime parameters"
    )
    input_files: list[str] | None = Field(
        default=None, description="Optional input file keys"
    )
    inputs: dict[str, list[dict[str, Any]]] | None = Field(
        default=None,
        description="Per step: objects you chose, {bucket, key, sha256, size} (listed)",
    )

    def as_trigger(self) -> WorkflowTriggerRequest:
        return WorkflowTriggerRequest(
            user_id=self.user_id,
            parameters=dict(self.params),
            input_files=self.input_files,
            project_id=self.project_id,
            version=self.version,
        )


class WorkflowCommitRequest(BaseModel):
    """``POST /umrs/workflows/{name}/commit`` body: a plan's ``signed`` dict
    and ``digest`` exactly as ``.../plan`` returned them."""

    signed: dict[str, Any] = Field(..., description="The plan's signed dict, unchanged")
    digest: str = Field(
        ...,
        pattern=r"^[0-9a-f]{64}$",
        description="The plan's digest (64 lowercase hex characters)",
    )
    auto: bool = Field(
        default=False,
        description=(
            "An unattended commit: refused unless the project's auto-commit "
            "threshold is set and the re-resolved max_gpu_hours is within it"
        ),
    )
    approval: PlanApproval | None = Field(
        default=None,
        description="Human approval of this exact digest, expiry and scope (agent plans)",
    )

    @model_validator(mode="before")
    @classmethod
    def _no_body_approver(cls, value: Any) -> Any:
        if isinstance(value, dict) and any(
            key in value for key in ("approved_by", "approver")
        ):
            raise ValueError("approver identity comes from verified headers")
        return value


class WorkflowUploadResponse(BaseModel):
    """Workflow upload response body."""

    status: str = Field(
        ..., description="'ok', or 'unchanged' when this version is already registered"
    )
    workflow_name: str = Field(..., description="Registered workflow name")
    accepted: bool = Field(..., description="Whether the upload was accepted")
    source_path: str = Field(..., description="Extracted workflow directory")
    message: str = Field(..., description="Human-readable result message")
    version: str = Field(default="", description="The registered version (ADR-113)")
    source_sha256: str = Field(
        default="", description="Digest of the version's files (ADR-113 D-2)"
    )
    warnings: list[str] = Field(
        default_factory=list,
        description="Advice, e.g. a version-like suffix in the name (ADR-113 D-1)",
    )


def _schema_from_item_list(items: list[Any]) -> dict[str, Any]:
    """Build a JSON-schema object from an item-list parameter declaration."""
    properties: dict[str, Any] = {}
    required: list[str] = []
    for item in items:
        entry = _schema_entry_from_item(item)
        if entry is None:
            continue
        name, spec, is_required = entry
        properties[name] = spec
        if is_required:
            required.append(name)
    schema: dict[str, Any] = {"type": "object", "properties": properties}
    if required:
        schema["required"] = required
    return schema


def _schema_entry_from_item(item: Any) -> tuple[str, dict[str, Any], bool] | None:
    """Normalize one parameter item into (name, spec, required) or None."""
    if not isinstance(item, dict):
        return None
    name = item.get("name")
    if not isinstance(name, str) or not name:
        return None
    spec = {
        key: value for key, value in item.items() if key not in {"name", "required"}
    }
    return name, spec, bool(item.get("required"))


def _workflow_parameter_schema(workflow_json: dict[str, Any]) -> dict[str, Any]:
    for key in ("parameter_schema", "parameters_schema", "parameters"):
        candidate = workflow_json.get(key)
        if isinstance(candidate, dict) and candidate.get("type"):
            return candidate
        if isinstance(candidate, list):
            return _schema_from_item_list(candidate)
    return {"type": "object", "properties": {}}


def _read_entry_workflow_json(entry: dict[str, Any]) -> dict[str, Any]:
    """Read a catalog entry's workflow.json ({} when unavailable)."""
    source_path = entry.get("source_path", "")
    wf_json_path = os.path.join(source_path, "workflow.json")
    if source_path and os.path.isfile(wf_json_path):
        with open(wf_json_path, encoding="utf-8") as handle:
            return json.load(handle)
    return {}


def _describe_workflow_entry(
    entry: dict[str, Any], versions: tuple[str, ...] | list[str] = ()
) -> dict[str, Any]:
    """The describe body of one resolved version. ADR-113: the row and its
    own directory are one version, so catalog and workflow.json agree."""
    workflow_json = _read_entry_workflow_json(entry)
    return {
        "status": "ok",
        "contract_version": "1.0.0",
        "workflow_name": entry.get("name"),
        "version": entry.get("version") or workflow_json.get("version", ""),
        "versions": list(versions) or [str(entry.get("version") or "")],
        "source_sha256": entry.get("source_sha256"),
        "code": entry.get("code") or "available",
        "description": entry.get("description") or workflow_json.get("description", ""),
        "scope": entry.get("scope", "user"),
        "user_id": entry.get("user_id", ""),
        "parameter_schema": _workflow_parameter_schema(workflow_json),
        # The version's own workflow.json first: rows registered before the
        # DAG edges were kept still describe them.
        "steps": catalog_steps(workflow_json) or entry.get("steps", []),
        "requirements": entry.get("requirements", []),
        # W4: declared event subscriptions (additive; empty by default)
        "triggers": workflow_json.get("triggers", []),
    }


#: Keys the platform puts into the run parameters itself: ``input_files``
#: (from the trigger body) and ``project_id`` (body, or the verified header).
#: A workflow schema that does not declare them never sees them, so an
#: ``additionalProperties: false`` schema keeps accepting the runs it did
#: before full validation (ADR-105 D-3; the r4 pre-check mirrors this rule).
#: ``mcp_tools`` is what ``r4 workflow run --mcp-tool`` injects;
#: ``endpoint_overrides`` what ``--serve-for`` / ``--keep-endpoints`` inject
#: (umrs_protocol.endpoint_policy.ENDPOINT_OVERRIDES_KEY).
_PLATFORM_INJECTED_PARAMS = frozenset(
    {"input_files", "project_id", "mcp_tools", ENDPOINT_OVERRIDES_KEY}
)
#: At most this many schema violations go back in one refusal.
_MAX_SCHEMA_ERRORS = 20

#: Regex keywords are not evaluated on the server: workflow authors are
#: ordinary users and Python ``re`` holds the GIL, so one backtracking
#: ``pattern`` would stall the sidecar for everyone (ReDoS; review of
#: ADR-105 S1). A level with ``patternProperties`` also loses its
#: ``additionalProperties`` / ``unevaluatedProperties`` check, which depends
#: on the patterns, so no valid run is refused for it.
_REGEX_KEYWORDS = ("pattern", "patternProperties")
_PATTERN_DEPENDENT = ("additionalProperties", "unevaluatedProperties")
#: Keywords whose value is a map of name -> subschema.
_SCHEMA_MAPS = ("properties", "$defs", "definitions", "dependentSchemas")
#: Keywords whose value is a subschema or a list of subschemas.
_SCHEMA_SLOTS = (
    "items",
    "prefixItems",
    "additionalItems",
    "contains",
    "not",
    "if",
    "then",
    "else",
    "allOf",
    "anyOf",
    "oneOf",
    "additionalProperties",
    "unevaluatedProperties",
    "unevaluatedItems",
    "propertyNames",
)
_SCALAR_PARSERS: dict[str, Any] = {
    "integer": int,
    "number": float,
    "boolean": lambda text: {"true": True, "false": False}[text.strip().lower()],
}


def _regex_free(node: Any) -> Any:
    """A copy of a schema (or list of schemas) without regex keywords."""
    if isinstance(node, list):
        return [_regex_free(item) for item in node]
    if not isinstance(node, dict):
        return node
    return _regex_free_children(_without_regex_keywords(node))


def _without_regex_keywords(node: dict[str, Any]) -> dict[str, Any]:
    drop = set(_REGEX_KEYWORDS)
    if "patternProperties" in node:
        drop |= set(_PATTERN_DEPENDENT)
    return {key: value for key, value in node.items() if key not in drop}


def _regex_free_children(out: dict[str, Any]) -> dict[str, Any]:
    for key in _SCHEMA_MAPS:
        if isinstance(out.get(key), dict):
            out[key] = {name: _regex_free(sub) for name, sub in out[key].items()}
    for key in _SCHEMA_SLOTS:
        if key in out:
            out[key] = _regex_free(out[key])
    return out


def _coerce_scalar(value: Any, spec: Any) -> Any:
    """A string parsed as the scalar type *spec* declares (else *value*)."""
    if not isinstance(value, str) or not isinstance(spec, dict):
        return value
    declared = spec.get("type")
    for name in declared if isinstance(declared, list) else [declared]:
        parser = _SCALAR_PARSERS.get(name)
        try:
            return parser(value) if parser else value
        except (ValueError, KeyError):
            continue
    return value


def _coerced_view(params: dict[str, Any], schema: dict[str, Any]) -> dict[str, Any]:
    """Top-level string values coerced to their declared scalar type.

    ``r4 workflow run --param k=v`` and the TUI's trigger line send every
    value as text; before D-3 only ``required`` was checked, so those runs
    passed. Validation sees the coerced copy; the run gets *params* unchanged.
    """
    properties = schema.get("properties")
    if not isinstance(properties, dict):
        return params
    return {
        key: _coerce_scalar(value, properties.get(key)) for key, value in params.items()
    }


def _schema_declared_names(schema: dict[str, Any]) -> set[str]:
    """Top-level parameter names a schema declares (properties or required)."""
    properties = schema.get("properties")
    required = schema.get("required")
    names = set(properties) if isinstance(properties, dict) else set()
    if isinstance(required, list):
        names |= {name for name in required if isinstance(name, str)}
    return names


def _params_validation_view(
    params: dict[str, Any], schema: dict[str, Any]
) -> dict[str, Any]:
    """*params* without the platform-injected keys the schema does not declare."""
    declared = _schema_declared_names(schema)
    return {
        key: value
        for key, value in params.items()
        if key in declared or key not in _PLATFORM_INJECTED_PARAMS
    }


def _missing_required_params(
    params: dict[str, Any], schema: dict[str, Any]
) -> list[str]:
    """Top-level ``required`` names absent from *params* (the pre-D-3 check)."""
    if schema.get("type") != "object":
        return []
    required = schema.get("required")
    if not isinstance(required, list):
        return []
    return [name for name in required if isinstance(name, str) and name not in params]


def _schema_error_path(error: ValidationError) -> str:
    """RFC 6901 JSON Pointer to the offending value ("" is the whole object)."""
    return "".join(
        "/" + str(part).replace("~", "~0").replace("/", "~1")
        for part in error.absolute_path
    )


def _schema_violations(
    params: dict[str, Any], schema: dict[str, Any]
) -> list[dict[str, str]] | None:
    """Up to ``_MAX_SCHEMA_ERRORS`` ``{path, message}`` rows; ``None`` when the
    workflow's own schema cannot be used (invalid, or an unresolvable $ref).

    The schema is a user's. The empty registry keeps jsonschema from opening
    what a ``$ref`` names: by default it reads ``file://`` and ``http://``."""
    validator_cls = validator_for(schema, default=Draft202012Validator)
    try:
        validator_cls.check_schema(schema)
        checked = _regex_free(schema)
        view = _coerced_view(params, checked)
        validator = validator_cls(checked, registry=Registry())
        found = list(islice(validator.iter_errors(view), _MAX_SCHEMA_ERRORS))
    except (SchemaError, Unresolvable, RecursionError) as exc:
        logger.warning(
            "Workflow parameter_schema is not valid JSON Schema (%s); "
            "falling back to the required-keys check",
            getattr(exc, "message", exc),
        )
        return None
    rows = [{"path": _schema_error_path(err), "message": err.message} for err in found]
    return sorted(rows, key=lambda row: (row["path"], row["message"]))


def _parameters_invalid_message(
    missing: list[str], errors: list[dict[str, str]]
) -> str:
    if missing:
        return f"Missing required workflow parameters: {', '.join(missing)}"
    first = errors[0]
    where = f" at '{first['path']}'" if first["path"] else ""
    return f"Workflow parameters do not match the workflow schema{where}: {first['message']}"


def _validate_params_against_schema(
    params: dict[str, Any],
    schema: dict[str, Any],
) -> None:
    """Full JSON Schema validation of the run parameters (ADR-105 D-3).

    The refusal is the typed 400 ``workflow_parameters_invalid`` with
    ``missing`` (top-level required names, the pre-D-3 contract) and
    ``errors`` (``{path, message}`` rows). A workflow whose own schema is not
    valid JSON Schema is not blocked: the old required-keys check applies.
    """
    if not isinstance(schema, dict):
        return
    view = _params_validation_view(params, schema)
    errors = _schema_violations(view, schema)
    if errors is None:
        errors = []
        missing = _missing_required_params(params, schema)
    else:
        missing = _missing_required_params(view, schema)
    if not (missing or errors):
        return
    raise_typed(
        PlatformError.workflows2(
            "bad_request",
            {
                "error": "validation_error",
                "code": "workflow_parameters_invalid",
                "message": _parameters_invalid_message(missing, errors),
                "missing": missing,
                "errors": errors,
            },
        ),
    )


def _raise_version_error(exc: WorkflowVersionError) -> NoReturn:
    """A version refusal (ADR-113) as its typed HTTP error."""
    raise_typed(
        PlatformError(code=exc.code, message=str(exc), http_status=exc.http_status),
        cause=exc,
    )


def _share_project(project: str | None) -> str | None:
    """The verified project header as a SHARING audience (ADR-080): None for
    no project and for ``default``, the claim every account starts with.
    Every workflow read path resolves through this one rule (list, describe,
    access, package, export, run definitions, trigger), as the ZMQ handler's
    ``_verified_caller_project`` always did. Before 2026-12-04 the REST read
    paths passed the header through, so a row shared with
    ``project:default`` was listed, described and exported to every account
    that had no project of its own."""
    return share_project(project)


def _resolve_visible(
    workflow_name: str,
    caller: str,
    *,
    is_admin: bool,
    caller_project: str | None,
    version: str | None = None,
) -> ResolvedWorkflow:
    """The version a caller may see (ADR-074 D-8, ADR-080, ADR-113 D-3), or
    the typed 404 (``workflows.not_found``; an unknown version of a known
    name is ``workflows.version_not_found`` listing the versions)."""
    try:
        resolved = resolve_workflow_version(
            workflow_name,
            caller,
            is_admin=is_admin,
            caller_project=_share_project(caller_project),
            version=version,
        )
    except WorkflowVersionError as exc:
        _raise_version_error(exc)
    if resolved is None:
        name = split_version_ref(workflow_name)[0]
        raise_typed(
            PlatformError.workflows("not_found", f"Workflow '{name}' not found")
        )
    return resolved


def _typed_handler_error(data: dict[str, Any]) -> None:
    """A handler error carrying an ADR-113 version code, an ADR-112
    ``hpcaccess.*`` code, an endpoint-override code or a run graph's: its
    typed error."""
    code = data.get("code")
    if isinstance(code, str) and code in ERROR_HTTP_STATUS:
        _raise_version_error(
            WorkflowVersionError(code, str(data.get("message") or code))
        )
    _raise_hpcaccess(code, data)
    _raise_named_refusal(code, data)
    selection_api.raise_handler_refusal(code, data)


#: The trigger's endpoint-override refusals (umrs.server.run_endpoint_listing)
#: and those of the graph it names (umrs.knowledge.run_graph).
_NAMED_REFUSALS = REFUSAL_CODES | {
    "workflows.serve_for_above_ceiling",
    "workflows.endpoint_overrides_need_provision",
}


def _raise_named_refusal(code: Any, data: dict[str, Any]) -> None:
    if not isinstance(code, str) or code not in _NAMED_REFUSALS:
        return
    raise_typed(
        PlatformError.workflows(code.split(".", 1)[1], str(data.get("message")))
    )


def _raise_hpcaccess(code: Any, data: dict[str, Any]) -> None:
    from umrs_protocol.errors import HPCACCESS_ERRORS

    if not isinstance(code, str) or code not in HPCACCESS_ERRORS:
        return
    detail = {k: data[k] for k in ("site", "reason") if isinstance(data.get(k), str)}
    raise_typed(
        PlatformError.hpcaccess(
            code.split(".", 1)[1], str(data.get("message") or code), **detail
        )
    )


def _parse_command_response(raw: str, *, action: str) -> dict[str, Any]:
    """Parse a workflow command response and map JSON errors to HTTP errors."""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        logger.exception("Invalid JSON from workflow command handler during %s", action)
        raise_typed(
            PlatformError.workflows(
                "bad_gateway", f"Invalid workflow handler response during {action}"
            ),
            cause=exc,
        )

    if not isinstance(data, dict):
        raise_typed(
            PlatformError.workflows(
                "bad_gateway", f"Unexpected workflow handler response during {action}"
            )
        )

    if data.get("status") != "error":
        return data
    _typed_handler_error(data)

    message = str(data.get("message", "Workflow operation failed"))
    lower_message = message.lower()

    if "not found" in lower_message or "missing at" in lower_message:
        code = status.HTTP_404_NOT_FOUND
    elif "invalid json" in lower_message or "required" in lower_message:
        code = status.HTTP_400_BAD_REQUEST
    else:
        code = status.HTTP_500_INTERNAL_SERVER_ERROR

    raise HTTPException(status_code=code, detail=message)


_MAX_WORKFLOW_UPLOAD_BYTES = MAX_UPLOAD_BYTES
_SPOOL_CHUNK = 1024 * 1024


async def _spool_upload(file: UploadFile, dest_path: str) -> None:
    """Copy the uploaded zip to *dest_path* in chunks, refusing an oversize
    part by its size before reading it (2026-10-21: ``await file.read()``
    held a 600 MiB upload in memory before the 500 MiB cap refused it)."""
    size = getattr(file, "size", None)
    if isinstance(size, int) and size > _MAX_WORKFLOW_UPLOAD_BYTES:
        _raise_upload_error(
            f"Zip file too large ({size} bytes, max {_MAX_WORKFLOW_UPLOAD_BYTES})"
        )
    await asyncio.to_thread(_copy_part, file.file, dest_path)


def _copy_part(source: Any, dest_path: str) -> None:
    with open(dest_path, "wb") as dest:
        shutil.copyfileobj(source, dest, _SPOOL_CHUNK)


def _raise_upload_error(message: str) -> None:
    """Map upload failures to HTTP errors."""
    lower_message = message.lower()
    if "too large" in lower_message:
        code = status.HTTP_413_REQUEST_ENTITY_TOO_LARGE
    elif (
        "not a valid zip" in lower_message
        or "workflow.json" in lower_message
        or "invalid workflow" in lower_message
        or "unsafe path" in lower_message
        or "escapes extracted directory" in lower_message
        or "missing after extraction" in lower_message
    ):
        code = status.HTTP_400_BAD_REQUEST
    else:
        code = status.HTTP_500_INTERNAL_SERVER_ERROR

    raise HTTPException(status_code=code, detail=message)


def _strict_auth_mode() -> bool:
    return strict_auth_mode()


def _header_str(value: Any) -> str | None:
    return value if isinstance(value, str) and value.strip() else None


def _verified_workflow_user(user_id: str | None, x_user_id: str | None) -> str:
    verified_user_id = _header_str(x_user_id)
    if verified_user_id:
        return verified_user_id
    if _strict_auth_mode():
        raise_typed(
            PlatformError.auth(
                "gateway_identity_required", "Missing Gateway-verified user identity"
            )
        )
    if not user_id or not user_id.strip():
        raise_typed(PlatformError.workflows("bad_request", "user_id is required"))
    return user_id.strip()


def _declared_workflow_project(resolved_params: dict[str, Any]) -> str:
    value = resolved_params.get("project_id")
    if isinstance(value, str):
        return value.strip()
    return ""


def _authorize_declared_workflow_project(
    declared_project_id: str,
    verified_project_id: str | None,
    memberships: frozenset[str] | None,
    x_verified_is_admin: str | None,
) -> None:
    """Workflow-declared project_id is authoritative — but only when the
    caller is authorized for it (admin role, or the declared project is in
    the caller's verified membership set). Anything else is a loud 403,
    never a silent rewrite (Phase P0-1).

    ``memberships`` comes from ``get_verified_memberships``: in strict mode
    the gateway list only when its own HMAC verified (wave-6 F1b ignored the
    unsigned list outright; H-1 2026-10-18 honours the signed one), in mvp
    the list as presented.
    """
    is_admin = _header_str(x_verified_is_admin) == "true"
    allowed = {p for p in (verified_project_id,) if p}
    allowed |= set(memberships or ())
    if is_admin or not verified_project_id:
        return
    if declared_project_id not in allowed:
        raise_typed(
            PlatformError.workflows(
                "forbidden",
                (
                    f"project_id '{declared_project_id}' is outside the "
                    "caller's verified projects"
                ),
            )
        )


def _verified_workflow_params(
    params: dict[str, Any],
    x_verified_project_id: str | None,
    memberships: frozenset[str] | None = None,
    x_verified_is_admin: str | None = None,
) -> dict[str, Any]:
    verified_project_id = _header_str(x_verified_project_id)
    resolved_params = dict(params)
    declared_project_id = _declared_workflow_project(resolved_params)
    if declared_project_id:
        _authorize_declared_workflow_project(
            declared_project_id,
            verified_project_id,
            memberships,
            x_verified_is_admin,
        )
        return resolved_params
    if verified_project_id:
        resolved_params["project_id"] = verified_project_id
        return resolved_params
    if _strict_auth_mode():
        raise_typed(
            PlatformError.auth(
                "gateway_identity_required", "Missing Gateway-verified project identity"
            )
        )
    return resolved_params


def require_verified_workflow_identity(
    x_user_id: str | None,
    x_verified_project_id: str | None,
    x_verified_is_admin: str | None = None,
    x_verified_hmac: str | None = None,
) -> None:
    """Strict-mode workflow identity gate.

    Wave-6 F1: this resolver previously passed on presence alone — any raw
    `X-User-ID` + `X-Verified-Project-ID` headers were trusted against strict,
    bypassing the signature requirement every other sealed resolver uses. Now:
    presence alone is insufficient in strict mode; the request must carry a
    valid gateway HMAC over the complete identity tuple.
    """
    if not (_header_str(x_user_id) and _header_str(x_verified_project_id)):
        if _strict_auth_mode():
            raise_typed(
                PlatformError.auth(
                    "gateway_identity_required",
                    "Missing Gateway-verified workflow identity",
                )
            )
        return
    if not _strict_auth_mode():
        return
    from ._verified_headers import handshake_secret, verified_headers_trusted

    if not verified_headers_trusted(
        strict=True,
        secret=handshake_secret(),
        presented_hmac=_header_str(x_verified_hmac),
        user_id=_header_str(x_user_id),
        project_id=_header_str(x_verified_project_id),
        is_admin=_header_str(x_verified_is_admin) == "true",
    ):
        raise_typed(
            PlatformError.auth(
                "gateway_signature_rejected",
                "Gateway-verified identity signature rejected",
            )
        )


# Public since U3 S1 item 10; the private name stays for this module's routes.
_require_verified_workflow_identity = require_verified_workflow_identity


def _scope_policy_decides(
    scope: str, is_admin: bool, headers_present: bool, deny: Any
) -> bool:
    """``scope=system`` needs admin (*deny* raises); True when the ADR-079
    D-1 policy already admits the upload: a gateway-verified researcher
    uploads their own user-scope workflows (maintainer 2026-09-25) — the code
    never runs in the server (ADR-074) and runs only for its owner (D-8)."""
    if scope == "system" and not is_admin:
        deny("system scope requires admin")
    return headers_present and verified_users_may_upload()


def _enforce_workflow_upload_role(
    *,
    scope: str,
    actor: str,
    project_id: str,
    is_admin: bool,
    presented_author: str | None,
    presented_author_hmac: str | None,
) -> None:
    """ADR-027 role gate on workflow uploads, audited either way.

    - ``scope=system`` requires admin (aligning with ModelScope/SkillScope).
    - Any other upload requires a trusted ``workflow_author`` claim or admin.
    - Claim trust is fail-closed: the wf signature (own basis) must verify;
      an unsigned or forged author header reads as not-author.

    Enforcement applies when the request carries a verified identity (the
    strict production path) or strict mode is active; the header-less compat
    path keeps legacy behavior (the compat deployments carry no role
    carrier yet and would otherwise soft-lock uploads).
    """
    from ._verified_headers import handshake_secret, workflow_author_trusted
    from .audit_events import emit_audit

    def _deny(reason: str) -> None:
        emit_audit(
            "workflow_upload",
            actor=actor,
            project_id=project_id,
            outcome="denied",
            scope=scope,
            details={"reason": reason},
        )
        raise_typed(PlatformError.workflows("forbidden", reason))

    headers_present = bool(actor and project_id)
    if not (_strict_auth_mode() or headers_present):
        return
    if _scope_policy_decides(scope, is_admin, headers_present, _deny):
        return
    author_ok = workflow_author_trusted(
        strict=_strict_auth_mode(),
        secret=handshake_secret(),
        presented_author=presented_author,
        presented_author_hmac=presented_author_hmac,
        user_id=actor,
        project_id=project_id,
    )
    if not (author_ok or is_admin):
        _deny("workflow uploads require the workflow_author role (or admin)")


def _workflow_job_status(job_status: JobStatus) -> str:
    return workflow_job_status(job_status)


def _workflow_job_payload(job) -> dict[str, Any]:
    return job.to_dict() if hasattr(job, "to_dict") else dict(job)


def _find_workflow_job_by_execution_id(
    store: JobStore | None,
    execution_id: str,
):
    return find_workflow_job_by_execution_id(store, execution_id)


def _get_job_for_record(store: JobStore | None, record) -> Any:
    if store is None or not record.durable_job_id:
        return None
    try:
        return store.get_job(record.durable_job_id)
    except JobNotFoundError:
        return None


def _execution_payload(record, job=None) -> dict[str, Any]:
    execution = record.to_dict()
    if job is not None:
        execution["durable_job_id"] = job.job_id
        execution["durable_job"] = _workflow_job_payload(job)
        durable_status = _workflow_job_status(job.status)
        if (
            job.status
            in {
                JobStatus.PLANNED,
                JobStatus.QUEUED,
                JobStatus.CANCELLED,
                JobStatus.FAILED,
            }
            or execution.get("status") == "submitted"
        ):
            execution["status"] = durable_status
        _pinned_from_spec(execution, job)
    return execution


def _pinned_from_spec(execution: dict[str, Any], job: Any) -> None:
    """ADR-113 D-4: a record without the pinned version takes the job's."""
    spec = getattr(job, "spec", None) or {}
    for key in ("workflow_version", "source_sha256"):
        if not execution.get(key) and spec.get(key):
            execution[key] = spec[key]


def _execution_payload_from_job(job) -> dict[str, Any]:
    return execution_payload_from_job(job)


def _list_workflows_payload(
    scope: str | None,
    name: str | None,
    resolved_user_id: str | None,
    *,
    caller_id: str | None,
    verified_project: str | None,
    admin_all: bool,
) -> dict[str, Any]:
    if admin_all:
        # Explicit admin audit view (mirrors ZMQ ``all_users: true``,
        # 2026-10-06): no owner/share scoping — filters only.
        pairs: tuple[tuple[str, Any], ...] = (("scope", scope), ("name", name))
    else:
        pairs = (
            ("scope", scope),
            ("name", name),
            ("user_id", resolved_user_id),
            # ADR-080: entries whose access list admits the caller (shared).
            ("include_shared_for", caller_id),
            ("verified_project", _share_project(verified_project)),
            # The owner filter above dropped the system-scope workflows every
            # user may run (review 2026-10-04).
            ("include_system", True if resolved_user_id else None),
        )
    return {key: value for key, value in pairs if value is not None}


@router.get(
    "",
    operation_id="workflow_list",
    response_model=WorkflowListResponse,
    response_model_exclude_unset=True,
)
async def list_workflows(
    scope: str | None = Query(None, description="Optional workflow scope filter"),
    name: str | None = Query(None, description="Optional workflow-name filter"),
    user_id: str | None = Query(None, description="Optional owner filter"),
    all_users: bool = Query(
        False,
        description="Admin-only: list the full catalog across owners",
    ),
    all_versions: bool = Query(
        False,
        description=(
            "One row per registered version (ADR-113); by default one row per "
            "name with the default `version` and every `versions`"
        ),
    ),
    x_user_id: str | None = Header(None),
    x_verified_project_id: str | None = Header(None),
    x_verified_is_admin: str | None = Header(None),
    x_verified_hmac: str | None = Header(None),
):
    _require_verified_workflow_identity(
        x_user_id, x_verified_project_id, x_verified_is_admin, x_verified_hmac
    )
    resolved_user_id = _header_str(x_user_id) or user_id
    payload = _list_workflows_payload(
        scope,
        name,
        resolved_user_id,
        caller_id=_header_str(x_user_id),
        verified_project=_header_str(x_verified_project_id),
        admin_all=all_users and _header_str(x_verified_is_admin) == "true",
    )
    if all_versions:
        payload["all_versions"] = True
    raw = handle_workflow_command(
        TaskCmd.LIST_WORKFLOWS,
        resolved_user_id or "_",
        dumps_with_correlation_id(payload) if payload else "",
    )
    return _parse_command_response(raw, action="list")


class GateDecisionRequest(BaseModel):
    """Manual gate approval decision (W5)."""

    approved: bool = Field(..., description="True = approve, False = reject")
    approver: str | None = Field(
        default=None,
        max_length=255,
        description="Not used: the approver recorded is the verified caller",
    )
    comment: str | None = Field(default=None, max_length=2000)


# ---------------------------------------------------------------------------
# Run definitions — persisted named invocation templates (replay without LLM)
# ---------------------------------------------------------------------------


class RunDefinitionRequest(BaseModel):
    """Create/update a run definition."""

    name: str = Field(..., min_length=1, max_length=128)
    workflow_name: str = Field(..., min_length=1)
    params: dict[str, Any] = Field(default_factory=dict)
    description: str = ""
    version: str | None = Field(
        default=None,
        description=(
            "The workflow version the definition pins (ADR-113 D-4); the "
            "default version at save time when absent"
        ),
    )
    graph_id: str | None = Field(
        default=None,
        description=(
            "Refused (workflows.graph_not_supported): a definition stores no "
            "graph; name it when you trigger or plan the workflow"
        ),
    )


class RunDefinitionTriggerRequest(BaseModel):
    graph_id: str | None = Field(
        default=None,
        description="Refused (workflows.graph_not_supported), as when it is saved",
    )


def _refuse_definition_graph(graph_id: str | None) -> None:
    if graph_id:
        raise_typed(
            PlatformError.workflows(
                "graph_not_supported",
                "a run definition stores no graph: trigger the workflow with graph_id",
            )
        )


def _resolve_definition_for_caller(
    name: str, caller: str, is_admin: bool
) -> dict[str, Any]:
    """Owner-first, then admin-any: admins see any definition by name."""
    from ..server.run_definition_registry import get_definition

    record = get_definition(name, caller)
    if record is not None:
        return record
    if is_admin:
        for candidate in _all_definitions():
            if candidate.get("name") == name:
                return candidate
    raise_typed(
        PlatformError.workflows("not_found", f"Run definition '{name}' not found")
    )


def _all_definitions() -> list[dict[str, Any]]:
    from ..server.run_definition_registry import list_definitions

    return list_definitions()


def _definition_payload(record_dict: dict[str, Any]) -> dict[str, Any]:
    """The contract record plus the version pin (ADR-113 D-4)."""
    from umrs_protocol.workflows import RunDefinitionRecord

    payload = RunDefinitionRecord.from_dict(record_dict).to_dict()
    for key in ("workflow_version", "source_sha256"):
        payload[key] = record_dict.get(key)
    return payload


def _definition_target(
    request: RunDefinitionRequest, caller: str, is_admin: bool, project: str | None
) -> dict[str, Any]:
    """The workflow version a run definition pins: run definitions must
    reference a registered workflow, and the version resolved now (the one
    asked for, else the default) is the one the definition replays."""
    try:
        resolved = resolve_workflow_version(
            request.workflow_name,
            caller,
            is_admin=is_admin,
            caller_project=_share_project(project),
            version=request.version,
        )
    except WorkflowVersionError as exc:
        _raise_version_error(exc)
    if resolved is None:
        raise_typed(
            PlatformError.workflows(
                "not_found",
                (
                    f"Workflow '{request.workflow_name}' not found; "
                    "run definitions must reference a registered workflow"
                ),
            )
        )
    return resolved.entry


@router.put("/run-definitions")
async def save_run_definition(
    request: RunDefinitionRequest,
    x_user_id: str | None = Header(None),
    x_verified_project_id: str | None = Header(None),
    x_verified_is_admin: str | None = Header(None),
    x_verified_hmac: str | None = Header(None),
):
    _require_verified_workflow_identity(
        x_user_id, x_verified_project_id, x_verified_is_admin, x_verified_hmac
    )
    from ..server.run_definition_registry import save_definition

    _refuse_definition_graph(request.graph_id)
    caller = _header_str(x_user_id) or ""
    entry = _definition_target(
        request,
        caller,
        _header_str(x_verified_is_admin) == "true",
        _header_str(x_verified_project_id),
    )
    try:
        record_dict = save_definition(
            name=request.name,
            workflow_name=str(entry.get("name")),
            params=request.params,
            user_id=caller,
            project_id=_header_str(x_verified_project_id) or "",
            description=request.description,
            workflow_version=entry.get("version"),
            source_sha256=entry.get("source_sha256"),
        )
    except ValueError as exc:
        raise_typed(PlatformError.workflows("bad_request", str(exc)), cause=exc)
    return {"status": "ok", "definition": _definition_payload(record_dict)}


# Declared before ``/{workflow_name}``: FastAPI matches routes in order,
# and "executions" must never be read as a workflow name.
@router.get(
    "/executions",
    operation_id="workflow_executions",
    response_model=WorkflowExecutionListResponse,
    summary="List workflow executions",
    description=(
        "The caller's workflow executions since this UMRS started, newest "
        "first (admins: every owner, or one with user_id). Read shaping "
        "(ADR-105 D-6): `fields=` returns only those keys; `next_cursor` is "
        "passed back as `cursor=`; `summary=true` returns counts by status "
        "and workflow instead of rows."
    ),
)
async def list_workflow_executions(
    status: str | None = Query(
        None, description="submitted|running|succeeded|failed|cancelled"
    ),
    user_id: str | None = Query(None, description="Admin only: one owner"),
    limit: int = Query(50, ge=1, le=500, description="Max rows"),
    cursor: str | None = Query(None, description="next_cursor of the previous page"),
    fields: str | None = Query(
        None, description="Comma-separated keys to return (execution_id always kept)"
    ),
    summary: bool = Query(False, description="Counts instead of rows"),
    identity: CallerIdentity = Depends(get_caller_identity),
) -> WorkflowExecutionListResponse:
    """ADR-105 D-6 (S6a); visibility as ``workflow_status`` (per record)."""
    query = ExecutionListQuery(
        status=status,
        owner=user_id,
        limit=limit,
        cursor=cursor,
        fields=fields,
        summary=summary,
    )
    return _list_executions(identity, query)


@router.get("/run-definitions")
async def list_run_definitions(
    x_user_id: str | None = Header(None),
    x_verified_project_id: str | None = Header(None),
    x_verified_is_admin: str | None = Header(None),
    x_verified_hmac: str | None = Header(None),
):
    _require_verified_workflow_identity(
        x_user_id, x_verified_project_id, x_verified_is_admin, x_verified_hmac
    )
    from ..server.run_definition_registry import list_definitions

    caller = _header_str(x_user_id) or ""
    is_admin = _header_str(x_verified_is_admin) == "true"
    # Params may embed sensitive invocation details: owner-scoped by default,
    # admins list everything.
    records = list_definitions(None if is_admin else caller)
    return {"status": "ok", "count": len(records), "definitions": records}


@router.get("/run-definitions/{name}")
async def get_run_definition(
    name: str,
    x_user_id: str | None = Header(None),
    x_verified_project_id: str | None = Header(None),
    x_verified_is_admin: str | None = Header(None),
    x_verified_hmac: str | None = Header(None),
):
    _require_verified_workflow_identity(
        x_user_id, x_verified_project_id, x_verified_is_admin, x_verified_hmac
    )
    caller = _header_str(x_user_id) or ""
    record = _resolve_definition_for_caller(
        name, caller, _header_str(x_verified_is_admin) == "true"
    )
    return {"status": "ok", "definition": record}


@router.delete("/run-definitions/{name}")
async def delete_run_definition(
    name: str,
    x_user_id: str | None = Header(None),
    x_verified_project_id: str | None = Header(None),
    x_verified_is_admin: str | None = Header(None),
    x_verified_hmac: str | None = Header(None),
):
    _require_verified_workflow_identity(
        x_user_id, x_verified_project_id, x_verified_is_admin, x_verified_hmac
    )
    from ..server.run_definition_registry import delete_definition

    caller = _header_str(x_user_id) or ""
    is_admin = _header_str(x_verified_is_admin) == "true"
    record = _resolve_definition_for_caller(name, caller, is_admin)
    owner = str(record.get("user_id", ""))
    # delete_definition is owner-scoped; admins deleting another user's
    # definition delete under the record's owner identity.
    victim = owner if is_admin else caller
    removed = delete_definition(name, victim)
    if removed == 0:
        raise_typed(
            PlatformError.workflows("not_found", f"Run definition '{name}' not found")
        )
    return {
        "status": "ok",
        "name": name,
        "message": f"Run definition '{name}' deleted",
    }


def _refuse_changed_definition(
    record: dict[str, Any], caller: str, is_admin: bool, project: str | None
) -> None:
    """A definition replays the files it pinned (ADR-113 D-4): when its
    version now has other files (re-uploaded after a delete), refuse."""
    pinned = record.get("source_sha256")
    if not pinned:
        return
    entry = _resolve_visible(
        str(record["workflow_name"]),
        caller,
        is_admin=is_admin,
        caller_project=project,
        version=record.get("workflow_version"),
    ).entry
    if entry.get("source_sha256") != pinned:
        _raise_version_error(
            WorkflowVersionError(
                "workflows.source_mismatch",
                f"Run definition '{record.get('name')}' pinned other files for "
                f"{record['workflow_name']}@{record.get('workflow_version')}",
            )
        )


@router.post("/run-definitions/{name}/trigger")
def trigger_run_definition(
    name: str,
    scope_request: Request,
    request_body: RunDefinitionTriggerRequest | None = None,
    x_user_id: str | None = Header(None),
    x_verified_project_id: str | None = Header(None),
    x_verified_is_admin: str | None = Header(None),
    x_verified_hmac: str | None = Header(None),
    x_r4_session_id: str | None = Depends(session_id_header),  # either name (U3 S6b)
    origin_actor: str = Depends(caller_actor),
    memberships: frozenset[str] = Depends(get_verified_memberships),
):
    """Replay one persisted (workflow_name, version, params) — exact same
    inputs, the version the definition pinned (ADR-113 D-4; a definition
    saved before ADR-113 runs the default version).

    No param overrides are accepted on purpose: a run definition is the
    reproducibility record; overriding would defeat it. The body is not
    read, except that a ``graph_id`` in it is refused by name.
    """
    _refuse_definition_graph(request_body.graph_id if request_body else None)
    caller = _header_str(x_user_id) or ""
    is_admin = _header_str(x_verified_is_admin) == "true"
    record = _resolve_definition_for_caller(name, caller, is_admin)
    _refuse_changed_definition(
        record, caller, is_admin, _header_str(x_verified_project_id)
    )
    request = WorkflowTriggerRequest(
        user_id=str(record.get("user_id") or caller),
        params=dict(record.get("params") or {}),
        version=record.get("workflow_version") or None,
    )
    return trigger_workflow(
        workflow_name=str(record["workflow_name"]),
        request=request,
        x_user_id=x_user_id,
        x_verified_project_id=x_verified_project_id,
        x_verified_is_admin=x_verified_is_admin,
        x_verified_hmac=x_verified_hmac,
        x_r4_session_id=x_r4_session_id,
        origin_actor=origin_actor,
        memberships=memberships,
        scope_request=scope_request,
    )


def _trigger_entry(resolved: ResolvedWorkflow, caller: str, is_admin: bool, project):
    """The row whose triggers fire (ADR-113 D-7): the owner's pin when it
    resolves, else the default."""
    pin = resolved.entry.get("trigger_version")
    if not pin or str(pin) == str(resolved.entry.get("version")):
        return resolved.entry
    pinned = resolve_workflow_for_caller(
        str(resolved.entry.get("name")),
        caller,
        is_admin=is_admin,
        caller_project=_share_project(project),
        version=str(pin),
    )
    return pinned or resolved.entry


@router.get("/{workflow_name}/triggers")
async def list_workflow_triggers(
    workflow_name: str,
    version: str | None = Query(None, description="One version's triggers"),
    x_user_id: str | None = Header(None),
    x_verified_project_id: str | None = Header(None),
    x_verified_is_admin: str | None = Header(None),
    x_verified_hmac: str | None = Header(None),
):
    """W4: the workflow's declared event trigger subscriptions: those of the
    version that fires (the owner's ``trigger_version`` pin, else the
    default; ADR-113 D-7), or of ``?version=``."""
    _require_verified_workflow_identity(
        x_user_id, x_verified_project_id, x_verified_is_admin, x_verified_hmac
    )
    caller = _header_str(x_user_id) or ""
    is_admin = _header_str(x_verified_is_admin) == "true"
    project = _header_str(x_verified_project_id)
    resolved = _resolve_visible(
        workflow_name,
        caller,
        is_admin=is_admin,
        caller_project=project,
        version=version,
    )
    entry = (
        resolved.entry
        if version or "@" in workflow_name
        else _trigger_entry(resolved, caller, is_admin, project)
    )
    workflow_json = _read_entry_workflow_json(entry)
    return {
        "status": "ok",
        "workflow_name": entry.get("name"),
        "version": entry.get("version"),
        "trigger_version": entry.get("trigger_version"),
        "triggers_disabled": bool(entry.get("triggers_disabled")),
        "adopted_as": entry.get("adopted_as"),
        "triggers": workflow_json.get("triggers", []),
    }


# ---------------------------------------------------------------------------
# Workflow package — definition + registered code for the console detail view
# ---------------------------------------------------------------------------

_PACKAGE_SKIP_DIRS = {"__pycache__", ".git", ".venv", "venv", "node_modules"}
_PACKAGE_FILE_CAP = 32 * 1024  # per-file bytes
_PACKAGE_TOTAL_CAP = 200 * 1024  # summed read across files
_PACKAGE_MAX_FILES = 24


def _package_file_row(root: str, path: str) -> dict[str, Any]:
    """One code file row: content capped honestly (`truncated` flags it)."""
    full = os.path.join(root, path)
    size = os.path.getsize(full)
    with open(full, encoding="utf-8", errors="replace") as handle:
        raw = handle.read(_PACKAGE_FILE_CAP + 1)
    truncated = len(raw) > _PACKAGE_FILE_CAP
    content = raw[:_PACKAGE_FILE_CAP]
    return {
        "path": path,
        "bytes": size,
        "lines": content.count("\n")
        + (0 if content.endswith("\n") or not content else 1),
        "content": content,
        "truncated": truncated,
    }


def _collect_package_files(source_path: str) -> tuple[list[dict[str, Any]], bool]:
    """Walk the workflow's registered source dir under budget.

    Returns (rows, truncated) — skipped dirs, the file-count cap and the
    total-bytes cap all mark ``truncated=True``, never a silent drop.
    """
    rows: list[dict[str, Any]] = []
    budget = _PACKAGE_TOTAL_CAP
    truncated = False
    for dirpath, dirnames, filenames in os.walk(source_path):
        dirnames[:] = [d for d in sorted(dirnames) if d not in _PACKAGE_SKIP_DIRS]
        for filename in sorted(filenames):
            rel = os.path.relpath(os.path.join(dirpath, filename), source_path)
            if len(rows) >= _PACKAGE_MAX_FILES or budget <= 0:
                truncated = True
                break
            row = _package_file_row(source_path, rel)
            budget -= len(row["content"])
            rows.append(row)
    return rows, truncated


class WorkflowTriggerPin(BaseModel):
    """``PUT /umrs/workflows/{name}/triggers`` body (ADR-113 D-7)."""

    version: str | None = Field(
        default=None,
        description="The version whose ingest triggers fire; null = the default version",
    )


@router.put("/{workflow_name}/triggers")
async def put_workflow_triggers(
    workflow_name: str,
    body: WorkflowTriggerPin,
    owner: str | None = Query(None, description="Admin-only: another owner's workflow"),
    x_user_id: str | None = Header(None),
    x_verified_project_id: str | None = Header(None),
    x_verified_is_admin: str | None = Header(None),
    x_verified_hmac: str | None = Header(None),
):
    """Pin (or unpin) the version whose ingest triggers fire for the caller's
    workflow (owner, or admin with ``?owner=``; audited). One (owner, name)
    fires once per event (ADR-113 D-7).
    # auth: verified
    """
    _require_verified_workflow_identity(
        x_user_id, x_verified_project_id, x_verified_is_admin, x_verified_hmac
    )
    caller = _header_str(x_user_id) or ""
    is_admin = _header_str(x_verified_is_admin) == "true"
    target_owner = _access_target_owner(workflow_name, caller, owner, is_admin)
    try:
        updated = set_trigger_version(workflow_name, target_owner, body.version)
    except WorkflowVersionError as exc:
        _raise_version_error(exc)
    if not updated:
        raise_typed(
            PlatformError.workflows(
                "not_found", f"Workflow '{workflow_name}' not found"
            )
        )
    from .audit_events import emit_audit

    emit_audit(
        "workflow.trigger_version_changed",
        project_id=_header_str(x_verified_project_id) or "",
        details={
            "workflow_name": workflow_name,
            "owner": target_owner,
            "trigger_version": body.version,
            "by": caller,
        },
    )
    return {
        "status": "ok",
        "workflow_name": workflow_name,
        "owner": target_owner,
        "trigger_version": body.version,
        "updated": len(updated),
    }


class WorkflowAdoptRequest(BaseModel):
    """``POST /umrs/workflows/adopt`` body (ADR-113 D-8)."""

    from_name: str = Field(..., min_length=1, description="The name-versioned workflow")
    name: str = Field(..., min_length=1, description="The stable name to register as")
    version: str = Field(..., min_length=1, description="SemVer to register as")


@router.post("/adopt")
async def adopt_workflow_route(
    body: WorkflowAdoptRequest,
    x_user_id: str | None = Header(None),
    x_verified_project_id: str | None = Header(None),
    x_verified_is_admin: str | None = Header(None),
    x_verified_hmac: str | None = Header(None),
):
    """Re-register a name-versioned workflow's files as (name, version):
    access and triggers carried over, the old name's triggers disabled
    (ADR-113 D-8). Owner or admin; audited.
    # auth: verified
    """
    _require_verified_workflow_identity(
        x_user_id, x_verified_project_id, x_verified_is_admin, x_verified_hmac
    )
    caller = _header_str(x_user_id) or ""
    try:
        result = adopt_workflow(
            body.from_name,
            body.name,
            body.version,
            caller=caller,
            is_admin=_header_str(x_verified_is_admin) == "true",
        )
    except LookupError as exc:
        raise_typed(PlatformError.workflows("not_found", str(exc)), cause=exc)
    except PermissionError as exc:
        raise_typed(PlatformError.workflows("forbidden", str(exc)), cause=exc)
    except WorkflowVersionError as exc:
        _raise_version_error(exc)
    from .audit_events import emit_audit

    emit_audit(
        "workflow.adopted",
        actor=caller,
        project_id=_header_str(x_verified_project_id) or "",
        details=result,
    )
    return {"status": "ok", **result}


@router.get("/{workflow_name}/package")
async def get_workflow_package(
    workflow_name: str,
    version: str | None = Query(None, description="One version (ADR-113)"),
    x_user_id: str | None = Header(None),
    x_verified_project_id: str | None = Header(None),
    x_verified_is_admin: str | None = Header(None),
    x_verified_hmac: str | None = Header(None),
):
    """Definition + registered CODE for the console definition card.
    # auth: verified

    Resolved exactly like describe (ADR-074 D-8, ADR-080): own or system
    entry, one whose access list admits the caller (``project:`` scopes only
    for the gateway-verified project), another owner's only for admins.
    Without the verified project a project-shared workflow listed in /work
    opened as a 404 (live 2026-10-23). ``files`` carries registered sources
    with honest caps (``truncated`` flags); a missing source dir ships an
    empty list, never an invented listing. ``?version=`` (or ``name@X``)
    shows one version, else the default (ADR-113 D-3).
    """
    resolved = _visible_workflow_entry(
        workflow_name,
        x_user_id,
        x_verified_project_id,
        x_verified_is_admin,
        x_verified_hmac,
        version,
    )
    return _package_payload(resolved.entry, resolved.versions)


def _visible_workflow_entry(
    workflow_name: str,
    x_user_id: str | None,
    x_verified_project_id: str | None,
    x_verified_is_admin: str | None,
    x_verified_hmac: str | None,
    version: str | None = None,
) -> ResolvedWorkflow:
    """The version ``/package`` and ``/export`` show the caller, or the
    typed 404: verified identity, then the describe resolution (own, system,
    an ADR-080 share for the verified project, another owner's for admins)."""
    _require_verified_workflow_identity(
        x_user_id, x_verified_project_id, x_verified_is_admin, x_verified_hmac
    )
    return _resolve_visible(
        workflow_name,
        _header_str(x_user_id) or "",
        is_admin=_header_str(x_verified_is_admin) == "true",
        caller_project=_header_str(x_verified_project_id),
        version=version,
    )


def _built_export(workflow_name: str, entry: dict[str, Any]) -> ExportResult:
    """Build the export archive; the size cap is a typed 413."""
    try:
        return build_export_zip(workflow_name, entry)
    except ExportTooLarge as exc:
        raise_typed(
            PlatformError(
                code="workflows.export_too_large",
                message=str(exc),
                http_status=413,
            ),
            cause=exc,
        )


_EXPORT_CHUNK = 1024 * 1024


def _opened_export(
    workflow_name: str, entry: dict[str, Any]
) -> tuple[ExportResult, Any]:
    """Build the archive, open it and unlink it at once (review fix
    2026-11-07): nothing is left in TMPDIR whatever happens to the response
    (bad or unsatisfiable Range, cancelled send); the open handle keeps the
    bytes alive until :func:`_stream_export` closes it."""
    result = _built_export(workflow_name, entry)
    try:
        handle = open(result.path, "rb")  # noqa: SIM115 - closed by _stream_export
    finally:
        os.unlink(result.path)
    return result, handle


def _stream_export(handle: Any) -> Iterator[bytes]:
    """The open (already unlinked) archive in chunks; always closed."""
    try:
        yield from iter(lambda: handle.read(_EXPORT_CHUNK), b"")
    finally:
        handle.close()


def _export_response(workflow_name: str, handle: Any) -> StreamingResponse:
    """The whole archive, never a range: ``application/zip`` with the
    ``FileResponse`` style ``Content-Disposition`` and an exact length."""
    filename = f"{workflow_name}.zip"
    quoted = quote(filename)
    disposition = (
        f'attachment; filename="{filename}"'
        if quoted == filename
        else f"attachment; filename*=utf-8''{quoted}"
    )
    headers = {
        "Content-Disposition": disposition,
        "Content-Length": str(os.fstat(handle.fileno()).st_size),
    }
    return StreamingResponse(
        _stream_export(handle), media_type="application/zip", headers=headers
    )


@router.get(
    "/{workflow_name}/export",
    response_class=StreamingResponse,
    responses={200: {"content": {"application/zip": {}}}},
)
async def export_workflow(
    workflow_name: str,
    version: str | None = Query(None, description="One version (ADR-113)"),
    x_user_id: str | None = Header(None),
    x_verified_project_id: str | None = Header(None),
    x_verified_is_admin: str | None = Header(None),
    x_verified_hmac: str | None = Header(None),
):
    """The workflow's registered source as a zip (2026-11-07).
    # auth: verified

    Whoever may open ``/package`` may export (same identity gate, same
    resolution: project members get a ``project:`` share through the
    verified project); everyone else gets the same typed 404. The zip holds
    the source tree (symlinks, hard links and secrets-shaped paths skipped
    and listed), ``workflow.json`` with a relative ``source.path`` and
    ``EXPORT.json`` (sha256 per file); container images are not included. Above
    ``MAX_EXPORT_BYTES`` it is a typed 413. Audited as ``workflow.exported``.
    The temp archive is unlinked before the response starts and streamed
    whole (no Range support), so no request outcome leaves it on disk.
    ``?version=`` (or ``name@X``) exports one version, else the default.
    """
    entry = _visible_workflow_entry(
        workflow_name,
        x_user_id,
        x_verified_project_id,
        x_verified_is_admin,
        x_verified_hmac,
        version,
    ).entry
    name = str(entry.get("name") or split_version_ref(workflow_name)[0])
    result, handle = await asyncio.to_thread(_opened_export, name, entry)
    caller = _header_str(x_user_id) or ""
    project_id = _header_str(x_verified_project_id) or ""
    from .audit_events import emit_audit

    emit_audit(
        "workflow.exported",
        actor=caller,
        project_id=project_id,
        details={
            "workflow": name,
            "version": entry.get("version"),
            "owner": str(entry.get("user_id", "")),
            "caller": caller,
            "project": project_id,
            "files": result.files,
            "bytes": result.bytes,
            "excluded": result.excluded,
        },
    )
    return _export_response(name, handle)


def _package_payload(
    entry: dict[str, Any], versions: tuple[str, ...] | list[str] = ()
) -> dict[str, Any]:
    """The ``/package`` body for a resolved catalog *entry* (split out of the
    route for the complexity ratchet, 2026-10-02): the definition and the
    files of that version's own directory (ADR-113)."""
    payload = _describe_workflow_entry(entry, versions)
    workflow_json = _read_entry_workflow_json(entry)
    # Rich definition fields for the graph card: the REAL workflow.json
    # carries depends_on/config detail catalog rows flatten away — it wins
    # whenever it declares steps; the catalog row set is the fallback.
    if isinstance(workflow_json.get("steps"), list) and workflow_json["steps"]:
        payload["steps"] = workflow_json["steps"]
    payload["resources"] = workflow_json.get("resources", {})
    payload["execution_mode"] = workflow_json.get("execution_mode")
    payload["output"] = workflow_json.get("output")
    payload["source_path"] = str(entry.get("source_path") or "")
    source_path = payload["source_path"]
    if source_path and os.path.isdir(source_path):
        files, truncated = _collect_package_files(source_path)
        payload["files"] = files
        payload["files_truncated"] = truncated or any(f["truncated"] for f in files)
    else:
        payload["files"] = []
        payload["files_truncated"] = False
    return payload


def _deletable_entry(
    workflow_name: str, caller: str, is_admin: bool
) -> tuple[str, str]:
    """(owner, scope) of the registration the caller may delete, or the
    typed 404/403: the caller must OWN it unless an admin; system scope is
    admin-only."""
    entry = _resolve_workflow_catalog_entry(workflow_name, caller)
    if entry is None:
        raise_typed(
            PlatformError.workflows(
                "not_found", f"Workflow '{workflow_name}' not found"
            )
        )
    owner = str(entry.get("user_id", ""))
    scope = str(entry.get("scope", "user"))
    if scope == "system" and not is_admin:
        raise_typed(
            PlatformError.auth(
                "admin_required", "Only admins may delete system workflows"
            )
        )
    if owner and owner != caller and not is_admin:
        raise_typed(
            PlatformError.workflows(
                "forbidden", f"Workflow '{workflow_name}' is owned by another user"
            )
        )
    return owner, scope


def _refuse_nothing_deleted(name: str, version: str | None, owner: str, scope: str):
    """No row matched: an unknown version names the versions there are."""
    if version:
        from ..server.workflow_registry_handler import workflow_access_entries as rows

        available = sort_versions_desc(
            e.get("version")
            for e in rows(name, owner)
            if e.get("scope", "user") == scope
        )
        _raise_version_error(
            WorkflowVersionError(
                "workflows.version_not_found",
                f"Workflow '{name}' has no version {version}; available "
                f"versions: {', '.join(available)}",
            )
        )
    raise_typed(PlatformError.workflows("not_found", f"Workflow '{name}' not found"))


@router.delete("/{workflow_name}")
async def delete_workflow(
    workflow_name: str,
    version: str | None = Query(
        None, description="Delete one version (ADR-113 D-6); all versions when absent"
    ),
    x_user_id: str | None = Header(None),
    x_verified_project_id: str | None = Header(None),
    x_verified_is_admin: str | None = Header(None),
    x_verified_hmac: str | None = Header(None),
):
    """Delete a registered workflow: one version (``?version=`` or
    ``name@X``), else every version of the name (ADR-113 D-6). A version's
    files go once no queued or running run references it.

    Authorization: caller must OWN the registration, unless the verified
    caller is an admin. System-scope workflows always require admin — a
    shared workflow must never be deletable by an arbitrary project member.
    Governance ledger (ownership + quota) is updated best-effort.
    """
    _require_verified_workflow_identity(
        x_user_id, x_verified_project_id, x_verified_is_admin, x_verified_hmac
    )
    caller = _header_str(x_user_id) or ""
    try:
        name, version = requested_version(workflow_name, version)
    except WorkflowVersionError as exc:
        _raise_version_error(exc)
    owner, scope = _deletable_entry(
        name, caller, _header_str(x_verified_is_admin) == "true"
    )
    result = unregister_workflow(name, user_id=owner, scope=scope, version=version)
    if result["removed"] == 0:
        _refuse_nothing_deleted(name, version, owner, scope)

    from .governance import record_resource_deleted

    record_resource_deleted(
        "workflows", name, project_id=_header_str(x_verified_project_id) or ""
    )
    return {
        "status": "ok",
        "workflow_name": name,
        "removed": result["removed"],
        "versions": result["versions"],
        "files_deferred": result["deferred"],
        "message": f"Workflow '{name}'"
        + (f" version {version}" if version else "")
        + " deleted",
    }


@router.get(
    "/{workflow_name}",
    operation_id="workflow_describe",
    response_model=WorkflowDescribeResponse,
    response_model_exclude_unset=True,
)
async def describe_workflow(
    workflow_name: str,
    version: str | None = Query(
        None, description="One version (ADR-113 D-3); the default when absent"
    ),
    x_user_id: str | None = Header(None),
    x_verified_project_id: str | None = Header(None),
    x_verified_is_admin: str | None = Header(None),
    x_verified_hmac: str | None = Header(None),
):
    """Return declared parameter schema and metadata for a workflow version.

    Owner-scoped (ADR-074 D-8): the caller's own or a system workflow;
    another owner's only for admins. ``?version=`` (or ``name@X``) names a
    version; an unknown one is ``workflows.version_not_found`` listing the
    versions. ``versions`` lists every version, highest first.
    """
    _require_verified_workflow_identity(
        x_user_id, x_verified_project_id, x_verified_is_admin, x_verified_hmac
    )
    resolved = _resolve_visible(
        workflow_name,
        _header_str(x_user_id) or "",
        is_admin=_header_str(x_verified_is_admin) == "true",
        caller_project=_header_str(x_verified_project_id),
        version=version,
    )
    return _describe_workflow_entry(resolved.entry, resolved.versions)


class WorkflowAccessUpdate(BaseModel):
    """ADR-080 access list update (canonical scope grammar)."""

    access: list[str] = Field(
        default_factory=list,
        description=(
            "user:<id> | project:<id> | circle:<proj>/<id> | system; [] = owner/system scopes only"
        ),
    )


def _access_target_owner(
    workflow_name: str, caller: str, owner: str | None, is_admin: bool
) -> str:
    """Whose entries the access update touches: the caller's, or another
    owner's when both requested and admin (typed 403 otherwise)."""
    if not owner or owner == caller:
        return caller
    if not is_admin:
        raise_typed(
            PlatformError.workflows(
                "forbidden", "only an admin may change another owner's access"
            )
        )
    return owner


@router.get("/{workflow_name}/access")
async def get_workflow_access(
    workflow_name: str,
    x_user_id: str | None = Header(None),
    x_verified_project_id: str | None = Header(None),
    x_verified_is_admin: str | None = Header(None),
    x_verified_hmac: str | None = Header(None),
):
    """The workflow's ADR-080 access list (any caller who may run/describe it).
    # auth: verified
    """
    _require_verified_workflow_identity(
        x_user_id, x_verified_project_id, x_verified_is_admin, x_verified_hmac
    )
    caller = _header_str(x_user_id) or ""
    entry = resolve_workflow_for_caller(
        workflow_name,
        caller,
        is_admin=_header_str(x_verified_is_admin) == "true",
        caller_project=_share_project(x_verified_project_id),
    )
    if entry is None:
        raise_typed(
            PlatformError.workflows(
                "not_found", f"Workflow '{workflow_name}' not found"
            )
        )
    return {
        "workflow_name": workflow_name,
        "owner": entry.get("user_id", ""),
        "access": list(entry.get("access") or []),
    }


@router.put("/{workflow_name}/access")
async def put_workflow_access(
    workflow_name: str,
    body: WorkflowAccessUpdate,
    request: Request,
    owner: str | None = Query(None, description="Admin-only: another owner's entries"),
    x_user_id: str | None = Header(None),
    x_verified_project_id: str | None = Header(None),
    x_verified_is_admin: str | None = Header(None),
    x_verified_hmac: str | None = Header(None),
):
    """Replace the access list on the caller's entries of *workflow_name*
    (all versions; owner or admin; audited).

    The list names who beyond the owner may RUN and describe the workflow
    (ADR-080); lifecycle (delete/re-upload) is unchanged. ``system``
    entries are admin-only; entries at ``system`` scope require admin to
    re-scope (the delete rule).
    # auth: verified
    """
    _require_verified_workflow_identity(
        x_user_id, x_verified_project_id, x_verified_is_admin, x_verified_hmac
    )
    caller = _header_str(x_user_id) or ""
    is_admin = _header_str(x_verified_is_admin) == "true"
    target_owner = _access_target_owner(workflow_name, caller, owner, is_admin)
    entries = workflow_access_entries(workflow_name, target_owner)
    if not entries:
        raise_typed(
            PlatformError.workflows(
                "not_found", f"Workflow '{workflow_name}' not found"
            )
        )
    if any(str(e.get("scope", "user")) == "system" for e in entries) and not is_admin:
        raise_typed(
            PlatformError.auth(
                "admin_required", "Only admins may re-scope system workflows"
            )
        )
    guard = resource_caller(
        request,
        user_id=caller,
        project_id=_header_str(x_verified_project_id) or "",
        is_admin=is_admin,
    )
    access = checked_access(body.access, guard, error=PlatformError.workflows)
    updated = set_workflow_access(workflow_name, target_owner, access)
    from .audit_events import emit_audit

    emit_audit(
        "workflow.access_changed",
        project_id=_header_str(x_verified_project_id) or "",
        details={
            "workflow_name": workflow_name,
            "owner": target_owner,
            "access": access,
            "by": caller,
        },
    )
    return {
        "status": "ok",
        "workflow_name": workflow_name,
        "owner": target_owner,
        "access": access,
        "updated": len(updated),
    }


def _check_workflow_quota(project_id: str) -> None:
    """Best-effort governance quota check (no-op when inactive)."""
    try:
        from .governance import check_quota

        check_quota(project_id, "workflows")
    except Exception as exc:
        if hasattr(exc, "status_code"):
            raise
        # governance not active


def _resolved_upload_name(filename: str, workflow_name: str | None) -> str:
    """Validate filename/name form inputs and return the final name."""
    if not filename:
        raise_typed(PlatformError.workflows("bad_request", "Filename required"))
    resolved = workflow_name or Path(filename).stem
    if not resolved:
        raise_typed(PlatformError.workflows("bad_request", "workflow_name is required"))
    refusal = workflow_name_refusal(resolved)
    if refusal:
        raise_typed(PlatformError.workflows("bad_request", refusal))
    return resolved


def _load_extracted_workflow_json(dest: str) -> tuple[str, dict[str, Any]]:
    """Read version + payload from the extracted workflow.json."""
    workflow_json_path = os.path.join(dest, "workflow.json")
    try:
        with open(workflow_json_path, encoding="utf-8") as handle:
            workflow_json = json.load(handle)
    except (OSError, UnicodeError, ValueError, RecursionError) as exc:
        raise_typed(
            PlatformError.workflows(
                "failure", f"Failed to load extracted workflow.json: {exc}"
            ),
            cause=exc,
        )
    return str(workflow_json.get("version", "0.1")), workflow_json


def _register_uploaded_workflow(
    *,
    resolved_workflow_name: str,
    outcome: UploadOutcome,
    resolved_user_id: str,
    workflow_json: dict[str, Any],
    scope: str,
    project_id: str,
    provenance: dict[str, Any] | None = None,
) -> None:
    """Register the uploaded version in the catalog + governance ledger."""
    result = register_workflow(
        workflow_name=resolved_workflow_name,
        version=outcome.version,
        user_id=resolved_user_id,
        source_path=str(outcome.dest),
        workflow_json=workflow_json,
        scope=scope,
        description=workflow_json.get("description", ""),
        source_sha256=outcome.source_sha256,
        provenance=provenance,
    )
    if result.get("status") == "error":
        _typed_handler_error(result)
        raise_typed(
            PlatformError.workflows(
                "failure", str(result.get("message", "Workflow registration failed"))
            ),
        )

    # Governance tracking
    from .governance import record_resource_created

    record_resource_created(
        "workflows",
        resolved_workflow_name,
        resolved_user_id,
        project_id=project_id,
        tier=scope,
    )


def _upload_provenance(raw: str | None) -> dict[str, Any] | None:
    """The upload's ``provenance`` form field (ADR-108 D-6): the source
    commit of the uploaded tree as the client reports it (repo, branch,
    commit, dirty), cleaned and marked ``client_reported``. A missing or
    malformed block is no provenance, never a failed upload."""
    from umrs.knowledge.client_provenance import clean_provenance

    try:
        return clean_provenance(json.loads(raw or "null"))
    except (TypeError, ValueError):
        return None


def _upload_message(workflow_name: str, notice: str | None) -> str:
    message = f"Workflow '{workflow_name}' uploaded and registered"
    return f"{message}; {notice}" if notice else message


def _refuse_upload(outcome: UploadOutcome) -> NoReturn:
    """A typed upload refusal (ADR-113 version codes), else the legacy map."""
    if outcome.code:
        _raise_version_error(WorkflowVersionError(outcome.code, str(outcome.message)))
    _raise_upload_error(outcome.message or "Workflow upload failed")
    raise AssertionError("unreachable")  # _raise_upload_error always raises


def _upload_response(
    workflow_name: str, outcome: UploadOutcome, response: Response
) -> WorkflowUploadResponse:
    if outcome.unchanged:
        # ADR-113 D-2: the same bundle again is a no-op success.
        response.status_code = status.HTTP_200_OK
    return WorkflowUploadResponse(
        status="unchanged" if outcome.unchanged else "ok",
        workflow_name=workflow_name,
        accepted=True,
        source_path=str(outcome.dest),
        message=_upload_message(workflow_name, outcome.message),
        version=outcome.version,
        source_sha256=outcome.source_sha256,
        warnings=list(outcome.warnings),
    )


@router.post(
    "/upload",
    response_model=WorkflowUploadResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def upload_workflow(
    response: Response,
    file: UploadFile = File(...),
    user_id: str | None = Form(None),
    workflow_name: str | None = Form(None),
    scope: str = Form("user"),
    provenance: str | None = Form(None),
    x_user_id: str | None = Header(None),
    x_verified_project_id: str | None = Header(None),
    x_verified_is_admin: str | None = Header(None),
    x_verified_workflow_author: str | None = Header(None),
    x_verified_workflow_author_hmac: str | None = Header(None),
    x_verified_hmac: str | None = Header(None),
):
    """Upload one workflow version (ADR-113 D-1/D-2): ``workflow.json`` must
    carry a SemVer ``version`` (else ``workflows.invalid_version``); the
    version is stored once, immutably — the same bundle again answers 200
    ``unchanged``, other content under that version is 409
    ``workflows.version_exists``. An optional ``provenance`` form field (a
    JSON object: repo, branch, commit, dirty) is kept on the version record
    (ADR-108 D-6); a malformed one is dropped."""
    _require_verified_workflow_identity(
        x_user_id, x_verified_project_id, x_verified_is_admin, x_verified_hmac
    )
    _enforce_workflow_upload_role(
        scope=scope,
        actor=_header_str(x_user_id),
        project_id=_header_str(x_verified_project_id),
        is_admin=_header_str(x_verified_is_admin) == "true",
        presented_author=x_verified_workflow_author,
        presented_author_hmac=x_verified_workflow_author_hmac,
    )
    resolved_user_id = _verified_workflow_user(user_id, x_user_id)

    project_id = x_verified_project_id or ""
    _check_workflow_quota(project_id)
    resolved_workflow_name = _resolved_upload_name(file.filename or "", workflow_name)

    with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as temp_file:
        temp_path = temp_file.name
    await _spool_upload(file, temp_path)

    # D-8: a catalog from before ADR-113 moves to per-version dirs first.
    ensure_catalog_layout()
    outcome = upload_workflow_bundle(
        resolved_user_id, temp_path, resolved_workflow_name
    )
    if not outcome.ok:
        _refuse_upload(outcome)

    _version, workflow_json = _load_extracted_workflow_json(str(outcome.dest))
    _register_uploaded_workflow(
        resolved_workflow_name=resolved_workflow_name,
        outcome=outcome,
        resolved_user_id=resolved_user_id,
        workflow_json=workflow_json,
        scope=scope,
        project_id=project_id,
        provenance=_upload_provenance(provenance),
    )
    from .audit_events import emit_audit

    emit_audit(
        "workflow_upload",
        actor=resolved_user_id,
        project_id=project_id,
        outcome="unchanged" if outcome.unchanged else "success",
        scope=scope,
        details={
            "workflow": resolved_workflow_name,
            "version": outcome.version,
            "source_sha256": outcome.source_sha256,
        },
    )
    return _upload_response(resolved_workflow_name, outcome, response)


def _run_workflow_payload(
    workflow_name: str,
    params: dict[str, Any],
    identity_verified: bool,
    session_header: Any,
    version: str | None = None,
    signed: tuple[str | None, str | None] = (None, None),
    grant_id: str | None = None,
    scope: dict[str, str] | None = None,
    actor: str = HUMAN_ACTOR,
    graph_id: str | None = None,
    approved_by: str | None = None,
) -> dict[str, Any]:
    """The RUN_WORKFLOW payload; a well-formed ``x-r4-session-id`` rides as
    ``_origin_session_id`` so the durable job carries ``spec.origin.session_id``
    (ADR-105 D-5). Absent or malformed: the payload is unchanged. *version*
    is the version the trigger resolved (ADR-113 D-3). *scope* is the
    verified work level of a scoped trigger (ADR-108 D-6), as ``_scope``;
    *actor* is who asks for the run (ADR-118 D-7), as ``_origin_actor``;
    *graph_id* is the graph it names for its outputs, checked by the handler."""
    from ..jobs.job_events import valid_session_id

    payload: dict[str, Any] = {
        "workflow_name": workflow_name,
        "version": version,
        "params": params,
        "_identity_verified": identity_verified,
        "_origin_actor": actor,
    }
    sid = valid_session_id(session_header)
    if sid is not None:
        payload["_origin_session_id"] = sid
    # ADR-112 B2: the signed intent and its signature, checked by the handler
    # (the same rules as a ZMQ RUN_WORKFLOW that carries them).
    payload.update({k: v for k, v in zip(("intent", "signature"), signed) if v})
    if grant_id:  # wave C: the standing grant the trigger names
        payload["grant_id"] = grant_id
    if scope:  # ADR-108 D-6: the handler stamps it on the durable job spec
        payload["_scope"] = dict(scope)
    if graph_id:
        payload["graph_id"] = graph_id
    if approved_by:
        payload["_approved_by"] = approved_by
    return payload


@router.post(
    "/{workflow_name}/trigger",
    operation_id="workflow_run",
    response_model=WorkflowTriggerResponse,
    response_model_exclude_unset=True,
)
# The trigger, plan and commit routes are plain ``def``: they read every
# selected object, so FastAPI runs them in its threadpool.
def trigger_workflow(
    workflow_name: str,
    request: WorkflowTriggerRequest,
    scope_request: Request,
    x_user_id: str | None = Header(None),
    x_verified_project_id: str | None = Header(None),
    x_verified_is_admin: str | None = Header(None),
    x_verified_hmac: str | None = Header(None),
    x_r4_session_id: str | None = Depends(session_id_header),  # either name (U3 S6b)
    origin_actor: str = Depends(caller_actor),
    memberships: frozenset[str] = Depends(get_verified_memberships),
):
    """Start a run. Refused (typed 403 ``workflows.plan_required``) when the
    project requires plan -> commit (ADR-105 D-4); a work level's request
    needs its scope's ``workflow:<name>`` grant (ADR-108 D-3). A trigger that
    carries a signed intent (ADR-112 B2) is not refused ``plan_required``:
    the person's signature over the exact run is the explicit approval a
    plan asks for, and the dispatch admits the intent or refuses it (plan
    §5 B2.0 §10.3, fixer amendment 2026-11-08; a plan cannot carry one).
    # auth: verified
    """
    _require_verified_workflow_identity(
        x_user_id, x_verified_project_id, x_verified_is_admin, x_verified_hmac
    )
    caller = _WorkflowHeaders(
        x_user_id, x_verified_project_id, x_verified_is_admin, x_verified_hmac
    )
    resolved = _resolve_trigger(workflow_name, request, caller, memberships)
    claims = _refuse_unscoped_trigger(scope_request, resolved.name, resolved)
    resolved = replace(resolved, scope=_scope_stamp(claims), actor=origin_actor)
    _refuse_hpc_user_work_trigger(workflow_name, resolved)
    if not resolved.signed[0]:
        _refuse_unplanned_trigger(workflow_name, resolved)
    return _dispatch_trigger(resolved, x_r4_session_id)


@router.post(
    "/{workflow_name}/intent-proposal", operation_id="workflow_intent_proposal"
)
def propose_workflow_intent(
    workflow_name: str,
    request: IntentProposalRequest,
    scope_request: Request,
    x_user_id: str | None = Header(None),
    x_verified_project_id: str | None = Header(None),
    x_verified_is_admin: str | None = Header(None),
    x_verified_hmac: str | None = Header(None),
    memberships: frozenset[str] = Depends(get_verified_memberships),
):
    """The server's proposed intent for a run under your own HPC account
    (ADR-112 B2): ``{intent_b64, intent_id, site_profile_sha256, summary}``.
    Refused ``hpcaccess.intent_invalid`` where the run does not resolve to
    your own account, ``hpcaccess.gate_version`` where your gate or its
    site profile is not current. A plain ``def`` route: the live ``hello``
    and the input hashing block, so FastAPI runs it in its threadpool.
    # auth: verified
    """
    _require_verified_workflow_identity(
        x_user_id, x_verified_project_id, x_verified_is_admin, x_verified_hmac
    )
    caller = _WorkflowHeaders(
        x_user_id, x_verified_project_id, x_verified_is_admin, x_verified_hmac
    )
    resolved = _resolve_trigger(
        workflow_name, request.as_trigger(), caller, memberships
    )
    _refuse_unscoped_trigger(scope_request, resolved.name, resolved)
    # ADR-115 D-7: the intent signs the frozen input manifest too.
    resolved = replace(
        resolved,
        params=selection_api.frozen_params(_selection_workflow(resolved), resolved),
    )
    return _proposal(workflow_name, resolved, request.inputs)


def _proposal(
    workflow_name: str, resolved: _ResolvedTrigger, inputs: Any
) -> dict[str, Any]:
    from ..hpc_accounts.intents import IntentInvalid
    from ..hpc_accounts.site_profile import SiteProfileUnavailable
    from ..server.intent_proposal import GateStale
    from ..server.step_executor import StepExecutionError

    try:
        return _proposal_or_raise(workflow_name, resolved, inputs)
    except IntentInvalid as exc:
        raise_typed(
            PlatformError.hpcaccess("intent_invalid", str(exc), reason=exc.reason),
            cause=exc,
        )
    except (GateStale, SiteProfileUnavailable) as exc:
        reason = getattr(exc, "reason", "site_profile_unavailable")
        raise_typed(
            PlatformError.hpcaccess("gate_version", f"{reason}: {exc}", reason=reason),
            cause=exc,
        )
    except StepExecutionError as exc:
        raise_typed(_proposal_step_error(exc), cause=exc)


def _proposal_step_error(exc: Any) -> PlatformError:
    """A gate that refused or cannot be reached (``gate_refused`` /
    ``not_enrolled``), or a stage plan the run could not have (``intent_invalid``)."""
    from ..server.gated_step_lane import GateFailure

    if isinstance(exc, GateFailure):
        name = "not_enrolled" if exc.name == "not_enrolled" else "gate_refused"
        return PlatformError.hpcaccess(name, exc.message, gate=exc.name)
    return PlatformError.hpcaccess("intent_invalid", exc.message, reason="stage_plan")


def _proposal_or_raise(
    workflow_name: str, resolved: _ResolvedTrigger, inputs: Any
) -> dict[str, Any]:
    from ..hpc_accounts.intents import IntentInvalid
    from ..server.hpc_user_work import is_user_account
    from ..server.intent_proposal import propose

    try:
        source_path, workflow_json, _ = _workflow_run_context(
            workflow_name,
            resolved.user_id,
            source_path=str(resolved.entry.get("source_path") or ""),
        )
    except ValueError as exc:
        raise_typed(PlatformError.workflows("not_found", str(exc)), cause=exc)
    identity = _refuse_hpc_user_work(workflow_json, source_path, resolved)
    if not is_user_account(identity):
        raise IntentInvalid(
            "not_user_account", "this run does not run under your own HPC account"
        )
    return propose(resolved, workflow_json, source_path, identity, inputs)


def _refuse_unscoped_trigger(
    http_request: Request | None, workflow_name: str, resolved: _ResolvedTrigger
) -> Any:
    """A scoped trigger needs ``workflow:<name>`` (or ``workflow:*``).
    Returns the request's verified scope claims (None when unscoped)."""
    if http_request is None:
        return None
    from umrs.api.scope_tokens import require_grant, scope_of

    claims = scope_of(http_request, user=resolved.user_id, project=resolved.project_id)
    require_grant(claims, f"workflow:{workflow_name}")
    return claims


#: The verified scope claims a scoped run records (ADR-108 D-6): the work
#: level's path and the repo/branch/commit it was issued for.
_SCOPE_STAMP_FIELDS = ("path", "repo", "branch", "commit")


def _scope_stamp(claims: Any) -> dict[str, str] | None:
    """The scope a run records: the token's path and its repo, branch and
    commit (the empty ones left out); None for an unscoped trigger."""
    if claims is None:
        return None
    stamp = {key: str(getattr(claims, key, "") or "") for key in _SCOPE_STAMP_FIELDS}
    return {key: value for key, value in stamp.items() if value} or None


def _approved_plan_scope(
    http_request: Request, signed: dict[str, Any], resolved: _ResolvedTrigger
) -> dict[str, Any] | None:
    """Use the plan's signed scope for a human-approved agent commit.

    The approver must not present the agent's work-level token: that token
    would make the request an agent request.  The plan signature binds the
    scope and its expiry cannot outlive that token, while the existing
    revocation store still fails closed.
    """
    scope = signed.get("scope")
    if scope is None:
        return None
    path = scope.get("path") if isinstance(scope, dict) else None
    if not isinstance(path, str) or not path:
        _plan_refusal("plan_mismatch", 403, "the plan scope is invalid")
    from umrs.scopes.store import store_for
    from umrs.scopes.tokens import ScopeError

    try:
        revoked = store_for(http_request.app).is_revoked(
            resolved.user_id, resolved.project_id, path
        )
    except ScopeError as exc:
        raise_typed(PlatformError.scopes(exc.code, str(exc)), cause=exc)
    if revoked:
        _plan_refusal(
            "plan_stale", 403, f"the plan's scope {path} was revoked; plan again"
        )
    return scope


# ---------------------------------------------------------------------------
# Plan -> commit (ADR-105 D-4): a plan is signed, never stored
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _WorkflowHeaders:
    """The gateway-verified identity headers of one workflow request."""

    x_user_id: str | None
    x_verified_project_id: str | None
    x_verified_is_admin: str | None
    x_verified_hmac: str | None

    @property
    def is_admin(self) -> bool:
        return _header_str(self.x_verified_is_admin) == "true"

    def identity_verified(self) -> bool:
        """Wave-6 F1: verified only when presence AND (strict mode) the HMAC
        hold; legacy unsigned paths stay False, so the durable layer never
        uprates a forged tuple into ``gateway_verified`` truth."""
        user, project = (
            _header_str(self.x_user_id),
            _header_str(self.x_verified_project_id),
        )
        if not (user and project):
            return False
        if not _strict_auth_mode():
            return True
        from ._verified_headers import handshake_secret, verified_headers_trusted

        return verified_headers_trusted(
            strict=True,
            secret=handshake_secret(),
            presented_hmac=_header_str(self.x_verified_hmac),
            user_id=user,
            project_id=project,
            is_admin=self.is_admin,
        )


@dataclass(frozen=True)
class _ResolvedTrigger:
    """A trigger's verified caller, parameters and catalog entry."""

    user_id: str
    params: dict[str, Any]
    entry: dict[str, Any]
    is_admin: bool
    identity_verified: bool
    #: ADR-112 B2: the trigger body's signed intent and signature, if any.
    signed: tuple[str | None, str | None] = (None, None)
    #: ADR-112 wave C: the standing grant the trigger names, if any.
    grant_id: str | None = None
    #: ADR-108 D-6: the verified scope of a scoped trigger (path, repo,
    #: branch, commit), stamped on the durable job; None when unscoped.
    scope: dict[str, str] | None = None
    #: ADR-118 D-7: ``agent`` or ``user``; the run's outputs are ingested as theirs.
    actor: str = HUMAN_ACTOR
    #: Plan slice K5: the graph the outputs go to, as the request (an id or a
    #: name) or the plan (the id) gives it; None: the project's default.
    graph_id: str | None = None
    #: ADR-126 D-06: the request's validated companion session, if any.
    origin_session_id: str | None = None
    #: Verified person who approved an agent-originated plan, if one did.
    approved_by: str | None = None
    #: Gate v6: the digest of the plan a commit starts this run from; ``""``
    #: on every other route. A grant run's spec names it for the gate's log.
    plan_digest: str = ""
    #: ADR-139 D-3: the step images that plan signed (``signed.step_images``),
    #: for the run to check what it loads; None on every other route.
    step_images: dict[str, Any] | None = None

    @property
    def name(self) -> str:
        """The workflow's name (never ``name@X``)."""
        return str(self.entry.get("name") or "")

    @property
    def version(self) -> str | None:
        """The resolved version (ADR-113 D-3)."""
        value = self.entry.get("version")
        return None if value in (None, "") else str(value)

    @property
    def project_id(self) -> str:
        """The project the durable job is recorded under (``default`` when
        none), as ``workflow_registry_handler._workflow_project_id``."""
        value = self.params.get("project_id")
        return value.strip() if isinstance(value, str) and value.strip() else "default"

    @property
    def verified_project(self) -> str | None:
        """The run's project when the identity verified (the header project,
        or a declared one checked against the verified memberships), else
        None; never ``default`` (as ``_verified_caller_project``)."""
        if not self.identity_verified or self.project_id == "default":
            return None
        return self.project_id


def _resolve_trigger(
    workflow_name: str,
    request: WorkflowTriggerRequest,
    caller: _WorkflowHeaders,
    memberships: frozenset[str] | None,
) -> _ResolvedTrigger:
    """Identity, project authorization, owner-scoped resolution of the
    version asked for (else the default, ADR-113 D-3) and the full
    parameter-schema validation: the one path trigger, plan and commit share.
    Each route also calls ``_require_verified_workflow_identity`` itself, so
    the H-1 scope guard sees the resolver in the handler."""
    _require_verified_workflow_identity(
        caller.x_user_id,
        caller.x_verified_project_id,
        caller.x_verified_is_admin,
        caller.x_verified_hmac,
    )
    user_id = _verified_workflow_user(request.user_id or "", caller.x_user_id)
    params = _verified_workflow_params(
        request.resolved_params(),
        caller.x_verified_project_id,
        memberships,
        caller.x_verified_is_admin,
    )
    # ADR-074 D-8: owner-scoped, the same resolution the run uses.
    entry = _resolve_visible(
        workflow_name,
        user_id,
        is_admin=caller.is_admin,
        caller_project=_header_str(caller.x_verified_project_id),
        version=request.version,
    ).entry
    try:
        require_code(entry)
    except WorkflowVersionError as exc:
        _raise_version_error(exc)
    schema = _describe_workflow_entry(entry).get("parameter_schema", {})
    _validate_params_against_schema(params, schema)
    return _ResolvedTrigger(
        user_id,
        params,
        entry,
        caller.is_admin,
        caller.identity_verified(),
        (request.intent, request.signature),
        getattr(request, "grant_id", None),
        graph_id=getattr(request, "graph_id", None),
    )


def _plan_digest_field(resolved: _ResolvedTrigger) -> dict[str, Any]:
    """``_plan_digest`` for the run handler when a plan commit set one (gate
    v6), and beside it ``_plan_step_images``, the step images that plan
    signed (ADR-139 D-3); nothing otherwise, so every other payload is
    unchanged. The handler honours both only beside the plan id the digest
    was derived from."""
    if not resolved.plan_digest:
        return {}
    fields: dict[str, Any] = {"_plan_digest": resolved.plan_digest}
    if resolved.step_images:
        fields["_plan_step_images"] = resolved.step_images
    return fields


def _dispatch_trigger(
    resolved: _ResolvedTrigger,
    session_header: Any,
    *,
    idempotency_key: str | None = None,
) -> dict[str, Any]:
    """RUN_WORKFLOW through the registry handler, for exactly the version
    resolved (ADR-113 D-3); a plan commit carries its plan id as the durable
    job's idempotency key."""
    store = get_optional_job_store()
    job_backend = DurableJobCommandBackend(store) if store is not None else None
    payload = json.dumps(
        {
            **_run_workflow_payload(
                resolved.name,
                resolved.params,
                resolved.identity_verified,
                session_header,
                resolved.version,
                resolved.signed,
                resolved.grant_id,
                resolved.scope,
                resolved.actor,
                resolved.graph_id,
                resolved.approved_by,
            ),
            **_plan_digest_field(resolved),
        }
    )
    # Wave-6 F1: the durable trust bridge reflects the verified flag, never
    # hardcoded True.
    if idempotency_key is None:
        raw = handle_workflow_command(
            TaskCmd.RUN_WORKFLOW,
            resolved.user_id,
            payload,
            job_backend=job_backend,
            trusted_identity=resolved.identity_verified,
            caller_is_admin=resolved.is_admin,
        )
        return selection_api.with_digest(_parse_command_response(raw, action="trigger"))
    raw = commit_workflow_run(
        resolved.user_id,
        payload,
        job_backend,
        trusted_identity=resolved.identity_verified,
        caller_is_admin=resolved.is_admin,
        idempotency_key=idempotency_key,
    )
    return selection_api.with_digest(_parse_command_response(raw, action="commit"))


def _plan_refusal(name: str, http_status: int, message: str) -> NoReturn:
    """A typed ``workflows.<name>`` refusal of the plan/commit family."""
    raise_typed(
        PlatformError(
            code=f"workflows.{name}", message=message, http_status=http_status
        )
    )


def _project_plan_policy(project_id: str) -> Any:
    """The project's plan policy over the job store's ``umrs_db`` pool; an
    unreadable policy is a typed 503 (fail closed)."""
    from ..workflow_plans import (
        POLICY_UNAVAILABLE_MESSAGE,
        PlanPolicyUnavailable,
        read_project_plan_policy,
    )

    pool = getattr(get_optional_job_store(), "db_pool", None)
    try:
        return read_project_plan_policy(pool, project_id)
    except PlanPolicyUnavailable:
        # read_project_plan_policy logged the database error; the reply is generic.
        _plan_refusal("policy_unavailable", 503, POLICY_UNAVAILABLE_MESSAGE)


def _refuse_unplanned_trigger(workflow_name: str, resolved: _ResolvedTrigger) -> None:
    """``plan_required`` in a project that asks for a plan. Objects that must
    be verified before they can be planned are queued first (ADR-115 D-7)."""
    from ..workflow_plans import plan_required_message

    project_id = resolved.project_id
    if _project_plan_policy(project_id).require_plan:
        selection_api.verify_before_plan(
            _selection_workflow(resolved), resolved, get_optional_job_store()
        )
        _plan_refusal(
            "plan_required", 403, plan_required_message(project_id, workflow_name)
        )


@dataclass(frozen=True)
class _BudgetTarget:
    """What the budget check reads of the run handler's target."""

    entry: dict[str, Any]
    workflow_json: dict[str, Any]
    source_path: str


def _refuse_over_budget_plan(
    identity: Any,
    resolved: _ResolvedTrigger,
    target: Any,
    params: dict[str, Any],
) -> None:
    """Refuse a plan whose run the dispatch would refuse for the project's
    GPU-hour budget, with the dispatch's own check and its typed answers
    (ADR-139 D-4): a person is not asked to approve a plan that cannot start.
    It admits nothing and reserves nothing; the dispatch checks again, and
    each step's ledger write is the binding one. A run that does not use the
    HPC lane, or runs under the caller's own account (checked from its
    signed intent or grant), is not checked here, as at the dispatch."""
    from ..hpc_accounts.intents import IntentInvalid
    from ..hpc_accounts.usage_ledger import BudgetExceeded, LedgerUnavailable
    from ..server.grant_admission import check_service_run_budget
    from ..server.hpc_user_work import is_user_account

    if identity is None or is_user_account(identity):
        return
    run = {
        "workflow": resolved.name,
        "version": resolved.version or "",
        "project": resolved.verified_project or "",
        "principal": resolved.user_id,
    }
    try:
        check_service_run_budget(target, identity, run, params)
    except (BudgetExceeded, LedgerUnavailable) as exc:
        name = exc.code.split(".", 1)[1]
        raise_typed(PlatformError.hpcaccess(name, str(exc)), cause=exc)
    except IntentInvalid as exc:
        # Resources no partition of the site gives: a refusal, not a crash,
        # audited as the dispatch audits the same code. A budget refusal is
        # not a lane, image or HPC-identity refusal and is not in that stream.
        from ..audit.step_events import emit_step_refusal

        emit_step_refusal(
            reason="intent_invalid",
            stage="plan",
            actor=resolved.user_id,
            project_id=resolved.verified_project,
            workflow_name=resolved.name,
        )
        raise_typed(
            PlatformError.hpcaccess("intent_invalid", str(exc), reason=exc.reason),
            cause=exc,
        )


def _quote_resolved(
    workflow_name: str,
    resolved: _ResolvedTrigger,
    *,
    budget_params: dict[str, Any] | None = None,
) -> _Quoted:
    """The run's quote; a workflow this site cannot run is a typed 409.
    With *budget_params* (a plan: the run's parameters with its frozen
    selection) the project's budget is checked as the dispatch checks it."""
    from ..workflow_plans import quote_workflow

    try:
        source_path, workflow_json, _ = _workflow_run_context(
            workflow_name,
            resolved.user_id,
            source_path=str(resolved.entry.get("source_path") or ""),
        )
    except ValueError as exc:
        raise_typed(PlatformError.workflows("not_found", str(exc)), cause=exc)
    quote = quote_workflow(
        workflow_json,
        source_path,
        run_identity=(resolved.user_id, resolved.verified_project, False),
    )
    if quote.refusal:
        from ..audit.step_events import LANE_UNAVAILABLE, emit_step_refusal

        emit_step_refusal(
            # The run's own reason when the quote names one (an image).
            reason=getattr(quote, "refusal_reason", "") or LANE_UNAVAILABLE,
            stage="plan",
            actor=resolved.user_id,
            project_id=resolved.verified_project,
            workflow_name=resolved.name,
        )
        _plan_refusal("lane_unavailable", 409, quote.refusal)
    identity = _refuse_hpc_user_work(workflow_json, source_path, resolved)
    if budget_params is not None:
        target = _BudgetTarget(resolved.entry, workflow_json, source_path)
        _refuse_over_budget_plan(identity, resolved, target, budget_params)
    from ..server.grant_admission import covering_grant_id
    from ..server.hpc_user_work import is_user_account

    if not is_user_account(identity):
        return _Quoted(_with_delegation(quote, identity, None, own=False), False)
    _refuse_typed_step_on_own_account(quote, resolved)
    run = {
        "workflow": resolved.name,
        "version": resolved.version or "",
        "project": resolved.verified_project or "",
    }
    grant_id = covering_grant_id(identity, run)
    return _Quoted(_with_delegation(quote, identity, grant_id, own=True), True, grant_id)


def _with_delegation(
    quote: Any, identity: Any, grant_id: str | None, *, own: bool
) -> Any:
    """*quote* with the delegation a plan signs (ADR-139 D-3, D-4): the HPC
    identity the run would use and the one standing grant that covers it
    now (None: no grant, several, or a run that takes none). None for a run
    that does not use the site's HPC lane.

    ``account`` is the Slurm account the run is charged to (under the
    person's own account the project link's), which the plan's top-level
    ``account``, the site's default, does not say. Each value is read by
    name, so an identity that lacks one signs None for it.

    ``login`` is signed only for a run under the caller's *own* account: the
    plan is returned to whoever asked for it, an agent included, and the
    site's service login is the site's to know, not a caller's."""
    if identity is None:
        return quote
    delegation = {
        "site": getattr(identity, "site", None),
        "mode": getattr(identity, "mode", None),
        "login": getattr(identity, "login", None) if own else None,
        "account": getattr(identity, "slurm_account", None),
        "grant_id": grant_id,
    }
    return replace(quote, delegation=delegation)


def _refuse_typed_step_on_own_account(quote: Any, resolved: _ResolvedTrigger) -> None:
    """A step with typed resources cannot run under the caller's own HPC
    account yet: the signed intent carries no topology, so the person's gate
    would start one node (ADR-139 D-3, D-4). Refused here, when planned and
    again at commit, before the person is asked to sign an intent for a run
    the step lane refuses when it starts
    (``step_topology_lane.refuse_gated``, which stays the last check)."""
    typed = quote.step_topology
    if not typed:
        return
    from ..audit.step_events import LANE_UNAVAILABLE, emit_step_refusal

    emit_step_refusal(
        reason=LANE_UNAVAILABLE,
        stage="plan",
        actor=resolved.user_id,
        project_id=resolved.verified_project,
        workflow_name=resolved.name,
    )
    steps = ", ".join(sorted(typed))
    _plan_refusal(
        "lane_unavailable",
        409,
        f"step {steps} asks for typed resources (node_count, gpus_per_node, "
        "ranks, launcher), and this site runs the workflow under your own "
        "account there, where they are not carried through your gate yet; "
        "nothing was planned",
    )


@dataclass(frozen=True)
class _Quoted:
    """A run's quote, and whether it needs a signed intent (ADR-112 B2: it
    runs under the caller's own HPC account; a commit cannot start it)."""

    quote: Any
    requires_intent: bool
    #: Wave C (plan §6 C/D.0 C4): the one standing grant that covers the run.
    grant_id: str | None = None


def _refuse_hpc_user_work(
    workflow_json: dict[str, Any], source_path: str, resolved: _ResolvedTrigger
) -> Any:
    """Typed 403 ``hpcaccess.*`` when the run would use this site's HPC lane
    and the site's ``hpc_access`` does not admit the caller's verified
    project (ADR-112 A.3.4). Uses the verified project, never the claimed
    ``params.project_id``; the admin bit is the caller's user record, the
    same source the runner reads, so an admitted run is not refused later.
    Returns the lane's identity (None: the run does not use the HPC lane);
    a ``user_account`` one needs a signed intent (B2, checked at dispatch)."""
    from ..orchestrator.hpc_identity import HpcAccessRefused, platform_error
    from ..server.hpc_user_work import workflow_user_work_identity

    try:
        return workflow_user_work_identity(
            workflow_json,
            source_path,
            user_id=resolved.user_id,
            project_id=resolved.verified_project,
        )
    except HpcAccessRefused as refused:
        from ..audit.step_events import emit_step_refusal

        emit_step_refusal(
            reason=refused.reason,
            stage="plan",
            actor=resolved.user_id,
            project_id=resolved.verified_project,
            workflow_name=resolved.name,
        )
        raise_typed(platform_error(refused), cause=refused)


def _refuse_hpc_user_work_trigger(
    workflow_name: str, resolved: _ResolvedTrigger
) -> None:
    """:func:`_refuse_hpc_user_work` for a trigger, before it is accepted. A
    workflow that does not load is left to the dispatch, which reports it."""
    try:
        source_path, workflow_json, _ = _workflow_run_context(
            workflow_name,
            resolved.user_id,
            source_path=str(resolved.entry.get("source_path") or ""),
        )
    except ValueError:
        return
    _refuse_hpc_user_work(workflow_json, source_path, resolved)


_PLATFORM_PARAM_KEYS = ("input_files", "project_id")


def _selection_workflow(resolved: _ResolvedTrigger) -> dict[str, Any]:
    """The resolved version's workflow.json, for its ``selection`` block."""
    return _read_entry_workflow_json(resolved.entry)


def _plan_fields(
    resolved: _ResolvedTrigger, quote: Any, manifest: dict[str, Any] | None = None
) -> dict[str, Any]:
    """The values a plan signs (``workflow_plans.SIGNED_FIELDS`` minus
    ``expires_at``): the resolved version and the digest of its files
    (ADR-113 D-4), and the digest of the input *manifest* the server froze
    for the run's selection (ADR-115 D-7; None when it selects nothing)."""
    params = resolved.params
    return {
        "project_id": resolved.project_id,
        "user_id": resolved.user_id,
        "origin_actor": resolved.actor,
        "origin_session_id": resolved.origin_session_id,
        "workflow_name": resolved.name,
        "version": resolved.entry.get("version"),
        "source_sha256": resolved.entry.get("source_sha256"),
        "parameters": {
            k: v for k, v in params.items() if k not in _PLATFORM_PARAM_KEYS
        },
        "input_files": params.get("input_files"),
        "input_manifest_digest": selection_api.digest(manifest),
        "graph_id": resolved.graph_id,
        "lane": quote.lane,
        "partition": quote.partition,
        "account": quote.account,
        "gpu_steps": quote.gpu_steps,
        "max_wall_seconds": quote.max_wall_seconds,
        "max_gpu_hours": quote.max_gpu_hours,
        "step_topology": quote.step_topology,
        "delegation": quote.delegation,
        "step_images": quote.step_images,
    }


def _with_plan_graph(resolved: _ResolvedTrigger) -> _ResolvedTrigger:
    """*resolved* with the id of the graph it names, checked as the run
    handler checks it: a plan signs the graph itself, not its name."""
    try:
        graph_id = admitted_run_graph(
            getattr(get_optional_job_store(), "db_pool", None),
            resolved.graph_id,
            user_id=resolved.user_id,
            project_id=resolved.verified_project,
        )
    except RunGraphRefused as refused:
        selection_api.raise_graph_refusal(refused)
    return replace(resolved, graph_id=graph_id)


def _plan_quota(user_id: str) -> dict[str, Any]:
    """The caller's agent units (reported; a workflow run is not one)."""
    from .agent_quota import agent_max_processes, count_active_agent_units

    pool = getattr(get_optional_job_store(), "db_pool", None)
    try:
        active: int | None = count_active_agent_units(pool, user_id=user_id)
    except Exception:  # a report, never a refusal
        logger.warning("agent unit count failed for %s", user_id, exc_info=True)
        active = None
    return {"active_units": active, "max_units": agent_max_processes()}


@router.post(
    "/{workflow_name}/plan",
    operation_id="workflow_plan",
    response_model=WorkflowPlanResponse,
    response_model_exclude_unset=True,
)
def plan_workflow(
    workflow_name: str,
    request: WorkflowPlanRequest,
    scope_request: Request,
    x_user_id: str | None = Header(None),
    x_verified_project_id: str | None = Header(None),
    x_verified_is_admin: str | None = Header(None),
    x_verified_hmac: str | None = Header(None),
    memberships: frozenset[str] = Depends(get_verified_memberships),
    x_r4_session_id: str | None = Depends(session_id_header),  # either name (U3 S6b)
    origin_actor: str = Depends(caller_actor),
):
    """Resolve and sign a run plan (ADR-105 D-4). The same identity,
    authorization, resolution, parameter validation and scope check as
    trigger; nothing is written (no job, no catalog change). Commit before
    ``expires_at``.
    # auth: verified
    """
    from ..workflow_plans import sign_plan

    _require_verified_workflow_identity(
        x_user_id, x_verified_project_id, x_verified_is_admin, x_verified_hmac
    )
    caller = _WorkflowHeaders(
        x_user_id, x_verified_project_id, x_verified_is_admin, x_verified_hmac
    )
    resolved = _resolve_trigger(
        workflow_name, request.as_trigger(), caller, memberships
    )
    claims = _refuse_unscoped_trigger(scope_request, resolved.name, resolved)
    from ..jobs.job_events import valid_session_id

    resolved = replace(
        resolved,
        actor=origin_actor,
        origin_session_id=valid_session_id(x_r4_session_id),
        scope=_scope_stamp(claims),
    )
    resolved = _with_plan_graph(resolved)
    manifest = selection_api.frozen_manifest(_selection_workflow(resolved), resolved)
    # The dispatch counts a chunked selection's runs from the frozen manifest.
    budget_params = {
        **resolved.params,
        selection_api.selection.RESERVED_PARAM: manifest,
    }
    quoted = _quote_resolved(workflow_name, resolved, budget_params=budget_params)
    quote = selection_api.batch_quote(quoted, manifest)
    policy = _project_plan_policy(resolved.project_id)
    plan_fields = _plan_fields(resolved, quote, manifest)
    if resolved.scope is not None:
        plan_fields["scope"] = resolved.scope
    signed, digest, plan_id = sign_plan(
        plan_fields, not_after=claims.exp if claims is not None else None
    )
    return {
        "status": "ok",
        "plan_id": plan_id,
        "digest": digest,
        "expires_at": signed["expires_at"],
        "signed": signed,
        "workflow_name": resolved.name,
        "version": signed["version"],
        "source_sha256": signed["source_sha256"],
        # ADR-115 D-7: the exact objects the run is pinned to (server-read).
        "input_manifest_digest": signed["input_manifest_digest"],
        "input_manifest": manifest,
        "steps": [step.to_dict() for step in quote.steps],
        # The endpoints the run would start (a listing, not a price).
        "endpoints": list(quote.endpoints),
        "lane": quote.lane,
        "partition": quote.partition,
        "account": quote.account,
        "gpu_steps": quote.gpu_steps,
        "max_wall_seconds": quote.max_wall_seconds,
        "max_gpu_hours": signed["max_gpu_hours"],
        "quota": _plan_quota(resolved.user_id),
        "auto_commit_max_gpu_hours": policy.auto_commit_max_gpu_hours,
        "require_plan": policy.require_plan,
        "auto_commit_allowed": policy.auto_commit_allows(quote.max_gpu_hours),
        "requires_intent": quoted.requires_intent,
        "grant_id": quoted.grant_id,
    }


def _verified_plan(workflow_name: str, body: WorkflowCommitRequest) -> dict[str, Any]:
    """The signed dict once its digest, expiry and workflow hold."""
    from ..workflow_plans import plan_expired, verify_plan

    signed = body.signed
    if not verify_plan(signed, body.digest):
        _plan_refusal("plan_invalid", 403, "plan signature does not verify")
    if plan_expired(signed):
        _plan_refusal(
            "plan_expired",
            409,
            f"plan expired at {signed.get('expires_at')}; plan again",
        )
    if signed.get("workflow_name") != split_version_ref(workflow_name)[0]:
        _plan_refusal("plan_mismatch", 403, "the plan was made for another workflow")
    return signed


def _verify_plan_attribution(
    signed: dict[str, Any], origin_actor: str, origin_session_id: str | None
) -> None:
    """Compare request attribution after the caller and scope are re-resolved.

    A pre-attribution envelope remains usable only by a human with no session.
    It must never become an agent-authority or session-bearing plan merely
    because the commit request carries those headers.
    """
    if "origin_actor" not in signed and "origin_session_id" not in signed:
        if origin_actor != HUMAN_ACTOR or origin_session_id is not None:
            _plan_refusal(
                "plan_mismatch",
                403,
                "an unsigned-attribution plan requires a human without a session",
            )
        return
    elif (
        ("origin_actor" in signed) != ("origin_session_id" in signed)
        or signed.get("origin_actor") != origin_actor
        or signed.get("origin_session_id") != origin_session_id
    ):
        _plan_refusal(
            "plan_mismatch", 403, "the plan was made for another actor or session"
        )


def _trigger_from_plan(signed: dict[str, Any]) -> WorkflowTriggerRequest:
    """The trigger request a plan was made from (its signed inputs, for the
    version it signed: a newer upload meanwhile does not change it)."""
    parameters = dict(signed.get("parameters") or {})
    if signed.get("input_files") is not None:
        parameters["input_files"] = signed["input_files"]
    project = signed.get("project_id")
    version = signed.get("version")
    return WorkflowTriggerRequest(
        user_id=signed.get("user_id") or None,
        parameters=parameters,
        project_id=None if project in (None, "", "default") else project,
        version=str(version) if version not in (None, "") else None,
        graph_id=signed.get("graph_id") or None,
    )


def _refuse_foreign_plan(signed: dict[str, Any], resolved: _ResolvedTrigger) -> None:
    if signed.get("user_id") != resolved.user_id:
        _plan_refusal("plan_mismatch", 403, "the plan was made for another user")
    if signed.get("project_id") != resolved.project_id:
        _plan_refusal("plan_mismatch", 403, "the plan was made for another project")


def _plan_has_run(project_id: str, plan_id: str) -> bool:
    """Whether a durable job already carries *plan_id* as its idempotency
    key in the project: the plan was committed before."""
    finder = getattr(get_optional_job_store(), "get_job_by_idempotency_key", None)
    return finder is not None and finder(project_id, plan_id) is not None


#: Signed values that may differ at a repeated commit of a plan that already
#: has its run: they describe what the first commit used, not that run.
_REPLAY_EXEMPT = frozenset({"delegation", "step_images"})


def _refuse_stale_plan(
    signed: dict[str, Any], fresh: dict[str, Any], project_id: str, plan_id: str
) -> None:
    """``plan_stale`` naming the signed values that resolve differently now.

    The delegation alone does not refuse a plan that already has its run
    (ADR-139 D-4: a repeated commit of a consumed plan id answers the
    original job): a grant ends or is replaced after the run started, and
    the commit below starts nothing for that plan id. The run handler then
    answers as it always did: the run when its grant still admits it, else
    that admission's refusal; another grant is never that run.

    The step images are treated the same (ADR-105 D-4): the site's digest
    file is rewritten when an image is rolled, which changes nothing about
    a run that already started, so a repeated commit still answers it. A
    first commit after the rewrite stays stale."""
    from ..workflow_plans import stale_fields

    changed = stale_fields(signed, fresh)
    replayable = bool(changed) and set(changed) <= _REPLAY_EXEMPT
    if replayable and _plan_has_run(project_id, plan_id):
        return
    if changed:
        _plan_refusal(
            "plan_stale",
            409,
            f"the plan no longer matches ({', '.join(changed)} changed); plan again",
        )


def _signed_step_images(signed: dict[str, Any]) -> dict[str, Any] | None:
    """The step images the verified plan signed, for its run (ADR-139 D-3):
    the staged lane refuses a step whose loaded image is not the signed one.
    None for a plan signed before the field, whose run checks as before."""
    images = signed.get("step_images")
    return images if isinstance(images, dict) and images else None


def _bind_signed_grant(
    resolved: _ResolvedTrigger, signed: dict[str, Any], plan_id: str
) -> _ResolvedTrigger:
    """*resolved* naming the grant the plan signed, for a plan's first commit.

    The stale check and the run handler's grant admission read the grant
    store separately. Without the name the handler takes whichever single
    grant covers the run at its own read, so a grant swapped in between
    would start the run under a grant the plan never named (ADR-139 D-4).
    With it the handler admits that grant or refuses.

    A plan that already has its run names none: the handler then answers
    the replay as it did before the delegation was signed. So does a plan
    that signed no grant (none covered it, or it was signed before the
    field); the handler's own choice is all there is for it."""
    grant_id = (signed.get("delegation") or {}).get("grant_id")
    if not grant_id or _plan_has_run(resolved.project_id, plan_id):
        return resolved
    return replace(resolved, grant_id=str(grant_id))


def _refuse_auto_commit(project_id: str, max_gpu_hours: float) -> None:
    """Fail closed: an ``auto`` commit needs a threshold the quote is within."""
    policy = _project_plan_policy(project_id)
    if policy.auto_commit_allows(max_gpu_hours):
        return
    limit = policy.auto_commit_max_gpu_hours
    threshold = "no auto-commit threshold" if limit is None else f"threshold {limit:g}"
    _plan_refusal(
        "auto_commit_refused",
        403,
        (
            f"auto commit refused: project '{project_id}' has {threshold} GPU hours; "
            f"this plan's max_gpu_hours is {max_gpu_hours:g}"
        ),
    )


@router.post(
    "/{workflow_name}/commit",
    operation_id="workflow_commit",
    response_model=WorkflowCommitResponse,
    response_model_exclude_unset=True,
)
def commit_workflow(
    workflow_name: str,
    request: WorkflowCommitRequest,
    scope_request: Request,
    x_user_id: str | None = Header(None),
    x_verified_project_id: str | None = Header(None),
    x_verified_is_admin: str | None = Header(None),
    x_verified_hmac: str | None = Header(None),
    x_r4_session_id: str | None = Depends(session_id_header),  # either name (U3 S6b)
    origin_actor: str = Depends(caller_actor),
    memberships: frozenset[str] = Depends(get_verified_memberships),
):
    """Start the run a plan describes (ADR-105 D-4): verify the signature,
    expiry, caller and work level (as trigger does), re-resolve (a changed
    target is ``plan_stale``), check ``auto`` against the project's threshold,
    then trigger with the plan id as the idempotency key: a second commit
    answers the run already started.
    The project's ``require_plan`` does not apply here.
    # auth: verified
    """
    _require_verified_workflow_identity(
        x_user_id, x_verified_project_id, x_verified_is_admin, x_verified_hmac
    )
    caller = _WorkflowHeaders(
        x_user_id, x_verified_project_id, x_verified_is_admin, x_verified_hmac
    )
    from ..jobs.job_events import valid_session_id

    origin_session_id = valid_session_id(x_r4_session_id)
    signed = _verified_plan(workflow_name, request)
    resolved = _resolve_trigger(
        workflow_name, _trigger_from_plan(signed), caller, memberships
    )
    resolved = replace(
        resolved, actor=origin_actor, origin_session_id=origin_session_id
    )
    _refuse_foreign_plan(signed, resolved)
    claims = _refuse_unscoped_trigger(scope_request, resolved.name, resolved)
    if signed.get("origin_actor") != AGENT_ACTOR or request.approval is None:
        _verify_plan_attribution(signed, origin_actor, origin_session_id)
    approved_by = verify_plan_approval(
        signed,
        request.digest,
        request.approval,
        auto=request.auto,
        http_request=scope_request,
        approver=x_user_id or "",
        family="workflows",
    )
    scope = _scope_stamp(claims)
    if approved_by is not None:
        scope = _approved_plan_scope(scope_request, signed, resolved)
        origin_actor = str(signed["origin_actor"])
        origin_session_id = signed.get("origin_session_id")
        resolved = replace(
            resolved, actor=origin_actor, origin_session_id=origin_session_id
        )
    if signed.get("scope") != scope:
        _plan_refusal("plan_mismatch", 403, "the plan was made for another scope")
    workflow_json = _selection_workflow(resolved)
    manifest = selection_api.frozen_manifest(
        workflow_json, resolved, queue_in=get_optional_job_store()
    )
    quoted = _quote_resolved(workflow_name, resolved)
    quote = selection_api.batch_quote(quoted, manifest)
    from ..workflow_plans import plan_id_for

    plan_id = plan_id_for(request.digest)
    fresh = _plan_fields(resolved, quote, manifest)
    _refuse_stale_plan(signed, fresh, resolved.project_id, plan_id)
    # The run handler freezes the selection once more: bind it to the plan.
    resolved = replace(
        _bind_signed_grant(resolved, signed, plan_id),
        params=selection_api.pinned_params(workflow_json, resolved, signed),
        scope=scope,
        actor=origin_actor,
        origin_session_id=origin_session_id,
        approved_by=approved_by,
        plan_digest=request.digest,
        step_images=_signed_step_images(signed),
    )
    if request.auto:
        _refuse_auto_commit(resolved.project_id, quote.max_gpu_hours)
    if get_optional_job_store() is None:
        _plan_refusal(
            "commit_unavailable", 503, "a plan commit needs the durable job store"
        )
    payload = _dispatch_trigger(resolved, origin_session_id, idempotency_key=plan_id)
    payload["plan_id"] = plan_id
    return payload


# ---------------------------------------------------------------------------
# Execution status / results / cancel
# ---------------------------------------------------------------------------


@router.get(
    "/executions/{execution_id}",
    operation_id="workflow_status",
    response_model=WorkflowExecutionResponse,
    response_model_exclude_unset=True,
)
async def get_execution_status(
    execution_id: str,
    identity: CallerIdentity = Depends(get_caller_identity),
):
    """Return workflow execution status, backed by durable job state when present."""
    store = get_optional_job_store()
    record, job = resolve_execution_context(execution_id, store=store)
    enforce_http_execution_access(
        identity,
        record=record,
        job=job,
        execution_id=execution_id,
    )
    if record is not None:
        linked_job = _get_job_for_record(store, record) if job is None else job
        execution = _execution_payload(record, linked_job)
        execution = with_chunks(execution, store, linked_job)
        # Slice 5a: the run's serving status (the status routes only).
        # Registry and release-store reads: off the event loop.
        execution["serving"] = await asyncio.to_thread(safe_serving, record, linked_job)
        # ADR-139 D-5: how far a cancel of the run got, as the cancel answer.
        execution = _with_cancel_state(execution, _run_cancel_state(record))
        return {"status": "ok", "execution": execution}
    execution = _execution_payload_from_job(job)
    execution["serving"] = job_only_serving()
    # ADR-115 S8: a chunked selection's parent shows its chunks.
    execution = with_chunks(execution, store, job)
    return {"status": "ok", "execution": execution}


@router.get(
    "/executions/{execution_id}/errors",
    operation_id="workflow_errors",
    response_model=WorkflowErrorsResponse,
    summary="Get bounded workflow execution errors",
    description=(
        "Workflow and failed-step error records from the in-process execution "
        "registry, with the same caller and execution ACL as workflow status."
    ),
)
def get_workflow_execution_errors(
    execution_id: str,
    tail: int = Query(50, ge=1, description="Maximum number of error records"),
    identity: CallerIdentity = Depends(get_caller_identity),
) -> WorkflowErrorsResponse:
    """HTTPS counterpart of WORKFLOW_ERRORS; never reads durable job logs."""
    record, execution = _diagnostic_execution(execution_id, identity)
    error_logs = execution_error_logs(record, tail=tail) if record is not None else []
    return WorkflowErrorsResponse(
        status="ok",
        execution=execution,
        error_logs=error_logs,
        count=len(error_logs),
    )


def _diagnostic_execution(execution_id: str, identity: CallerIdentity):
    """Resolve and authorize diagnostics exactly as execution status does."""
    record, job = resolve_execution_context(
        execution_id, store=get_optional_job_store()
    )
    enforce_http_execution_access(
        identity, record=record, job=job, execution_id=execution_id
    )
    execution = record.to_dict() if record is not None else _execution_payload_from_job(job)
    return record, execution


def _diagnostic_log(timestamp, level: str, source: str, message: str) -> dict[str, Any]:
    return {
        "timestamp": _iso_utc(timestamp),
        "level": level,
        "source": source,
        "message": message,
    }


def _workflow_diagnostic_logs(record) -> list[dict[str, Any]]:
    entries = [
        _diagnostic_log(
            record.submitted_at,
            "INFO",
            "workflow",
            f"Workflow '{record.workflow_name}' submitted",
        )
    ]
    if record.started_at:
        entries.append(
            _diagnostic_log(
                record.started_at, "INFO", "workflow", "Workflow execution started"
            )
        )
    if record.finished_at:
        entries.append(
            _diagnostic_log(
                record.finished_at,
                "INFO" if record.status == "succeeded" else "ERROR",
                "workflow",
                f"Workflow finished with status '{record.status}'",
            )
        )
    return entries


def _step_diagnostic_logs(step_name: str, step) -> list[dict[str, Any]]:
    entries = []
    if step.started_at:
        entries.append(
            _diagnostic_log(
                step.started_at,
                "INFO",
                f"step:{step_name}",
                f"Step '{step_name}' started",
            )
        )
    if step.finished_at:
        entries.append(
            _diagnostic_log(
                step.finished_at,
                "ERROR" if step.status == "failed" else "INFO",
                f"step:{step_name}",
                f"Step '{step_name}' {step.status}"
                + (f": {step.error}" if step.error else ""),
            )
        )
    return entries


def _execution_diagnostic_logs(record, tail: int) -> list[dict[str, Any]]:
    entries = _workflow_diagnostic_logs(record)
    for step_name, step in record.steps.items():
        entries.extend(_step_diagnostic_logs(step_name, step))
    entries.sort(key=lambda entry: entry.get("timestamp", ""))
    return entries[-tail:]


@router.get(
    "/executions/{execution_id}/logs",
    operation_id="workflow_logs",
    response_model=WorkflowLogsResponse,
    response_model_exclude_unset=True,
    summary="Get bounded workflow execution logs",
    description=(
        "Workflow lifecycle and step events from the in-process execution "
        "registry, with the same caller and execution ACL as workflow status."
    ),
)
def get_workflow_execution_logs(
    execution_id: str,
    tail: int = Query(200, ge=1, description="Maximum number of log records"),
    identity: CallerIdentity = Depends(get_caller_identity),
) -> WorkflowLogsResponse:
    """HTTPS counterpart of WORKFLOW_LOGS; never reads durable job logs."""
    record, execution = _diagnostic_execution(execution_id, identity)
    logs = _execution_diagnostic_logs(record, tail) if record is not None else []
    return WorkflowLogsResponse(
        status="ok", execution=execution, logs=logs, count=len(logs)
    )


@router.get(
    "/executions/{execution_id}/results",
    operation_id="workflow_results",
    response_model=WorkflowResultsResponse,
    response_model_exclude_unset=True,
)
async def get_execution_results(
    execution_id: str,
    identity: CallerIdentity = Depends(get_caller_identity),
):
    """Return the structured outputs of a finished execution.

    For unfinished executions, returns the partial results gathered so
    far (so clients can render progressive UIs without retrying).
    ``workflow_version`` and ``source_sha256`` name what the run pinned
    (ADR-113 D-4).
    """
    from ..server.workflow_runner import list_artifacts

    store = get_optional_job_store()
    record, job = resolve_execution_context(execution_id, store=store)
    enforce_http_execution_access(
        identity,
        record=record,
        job=job,
        execution_id=execution_id,
    )
    if record is None:
        execution = _execution_payload_from_job(job)
        return {
            "status": "ok",
            "execution_id": execution_id,
            "execution_status": execution["status"],
            "progress": execution["progress"],
            "error": execution["error"],
            "workflow_version": execution.get("workflow_version"),
            "source_sha256": execution.get("source_sha256"),
            "results": {"steps": {}, "final": None},
            "artifacts": [],
            "durable_job_id": job.job_id,
            "durable_job": execution["durable_job"],
        }

    linked_job = _get_job_for_record(store, record) if job is None else job
    execution = _execution_payload(record, linked_job)

    artifacts = [
        {"key": key, "size_bytes": size} for key, size in list_artifacts(record)
    ]
    return {
        "status": "ok",
        "execution_id": record.execution_id,
        "execution_status": execution["status"],
        "progress": execution["progress"],
        "error": execution["error"],
        "workflow_version": execution.get("workflow_version"),
        "source_sha256": execution.get("source_sha256"),
        "results": {
            "steps": record.results.get("steps", {}),
            "final": record.results.get("final"),
        },
        "artifacts": artifacts,
        "durable_job_id": execution.get("durable_job_id"),
        "durable_job": execution.get("durable_job"),
    }


# ── ADR-115 D-4 (slice MB-S2b): the run's declared outputs ─────────────────


class ExecutionOutput(BaseModel):
    """One object a step declared in ``output_keys``."""

    step: str
    bucket: str
    key: str
    #: The ``object_provenance`` row (else the legacy record) for objects in
    #: the run's own bucket pair; None for any other bucket.
    provenance: dict[str, Any] | None = None
    #: Verified playable copies of this output, from this run's outputs only.
    playback_candidates: list[dict[str, str]] = Field(default_factory=list)


class ExecutionOutputsResponse(BaseModel):
    """``GET …/executions/{execution_id}/outputs``."""

    status: str = "ok"
    execution_id: str
    execution_status: str | None = None
    #: ``run_record``: the live run's ``results.steps[*].output_keys``;
    #: ``provenance``: the run's record is gone (a server restart), so its
    #: ``step_output`` rows answer (objects staged steps stored; an
    #: in-process step that wrote no row is not listed).
    outputs_source: str = "run_record"
    outputs: list[ExecutionOutput] = Field(default_factory=list)


def _output_ref(raw: Any, default_bucket: str) -> tuple[str, str] | None:
    """``(bucket, key)`` of one declared output: ``s3://b/k`` names its
    bucket, a bare key lives in the run's ``-output`` bucket."""
    text = str(raw or "").strip()
    if text.startswith("s3://"):
        bucket, _, key = text[len("s3://") :].partition("/")
        return (bucket, key) if bucket and key else None
    key = text.lstrip("/")
    return (default_bucket, key) if key else None


def _step_outputs(
    step: str, body: Any, default_bucket: str, seen: set[tuple[str, str]]
) -> list[ExecutionOutput]:
    keys = body.get("output_keys") if isinstance(body, dict) else None
    found: list[ExecutionOutput] = []
    for raw in keys or []:
        ref = _output_ref(raw, default_bucket)
        if ref is not None and ref not in seen:
            seen.add(ref)
            found.append(ExecutionOutput(step=str(step), bucket=ref[0], key=ref[1]))
    return found


def _run_buckets(params: Any) -> tuple[str, str]:
    bucket = str((params or {}).get("bucket") or "wf-runner")
    return bucket, f"{bucket}-output"


def _step_bodies(record: Any) -> dict[str, Any]:
    """Each step's ``{"output_keys": ...}``: ``results.steps``, then the
    progress entry of a finished step that is not in it. The runner fills
    ``results.steps`` at the end of a run and never for a cancelled one."""
    bodies = dict((record.results or {}).get("steps") or {})
    for name, step in dict(getattr(record, "steps", None) or {}).items():
        bodies.setdefault(name, step.extra)
    return bodies


def declared_outputs(record: Any) -> list[ExecutionOutput]:
    """The union of the steps' ``output_keys`` in step order, each object
    once (the first step that declared it). Nothing is listed or HEAD-ed in
    the store: the run's own record says what it wrote."""
    _input, output = _run_buckets(record.params)
    seen: set[tuple[str, str]] = set()
    outputs: list[ExecutionOutput] = []
    for step, body in _step_bodies(record).items():
        outputs.extend(_step_outputs(step, body, output, seen))
    return outputs


def _joined_provenance(
    pool: Any, record: Any, outputs: list[ExecutionOutput]
) -> list[ExecutionOutput]:
    """Provenance for the outputs in the run's own bucket pair, one SELECT.
    A step that named a foreign bucket gets none: this route never reports
    rows for a bucket the run does not own."""
    from ..data_catalog.provenance import lookup_many_best_effort

    own = set(_run_buckets(record.params))
    refs = [(o.bucket, o.key, "") for o in outputs if o.bucket in own]
    found = lookup_many_best_effort(pool, refs)
    return _with_playback_candidates(
        [
            o.model_copy(update={"provenance": found[(o.bucket, o.key)].as_dict()})
            if (o.bucket, o.key) in found
            else o
            for o in outputs
        ]
    )


def _output_provenance(output: ExecutionOutput) -> dict[str, Any]:
    return output.provenance or {}


def _original_playback_candidate(output: ExecutionOutput) -> list[dict[str, str]]:
    provenance = _output_provenance(output)
    content_type = provenance.get("content_type")
    if (
        provenance.get("sha256_state") == "verified"
        and isinstance(content_type, str)
        and content_type.startswith("video/")
        and not provenance.get("derivative_of")
    ):
        return [{"bucket": output.bucket, "key": output.key, "kind": "original"}]
    return []


def _with_playback_candidates(outputs: list[ExecutionOutput]) -> list[ExecutionOutput]:
    """Attach verified originals and derivatives from the run's output rows."""
    candidates: dict[str, list[dict[str, str]]] = {}
    for output in outputs:
        provenance = _output_provenance(output)
        derivative_of = provenance.get("derivative_of")
        if derivative_of and provenance.get("sha256_state") == "verified":
            candidates.setdefault(str(derivative_of), []).append(
                {"bucket": output.bucket, "key": output.key, "kind": "derivative"}
            )

    result = []
    for output in outputs:
        provenance = _output_provenance(output)
        source_sha256 = str(provenance.get("sha256") or "")
        original = _original_playback_candidate(output)
        playable = [
            candidate
            for candidate in candidates.get(source_sha256, [])
            if (candidate["bucket"], candidate["key"]) != (output.bucket, output.key)
        ]
        result.append(
            output.model_copy(update={"playback_candidates": original + playable})
        )
    return result


def outputs_from_rows(pool: Any, job: Any) -> list[ExecutionOutput]:
    """The outputs of a run whose in-memory record is gone (a server
    restart empties the registry; every converge restarts the front): the
    ``step_output`` rows its staged steps wrote, for its own bucket pair
    only, one SELECT (review MB-S2b, 2026-11-27)."""
    from ..data_catalog.provenance import rows_of_execution_best_effort

    spec = getattr(job, "spec", None) or {}
    execution_id = str(spec.get("execution_id") or "")
    if not execution_id:
        return []
    rows = rows_of_execution_best_effort(
        pool, execution_id, list(_run_buckets(spec.get("params")))
    )
    return _with_playback_candidates(
        [
            ExecutionOutput(
                step=str(row.step or ""),
                bucket=row.bucket,
                key=row.key,
                provenance=row.as_dict(),
            )
            for row in rows
        ]
    )


def _provenance_pool(request: Request) -> Any:
    from ..data_catalog.provenance import provenance_pool

    return getattr(request.app.state, "umrs_db_pool", None) or provenance_pool()


@router.get(
    "/executions/{execution_id}/outputs",
    response_model=ExecutionOutputsResponse,
    summary="The objects a run declared, joined to their provenance (ADR-115 D-4)",
)
async def get_execution_outputs(
    execution_id: str,
    request: Request,
    identity: CallerIdentity = Depends(get_caller_identity),
) -> ExecutionOutputsResponse:
    """The union of the run's step ``output_keys`` (a running or cancelled
    run: those of its finished steps) with each object's provenance (sha256, state, origin). The client never guesses a
    ``runs/<id>/`` prefix. Visibility is the execution's (the same rule as
    ``/results``): another project's run is 403. A run known only as a
    durable job (its record lost to a restart) answers from its
    ``step_output`` provenance rows (``outputs_source: provenance``).
    # auth: edge-auth(nginx)
    """
    store = get_optional_job_store()
    record, job = resolve_execution_context(execution_id, store=store)
    enforce_http_execution_access(
        identity, record=record, job=job, execution_id=execution_id
    )
    if record is None:
        return ExecutionOutputsResponse(
            execution_id=execution_id,
            execution_status=_execution_payload_from_job(job)["status"],
            outputs_source="provenance",
            outputs=await asyncio.to_thread(
                outputs_from_rows, _provenance_pool(request), job
            ),
        )
    linked_job = _get_job_for_record(store, record) if job is None else job
    outputs = await asyncio.to_thread(
        _joined_provenance, _provenance_pool(request), record, declared_outputs(record)
    )
    return ExecutionOutputsResponse(
        execution_id=record.execution_id,
        execution_status=_execution_payload(record, linked_job)["status"],
        outputs=outputs,
    )


def _note_cancel_request(record: Any, requester: Any) -> None:
    """Keep the first cancel request of a run that has not ended on its
    *record*; the runner copies it into the cancel records of the step jobs
    the lane cancels because of it."""
    from ..jobs.cancel_record import opened

    if record is None or record.is_terminal():
        return
    if record.cancel_request is None:
        record.cancel_request = opened(requester)


def _job_to_cancel(job: Any) -> str | None:
    """The id of the run's durable *job* when a cancel can still end it."""
    if job is None or job.status == JobStatus.CANCELLED:
        return None
    return str(job.job_id)


def _record_job_cancel(store: Any, job_id: str | None, requester: Any) -> str | None:
    """Keep the cancel record of the run's durable job *job_id* (one that was
    not cancelled before this request) when it is cancelled now; its state,
    None when there is no such job or it cannot be read."""
    from ..jobs.cancel_record import least_advanced
    from ..jobs.hpc_script_cancel import stop_and_record

    if job_id is None:
        return None
    try:
        job = store.get_job(job_id)
    except Exception:  # the answer then names no state rather than a guess
        logger.warning("cancel record of job %s not kept", job_id, exc_info=True)
        return None
    if job.status != JobStatus.CANCELLED:
        return None
    stopped = stop_and_record(store, [job], requester=requester)
    return least_advanced(r["state"] for r in stopped.records)


def _step_job_cancel_state(job: dict[str, Any]) -> str | None:
    """Where the cancel of one recorded step job stands; None for a job that
    had ended before any cancel, or whose workdir the lane removed without a
    job id (nothing was submitted). A job without an id whose workdir is
    kept may have been queued by an sbatch of unknown outcome: it counts as
    only requested."""
    from ..jobs.cancel_record import CANCEL_KEY, REQUESTED
    from ..shared.slurm_accounting import TERMINAL_STATES

    cancel = job.get(CANCEL_KEY)
    if isinstance(cancel, dict):
        return cancel.get("state")
    if not job.get("job_id"):
        return None if job.get("cleaned") else REQUESTED
    return None if job.get("state") in TERMINAL_STATES else REQUESTED


def _run_cancel_state(record: Any) -> str | None:
    """Where the cancel of a run stands at answer time (ADR-139 D-5); None
    when the run had ended before the request. A run whose runner has not
    stopped yet is only requested; one that stopped is as far as the least
    advanced of its step jobs, and cancelled when none of them is left on a
    scheduler."""
    from ..jobs.cancel_record import CANCELLED, REQUESTED, least_advanced
    from ..server.step_reaper import JOBS_KEY

    if not record.cancel_requested:
        return None
    if not record.is_terminal():
        return REQUESTED
    steps = record.to_dict()["steps"]
    jobs = [j for step in steps for j in (step["extra"].get(JOBS_KEY) or {}).values()]
    state = least_advanced(_step_job_cancel_state(job) for job in jobs)
    return state or (CANCELLED if record.status == "cancelled" else None)


def _with_cancel_state(execution: dict[str, Any], state: str | None) -> dict[str, Any]:
    return execution if state is None else {**execution, "cancel_state": state}


@router.post(
    "/executions/{execution_id}/cancel",
    operation_id="workflow_cancel",
    response_model=WorkflowExecutionResponse,
    response_model_exclude_unset=True,
)
async def cancel_execution(
    execution_id: str,
    request: Request = None,  # type: ignore[assignment]  # absent in direct calls
    identity: CallerIdentity = Depends(get_caller_identity),
):
    """Request cancellation of a workflow execution. The answer means the
    cancel was requested; ``execution.cancel_state`` says how far it is."""
    from ..jobs.cancel_record import cancel_requester
    from ..jobs.workflow_run import cancel_workflow_execution
    from ..server.step_reaper import durable_job_store

    # The sidecar's job store, else the durable runtime's (peer review F2).
    store = durable_job_store()
    record, job = resolve_execution_context(execution_id, store=store)
    enforce_http_execution_access(
        identity,
        record=record,
        job=job,
        execution_id=execution_id,
    )

    linked_job = job
    if record is not None and linked_job is None:
        linked_job = _get_job_for_record(store, record)
    requester = cancel_requester(
        getattr(identity, "user_id", None), getattr(request, "headers", None)
    )
    _note_cancel_request(record, requester)
    to_cancel = _job_to_cancel(linked_job)
    # The durable job, then the registry record whatever the lookup above
    # found: a dispatch may have registered it since (peer review F2).
    cancelled_record = await asyncio.to_thread(
        cancel_workflow_execution, execution_id, store=store, job=linked_job
    )
    job_state = await asyncio.to_thread(
        _record_job_cancel, store, to_cancel, requester
    )
    if cancelled_record is not None:
        record = cancelled_record

    if record is not None:
        execution = _execution_payload(record, linked_job)
        return {
            "status": "ok",
            "execution": _with_cancel_state(execution, _run_cancel_state(record)),
        }
    execution = _execution_payload_from_job(linked_job)
    return {"status": "ok", "execution": _with_cancel_state(execution, job_state)}


# ---------------------------------------------------------------------------
# Manual gate approval (W5)
# ---------------------------------------------------------------------------


def _gate_state_for(record: Any, step_name: str) -> str:
    """Classify a step's gate state for approve-route validation."""
    step = record.steps.get(step_name)
    if step is None:
        return "unknown_step"
    if record.gate_decisions.get(step_name) is not None:
        return "already_decided"
    if step.status != "waiting_approval":
        return "not_waiting"
    return "waiting"


def _reject_gate_decision(state: str, execution_id: str, step_name: str) -> None:
    """Raise the HTTP error matching a non-waiting gate state."""
    if state == "unknown_step":
        raise_typed(
            PlatformError.workflows(
                "not_found",
                (f"Step '{step_name}' is not part of execution '{execution_id}'"),
            )
        )
    detail = (
        f"Step '{step_name}' in execution '{execution_id}' already has a "
        "recorded gate decision"
        if state == "already_decided"
        else (
            f"Step '{step_name}' in execution '{execution_id}' is not "
            "waiting for approval"
        )
    )
    raise_typed(PlatformError.workflows("conflict", detail))


@router.post("/executions/{execution_id}/steps/{step_name}/approve")
async def approve_execution_gate(
    execution_id: str,
    step_name: str,
    request: GateDecisionRequest,
    http_request: Request,
    identity: CallerIdentity = Depends(get_caller_identity),
):
    """W5: approve or reject a waiting manual-gate step. A person decides:
    an agent's request is refused (403), and the verified caller is recorded.

    Releases the parked worker thread; the decision lands in the
    execution's ``results.gate_audit`` trail (durable via the record's
    persist hook). Non-waiting steps return 409 with the reason.
    """
    from ..server.workflow_execution_registry import get_execution_registry

    require_person(http_request, PlatformError.workflows, "answering a workflow gate")
    store = get_optional_job_store()
    record, job = resolve_execution_context(execution_id, store=store)
    enforce_http_execution_access(
        identity,
        record=record,
        job=job,
        execution_id=execution_id,
    )
    if record is None:
        raise_typed(
            PlatformError.workflows(
                "not_found",
                (
                    f"Execution '{execution_id}' is not tracked by the in-process registry"
                ),
            )
        )

    gate_state = _gate_state_for(record, step_name)
    if gate_state != "waiting":
        _reject_gate_decision(gate_state, execution_id, step_name)

    registry = get_execution_registry()
    approver = identity.user_id or "anonymous"
    updated = registry.resolve_approval(
        execution_id,
        step_name,
        approved=request.approved,
        approver=approver,
        comment=request.comment,
    )
    if updated is None:
        raise_typed(
            PlatformError.workflows(
                "not_found",
                f"Execution '{execution_id}' is not tracked by the registry",
            )
        )

    linked_job = _get_job_for_record(store, record) if job is None else job

    # ADR-034 Phase 2: conserve the HITL verdict (best-effort, never blocks).
    try:
        from umrs.a2l.recorder import get_recorder

        await get_recorder().record_decision(
            decided_by=approver,
            decision="gate_approved" if request.approved else "gate_rejected",
            rationale=request.comment or "",
            job_id=getattr(linked_job, "job_id", "") if linked_job else "",
            payload={
                "kind": "gate_verdict",
                "execution_id": execution_id,
                "step_name": step_name,
                "workflow_name": getattr(record, "workflow_name", ""),
            },
        )
    except Exception:
        logger.warning("a2l gate decision conservation failed", exc_info=True)

    return {"status": "ok", "execution": _execution_payload(updated, linked_job)}


# ADR-128 D-3 (step B4): GET /executions/{execution_id}/manifest, the run's
# results as references, derived on read (``workflow_run_manifest``).
from .workflow_run_manifest import register as _register_manifest_route

_register_manifest_route(router)

# ADR-141 slice 4 (gate v6): POST /{workflow_name}/build/plan, /proposal and
# /commit, a typed native build under the person's own account.
from .workflow_builds import register as _register_build_routes

_register_build_routes(router)

# ADR-141 slice 5 (D-6): POST /{workflow_name}/build/sweep/plan and /commit,
# several toolchain variants of one build planned and committed together, and
# GET /{workflow_name}/build/sweeps[/{sweep_id}], their record and table.
from .workflow_build_sweeps import register as _register_sweep_routes

_register_sweep_routes(router)
