"""Script models over HTTPS: register one, find one, ask for its workflow."""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import quote

from umrs.client.errors import PASSING_FAILURES, UMRSError, checked, send
from umrs.client.http_reply import data_reply
from umrs.client.transport import GatewayTransport
from umrs.shared.model_ids import id_form_refusal

_MODELS = "/umrs/models"
_PAGE = 1000
#: The rule of the server for a model that can run: its name becomes a part of
#: a workflow name (``umrs.model_registry.script_workflow``).
MODEL_NAME_RE = re.compile(r"[A-Za-z0-9._-]{1,122}")


def check_name(name: str) -> str:
    """Refuse a name that could not run, before any file is sent."""
    if not MODEL_NAME_RE.fullmatch(name) or not name.strip("."):
        raise UMRSError(
            f"The model name {name[:80]!r} cannot be used: it needs 1 to 122 "
            "letters, digits, '.', '_' or '-'",
            code="model_name_invalid",
        )
    check_not_an_id(name)
    return name


def check_not_an_id(name: str) -> None:
    """Refuse a name of the id form (``umrs.shared.model_ids``)."""
    refusal = id_form_refusal(name)
    if refusal:
        raise UMRSError(refusal, code="model_name_invalid")


def stage(
    transport: GatewayTransport,
    *,
    huggingface_id: str,
    name: str,
    scope: str,
    model_type: str,
    project_id: str | None,
    description: str | None,
    serving_profile: dict[str, Any] | None,
) -> dict[str, Any]:
    """Ask the server to stage a repository as one durable model-download job."""
    body = {
        "huggingface_id": huggingface_id,
        "name": name,
        "scope": scope,
        "model_type": model_type,
        "project_id": project_id,
        "description": description,
        "serving_profile": serving_profile,
    }
    result = transport.request("POST", f"{_MODELS}/stage", json_body=body)
    return data_reply(result, "job_id")


def register(transport: GatewayTransport, entry: dict[str, Any]) -> dict[str, Any]:
    """Add *entry* to the model catalog; returns the stored entry."""
    name = entry["name"]
    body = {key: value for key, value in entry.items() if value is not None}
    result = send(lambda: transport.request("POST", _MODELS, json_body=body))
    try:
        return checked(result, "model_id", f"Could not register {name!r}")
    except UMRSError as exc:
        if exc.code == "models.conflict":
            # Without the scope the command takes a model of the same name in
            # the user's own scope.
            command = f"umrs model delete {name} --scope {entry['scope']}"
            exc.add_hint(f"To replace it, first run `{command}`")
        raise


def certify(
    transport: GatewayTransport, model_id: str, evidence: dict[str, Any]
) -> dict[str, Any]:
    """Record externally obtained certification evidence exactly once."""
    path = f"{_MODELS}/{quote(model_id, safe='')}/certifications"
    result = transport.request("POST", path, json_body=evidence)
    return data_reply(result, "cert_id")


def get_certification(
    transport: GatewayTransport, model_id: str, cert_id: str
) -> dict[str, Any]:
    """Read one certification belonging to a model visible to the caller."""
    path = (
        f"{_MODELS}/{quote(model_id, safe='')}/certifications/"
        f"{quote(cert_id, safe='')}"
    )
    result = transport.request("GET", path)
    return data_reply(result, "cert_id")


def list_certifications(
    transport: GatewayTransport,
    model_id: str,
    *,
    limit: int = 100,
    offset: int = 0,
    active_only: bool = False,
    launcher_fingerprint: str | None = None,
) -> dict[str, Any]:
    """Read one page of certification history, optionally only active evidence."""
    try:
        resolved_id = find(transport, model_id)
    except UMRSError as exc:
        return {
            "status": "error",
            "message": exc.message,
            "code": exc.code,
            "http_status": exc.http_status,
            "request_id": exc.request_id,
        }
    path = f"{_MODELS}/{quote(resolved_id, safe='')}/certifications"
    params: dict[str, Any] = {"limit": limit, "offset": offset}
    if active_only:
        params["active_only"] = "true"
    if launcher_fingerprint is not None:
        params["launcher_fingerprint"] = launcher_fingerprint
    result = transport.request("GET", path, params=params)
    if result.ok and isinstance(result.body, list):
        return {"status": "ok", "certifications": result.body}
    return data_reply(result, "certifications")


def invalidate_certification(
    transport: GatewayTransport, model_id: str, cert_id: str, reason: str
) -> dict[str, Any]:
    """Invalidate one certification once, after checking the required reason."""
    if not reason.strip():
        return {
            "status": "error",
            "message": "The invalidation reason must not be empty or whitespace-only.",
            "code": "invalidation_reason_required",
            "http_status": None,
            "request_id": None,
        }
    path = (
        f"{_MODELS}/{quote(model_id, safe='')}/certifications/"
        f"{quote(cert_id, safe='')}/invalidate"
    )
    result = transport.request("POST", path, json_body={"reason": reason})
    return data_reply(result, "cert_id")


def _science_models(transport: GatewayTransport) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    while True:
        params = {"model_type": "science", "limit": _PAGE, "offset": len(rows)}
        result = send(
            lambda params=params: transport.request("GET", _MODELS, params=params),
            passing=PASSING_FAILURES,
        )
        page = checked(result, "models", "Could not list the models")
        rows.extend(page["models"])
        if not page["models"] or len(rows) >= int(page.get("total") or 0):
            return rows


def find(transport: GatewayTransport, name: str) -> str:
    """The id of the script model *name*, which may also be the id itself."""
    found = [
        row
        for row in _science_models(transport)
        if name in (row.get("model_id"), row.get("name"))
    ]
    if not found:
        raise UMRSError(
            f"You have no script model {name!r}. `umrs model list` shows the models",
            code="model_not_found",
        )
    if len(found) > 1:
        listed = ", ".join(f"{row['model_id']} ({row.get('scope')})" for row in found)
        raise UMRSError(
            f"More than one script model has the name {name!r}. Use an id: {listed}",
            code="model_ambiguous",
        )
    return str(found[0]["model_id"])


def info(transport: GatewayTransport, model_id: str) -> dict[str, Any]:
    """Read one model by its exact id through the gateway."""
    path = f"{_MODELS}/{quote(model_id, safe='')}"
    result = transport.request("GET", path)
    reply = data_reply(result, "model_id")
    if not result.ok or "model_id" not in reply or reply.get("status") == "error":
        return reply
    # The model response has its own status; keep it distinct from the CLI's.
    return {
        "status": "ok",
        **{key: value for key, value in reply.items() if key != "status"},
        "model_status": reply["status"],
    }


def workflow_of(transport: GatewayTransport, name: str) -> str:
    """The workflow of the model *name* as ``<workflow>@<version>``.

    The server makes it, or finds it again. Start exactly this version: the
    highest one can belong to another state of the model.
    """
    path = f"{_MODELS}/{quote(find(transport, name), safe='')}/workflow"
    result = send(lambda: transport.request("POST", path), passing=PASSING_FAILURES)
    reply = checked(result, "version", f"Could not prepare the model {name!r}")
    return f"{reply['workflow_name']}@{reply['version']}"
