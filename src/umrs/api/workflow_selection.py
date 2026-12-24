"""The HTTP side of a workflow's selection (ADR-115 D-7, slice S4).

The rules live in :mod:`umrs.server.workflow_selection`; the run handler
applies them to every run. This module is what the plan, commit and
intent-proposal routes add: the manifest a plan shows and signs, the
binding of a commit to that signed digest, and the typed
``selection.<name>`` errors (``x-platform-error-code``).
"""

from __future__ import annotations

from typing import Any, NoReturn

from umrs_protocol.errors import SELECTION_ERRORS

from ..server import workflow_selection as selection
from .typed_errors import PlatformError, raise_typed


def raise_refusal(refused: selection.SelectionRefused) -> NoReturn:
    """A selection refusal as its typed HTTP error."""
    raise_typed(
        PlatformError(
            code=refused.code, message=str(refused), http_status=refused.http_status
        ),
        cause=refused,
    )


def raise_handler_refusal(code: Any, data: dict[str, Any]) -> None:
    """The run handler's ``selection.*`` error JSON as its typed HTTP error;
    returns for any other code."""
    if not isinstance(code, str) or code not in SELECTION_ERRORS:
        return
    raise_typed(
        PlatformError(
            code=code,
            message=str(data.get("message") or code),
            http_status=SELECTION_ERRORS[code],
        )
    )


def _reader(resolved: Any) -> Any:
    return lambda: selection.store_reader(
        resolved.user_id, resolved.verified_project, resolved.params
    )


def frozen_manifest(workflow_json: Any, resolved: Any) -> dict[str, Any] | None:
    """The input manifest the resolved trigger selects, read by the server
    now; None when it selects nothing. Refusals are typed HTTP errors."""
    try:
        frozen = selection.frozen_for(workflow_json, resolved.params, _reader(resolved))
    except selection.SelectionRefused as refused:
        raise_refusal(refused)
    return None if frozen is None else frozen[2]


def frozen_params(workflow_json: Any, resolved: Any) -> dict[str, Any]:
    """The parameters the run would execute with (manifest included): what
    a signed intent covers, so the trigger that carries it must freeze the
    same objects."""
    try:
        return selection.admit(workflow_json, resolved.params, _reader(resolved))
    except selection.SelectionRefused as refused:
        raise_refusal(refused)


def digest(manifest: dict[str, Any] | None) -> str | None:
    """The manifest's digest (None: nothing selected)."""
    return None if manifest is None else str(manifest["digest"])


def pinned_params(
    workflow_json: Any, resolved: Any, signed: dict[str, Any]
) -> dict[str, Any]:
    """The commit's parameters, their selection bound to the digest the
    plan signed: the run handler freezes the objects once more and refuses
    ``selection.digest_mismatch`` when that is not the signed manifest."""
    return selection.pinned(
        workflow_json, resolved.params, signed.get("input_manifest_digest")
    )


def with_digest(answer: dict[str, Any]) -> dict[str, Any]:
    """A run's answer with ``input_manifest_digest`` beside its params."""
    found = selection.digest_of(answer.get("params"))
    if found is not None:
        answer["input_manifest_digest"] = found
    return answer


__all__ = [
    "digest",
    "frozen_manifest",
    "frozen_params",
    "pinned_params",
    "raise_handler_refusal",
    "raise_refusal",
    "with_digest",
]
