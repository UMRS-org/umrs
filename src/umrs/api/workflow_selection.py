"""The HTTP side of a workflow's selection (ADR-115 D-7, slice S4).

The rules live in :mod:`umrs.server.workflow_selection`; the run handler
applies them to every run. This module is what the plan, commit and
intent-proposal routes add: the manifest a plan shows and signs, the
binding of a commit to that signed digest, and the typed
``selection.<name>`` errors (``x-platform-error-code``).
"""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any, NoReturn

from fastapi import HTTPException
from umrs_protocol.errors import ERROR_CODE_HEADER, SELECTION_ERRORS

from ..knowledge.run_graph import RunGraphRefused
from ..server import workflow_batch
from ..server import workflow_selection as selection
from ..server.selection_verify import queue_verification
from .typed_errors import PlatformError, raise_typed


def _raise_verifying(code: str, message: str, verification: dict[str, Any]) -> NoReturn:
    """The refusal that names the verification jobs: they ride in the error's
    ``details`` (``error_responses``), with ``Retry-After`` when a retry helps."""
    headers = {ERROR_CODE_HEADER: code}
    if verification["retryable"]:
        headers["Retry-After"] = str(verification["retry_after_seconds"])
    raise HTTPException(
        status_code=SELECTION_ERRORS[code],
        detail={"message": message, **verification},
        headers=headers,
    )


def raise_refusal(refused: selection.SelectionRefused) -> NoReturn:
    """A selection refusal as its typed HTTP error."""
    if refused.verification:
        _raise_verifying(refused.code, str(refused), refused.verification)
    raise_typed(
        PlatformError(
            code=refused.code, message=str(refused), http_status=refused.http_status
        ),
        cause=refused,
    )


def raise_graph_refusal(refused: RunGraphRefused) -> NoReturn:
    """The refusal of the graph a run names as its typed HTTP error."""
    name = refused.code.split(".", 1)[1]
    raise_typed(PlatformError.workflows(name, str(refused)), cause=refused)


def raise_handler_refusal(code: Any, data: dict[str, Any]) -> None:
    """The run handler's ``selection.*`` error JSON as its typed HTTP error;
    returns for any other code."""
    if not isinstance(code, str) or code not in SELECTION_ERRORS:
        return
    if data.get("verification"):
        _raise_verifying(code, str(data.get("message")), data["verification"])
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


def frozen_manifest(
    workflow_json: Any, resolved: Any, *, queue_in: Any = None
) -> dict[str, Any] | None:
    """The input manifest the resolved trigger selects, read by the server
    now; None when it selects nothing. Refusals are typed HTTP errors.

    A plan writes nothing (ADR-105 D-4). A commit passes its job store as
    *queue_in*: objects that are not verified yet are queued for
    verification, as the run handler does for a trigger."""
    try:
        frozen = selection.frozen_for(workflow_json, resolved.params, _reader(resolved))
    except selection.SelectionRefused as refused:
        if queue_in is not None:
            refused = _queued(refused, resolved, queue_in)
        raise_refusal(refused)
    return None if frozen is None else frozen[2]


def _queued(refused: Any, resolved: Any, store: Any) -> Any:
    """The refusal once its objects are queued. Raises the refusal of the
    graph the run names, which queues nothing."""
    found = queue_verification(
        refused,
        store,
        owner=resolved.user_id,
        project=resolved.verified_project,
        graph_id=resolved.graph_id,
    )
    if isinstance(found, RunGraphRefused):
        raise_graph_refusal(found)
    return found


def verify_before_plan(workflow_json: Any, resolved: Any, store: Any) -> None:
    """For a trigger its project refuses ``plan_required``: raises
    ``selection.input_verifying`` when the selection had objects to verify
    (``input_unverified`` when that failed too often), and returns otherwise. Such a project's plan needs verified objects and
    writes nothing, so without this nothing would queue them."""
    from ..server.step_executor import StepExecutionError

    try:
        selection.frozen_for(workflow_json, resolved.params, _reader(resolved))
    except selection.SelectionRefused as refused:
        found = _queued(refused, resolved, store)
        if found.verification:
            raise_refusal(found)
    except StepExecutionError:  # the store cannot be read: plan_required stands
        return


def frozen_params(workflow_json: Any, resolved: Any) -> dict[str, Any]:
    """The parameters the run would execute with (manifest included): what
    a signed intent covers, so the trigger that carries it must freeze the
    same objects."""
    try:
        params = selection.admit(workflow_json, resolved.params, _reader(resolved))
    except selection.SelectionRefused as refused:
        raise_refusal(refused)
    raise_own_account_batch(params)
    return params


def raise_own_account_batch(params: dict[str, Any]) -> None:
    """The typed refusal of a chunked selection under the caller's own HPC
    account (ADR-115 S8): an intent or a grant covers one exact run."""
    refused = workflow_batch.refuse_own_account(params)
    if refused is not None:
        body = json.loads(refused)
        raise_handler_refusal(body["code"], body)


def batch_quote(quoted: Any, manifest: dict[str, Any] | None) -> Any:
    """The quote of the whole selection: a chunked one runs the workflow
    once per chunk, so the bounds a plan signs, and the auto-commit threshold
    reads, are those of every chunk together. Refused under the caller's own
    HPC account."""
    params = {selection.RESERVED_PARAM: manifest}
    if quoted.requires_intent:
        raise_own_account_batch(params)
    return replace(quoted.quote, runs=max(1, selection.chunk_count(params)))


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
    "batch_quote",
    "digest",
    "frozen_manifest",
    "frozen_params",
    "pinned_params",
    "raise_graph_refusal",
    "raise_handler_refusal",
    "raise_own_account_batch",
    "raise_refusal",
    "verify_before_plan",
    "with_digest",
]
