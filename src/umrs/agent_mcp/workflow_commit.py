"""Human-only CLI commit of a saved, standalone ``workflow_plan`` result.

This module does not add an MCP tool or approval store. The interactive TTY is a
local process boundary, not human authentication; only UMRS can verify the HMAC
and authorize admission of the returned plan.
"""

from __future__ import annotations

import json
import math
import re
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, TextIO
from urllib.parse import quote

from jsonschema import Draft202012Validator, SchemaError

from .config import resolve_config
from .http import GatewayTransport, HTTPResult
from .operations import load_contract

MAX_PLAN_FILE_BYTES = 1_048_576
_ENVELOPE_KEYS = frozenset(
    {"ok", "http_status", "platform_error_code", "request_id", "result"}
)
_BASELINE_SIGNED_FIELDS = (
    "project_id",
    "user_id",
    "workflow_name",
    "version",
    "source_sha256",
    "parameters",
    "input_files",
    "lane",
    "partition",
    "account",
    "gpu_steps",
    "max_wall_seconds",
    "max_gpu_hours",
    "expires_at",
)
_DIGEST_RE = re.compile(r"[0-9a-f]{64}")


class PlanCommitError(ValueError):
    """A typed local refusal raised before any gateway request."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class SavedPlan:
    """The validated parts of an otherwise unverified saved plan envelope."""

    signed: dict[str, Any]
    digest: str
    plan_id: str
    requires_intent: bool
    grant_id: str | None
    expires_at: datetime
    steps: list[Any]
    request_id: str | None
    commit_path: str


def _refuse(code: str, message: str) -> None:
    raise PlanCommitError(code, message)


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            _refuse("duplicate_json_key", f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _nonfinite_constant(value: str) -> None:
    _refuse("nonfinite_json", f"non-finite JSON number {value!r} is not accepted")


def _require_finite_json(value: Any) -> None:
    pending = [value]
    while pending:
        current = pending.pop()
        if isinstance(current, float) and not math.isfinite(current):
            _refuse("nonfinite_json", "non-finite JSON numbers are not accepted")
        if isinstance(current, dict):
            pending.extend(current.values())
        elif isinstance(current, list):
            pending.extend(current)


def _read_json_object(path: Path) -> dict[str, Any]:
    try:
        with path.open("rb") as source:
            raw = source.read(MAX_PLAN_FILE_BYTES + 1)
    except OSError as exc:
        raise PlanCommitError("plan_file_unreadable", str(exc)) from exc
    if len(raw) > MAX_PLAN_FILE_BYTES:
        _refuse("plan_file_too_large", f"plan file exceeds {MAX_PLAN_FILE_BYTES} bytes")
    try:
        text = raw.decode("utf-8")
        value = json.loads(
            text, object_pairs_hook=_unique_object, parse_constant=_nonfinite_constant
        )
        _require_finite_json(value)
    except PlanCommitError:
        raise
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise PlanCommitError("invalid_plan_json", f"invalid plan JSON: {exc}") from exc
    if not isinstance(value, dict):
        _refuse("invalid_plan_envelope", "the plan file must contain one JSON object")
    return value


def _envelope_result(envelope: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
    valid_header = (
        set(envelope) == _ENVELOPE_KEYS
        and envelope["ok"] is True
        and type(envelope["http_status"]) is int
        and envelope["http_status"] == 200
        and envelope["platform_error_code"] is None
    )
    if not valid_header:
        _refuse(
            "invalid_plan_envelope",
            "expected only ok=true, http_status=200, platform_error_code=null, "
            "request_id and result from structured_content",
        )
    request_id = envelope["request_id"]
    if request_id is not None and not isinstance(request_id, str):
        _refuse("invalid_plan_envelope", "request_id must be a string or null")
    result = envelope["result"]
    if not isinstance(result, dict):
        _refuse("invalid_plan_envelope", "result must be a WorkflowPlanResponse object")
    return result, request_id


def _validate_response_schema(result: dict[str, Any]) -> None:
    _, openapi = load_contract()
    schema = {
        "$ref": "#/components/schemas/WorkflowPlanResponse",
        "components": openapi.get("components", {}),
    }
    try:
        validator = Draft202012Validator(schema)
        validator.check_schema(schema)
        errors = sorted(
            validator.iter_errors(result), key=lambda error: error.json_path
        )
    except SchemaError as exc:
        raise PlanCommitError("invalid_plan_schema", exc.message) from exc
    if errors:
        details = "; ".join(
            f"{error.json_path} failed {error.validator}" for error in errors[:3]
        )
        _refuse(
            "invalid_plan_response",
            f"WorkflowPlanResponse validation failed: {details}",
        )


def _signed_expiry(signed: dict[str, Any]) -> datetime:
    raw = signed.get("expires_at")
    try:
        normalized = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
        expires_at = datetime.fromisoformat(normalized)
    except ValueError:
        expires_at = None
    if (
        expires_at is None
        or expires_at.tzinfo is None
        or expires_at.utcoffset() is None
    ):
        _refuse(
            "invalid_plan_response", "signed.expires_at must be timezone-aware ISO-8601"
        )
    return expires_at


def _require_signed_baseline(signed: dict[str, Any]) -> None:
    missing = [name for name in _BASELINE_SIGNED_FIELDS if name not in signed]
    if missing:
        _refuse(
            "invalid_plan_response",
            f"signed is missing required baseline fields: {', '.join(missing)}",
        )


def _reject_grants(result: dict[str, Any], signed: dict[str, Any]) -> None:
    for location, container in (("result", result), ("signed", signed)):
        if container.get("grant_id") is not None:
            _refuse(
                "plan_grant_forbidden",
                f"{location}.grant_id is not allowed in the generic CLI; "
                "use the trusted ADR-112 grant flow",
            )


def _reject_contradictions(result: dict[str, Any], signed: dict[str, Any]) -> None:
    for name in _BASELINE_SIGNED_FIELDS:
        if name in result and result[name] != signed[name]:
            _refuse("plan_contradiction", f"result.{name} contradicts signed.{name}")


def _commit_path(workflow_name: str) -> str:
    if workflow_name in {".", ".."}:
        _refuse(
            "invalid_plan_response", "signed.workflow_name is not a valid path value"
        )
    return f"/umrs/workflows/{quote(workflow_name, safe='')}/commit"


def _validated_workflow_name(
    result: dict[str, Any], signed: dict[str, Any], digest: Any
) -> str:
    workflow_name = signed.get("workflow_name")
    if result["status"] != "ok":
        _refuse("invalid_plan_response", "result.status must be 'ok'")
    if not isinstance(workflow_name, str):
        _refuse("invalid_plan_response", "signed.workflow_name must be a string")
    if not workflow_name.strip():
        _refuse("invalid_plan_response", "signed.workflow_name must not be empty")
    if not isinstance(digest, str) or _DIGEST_RE.fullmatch(digest) is None:
        _refuse(
            "invalid_plan_response",
            "digest must be 64 lowercase hexadecimal characters",
        )
    if result["plan_id"] != f"plan-{digest[:24]}":
        _refuse("invalid_plan_response", "plan_id must be 'plan-' plus digest[:24]")
    return workflow_name


def load_saved_plan(path: str | Path) -> SavedPlan:
    """Validate the exact saved structured-content envelope without verifying HMAC."""
    envelope = _read_json_object(Path(path))
    result, request_id = _envelope_result(envelope)
    if type(result.get("requires_intent")) is not bool or result["requires_intent"]:
        _refuse(
            "plan_requires_intent",
            "this plan requires a signed intent; use the trusted ADR-112 flow",
        )
    _validate_response_schema(result)
    signed = result["signed"]
    _require_signed_baseline(signed)
    _reject_grants(result, signed)
    digest = result["digest"]
    workflow_name = _validated_workflow_name(result, signed, digest)
    _reject_contradictions(result, signed)
    return SavedPlan(
        signed=signed,
        digest=digest,
        plan_id=result["plan_id"],
        requires_intent=result["requires_intent"],
        grant_id=result.get("grant_id"),
        expires_at=_signed_expiry(signed),
        steps=result["steps"],
        request_id=request_id,
        commit_path=_commit_path(workflow_name),
    )


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"))


def _is_tty(stream: TextIO) -> bool:
    try:
        return bool(stream.isatty())
    except (AttributeError, OSError):
        return False


def _render_review(plan: SavedPlan, stderr: TextIO) -> None:
    print(
        "UMRS WORKFLOW PLAN REVIEW — local file, not yet server verified", file=stderr
    )
    print(
        f"Envelope request_id (UNVERIFIED metadata): {_canonical(plan.request_id)}",
        file=stderr,
    )
    intent_grant = {
        "requires_intent": plan.requires_intent,
        "result_grant_id": plan.grant_id,
        "signed_grant_id": plan.signed.get("grant_id"),
    }
    print(
        "UNVERIFIED intent/grant metadata (editable file values, not trust evidence): "
        f"{_canonical(intent_grant)}",
        file=stderr,
    )
    print(f"Full digest (claimed, not locally verified): {plan.digest}", file=stderr)
    print(f"Full plan_id (claimed): {plan.plan_id}", file=stderr)
    print(
        "Signed object (canonical JSON). Digest-covered values are NOT yet server verified:",
        file=stderr,
    )
    print(_canonical(plan.signed), file=stderr)
    print(
        f"Full signed expiry: {_canonical(plan.signed['expires_at'])}",
        file=stderr,
    )
    print(
        "Steps (informational quote, JSON-escaped; NOT independently covered by digest):",
        file=stderr,
    )
    print(_canonical(plan.steps), file=stderr)


def _confirm_once(plan: SavedPlan, stdin: TextIO, stderr: TextIO) -> None:
    if not _is_tty(stdin) or not _is_tty(stderr):
        _refuse("interactive_terminal_required", "both stdin and stderr must be TTYs")
    _render_review(plan, stderr)
    print(
        f"Type exactly COMMIT {plan.digest} to commit once.\n> ",
        end="",
        file=stderr,
        flush=True,
    )
    response = stdin.readline()
    expected = f"COMMIT {plan.digest}"
    if response not in {expected + "\n", expected + "\r\n"}:
        _refuse(
            "confirmation_mismatch", "confirmation did not match; no request was sent"
        )


def _ensure_not_expired(plan: SavedPlan, now: Callable[[], float]) -> None:
    if now() >= plan.expires_at.timestamp():
        _refuse(
            "plan_expired",
            f"plan expired at {_canonical(plan.signed['expires_at'])}; request a new plan",
        )


def _confirmed_plan(
    path: str | Path, stdin: TextIO, stderr: TextIO, now: Callable[[], float]
) -> SavedPlan:
    plan = load_saved_plan(path)
    _ensure_not_expired(plan, now)
    _confirm_once(plan, stdin, stderr)
    _ensure_not_expired(plan, now)
    return plan


def _local_error(error: PlanCommitError, stderr: TextIO) -> int:
    payload = {"ok": False, "error": error.code, "message": str(error)}
    print(json.dumps(payload, ensure_ascii=True), file=stderr)
    return 2


def _print_gateway_result(
    result: HTTPResult, plan: SavedPlan, *, exit_code: int | None = None
) -> int:
    payload = result.payload()
    if result.status == 0 or 500 <= result.status < 600:
        payload["plan_id"] = plan.plan_id
        payload["outcome_unknown"] = True
    print(json.dumps(payload, indent=2, default=str))
    return exit_code if exit_code is not None else (0 if result.ok else 1)


def commit_saved_plan(
    path: str | Path,
    *,
    stdin: TextIO | None = None,
    stderr: TextIO | None = None,
    client: GatewayTransport | None = None,
    now: Callable[[], float] = time.time,
) -> int:
    """Review and commit once; all local refusals and confirmation precede HTTP."""
    input_stream = sys.stdin if stdin is None else stdin
    error_stream = sys.stderr if stderr is None else stderr
    try:
        plan = _confirmed_plan(path, input_stream, error_stream, now)
        active_client = (
            client if client is not None else GatewayTransport(resolve_config())
        )
    except PlanCommitError as exc:
        return _local_error(exc, error_stream)
    except ValueError as exc:
        return _local_error(
            PlanCommitError("configuration_error", str(exc)), error_stream
        )
    except KeyboardInterrupt:
        _local_error(
            PlanCommitError("interrupted", "confirmation interrupted"), error_stream
        )
        return 130
    try:
        result = active_client.request(
            "POST",
            plan.commit_path,
            json_body={"signed": plan.signed, "digest": plan.digest, "auto": False},
        )
    except KeyboardInterrupt:
        interrupted = HTTPResult(
            0,
            {
                "kind": "interrupted_after_dispatch",
                "message": "interrupted after request dispatch; outcome unknown",
            },
        )
        return _print_gateway_result(interrupted, plan, exit_code=130)
    return _print_gateway_result(result, plan)
