"""Standalone JSON Schema validation over the shared UMRS agent projection."""

from __future__ import annotations

import json
from importlib import resources
from typing import Any

from jsonschema import Draft202012Validator, SchemaError
from umrs_protocol.agent_tools import (
    AgentOperation as Operation,
)
from umrs_protocol.agent_tools import (
    _body_fields as _agent_body_fields,
)
from umrs_protocol.agent_tools import (
    basic_argument_problem,
    build_operation,
    build_operations,
)


def load_contract() -> tuple[dict[str, Any], dict[str, Any]]:
    """Load the generated contract packaged inside this distribution."""
    root = resources.files("umrs_mcp").joinpath("contracts")
    manifest = json.loads(root.joinpath("agent-tools.json").read_text(encoding="utf-8"))
    openapi = json.loads(root.joinpath("agent-openapi.json").read_text(encoding="utf-8"))
    return manifest, openapi


def _schema_problem(op: Operation, arguments: dict[str, Any]) -> str | None:
    try:
        validator = Draft202012Validator(op.input_schema)
        errors = sorted(
            validator.iter_errors(arguments),
            key=lambda error: [str(part) for part in error.absolute_path],
        )
    except SchemaError as exc:
        return f"schema for {op.name} is invalid; no request sent: {exc.message}"
    details = []
    for error in errors[:3]:
        path = "$" + "".join(f"[{part}]" for part in error.absolute_path)
        details.append(f"{path} failed {error.validator} validation")
    if len(errors) > 3:
        details.append(f"and {len(errors) - 3} more")
    return "; ".join(details) if details else None


def argument_problem(op: Operation, arguments: dict[str, Any]) -> str | None:
    """Reject the complete argument object before any network request."""
    basic = basic_argument_problem(op, arguments)
    if basic:
        return basic
    schema_problem = _schema_problem(op, arguments)
    if schema_problem:
        return f"Invalid arguments for {op.name}: {schema_problem}"
    return None


__all__ = [
    "Operation",
    "_agent_body_fields",
    "argument_problem",
    "build_operation",
    "build_operations",
    "load_contract",
]
