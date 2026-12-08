"""Build native MCP operations from the shared UMRS agent projection."""

from __future__ import annotations

import json
from dataclasses import dataclass
from importlib import resources
from typing import Any

from jsonschema import Draft202012Validator, SchemaError
from umrs_protocol.agent_tools import AgentOperation, basic_argument_problem
from umrs_protocol.agent_tools import build_operation as build_agent_operation
from umrs_protocol.agent_tools import build_operations as build_agent_operations

NATIVE_OPERATION_NAMES = {"model_details": "model_get"}
WORKFLOW_POLICY_OPERATIONS = {
    "workflow_list": "list",
    "workflow_describe": "describe",
    "workflow_executions": "status",
    "workflow_run": "run",
    "workflow_status": "status",
    "workflow_results": "results",
    "workflow_cancel": "cancel",
    "workflow_plan": "describe",
}


@dataclass(frozen=True)
class Operation(AgentOperation):
    """One native operation, retaining UMRS paths and local policy metadata."""

    risk: str = "safe"
    policy_operation: str | None = None

    def to_mcp_tool(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": self.input_schema,
        }


def load_contract() -> tuple[dict[str, Any], dict[str, Any]]:
    root = resources.files("umrs.agent_mcp").joinpath("contracts")
    manifest = json.loads(root.joinpath("agent-tools.json").read_text(encoding="utf-8"))
    openapi = json.loads(
        root.joinpath("agent-openapi.json").read_text(encoding="utf-8")
    )
    return manifest, openapi


def _policy_operation(row: dict[str, Any]) -> str | None:
    name = row["operation_id"]
    if not (name.startswith("workflow_") or row["tool"].startswith("workflow_")):
        return None
    return WORKFLOW_POLICY_OPERATIONS.get(name, name)


def build_operation(
    row: dict[str, Any], op: dict[str, Any], schemas: dict[str, Any]
) -> Operation:
    """Use the shared schema builder without adopting R4's gateway paths."""
    base = build_agent_operation(row, op, schemas)
    return Operation(
        name=NATIVE_OPERATION_NAMES.get(base.name, base.name),
        method=base.method,
        path=row["path"],
        description=base.description,
        input_schema=base.input_schema,
        risk=base.risk,
        locations=base.locations,
        has_body=base.has_body,
        policy_operation=_policy_operation(row),
    )


def build_operations(
    manifest: dict[str, Any], openapi: dict[str, Any], max_risk: str | None = "safe"
) -> tuple[list[Operation], dict[str, str]]:
    """Build allowed generated operations and named skip reasons."""
    generated, skipped = build_agent_operations(manifest, openapi, max_risk=max_risk)
    by_id = {row["operation_id"]: row for row in manifest.get("operations", [])}
    operations = []
    for base in generated:
        row = by_id[base.name]
        op = openapi["paths"][row["path"]][row["method"].lower()]
        operations.append(build_operation(row, op, openapi["components"]["schemas"]))
    return operations, skipped


def _schema_problem(op: Operation, arguments: dict[str, Any]) -> str | None:
    try:
        validator = Draft202012Validator(op.input_schema)
        errors = sorted(
            validator.iter_errors(arguments),
            key=lambda error: [str(part) for part in error.absolute_path],
        )
    except SchemaError as exc:
        return f"schema for {op.name} is invalid; no request sent: {exc.message}"
    details = [
        f"${''.join(f'[{part}]' for part in error.absolute_path)} "
        f"failed {error.validator} validation"
        for error in errors[:3]
    ]
    if len(errors) > 3:
        details.append(f"and {len(errors) - 3} more")
    return "; ".join(details) if details else None


def argument_problem(operation: Operation, arguments: dict[str, Any]) -> str | None:
    """Reject the complete argument object before any network request."""
    basic = basic_argument_problem(operation, arguments)
    if basic:
        return basic
    problem = _schema_problem(operation, arguments)
    return f"Invalid arguments for {operation.name}: {problem}" if problem else None
