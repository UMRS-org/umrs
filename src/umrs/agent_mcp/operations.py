"""Build MCP operations from UMRS's packaged ADR-105 capability contract."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from importlib import resources
from typing import Any
from urllib.parse import quote

from umrs_protocol.workflows import WORKFLOW_TOOL_HELP

MCP_SCOPE = "mcp-eligible"
UMRS_PREFIX = "/umrs"
_REF_PREFIX = "#/components/schemas/"
_JSON_MEDIA = "application/json"
_HIDDEN_BODY_MARKER = "MVP mode only"
_BODY_ALIASES = {"params": "parameters"}
WORKFLOW_POLICY_OPERATIONS = {
    "workflow_list": "list",
    "workflow_describe": "describe",
    "workflow_run": "run",
    "workflow_status": "status",
    "workflow_results": "results",
    "workflow_cancel": "cancel",
    "workflow_plan": "describe",
}


def path_segment(name: str, value: Any) -> str:
    """Encode one path value; empty and dot segments would re-route requests."""
    text = str(value)
    if text in ("", ".", ".."):
        raise ValueError(f"{name}: {text!r} is not a valid path value")
    return quote(text, safe="")


@dataclass(frozen=True)
class Operation:
    name: str
    method: str
    path: str
    description: str
    input_schema: dict[str, Any]
    locations: dict[str, str] = field(default_factory=dict)
    has_body: bool = False
    policy_operation: str | None = None

    @property
    def required(self) -> list[str]:
        return list(self.input_schema.get("required", []))

    def split(self, arguments: dict[str, Any]) -> tuple[str, dict[str, Any], Any]:
        path, query, body = self.path, {}, {}
        for name, value in arguments.items():
            where = self.locations[name]
            if where == "path":
                path = path.replace("{" + name + "}", path_segment(name, value))
            elif value is not None:
                (query if where == "query" else body)[name] = value
        return path, query, body if self.has_body else None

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


def _inline(
    node: Any, schemas: dict[str, Any], seen: frozenset[str] = frozenset()
) -> Any:
    if isinstance(node, list):
        return [_inline(item, schemas, seen) for item in node]
    if not isinstance(node, dict):
        return node
    ref = node.get("$ref")
    if isinstance(ref, str) and ref.startswith(_REF_PREFIX):
        name = ref[len(_REF_PREFIX) :]
        if name in seen or name not in schemas:
            return {"type": "object"}
        return _inline(schemas[name], schemas, seen | {name})
    return {key: _inline(value, schemas, seen) for key, value in node.items()}


def _clean(schema: dict[str, Any]) -> dict[str, Any]:
    branches = schema.get("anyOf")
    out = {key: value for key, value in schema.items() if key not in ("title", "anyOf")}
    if not isinstance(branches, list):
        return out
    real = [branch for branch in branches if branch != {"type": "null"}]
    if len(real) == 1:
        return {**real[0], **out}
    out["anyOf"] = real
    return out


def _param_schema(param: dict[str, Any], schemas: dict[str, Any]) -> dict[str, Any]:
    raw = param.get("schema", {})
    schema = _clean(_inline(raw, schemas))
    description = param.get("description") or raw.get("title")
    if description and "description" not in schema:
        schema["description"] = description
    return schema


def _json_body(op: dict[str, Any]) -> tuple[bool, dict[str, Any] | None]:
    content = (op.get("requestBody") or {}).get("content")
    if not content:
        return False, None
    media = content.get(_JSON_MEDIA)
    return True, media.get("schema", {}) if isinstance(media, dict) else None


def _body_fields(body: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    props = body.get("properties", {})
    visible = {}
    for name, schema in props.items():
        hidden = _HIDDEN_BODY_MARKER in str(schema.get("description", ""))
        hidden = hidden or _BODY_ALIASES.get(name) in props
        if not hidden:
            visible[name] = _clean(schema)
    return visible, [name for name in body.get("required", []) if name in visible]


class _SchemaBuilder:
    def __init__(self) -> None:
        self.properties: dict[str, Any] = {}
        self.required: list[str] = []
        self.locations: dict[str, str] = {}

    def add(
        self, name: str, schema: dict[str, Any], where: str, required: bool
    ) -> None:
        if name in self.locations:
            raise ValueError(f"argument {name!r} has duplicate locations")
        self.properties[name] = schema
        self.locations[name] = where
        if required:
            self.required.append(name)

    def schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": self.properties,
            "required": self.required,
            "additionalProperties": False,
        }


def _first_paragraph(text: str) -> str:
    lines = (text or "").strip().split("\n\n")[0].splitlines()
    return " ".join(
        line.strip() for line in lines if not line.strip().startswith("# auth")
    )


def _description(row: dict[str, Any], op: dict[str, Any]) -> str:
    contract_op = row["operation_id"].removeprefix("workflow_")
    is_contract = (
        row["operation_id"].startswith("workflow_")
        and contract_op in WORKFLOW_TOOL_HELP
    )
    lead = (
        WORKFLOW_TOOL_HELP[contract_op]
        if is_contract
        else (op.get("summary") or row["tool"])
    )
    parts = [lead]
    detail = _first_paragraph(op.get("description", ""))
    if detail and detail != lead:
        parts.append(detail)
    parts.append(
        f"[UMRS {row['method']} {row['path']} ({row['operation_id']}); "
        f"risk: {row['risk']}; taint: {row['taint']}]"
    )
    return "\n\n".join(parts)


def _policy_operation(row: dict[str, Any]) -> str | None:
    name = row["operation_id"]
    if not (name.startswith("workflow_") or row["tool"].startswith("workflow_")):
        return None
    return WORKFLOW_POLICY_OPERATIONS.get(name, name)


def _unsupported(row: dict[str, Any], op: dict[str, Any]) -> str | None:
    if not row["path"].startswith(UMRS_PREFIX + "/"):
        return f"path {row['path']} is not under {UMRS_PREFIX}/"
    has_body, body = _json_body(op)
    if has_body and body is None:
        media = ", ".join(op["requestBody"]["content"])
        return f"request body is {media}, not JSON"
    return None


def build_operation(
    row: dict[str, Any], op: dict[str, Any], schemas: dict[str, Any]
) -> Operation:
    builder = _SchemaBuilder()
    for param in op.get("parameters", []):
        if param.get("in") in ("path", "query"):
            schema = _param_schema(param, schemas)
            builder.add(param["name"], schema, param["in"], bool(param.get("required")))
    has_body, body = _json_body(op)
    fields, required = _body_fields(_inline(body or {}, schemas))
    for name, schema in fields.items():
        builder.add(name, schema, "body", name in required)
    return Operation(
        name=row["operation_id"],
        method=row["method"],
        path=row["path"],
        description=_description(row, op),
        input_schema=builder.schema(),
        locations=builder.locations,
        has_body=has_body,
        policy_operation=_policy_operation(row),
    )


def build_operations(
    manifest: dict[str, Any], openapi: dict[str, Any]
) -> tuple[list[Operation], dict[str, str]]:
    schemas = openapi.get("components", {}).get("schemas", {})
    operations: list[Operation] = []
    skipped: dict[str, str] = {}
    for row in manifest.get("operations", []):
        if row.get("scope") != MCP_SCOPE:
            skipped[row["operation_id"]] = "scope is not mcp-eligible"
            continue
        op = openapi["paths"][row["path"]][row["method"].lower()]
        reason = _unsupported(row, op)
        if reason:
            skipped[row["operation_id"]] = reason
            continue
        operations.append(build_operation(row, op, schemas))
    return operations, skipped


def argument_problem(operation: Operation, arguments: dict[str, Any]) -> str | None:
    unexpected = sorted(set(arguments) - set(operation.locations))
    missing = [name for name in operation.required if arguments.get(name) is None]
    problems = []
    if unexpected:
        problems.append(f"unexpected argument(s) {unexpected}")
    if missing:
        problems.append(f"missing required argument(s) {missing}")
    if not problems:
        return None
    return f"Invalid arguments for {operation.name}: {'; '.join(problems)}"
