"""Stdlib-only projection of the UMRS agent manifest into MCP operations.

This module describes operations and builds closed argument schemas; it performs
no I/O and has no client, transport, framework or authorization dependencies.
Client adapters retain their own transport, policy and response behavior.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from urllib.parse import quote

MCP_SCOPE = "mcp-eligible"
UMRS_PREFIX = "/umrs"
GATEWAY_PREFIX = "/gw"
_REF_PREFIX = "#/components/schemas/"
_JSON_MEDIA = "application/json"
_HIDDEN_BODY_MARKER = "MVP mode only"
_BODY_ALIASES = {"params": "parameters"}
_RESERVED_REQUEST_FIELDS = frozenset({"grant_id", "intent", "signature"})
_RISK_ORDER = {"safe": 0, "elevated": 1, "privileged": 2}


@dataclass(frozen=True)
class AgentOperation:
    """One manifest operation with a closed client-input schema."""

    name: str
    method: str
    path: str
    description: str
    input_schema: dict[str, Any]
    risk: str
    locations: dict[str, str] = field(default_factory=dict)
    has_body: bool = False

    @property
    def required(self) -> list[str]:
        """Names required by the generated schema."""
        return list(self.input_schema.get("required", []))

    def split(self, arguments: dict[str, Any]) -> tuple[str, dict[str, Any], Any]:
        """Split client arguments into an escaped path, query and JSON body."""
        path, query, body = self.path, {}, {}
        for name, value in arguments.items():
            where = self.locations[name]
            if where == "path":
                path = path.replace("{" + name + "}", _path_segment(name, value))
            elif value is not None:
                (query if where == "query" else body)[name] = value
        return path, query, body if self.has_body else None


def _path_segment(name: str, value: Any) -> str:
    text = str(value)
    if text in ("", ".", ".."):
        raise ValueError(f"{name}: {text!r} is not a valid path value")
    return quote(text, safe="")


def _inline(node: Any, schemas: dict[str, Any], seen: frozenset[str] = frozenset()) -> Any:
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
    if isinstance(branches, list):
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


def _hidden_body_field(name: str, schema: dict[str, Any], siblings: dict[str, Any]) -> bool:
    if name in _RESERVED_REQUEST_FIELDS:
        return True
    if _HIDDEN_BODY_MARKER in str(schema.get("description", "")):
        return True
    return _BODY_ALIASES.get(name) in siblings


def _body_fields(body: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    properties = body.get("properties", {})
    visible = {
        name: _clean(schema)
        for name, schema in properties.items()
        if not _hidden_body_field(name, schema, properties)
    }
    return visible, [name for name in body.get("required", []) if name in visible]


class _SchemaBuilder:
    def __init__(self) -> None:
        self.properties: dict[str, Any] = {}
        self.required: list[str] = []
        self.locations: dict[str, str] = {}

    def add(self, name: str, schema: dict[str, Any], where: str, required: bool) -> None:
        if name in self.locations:
            raise ValueError(f"argument {name!r} occurs in both {self.locations[name]} and {where}")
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
    return " ".join(line.strip() for line in lines if not line.strip().startswith("# auth"))


def _description(row: dict[str, Any], op: dict[str, Any]) -> str:
    parts = [op.get("summary") or row["tool"]]
    detail = _first_paragraph(op.get("description", ""))
    if detail and detail != parts[0]:
        parts.append(detail)
    parts.append(
        f"[UMRS {row['method']} {row['path']} ({row['operation_id']}); "
        f"risk: {row['risk']}; taint: {row['taint']}]"
    )
    return "\n\n".join(parts)


def _unsupported(row: dict[str, Any], op: dict[str, Any]) -> str | None:
    if not row["path"].startswith(UMRS_PREFIX + "/"):
        return f"path {row['path']} is not under {UMRS_PREFIX}/"
    for param in op.get("parameters", []):
        if param.get("name") in _RESERVED_REQUEST_FIELDS:
            return f"authorization material parameter {param['name']!r} is not agent-settable"
    has_body, body = _json_body(op)
    if has_body and body is None:
        media = ", ".join(op["requestBody"]["content"])
        return f"request body is {media}, not JSON (no file-path upload adapter)"
    return None


def build_operation(
    row: dict[str, Any], op: dict[str, Any], schemas: dict[str, Any]
) -> AgentOperation:
    """Build one client operation without headers or signing inputs."""
    builder = _SchemaBuilder()
    for param in op.get("parameters", []):
        if param.get("in") in ("path", "query"):
            schema = _param_schema(param, schemas)
            builder.add(param["name"], schema, param["in"], bool(param.get("required")))
    has_body, body = _json_body(op)
    fields, required = _body_fields(_inline(body or {}, schemas))
    for name, schema in fields.items():
        builder.add(name, schema, "body", name in required)
    return AgentOperation(
        name=row["operation_id"],
        method=row["method"],
        path=GATEWAY_PREFIX + row["path"][len(UMRS_PREFIX) :],
        description=_description(row, op),
        input_schema=builder.schema(),
        risk=row["risk"],
        locations=builder.locations,
        has_body=has_body,
    )


def _skip_reason(row: dict[str, Any], op: dict[str, Any], max_risk: str | None) -> str | None:
    risk = row.get("risk", "privileged")
    if max_risk is not None and (
        risk not in _RISK_ORDER or _RISK_ORDER[risk] > _RISK_ORDER[max_risk]
    ):
        return f"risk {risk!r} exceeds configured maximum {max_risk!r}"
    return _unsupported(row, op)


def build_operations(
    manifest: dict[str, Any], openapi: dict[str, Any], max_risk: str | None = "safe"
) -> tuple[list[AgentOperation], dict[str, str]]:
    """Build allowed operations; ``None`` preserves R4's unfiltered legacy mode."""
    if max_risk not in {None, "safe", "elevated"}:
        raise ValueError("max_risk must be safe, elevated or None")
    schemas = openapi.get("components", {}).get("schemas", {})
    operations, skipped = [], {}
    for row in manifest.get("operations", []):
        if row.get("scope") != MCP_SCOPE:
            continue
        op = openapi["paths"][row["path"]][row["method"].lower()]
        reason = _skip_reason(row, op, max_risk)
        if reason:
            skipped[row["operation_id"]] = reason
            continue
        operations.append(build_operation(row, op, schemas))
    return operations, skipped


def basic_argument_problem(op: AgentOperation, arguments: dict[str, Any]) -> str | None:
    """Reject unexpected or missing arguments before any client transport."""
    unexpected = sorted(set(arguments) - set(op.locations))
    missing = [name for name in op.required if arguments.get(name) is None]
    problems = []
    if unexpected:
        problems.append(f"unexpected argument(s) {unexpected}")
    if missing:
        problems.append(f"missing required argument(s) {missing}")
    if not problems:
        return None
    return f"Invalid arguments for {op.name}: {'; '.join(problems)}"
