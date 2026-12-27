"""Generate the canonical UMRS generic-agent HTTP contract (ADR-124 A2).

The input allowlist and generated artifacts live in ``contracts/umrs-http/v1``
in the UMRS repository. The full UMRS application and its models are never
mutated. Generic-agent signing inputs are projected out of request parameters
and request schemas only; response provenance remains intact.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from importlib import metadata
from pathlib import Path
from typing import Any

UMRS_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = UMRS_ROOT / "contracts" / "umrs-http" / "v1"
ALLOWLIST_NAME = "agent-tools.allowlist.json"
ALLOWLIST = OUT_DIR / ALLOWLIST_NAME
MANIFEST_NAME = "agent-tools.json"
OPENAPI_NAME = "agent-openapi.json"

_IDENTITY_HEADER_RE = re.compile(r"^x-(user|verified)-|-hmac$", re.IGNORECASE)
_CLIENT_HEADERS = frozenset({"x-r4-session-id", "authorization", "x-project-id"})
_IDENTITY_QUERY_RE = re.compile(r"^(caller_|verified_)|^is_admin$", re.IGNORECASE)
# Route-specific owner inputs are withheld because generic agents never choose
# whose workflows or runs they read. ``workflow_executions.user_id`` is a real
# admin-only filter for trusted clients (ADR-105 S6a, 2026-11-27), not an MVP
# parameter, but it is identity material on every generic-agent surface.
_MVP_ONLY_QUERY = frozenset(
    {
        ("workflow_list", "user_id"),
        ("workflow_executions", "user_id"),
        ("model_list", "user_id"),
        ("model_list", "project_memberships"),
        ("model_details", "user_id"),
        ("model_details", "project_memberships"),
    }
)
_RESERVED_REQUEST_FIELDS = frozenset({"grant_id", "intent", "signature"})
_DB_ENV_RE = re.compile(r"^(PG[A-Z]*|DATABASE_URL|POSTGRES_[A-Z_]+|UMRS_DB_[A-Z_]+)$")
_SUCCESS_CODES = ("200", "201", "202")
_METHODS = ("get", "post", "put", "patch", "delete")
_REF_PREFIX = "#/components/schemas/"


@contextmanager
def _without_db_env() -> Iterator[None]:
    saved = {
        key: os.environ.pop(key) for key in list(os.environ) if _DB_ENV_RE.match(key)
    }
    try:
        yield
    finally:
        os.environ.update(saved)


def build_openapi() -> dict[str, Any]:
    """Build the full UMRS OpenAPI document offline."""
    from umrs.server import http_sidecar

    original = http_sidecar._build_db_pool
    http_sidecar._build_db_pool = lambda *_args, **_kwargs: None
    try:
        with _without_db_env():
            return http_sidecar._create_app().openapi()
    finally:
        http_sidecar._build_db_pool = original


def _operations(spec: dict[str, Any]) -> dict[str, tuple[str, str, dict[str, Any]]]:
    found: dict[str, tuple[str, str, dict[str, Any]]] = {}
    for path, item in spec.get("paths", {}).items():
        for method in _METHODS:
            op = item.get(method)
            if isinstance(op, dict) and op.get("operationId"):
                found[op["operationId"]] = (method, path, op)
    return found


def _schema_name(schema: Any) -> str | None:
    """Return a typed schema's component name, or None when untyped."""
    if not isinstance(schema, dict):
        return None
    ref = schema.get("$ref") or (schema.get("items") or {}).get("$ref")
    if isinstance(ref, str) and ref.startswith(_REF_PREFIX):
        name = ref[len(_REF_PREFIX) :]
        return f"{name}[]" if "items" in schema else name
    return "inline" if schema.get("properties") else None


def _request_schema(op: dict[str, Any]) -> tuple[bool, str | None]:
    """Return ``(has_body, schema_name)`` for an operation's request body."""
    body = op.get("requestBody")
    if not body:
        return False, None
    for media in body.get("content", {}).values():
        return True, _schema_name(media.get("schema"))
    return True, None


def _response_schema(op: dict[str, Any]) -> str | None:
    for code in _SUCCESS_CODES:
        content = op.get("responses", {}).get(code, {}).get("content", {})
        for media in content.values():
            return _schema_name(media.get("schema"))
    return None


def _is_identity_param(op_id: str, param: dict[str, Any]) -> bool:
    """Return whether the gateway or trusted client, not the agent, sets an input."""
    name, where = param.get("name", ""), param.get("in")
    if where == "header":
        return bool(_IDENTITY_HEADER_RE.search(name)) or name.lower() in _CLIENT_HEADERS
    if where == "query":
        return bool(_IDENTITY_QUERY_RE.search(name)) or (op_id, name) in _MVP_ONLY_QUERY
    return False


def _strip_identity(op: dict[str, Any]) -> dict[str, Any]:
    op_id = op.get("operationId", "")
    params = [
        param
        for param in op.get("parameters", [])
        if param.get("name") not in _RESERVED_REQUEST_FIELDS
        and not _is_identity_param(op_id, param)
    ]
    return {**op, "parameters": params}


def _refs(node: Any) -> set[str]:
    if isinstance(node, dict):
        ref = node.get("$ref")
        is_local = isinstance(ref, str) and ref.startswith(_REF_PREFIX)
        own = {ref[len(_REF_PREFIX) :]} if is_local else set()
        return own.union(*(_refs(value) for value in node.values()))
    if isinstance(node, list):
        return set().union(*(_refs(value) for value in node))
    return set()


def _closure(schemas: dict[str, Any], roots: set[str]) -> dict[str, Any]:
    seen: set[str] = set()
    todo = sorted(roots)
    while todo:
        name = todo.pop()
        if name in seen or name not in schemas:
            continue
        seen.add(name)
        todo.extend(sorted(_refs(schemas[name]) - seen))
    return {name: schemas[name] for name in sorted(seen)}


def _project_properties(projected: dict[str, Any]) -> None:
    properties = projected.get("properties")
    if not isinstance(properties, dict):
        return
    projected["properties"] = {
        name: value
        for name, value in properties.items()
        if name not in _RESERVED_REQUEST_FIELDS
    }


def _project_required(projected: dict[str, Any]) -> None:
    required = projected.get("required")
    if not isinstance(required, list):
        return
    kept = [name for name in required if name not in _RESERVED_REQUEST_FIELDS]
    projected.pop("required")
    if kept:
        projected["required"] = kept


def _project_reserved(node: Any) -> Any:
    """Copy a request node without reserved properties or required names."""
    if isinstance(node, list):
        return [_project_reserved(value) for value in node]
    if not isinstance(node, dict):
        return node
    projected = {key: _project_reserved(value) for key, value in node.items()}
    _project_properties(projected)
    _project_required(projected)
    return projected


def _project_request(op: dict[str, Any]) -> dict[str, Any]:
    body = op.get("requestBody")
    if body is None:
        return op
    return {**op, "requestBody": _project_reserved(body)}


def _request_response_nodes(
    paths: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    requests = {
        path: {method: op.get("requestBody", {}) for method, op in item.items()}
        for path, item in paths.items()
    }
    responses = {
        path: {method: op.get("responses", {}) for method, op in item.items()}
        for path, item in paths.items()
    }
    return requests, responses


def _project_components(
    schemas: dict[str, Any], paths: dict[str, Any]
) -> tuple[dict[str, Any], list[str]]:
    """Project request-only components and refuse destructive response sharing."""
    requests, responses = _request_response_nodes(paths)
    request_names = set(_closure(schemas, _refs(requests)))
    response_names = set(_closure(schemas, _refs(responses)))
    projected = {name: _project_reserved(schemas[name]) for name in request_names}
    conflicts = sorted(
        name
        for name in request_names & response_names
        if projected[name] != schemas[name]
    )
    problems = [
        f"request/response shared schema {name!r}: reserved request fields would remove response fields"
        for name in conflicts
    ]
    safe = {name: value for name, value in projected.items() if name not in conflicts}
    return {**schemas, **safe}, problems


def _row_problems(entry: dict[str, Any], op: dict[str, Any] | None) -> list[str]:
    operation_id = entry["operation_id"]
    if op is None:
        return [f"{operation_id}: no UMRS route declares this explicit operation_id"]
    problems = []
    has_body, request = _request_schema(op)
    if has_body and request is None:
        problems.append(f"{operation_id}: untyped request body (type before expose)")
    if _response_schema(op) is None:
        problems.append(
            f"{operation_id}: untyped success response (type before expose)"
        )
    return problems


def build(
    spec: dict[str, Any], allowlist: dict[str, Any]
) -> tuple[dict, dict, list[str]]:
    """Return ``(manifest, generic-agent OpenAPI subset, problems)``."""
    operations = _operations(spec)
    rows, paths, problems = [], {}, []
    for entry in sorted(allowlist["operations"], key=lambda item: item["operation_id"]):
        method, path, op = operations.get(entry["operation_id"], (None, None, None))
        problems += _row_problems(entry, op)
        if op is None:
            continue
        clean = _project_request(_strip_identity(op))
        paths.setdefault(path, {})[method] = clean
        rows.append(
            {
                **entry,
                "method": method.upper(),
                "path": path,
                "request_schema": _request_schema(op)[1],
                "response_schema": _response_schema(op),
                "summary": op.get("summary", ""),
            }
        )
    schemas = spec.get("components", {}).get("schemas", {})
    projected_schemas, projection_problems = _project_components(schemas, paths)
    # Newer FastAPI may add ``format`` to binary uploads. Keep the field's
    # existing omission in the generic agent contract across library versions.
    upload_file = (
        projected_schemas.get("Body_rag_upload", {}).get("properties", {}).get("file")
    )
    if isinstance(upload_file, dict):
        upload_file.pop("format", None)
    subset = {
        "openapi": spec.get("openapi"),
        "info": {
            **spec.get("info", {}),
            "description": "UMRS agent surface (ADR-105 D-1); generated",
            "x-generated-with": generator_versions(),
        },
        "paths": paths,
        "components": {"schemas": _closure(projected_schemas, _refs(paths))},
    }
    manifest = {"version": allowlist.get("version", 1), "operations": rows}
    return manifest, subset, problems + projection_problems


def generator_versions() -> dict[str, str]:
    """Return the libraries whose versions shape the OpenAPI text."""
    return {name: metadata.version(name) for name in ("fastapi", "pydantic")}


def _semantic_document(openapi_text: str) -> dict[str, Any]:
    document = json.loads(openapi_text)
    info = document.get("info")
    if isinstance(info, dict):
        info.pop("x-generated-with", None)
    return document


def _same(
    name: str,
    committed: str,
    fresh: str,
    versions: dict[str, str] | None = None,
) -> bool:
    """Compare exact bytes, or full semantics across generator versions."""
    if committed == fresh or name != OPENAPI_NAME:
        return committed == fresh
    recorded = json.loads(committed).get("info", {}).get("x-generated-with")
    current = generator_versions() if versions is None else versions
    if recorded == current:
        return False
    return _semantic_document(committed) == _semantic_document(fresh)


def _dump(data: Any) -> str:
    return json.dumps(data, indent=2, sort_keys=True) + "\n"


def render(
    spec: dict[str, Any] | None = None, allowlist_path: Path | None = None
) -> tuple[dict[str, str], list[str]]:
    """Return generated ``{filename: content}`` and generation problems."""
    source = allowlist_path or ALLOWLIST
    allowlist = json.loads(source.read_text(encoding="utf-8"))
    manifest, subset, problems = build(spec or build_openapi(), allowlist)
    return {MANIFEST_NAME: _dump(manifest), OPENAPI_NAME: _dump(subset)}, problems


def drifted(out_dir: Path = OUT_DIR, spec: dict[str, Any] | None = None) -> list[str]:
    """Return generation problems and missing or stale canonical artifacts."""
    artifacts, problems = render(spec)
    stale = [
        name
        for name, content in artifacts.items()
        if not (out_dir / name).exists()
        or not _same(name, (out_dir / name).read_text(encoding="utf-8"), content)
    ]
    return problems + stale


def _write(artifacts: dict[str, str], out_dir: Path = OUT_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, content in artifacts.items():
        (out_dir / name).write_text(content, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    if not args.write:
        drift = drifted()
        for item in drift:
            print(f"drift: {item}", file=sys.stderr)
        if drift:
            print("run: python tools/umrs_agent_manifest.py --write", file=sys.stderr)
        return 1 if drift else 0
    artifacts, problems = render()
    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 1
    _write(artifacts)
    return 0
