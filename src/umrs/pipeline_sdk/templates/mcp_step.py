"""Typed resolution for the native DAG emitted by the MCP converter.

The converter describes an MCP call, but this module deliberately does not
make one.  The helpers here resolve only values already supplied by the
workflow runner and project a tool result that a future, separately
authorised trusted broker has returned.  There is no local execution or
fallback: :meth:`MCPStep.run` always fails closed after validating its
arguments while that broker is unavailable.

``StepResult.extra["mcp_outputs"]`` is the data channel between MCP steps.
It maps each declared output name to its projected value.  File values are
strings and are also present, in declaration order, in ``output_keys``;
``StepResult.extra["mcp_file_outputs"]`` records their output names so a
later step can distinguish them from scalar strings when the parent was
projected by this adapter.  A legacy parent containing only ``mcp_outputs``
still supplies declared scalar values; no type metadata is required for that
existing contract.  Scalar values never become implicit file inputs.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import Any

from ..step import Step, StepContext, StepResult

__all__ = [
    "MCPBrokerUnavailable",
    "MCPStep",
    "MCPStepError",
    "TrustedBrokerUnavailable",
    "project_declared_outputs",
    "project_outputs",
    "resolve_arguments",
    "resolve_supplied_values",
    "resolve_value",
]


# This is the same RFC 6901 subset accepted by the protocol converter.  In
# particular, a bare "text" is not a pointer and "~2" is not an escape.
_POINTER_RE = re.compile(r"(?:/(?:[^~/]|~[01])*)*")
_REFERENCE_MEMBERS = {
    "$param": frozenset({"$param"}),
    "$input": frozenset({"$input"}),
    "$step": frozenset({"$step", "output"}),
}
_OUTPUT_TYPES = frozenset({"string", "boolean", "integer", "number", "array", "object", "file"})
_MISSING = object()


class MCPStepError(RuntimeError):
    """A structured refusal with a stable code, JSON Pointer and reason."""

    def __init__(self, code: str, path: str, reason: str) -> None:
        super().__init__(f"{path or '/'}: {reason} [{code}]")
        self.code = code
        self.path = path
        self.reason = reason

    def to_dict(self) -> dict[str, str]:
        """Return the serialisable form used by adapter callers and tests."""
        return {"code": self.code, "path": self.path, "reason": self.reason}


class MCPBrokerUnavailable(MCPStepError):
    """The authorised trusted MCP broker is not available in this release."""

    def __init__(self, server_id: str = "", tool: str = "") -> None:
        target = f" for {server_id!r}/{tool!r}" if server_id or tool else ""
        super().__init__(
            "trusted_broker_unavailable",
            "",
            f"trusted MCP broker unavailable{target}; no tool was executed",
        )


# A descriptive alias for callers that name the error after its boundary.
TrustedBrokerUnavailable = MCPBrokerUnavailable


def _pointer(path: str, *parts: str | int) -> str:
    tokens = (str(part).replace("~", "~0").replace("/", "~1") for part in parts)
    return path + "".join(f"/{token}" for token in tokens)


def _error(code: str, path: str, reason: str) -> None:
    raise MCPStepError(code, path, reason)


def _has_reference_key(value: Mapping[Any, Any]) -> bool:
    return any(isinstance(name, str) and name.startswith("$") for name in value)


def _reference_kind(value: Any, path: str) -> str | None:
    """Return the reference kind, or reject a reference-shaped object."""
    if not isinstance(value, Mapping):
        return None
    if not _has_reference_key(value):
        return None
    for kind, members in _REFERENCE_MEMBERS.items():
        if set(value) == members:
            if all(isinstance(item, str) and item for item in value.values()):
                return kind
            break
    _error("wrong_reference_shape", path, "is not one of the three reference objects")
    return None  # pragma: no cover - _error always raises


def _context_values(
    ctx: StepContext | Mapping[str, Any],
) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    """Read only the runner's parameter and parent-result channels."""
    if isinstance(ctx, Mapping):
        config = ctx.get("config", ctx)
        parameters = ctx.get("parameters", _MISSING)
        parents = ctx.get("parent_results", {})
    else:
        config = getattr(ctx, "config", None)
        parameters = _MISSING
        parents = getattr(ctx, "parent_results", {})
    if not isinstance(config, Mapping):
        _error("wrong_type", "/config", "must be an object")
    if parameters is _MISSING:
        parameters = config.get("_workflow_params", {})
    if not isinstance(parameters, Mapping):
        _error("wrong_type", "/config/_workflow_params", "must be an object")
    if parents is None:
        parents = {}
    if not isinstance(parents, Mapping):
        _error("wrong_type", "/parent_results", "must be an object")
    return parameters, parents


def _parameter_value(
    parameters: Mapping[str, Any], name: str, path: str, *, file_list: bool
) -> Any:
    if name not in parameters or parameters[name] is None:
        _error("missing_parameter", path, f"missing or unknown parameter {name!r}")
    value = parameters[name]
    if not file_list:
        return value
    if not isinstance(value, list):
        _error("wrong_type", path, f"input parameter {name!r} must be a list of file keys")
    if any(not isinstance(key, str) or not key for key in value):
        _error(
            "non_string_file_key",
            path,
            f"input parameter {name!r} must contain only non-empty strings",
        )
    return list(value)


def _parent_result(parents: Mapping[str, Any], step_name: str, path: str) -> Any:
    if step_name not in parents or parents[step_name] is None:
        _error("unavailable_parent", path, f"parent step {step_name!r} has no result")
    return parents[step_name]


def _parent_outputs(result: Any, step_name: str, path: str) -> Mapping[str, Any]:
    extra = getattr(result, "extra", None)
    if not isinstance(extra, Mapping):
        _error("wrong_type", path, f"parent step {step_name!r} has no result extra object")
    declared = extra.get("mcp_outputs")
    if not isinstance(declared, Mapping):
        _error(
            "unavailable_parent_output",
            path,
            f"parent step {step_name!r} has no declared MCP outputs",
        )
    return declared


def _parent_file_keys(result: Any, step_name: str, path: str) -> list[str]:
    output_keys = getattr(result, "output_keys", None)
    if not isinstance(output_keys, list):
        _error("wrong_type", path, f"parent step {step_name!r} output_keys must be a list")
    if any(not isinstance(key, str) for key in output_keys):
        _error("non_string_file_key", path, "parent output_keys must contain only strings")
    return output_keys


def _parent_file_output_names(result: Any, step_name: str, path: str) -> list[str] | None:
    names = result.extra.get("mcp_file_outputs")
    if names is None:
        return None
    if not isinstance(names, list) or any(not isinstance(name, str) for name in names):
        _error(
            "wrong_type",
            path,
            f"parent step {step_name!r} mcp_file_outputs must be a list of strings",
        )
    return names


def _legacy_parent_value(
    value: Any, output_keys: list[str], step_name: str, path: str
) -> Any:
    # A legacy value that is also a native key is ambiguous: do not silently
    # treat a possible file as a scalar without its declaration.
    if isinstance(value, str) and value in output_keys:
        _error(
            "unavailable_parent_output",
            path,
            f"parent step {step_name!r} has no declared MCP output types",
        )
    return value


def _parent_value(
    parents: Mapping[str, Any], step_name: str, output_name: str, path: str
) -> Any:
    result = _parent_result(parents, step_name, path)
    declared = _parent_outputs(result, step_name, path)
    # Never infer an undeclared file from the native channel.  The separate
    # name list distinguishes a projected file key from a scalar string.
    output_keys = _parent_file_keys(result, step_name, path)
    if output_name not in declared or declared[output_name] is None:
        _error(
            "undeclared_parent_output",
            path,
            f"parent step {step_name!r} does not declare output {output_name!r}",
        )
    file_outputs = _parent_file_output_names(result, step_name, path)
    value = declared[output_name]
    if file_outputs is None:
        return _legacy_parent_value(value, output_keys, step_name, path)
    if output_name not in file_outputs:
        return value
    if not isinstance(value, str) or not value:
        _error("non_string_file_key", path, "declared parent file value must be a non-empty string")
    if value not in output_keys:
        _error(
            "unavailable_parent_output",
            path,
            f"declared parent file {output_name!r} is absent from native output_keys",
        )
    return value


def _resolve(value: Any, parameters: Mapping[str, Any], parents: Mapping[str, Any], path: str) -> Any:
    kind = _reference_kind(value, path)
    if kind == "$param":
        return _parameter_value(parameters, value[kind], path, file_list=False)
    if kind == "$input":
        return _parameter_value(parameters, value[kind], path, file_list=True)
    if kind == "$step":
        return _parent_value(parents, value[kind], value["output"], path)
    if isinstance(value, Mapping):
        resolved: dict[str, Any] = {}
        for name, item in value.items():
            if not isinstance(name, str):
                _error("wrong_type", path, "argument object keys must be strings")
            resolved[name] = _resolve(item, parameters, parents, _pointer(path, name))
        return resolved
    if isinstance(value, list):
        return [
            _resolve(item, parameters, parents, _pointer(path, index))
            for index, item in enumerate(value)
        ]
    return value


def resolve_value(value: Any, ctx: StepContext | Mapping[str, Any], path: str = "") -> Any:
    """Resolve one nested literal/reference value from a ``StepContext``."""
    parameters, parents = _context_values(ctx)
    return _resolve(value, parameters, parents, path)


def resolve_arguments(
    arguments: Mapping[str, Any],
    ctx: StepContext | Mapping[str, Any],
    *,
    parameters: Mapping[str, Any] | None = None,
    parent_results: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve a converter ``arguments`` object without applying defaults.

    ``parameters`` and ``parent_results`` are explicit pure-helper overrides;
    normal step execution reads ``ctx.config['_workflow_params']`` and
    ``ctx.parent_results`` instead.  Missing values are never replaced by an
    empty list, a schema default, or a fabricated output.
    """
    if not isinstance(arguments, Mapping):
        _error("wrong_type", "/arguments", "must be an object")
    if _reference_kind(arguments, "/arguments") is not None:
        _error("wrong_reference_shape", "/arguments", "must be an object of named arguments")
    supplied, parents = _context_values(ctx)
    if parameters is not None:
        if not isinstance(parameters, Mapping):
            _error("wrong_type", "/parameters", "must be an object")
        supplied = parameters
    if parent_results is not None:
        if not isinstance(parent_results, Mapping):
            _error("wrong_type", "/parent_results", "must be an object")
        parents = parent_results
    resolved = _resolve(arguments, supplied, parents, "/arguments")
    if not isinstance(resolved, dict):  # defensive; the root checks above make this unreachable
        _error("wrong_reference_shape", "/arguments", "must resolve to an object")
    return resolved


def resolve_supplied_values(
    value: Any,
    parameters: Mapping[str, Any],
    parent_results: Mapping[str, Any] | None = None,
) -> Any:
    """Pure helper for callers that already hold validated supplied values."""
    if not isinstance(parameters, Mapping):
        _error("wrong_type", "/parameters", "must be an object")
    parents = {} if parent_results is None else parent_results
    if not isinstance(parents, Mapping):
        _error("wrong_type", "/parent_results", "must be an object")
    return _resolve(value, parameters, parents, "")


def _projection_members(projection: Any, path: str) -> tuple[Any, Any, Any]:
    required = {"name", "type", "path"}
    if not isinstance(projection, Mapping) or set(projection) != required:
        _error("wrong_type", path, "must contain exactly name, type and path")
    return projection["name"], projection["type"], projection["path"]


def _checked_projection(projection: Any, index: int, names: set[str]) -> dict[str, str]:
    path = _pointer("/output_projections", index)
    name, kind, target = _projection_members(projection, path)
    if not isinstance(name, str) or not name:
        _error("wrong_type", _pointer(path, "name"), "must be a non-empty string")
    if name in names:
        _error("duplicate_output", _pointer(path, "name"), f"duplicate output {name!r}")
    if not isinstance(kind, str) or kind not in _OUTPUT_TYPES:
        _error("wrong_type", _pointer(path, "type"), "is not a supported output type")
    if not isinstance(target, str) or _POINTER_RE.fullmatch(target) is None:
        _error("malformed_pointer", _pointer(path, "path"), "must be an RFC 6901 JSON Pointer")
    names.add(name)
    return {"name": name, "type": kind, "path": target}


def _checked_projections(projections: Any) -> list[dict[str, str]]:
    if not isinstance(projections, list):
        _error("wrong_type", "/output_projections", "must be a list")
    names: set[str] = set()
    return [
        _checked_projection(projection, index, names)
        for index, projection in enumerate(projections)
    ]


def _mapping_pointer_value(current: Mapping[Any, Any], token: str, path: str) -> Any:
    if token not in current:
        _error("unavailable_output", path, f"JSON Pointer token {token!r} is absent")
    return current[token]


def _array_pointer_index(token: str, path: str) -> int:
    if not token.isascii() or not token.isdigit() or (len(token) > 1 and token[0] == "0"):
        _error("malformed_pointer", path, f"invalid array index {token!r}")
    try:
        return int(token)
    except ValueError:
        # Python limits decimal-to-int conversion digits; keep that refusal
        # inside the adapter's structured error contract.
        _error("malformed_pointer", path, "array index is too large")


def _list_pointer_value(current: list[Any], token: str, path: str) -> Any:
    index = _array_pointer_index(token, path)
    if index >= len(current):
        _error("unavailable_output", path, f"array index {index} is absent")
    return current[index]


def _pointer_value(document: Any, target: str, path: str) -> Any:
    current = document
    for encoded in target.split("/")[1:]:
        token = encoded.replace("~1", "/").replace("~0", "~")
        if isinstance(current, Mapping):
            current = _mapping_pointer_value(current, token, path)
            continue
        if isinstance(current, list):
            current = _list_pointer_value(current, token, path)
            continue
        _error("unavailable_output", path, f"cannot select {token!r} from a scalar")
    return current


def _scalar_output_type_valid(value: Any, kind: str) -> bool:
    if kind == "string":
        return isinstance(value, str)
    if kind == "file":
        return isinstance(value, str) and bool(value)
    if kind == "boolean":
        return type(value) is bool
    if kind == "integer":
        return type(value) is int
    if kind == "number":
        try:
            return type(value) in {int, float} and math.isfinite(value)
        except OverflowError:
            return False
    return True


def _check_output_type(value: Any, kind: str, path: str) -> None:
    valid = _scalar_output_type_valid(value, kind)
    if kind == "array":
        valid = isinstance(value, list)
    elif kind == "object":
        valid = isinstance(value, dict)
    if not valid:
        code = "non_string_file_key" if kind == "file" else "wrong_type"
        _error(code, path, f"projected value is not a declared {kind}")


def project_outputs(tool_result: Any, output_projections: list[Mapping[str, Any]]) -> StepResult:
    """Project declared outputs, preserving projection and file-key order.

    This function only traverses ``tool_result``.  It never calls a broker,
    imports a package, reads a file, or manufactures a missing value.
    """
    projections = _checked_projections(output_projections)
    values: dict[str, Any] = {}
    file_outputs: list[str] = []
    output_keys: list[str] = []
    for index, projection in enumerate(projections):
        path = _pointer("/output_projections", index)
        value = _pointer_value(tool_result, projection["path"], _pointer(path, "path"))
        _check_output_type(value, projection["type"], path)
        values[projection["name"]] = value
        if projection["type"] == "file":
            file_outputs.append(projection["name"])
            output_keys.append(value)
    return StepResult(
        output_keys=output_keys,
        extra={"mcp_outputs": values, "mcp_file_outputs": file_outputs},
    )


# Explicit name for callers that want to emphasise that only declarations are
# projected; it is intentionally the same pure operation.
project_declared_outputs = project_outputs


class MCPStep(Step):
    """Platform-owned typed MCP boundary; execution remains unauthorised."""

    name = "mcp"

    def setup(self, config: dict) -> None:
        if not isinstance(config, dict):
            _error("wrong_type", "/config", "must be an object")
        for key in ("server_id", "tool"):
            if not isinstance(config.get(key), str) or not config[key]:
                _error("wrong_type", _pointer("/config", key), "must be a non-empty string")
        if "arguments" not in config or not isinstance(config["arguments"], dict):
            _error("wrong_type", "/config/arguments", "must be an object")
        if _reference_kind(config["arguments"], "/config/arguments") is not None:
            _error("wrong_reference_shape", "/config/arguments", "must contain named arguments")
        self.server_id = config["server_id"]
        self.tool = config["tool"]
        self.arguments = dict(config["arguments"])
        self.output_projections = _checked_projections(config.get("output_projections"))

    def resolve_arguments(self, ctx: StepContext) -> dict[str, Any]:
        """Resolve this step's arguments using only the supplied context."""
        return resolve_arguments(self.arguments, ctx)

    def project_outputs(self, tool_result: Any) -> StepResult:
        """Project an already authorised broker result; do not invoke one."""
        return project_outputs(tool_result, self.output_projections)

    def run(self, ctx: StepContext) -> StepResult:
        """Validate the call, then fail closed before any broker operation."""
        if not hasattr(self, "arguments"):
            self.setup(ctx.config)
        self.resolve_arguments(ctx)
        raise MCPBrokerUnavailable(self.server_id, self.tool)
