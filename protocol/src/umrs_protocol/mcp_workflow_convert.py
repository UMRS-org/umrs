"""MCP-contributed workflow templates: the deterministic converter (ADR-136).

``convert_template`` turns a ``VerifiedTemplate`` into two plain dictionaries:
the R4 authoring DAG (``r4.agent.models.WorkflowDefinition``) and the UMRS
execution DAG (``umrs.pipeline_sdk.workflow.WorkflowDefinition``). It is a pure
function: no network, files, clock, random values, imports or package code.

The result is for validation and review. **It cannot run yet**: the step
adapter named in every native step (F-31-I1 item 3) and the registration that
binds the server, the pins and the execution policy (item 4) do not exist. The
native definition states no ``execution_mode``, and the native model reads
that as ``in_process``, so registration must set the approved one.

Items 3 and 4 must also apply the ``default`` values of ``parameter_schema``
before the references resolve. A parameter with a default counts as always
present here, so it may fill a required argument, but nothing in UMRS applies
defaults today, and the step config (fixed by ADR-136) does not hold them.

Strict readings where ADR-136 leaves a point open:

- a reference must fit its argument for every value it can take, so a tool
  bound that the source does not promise is refused;
- a value that may be absent (an optional parameter without a default, an
  optional input) may only fill an optional argument;
- an output pointer passes only through members that are always present;
- R4 step inputs are named by their argument path, and their ``source`` is
  ``param/<name>``, ``input/<name>`` or ``step/<id>/<output>``;
- what neither shape has a field for (media type, output alias and its
  ``required``) is kept in the report.
"""

from __future__ import annotations

import heapq
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from .mcp_workflow_template import (
    SCHEMA_VERSION,
    TemplateError,
    VerifiedTemplate,
    canonical_json,
    check_value,
    is_semver,
    parse_manifest,
    pointer,
    sha256_digest,
)
from .workflow_package import errors_of, workflow_package_problems

__all__ = [
    "CONVERTER_VERSION",
    "MCP_STEP_ENTRYPOINT",
    "ConversionContext",
    "ConversionResult",
    "convert_template",
]

#: Goes up with any change to the emitted bytes.
CONVERTER_VERSION = "1.0.0"
#: The platform's own step adapter (F-31-I1 item 3): never read from a manifest.
MCP_STEP_ENTRYPOINT = "umrs.pipeline_sdk.templates.mcp_step:MCPStep"

_REFERENCES = {
    "$param": frozenset({"$param"}),
    "$input": frozenset({"$input"}),
    "$step": frozenset({"$step", "output"}),
}
_R4_TYPES = {
    "string": "string",
    "integer": "int",
    "number": "float",
    "boolean": "bool",
    "array": "list",
    "object": "dict",
}


@dataclass(frozen=True)
class ConversionContext:
    """What the server adds: the native ``source`` and the adapter version."""

    source: Mapping[str, str]
    adapter_version: str


@dataclass(frozen=True)
class ConversionResult:
    """Both DAGs, the canonical ``workflow.json`` bytes and the report."""

    r4_definition: dict[str, Any]
    umrs_definition: dict[str, Any]
    workflow_json: bytes
    report: dict[str, Any]


@dataclass(frozen=True)
class _Value:
    """What a reference can yield: its schema and whether it may be absent."""

    schema: Mapping[str, Any]
    optional: bool = False


def _by_name(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(items, key=lambda item: item["name"])


# ── run parameters ────────────────────────────────────────────────────────


def _input_schema(item: Mapping[str, Any]) -> dict[str, Any]:
    schema: dict[str, Any] = {"type": "array", "items": {"type": "string"}}
    for ours, theirs in (("min_items", "minItems"), ("max_items", "maxItems")):
        if ours in item:
            schema[theirs] = item[ours]
    return schema


def _parameter_schema(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """The closed run schema: the parameters and the file inputs together."""
    declared = manifest["parameters"]
    properties = dict(declared["properties"])
    required = list(declared["required"])
    for index, item in enumerate(manifest["inputs"]):
        if item["name"] in properties:
            where = pointer("/inputs", index, "name")
            raise TemplateError("duplicate_name", where, "is also a parameter")
        properties[item["name"]] = _input_schema(item)
        if item["required"]:
            required.append(item["name"])
    return {**declared, "properties": properties, "required": sorted(required)}


def _run_values(names: list[str], schema: Mapping[str, Any]) -> dict[str, _Value]:
    properties = schema["properties"]
    return {
        name: _Value(
            properties[name], name not in schema["required"] and "default" not in properties[name]
        )
        for name in names
    }


# ── references ────────────────────────────────────────────────────────────


def _reference_kind(value: Any, path: str) -> str | None:
    """The kind of a reference object; None for a literal."""
    if not isinstance(value, dict) or not any(name.startswith("$") for name in value):
        return None
    for kind, members in _REFERENCES.items():
        if set(value) == members and all(isinstance(item, str) for item in value.values()):
            return kind
    raise TemplateError("bad_reference", path, "is not one of the three reference objects")


def _references(value: Any, path: str) -> Iterator[tuple[str, str, dict[str, str]]]:
    """(path, kind, reference) for every reference inside ``value``."""
    kind = _reference_kind(value, path)
    if kind:
        yield path, kind, value
    elif isinstance(value, dict):
        for name in sorted(value):
            yield from _references(value[name], pointer(path, name))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _references(item, pointer(path, index))


def _child_schema(schema: Mapping[str, Any], token: str) -> Mapping[str, Any] | None:
    """The schema one pointer token below, if that value is always present."""
    if token in schema.get("required", ()):
        return schema["properties"][token]
    is_index = token.isascii() and token.isdigit() and str(int(token[:9])) == token
    if is_index and int(token) < schema.get("minItems", 0):
        return schema["items"]
    return None


def _projected_schema(schema: Mapping[str, Any], target: str, path: str) -> Mapping[str, Any]:
    """The part of a tool's output schema a JSON Pointer selects."""
    for token in target.split("/")[1:]:
        child = _child_schema(schema, token.replace("~1", "/").replace("~0", "~"))
        if child is None:
            raise TemplateError("bad_reference", path, "names no value the tool always returns")
        schema = child
    return schema


class _Resolver:
    """The values the references of one manifest can name."""

    def __init__(self, manifest: Mapping[str, Any], schema: Mapping[str, Any]) -> None:
        self.tools = manifest["tools"]
        self.steps = {step["id"]: step for step in manifest["steps"]}
        self.run = {
            "$param": _run_values(list(manifest["parameters"]["properties"]), schema),
            "$input": _run_values([item["name"] for item in manifest["inputs"]], schema),
        }

    def tool(self, step: Mapping[str, Any], path: str) -> Mapping[str, Any]:
        if step["tool"] not in self.tools:
            raise TemplateError("unknown_reference", pointer(path, "tool"), "is not in tools")
        return self.tools[step["tool"]]

    def output(self, step_id: str, name: str, path: str) -> dict[str, Any]:
        """The declared output ``name`` of ``step_id``."""
        outputs = self.steps[step_id]["outputs"] if step_id in self.steps else []
        for output in outputs:
            if output["name"] == name:
                return output
        raise TemplateError("unknown_reference", path, f"no step output {step_id!r}/{name!r}")

    def value(self, step: Mapping[str, Any], kind: str, ref: dict[str, str], path: str) -> _Value:
        """What the reference ``ref`` in ``step`` yields."""
        if kind != "$step":
            if ref[kind] not in self.run[kind]:
                raise TemplateError("unknown_reference", path, f"{ref[kind]!r} is not declared")
            return self.run[kind][ref[kind]]
        output = self.output(ref["$step"], ref["output"], path)
        if ref["$step"] not in step["depends_on"]:
            raise TemplateError("missing_edge", path, f"depends_on does not list {ref['$step']!r}")
        schema = self.tools[self.steps[ref["$step"]]["tool"]]["output_schema"]
        return _Value(_projected_schema(schema, output["path"], path))


# ── argument types ────────────────────────────────────────────────────────


def _check_limits(target: Mapping[str, Any], source: Mapping[str, Any], path: str) -> None:
    """Every bound of ``target`` is promised by ``source``."""
    for low, floor in (("minimum", float("-inf")), ("minItems", 0)):
        if source.get(low, floor) < target.get(low, floor):
            raise TemplateError("type_mismatch", path, f"the source may be below {low}")
    for high in ("maximum", "maxItems"):
        if source.get(high, float("inf")) > target.get(high, float("inf")):
            raise TemplateError("type_mismatch", path, f"the source may be above {high}")


def _check_object_fit(target: Mapping[str, Any], source: Mapping[str, Any], path: str) -> None:
    ours, theirs = target["properties"], source["properties"]
    if not set(theirs) <= set(ours) or not set(target["required"]) <= set(source["required"]):
        raise TemplateError("type_mismatch", path, "the source object has other members")
    for name in sorted(theirs):
        _check_fit(ours[name], theirs[name], path)


def _check_fit(target: Mapping[str, Any], source: Mapping[str, Any], path: str) -> None:
    """Refuse unless ``target`` accepts every value ``source`` allows."""
    if "enum" in source:
        for value in source["enum"]:
            check_value(target, value, path)
        return
    if "enum" in target:
        raise TemplateError("type_mismatch", path, "the source is not limited to the enum")
    ours, theirs = target["type"], source["type"]
    if ours != theirs and (ours, theirs) != ("number", "integer"):
        raise TemplateError("type_mismatch", path, f"needs {ours}, the source is {theirs}")
    _check_limits(target, source, path)
    if ours == "array":
        _check_fit(target["items"], source["items"], path)
    if ours == "object":
        _check_object_fit(target, source, path)


class _ArgumentCheck:
    """Checks one step's arguments against its tool's input schema."""

    def __init__(self, resolver: _Resolver, step: Mapping[str, Any]) -> None:
        self.resolver = resolver
        self.step = step

    def check(
        self, schema: Mapping[str, Any], value: Any, path: str, optional: bool = False
    ) -> None:
        kind = _reference_kind(value, path)
        if kind:
            found = self.resolver.value(self.step, kind, value, path)
            if found.optional and not optional:
                raise TemplateError("type_mismatch", path, "the source may be absent")
            _check_fit(schema, found.schema, path)
        elif next(_references(value, path), None) is None:
            check_value(schema, value, path)
        else:
            self._check_container(schema, value, path)

    def _check_container(self, schema: Mapping[str, Any], value: Any, path: str) -> None:
        """An array or object literal with references inside."""
        wanted = "array" if isinstance(value, list) else "object"
        if schema["type"] != wanted or "enum" in schema:
            raise TemplateError("type_mismatch", path, f"must be a literal {schema['type']}")
        if wanted == "array":
            # The length is known now; the items are checked one by one.
            open_items = {**schema, "items": {"type": "string"}}
            check_value(open_items, [""] * len(value), path)
            for index, item in enumerate(value):
                self.check(schema["items"], item, pointer(path, index))
        else:
            self._check_members(schema, value, path)

    def _check_members(self, schema: Mapping[str, Any], value: Any, path: str) -> None:
        for name in sorted(value):
            if name not in schema["properties"]:
                raise TemplateError("unknown_member", pointer(path, name), "is not an argument")
            optional = name not in schema["required"]
            self.check(schema["properties"][name], value[name], pointer(path, name), optional)
        for name in schema["required"]:
            if name not in value:
                raise TemplateError("missing_member", pointer(path, name), "is required")


# ── the graph ─────────────────────────────────────────────────────────────


def _check_edges(steps: list[dict[str, Any]]) -> None:
    known = {step["id"] for step in steps}
    for index, step in enumerate(steps):
        for position, parent in enumerate(step["depends_on"]):
            where = pointer("/steps", index, "depends_on", position)
            if parent not in known:
                raise TemplateError("unknown_reference", where, f"no step {parent!r}")
            if parent == step["id"]:
                raise TemplateError("dependency_cycle", where, "a step cannot wait for itself")


def _topological_order(steps: list[dict[str, Any]]) -> list[str]:
    """Step ids, parents first, the lowest id first among the ready ones."""
    waiting = {step["id"]: set(step["depends_on"]) for step in steps}
    ready = [name for name, parents in waiting.items() if not parents]
    heapq.heapify(ready)
    order: list[str] = []
    while ready:
        done = heapq.heappop(ready)
        order.append(done)
        for name, parents in waiting.items():
            if done in parents:
                parents.remove(done)
                if not parents:
                    heapq.heappush(ready, name)
    if len(order) != len(steps):
        stuck = ", ".join(sorted(set(waiting) - set(order)))
        raise TemplateError("dependency_cycle", "/steps", f"a cycle blocks: {stuck}")
    return order


# ── checks over the whole manifest ────────────────────────────────────────


def _check_outputs_exist(resolver: _Resolver, manifest: Mapping[str, Any]) -> None:
    for index, output in enumerate(manifest["outputs"]):
        where = pointer("/outputs", index, "from_output")
        source = resolver.output(output["from_step"], output["from_output"], where)
        if source["type"] != "file":
            raise TemplateError("type_mismatch", where, "is not a file output")


def _check_projections(tool: Mapping[str, Any], step: Mapping[str, Any], path: str) -> None:
    for index, output in enumerate(step["outputs"]):
        here = pointer(path, "outputs", index)
        found = _projected_schema(tool["output_schema"], output["path"], pointer(here, "path"))
        wanted = "string" if output["type"] == "file" else output["type"]
        if found["type"] != wanted:
            reason = f"the tool returns {found['type']} there"
            raise TemplateError("type_mismatch", pointer(here, "type"), reason)


def _check_steps(resolver: _Resolver, steps: list[dict[str, Any]]) -> None:
    for index, step in enumerate(steps):  # first, so a reference finds its tool
        path = pointer("/steps", index)
        _check_projections(resolver.tool(step, path), step, path)
    for index, step in enumerate(steps):
        path = pointer("/steps", index, "arguments")
        schema = resolver.tools[step["tool"]]["input_schema"]
        if _reference_kind(step["arguments"], path):
            raise TemplateError("bad_reference", path, "must be an object of named arguments")
        _ArgumentCheck(resolver, step).check(schema, step["arguments"], path)


# ── the R4 authoring DAG ──────────────────────────────────────────────────


def _r4_run_input(name: str, value: _Value, required: bool, input_type: str) -> dict[str, Any]:
    item: dict[str, Any] = {
        "name": name,
        "description": value.schema.get("description", ""),
        "type": input_type,
        "required": required,
    }
    if "default" in value.schema:
        item["default"] = value.schema["default"]
    return item


def _r4_run_inputs(resolver: _Resolver, schema: Mapping[str, Any]) -> list[dict[str, Any]]:
    items = [
        _r4_run_input(
            name,
            value,
            name in schema["required"],
            "file_list" if kind == "$input" else _R4_TYPES[value.schema["type"]],
        )
        for kind, values in resolver.run.items()
        for name, value in values.items()
    ]
    return _by_name(items)


def _r4_step_input(
    resolver: _Resolver, step: Mapping[str, Any], path: str, kind: str, ref: dict[str, str]
) -> dict[str, Any]:
    value = resolver.value(step, kind, ref, path)
    input_type, source = _R4_TYPES[value.schema["type"]], f"param/{ref[kind]}"
    if kind == "$input":
        input_type, source = "file_list", f"input/{ref[kind]}"
    elif kind == "$step":
        source = f"step/{ref[kind]}/{ref['output']}"
        if resolver.output(ref[kind], ref["output"], path)["type"] == "file":
            input_type = "file"
    return {
        "name": path.removeprefix("/"),
        "type": input_type,
        "required": not value.optional,
        "source": source,
    }


def _r4_step(resolver: _Resolver, step: dict[str, Any], server_id: str) -> dict[str, Any]:
    return {
        "id": step["id"],
        "description": step["description"],
        "step_type": "mcp_call",
        "tool_name": step["tool"],
        "depends_on": sorted(step["depends_on"]),
        "config": {"server_id": server_id, "arguments": step["arguments"]},
        "inputs": _by_name(
            [
                _r4_step_input(resolver, step, path, kind, ref)
                for path, kind, ref in _references(step["arguments"], "")
            ]
        ),
        "outputs": _by_name(
            [
                {"name": output["name"], "type": output["type"], "from_step": step["id"]}
                for output in step["outputs"]
            ]
        ),
    }


# ── the UMRS execution DAG ────────────────────────────────────────────────


def _umrs_step(step: dict[str, Any], server_id: str) -> dict[str, Any]:
    staged = {ref[kind] for _, kind, ref in _references(step["arguments"], "") if kind == "$input"}
    return {
        "name": step["id"],
        "entrypoint": MCP_STEP_ENTRYPOINT,
        "depends_on": sorted(step["depends_on"]),
        "config": {
            "server_id": server_id,
            "tool": step["tool"],
            "arguments": step["arguments"],
            "output_projections": _by_name(step["outputs"]),
        },
        "stage_inputs": {"params": sorted(staged), "prefixes": []},
    }


def _checked_context(context: ConversionContext) -> dict[str, str]:
    source = dict(context.source)
    texts = all(isinstance(item, str) and item.strip() for item in source.values())
    if not {"type", "path"} <= set(source) <= {"type", "path", "ref"} or not texts:
        raise TemplateError("bad_value", "", "context: source needs type, path and maybe ref")
    if not is_semver(context.adapter_version):
        raise TemplateError("bad_value", "", "context: adapter_version must be exact SemVer")
    return source


def _check_native(definition: dict[str, Any]) -> None:
    """The rules every uploaded workflow.json must meet.

    Without the step configs: they are checked already, and the advice on
    ``{{ }}`` in them (never evaluated here) runs regexes over package text."""
    bare = {**definition, "steps": [{**step, "config": {}} for step in definition["steps"]]}
    problems = errors_of(workflow_package_problems(bare))
    if problems:
        raise TemplateError("bad_value", "", f"native definition: {problems[0]}")


# ── the report ────────────────────────────────────────────────────────────


def _pins(manifest: Mapping[str, Any]) -> dict[str, Any]:
    package = manifest["package"]
    names = ("name", "version", "digest", "manifest_digest")
    return {
        "template": dict(manifest["template"]),
        "package": {name: package[name] for name in names},
        "key_id": package["verification"]["key_id"],
        "method": package["verification"]["method"],
    }


def _report(
    manifest: Mapping[str, Any], order: list[str], adapter_version: str, digest: str
) -> dict[str, Any]:
    names = ("name", "from_step", "from_output", "required")
    return {
        "schema_version": SCHEMA_VERSION,
        "converter_version": CONVERTER_VERSION,
        "adapter_version": adapter_version,
        "pins": _pins(manifest),
        "native_digest": digest,
        "step_order": order,
        "inputs": _by_name(
            [{"name": i["name"], "media_type": i.get("media_type")} for i in manifest["inputs"]]
        ),
        "outputs": _by_name([{name: o[name] for name in names} for o in manifest["outputs"]]),
    }


def convert_template(verified: VerifiedTemplate, context: ConversionContext) -> ConversionResult:
    """Compile a verified template to both DAGs, or raise one ``TemplateError``.

    The same template, context and ``CONVERTER_VERSION`` give the same bytes."""
    if not isinstance(verified, VerifiedTemplate):
        raise TypeError("convert_template takes the result of verify_template")
    source = _checked_context(context)
    manifest = parse_manifest(verified.canonical)
    schema = _parameter_schema(manifest)
    resolver = _Resolver(manifest, schema)
    _check_edges(manifest["steps"])
    order = _topological_order(manifest["steps"])
    _check_steps(resolver, manifest["steps"])
    _check_outputs_exist(resolver, manifest)

    server_id = manifest["trust"]["server_id"]
    steps = sorted(manifest["steps"], key=lambda step: step["id"])
    name, description = manifest["template"]["name"], manifest["description"]
    native = {
        "name": name,
        "version": manifest["template"]["version"],
        "description": description,
        "parameter_schema": schema,
        "source": source,
        "output": {"return_type": "file", "embedding_vector_size": 0},
        "steps": [_umrs_step(step, server_id) for step in steps],
    }
    _check_native(native)
    workflow_json = canonical_json(native)
    r4 = {
        "name": name,
        "description": description,
        "inputs": _r4_run_inputs(resolver, schema),
        "steps": [_r4_step(resolver, step, server_id) for step in steps],
        "outputs": _by_name(
            [
                {"name": o["name"], "type": o["type"], "from_step": o["from_step"]}
                for o in manifest["outputs"]
            ]
        ),
    }
    report = _report(manifest, order, context.adapter_version, sha256_digest(workflow_json))
    return ConversionResult(r4, native, workflow_json, report)
