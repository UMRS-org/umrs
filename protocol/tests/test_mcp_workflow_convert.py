"""The deterministic converter (ADR-136 "Conversion semantics")."""

from __future__ import annotations

import base64
import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import mcp_template_kit as kit
import pytest

from umrs_protocol import mcp_workflow_convert as mc
from umrs_protocol import mcp_workflow_template as mt

Manifest = dict[str, Any]


def refused(manifest: Manifest) -> tuple[str, str]:
    with pytest.raises(mt.TemplateError) as caught:
        kit.run(manifest)
    return caught.value.code, caught.value.path


def reversed_members(value: Any) -> Any:
    if isinstance(value, dict):
        return {name: reversed_members(value[name]) for name in reversed(list(value))}
    if isinstance(value, list):
        return [reversed_members(item) for item in value]
    return value


# ── golden and determinism ────────────────────────────────────────────────


def test_golden_conversion() -> None:
    golden = kit.golden()
    data = json.dumps(golden["contribution"]).encode()
    verified = kit.verify(data, base64.b64decode(golden["archive_b64"]))
    result = mc.convert_template(verified, kit.CONTEXT)
    assert result.r4_definition == golden["r4_definition"]
    assert result.umrs_definition == golden["umrs_definition"]
    assert result.report == golden["report"]
    assert result.workflow_json == mt.canonical_json(golden["umrs_definition"])
    assert mt.sha256_digest(result.workflow_json) == golden["report"]["native_digest"]


def test_member_order_does_not_change_the_result() -> None:
    golden = kit.golden()
    archive = base64.b64decode(golden["archive_b64"])
    turned = json.dumps(reversed_members(golden["contribution"]), indent=3).encode()
    result = mc.convert_template(kit.verify(turned, archive), kit.CONTEXT)
    assert result.workflow_json == mt.canonical_json(golden["umrs_definition"])
    assert mt.canonical_json(result.r4_definition) == mt.canonical_json(golden["r4_definition"])
    assert result.report == golden["report"]


def test_step_order_changes_no_edge_and_no_native_step() -> None:
    manifest = kit.base_manifest()
    manifest["steps"].reverse()
    result = kit.run(manifest)
    assert result.umrs_definition == kit.golden()["umrs_definition"]
    assert result.report["step_order"] == ["extract", "summarise"]


def test_only_a_verified_template_converts() -> None:
    with pytest.raises(TypeError):
        mc.convert_template(kit.base_manifest(), kit.CONTEXT)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("source", "adapter"),
    [
        ({}, "1.0.0"),
        ({"type": "local_path", "path": ".", "entrypoint": "x:Y"}, "1.0.0"),
        ({"type": "LOCAL", "path": "."}, "1.0.0"),
        ({"type": "local_path", "path": " "}, "1.0.0"),
        ({"type": "local_path", "path": "."}, "latest"),
    ],
)
def test_the_context_is_checked(source: dict[str, str], adapter: str) -> None:
    verified = kit.verify(*kit.seal(kit.base_manifest()))
    with pytest.raises(mt.TemplateError):
        mc.convert_template(verified, mc.ConversionContext(source, adapter))


# ── references ────────────────────────────────────────────────────────────


def _text_tool(properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    schema = {"type": "object", "additionalProperties": False}
    result = {"key": {"type": "string"}, "sizes": {"type": "integer"}}
    return {
        "input_schema": {**schema, "required": required, "properties": properties},
        "output_schema": {**schema, "required": ["key"], "properties": result},
    }


def rich_manifest(arguments: dict[str, Any], schema: dict[str, Any]) -> Manifest:
    """The base manifest with ``summarise`` taking these arguments instead."""
    manifest = kit.base_manifest()
    manifest["tools"]["documents.summarise"] = _text_tool(schema, sorted(schema))
    step = manifest["steps"][1]
    step["arguments"] = arguments
    step["outputs"][0]["path"] = "/key"
    return manifest


STRINGS = {"type": "array", "items": {"type": "string"}}


def test_references_inside_containers_keep_their_type_and_order() -> None:
    options = {
        "type": "object",
        "additionalProperties": False,
        "required": ["limit"],
        "properties": {"limit": {"type": "number"}, "note": {"type": "string"}},
    }
    arguments = {
        "texts": ["z", {"$step": "extract", "output": "text_file"}, {"$param": "language"}],
        "options": {"limit": {"$param": "top_k"}, "note": "{{ params.top_k }} ${HOME}"},
        "files": {"$input": "source_files"},
    }
    schema = {"texts": STRINGS, "options": options, "files": STRINGS}
    result = kit.run(rich_manifest(arguments, schema))
    native = result.umrs_definition["steps"][1]
    assert native["config"]["arguments"] == arguments
    assert native["stage_inputs"] == {"params": ["source_files"], "prefixes": []}
    inputs = result.r4_definition["steps"][1]["inputs"]
    assert [(i["name"], i["type"], i["source"]) for i in inputs] == [
        ("files", "file_list", "input/source_files"),
        ("options/limit", "int", "param/top_k"),
        ("texts/1", "file", "step/extract/text_file"),
        ("texts/2", "string", "param/language"),
    ]


@pytest.mark.parametrize(
    "reference",
    [
        {"$param": "language", "default": "en"},
        {"$param": 1},
        {"$step": "extract"},
        {"$input": "source_files", "$param": "language"},
        {"$env": "HOME"},
        {"$ref": "#/x"},
    ],
)
def test_malformed_references_are_refused(reference: Any) -> None:
    manifest = rich_manifest({"text": reference}, {"text": {"type": "string"}})
    assert refused(manifest) == ("bad_reference", "/steps/1/arguments/text")


@pytest.mark.parametrize(
    ("reference", "code"),
    [
        ({"$param": "missing"}, "unknown_reference"),
        ({"$param": "source_files"}, "unknown_reference"),
        ({"$input": "missing"}, "unknown_reference"),
        ({"$input": "source_files"}, "type_mismatch"),
        ({"$param": "top_k"}, "type_mismatch"),
        ({"$step": "missing", "output": "text"}, "unknown_reference"),
        ({"$step": "extract", "output": "missing"}, "unknown_reference"),
        ({"$step": "summarise", "output": "summary_file"}, "missing_edge"),
        (5, "type_mismatch"),
        (["a"], "type_mismatch"),
        ([{"$param": "language"}], "type_mismatch"),
    ],
)
def test_arguments_must_resolve_and_fit(reference: Any, code: str) -> None:
    manifest = rich_manifest({"text": reference}, {"text": {"type": "string"}})
    assert refused(manifest) == (code, "/steps/1/arguments/text")


def test_a_data_reference_never_adds_an_edge() -> None:
    manifest = kit.base_manifest()
    manifest["steps"][1]["depends_on"] = []
    assert refused(manifest) == ("missing_edge", "/steps/1/arguments/text")


def test_arguments_are_the_declared_ones() -> None:
    manifest = kit.base_manifest()
    manifest["steps"][1]["arguments"]["shell"] = "x"
    assert refused(manifest) == ("unknown_member", "/steps/1/arguments/shell")
    del manifest["steps"][1]["arguments"]["shell"]
    del manifest["steps"][1]["arguments"]["top_k"]
    assert refused(manifest) == ("missing_member", "/steps/1/arguments/top_k")


@pytest.mark.parametrize(
    ("target", "accepted"),
    [
        ({"type": "integer", "minimum": 1, "maximum": 50}, True),
        ({"type": "number"}, True),
        ({"type": "integer", "maximum": 49}, False),
        ({"type": "integer", "minimum": 2}, False),
        ({"type": "integer", "enum": [5]}, False),
    ],
)
def test_a_source_must_fit_for_every_value_it_can_take(target: Any, accepted: bool) -> None:
    manifest = rich_manifest({"n": {"$param": "top_k"}}, {"n": target})
    if accepted:
        kit.run(manifest)
    else:
        assert refused(manifest) == ("type_mismatch", "/steps/1/arguments/n")


@pytest.mark.parametrize(("allowed", "accepted"), [(["en", "ja", "fr"], True), (["en"], False)])
def test_an_enum_source_is_compared_value_by_value(allowed: list[str], accepted: bool) -> None:
    schema = {"lang": {"type": "string", "enum": allowed}}
    manifest = rich_manifest({"lang": {"$param": "language"}}, schema)
    if accepted:
        kit.run(manifest)
    else:
        assert refused(manifest)[0] == "type_mismatch"


def test_a_value_that_may_be_absent_fills_only_an_optional_argument() -> None:
    manifest = kit.base_manifest()
    manifest["parameters"]["required"] = []
    kit.run(manifest)  # "language" is optional for documents.extract
    manifest["tools"]["documents.extract"]["input_schema"]["required"] = ["files", "language"]
    assert refused(manifest) == ("type_mismatch", "/steps/0/arguments/language")


def test_a_parameter_and_an_input_cannot_share_a_name() -> None:
    manifest = kit.base_manifest()
    manifest["inputs"][0]["name"] = "language"
    assert refused(manifest) == ("duplicate_name", "/inputs/0/name")


# ── graph, tools and outputs ──────────────────────────────────────────────


@pytest.mark.parametrize(
    ("edges", "found"),
    [
        ((["summarise"], ["extract"]), ("dependency_cycle", "/steps")),
        ((["extract"], []), ("dependency_cycle", "/steps/0/depends_on/0")),
        (([], ["missing"]), ("unknown_reference", "/steps/1/depends_on/0")),
    ],
)
def test_the_graph_is_checked(edges: tuple[list[str], list[str]], found: tuple[str, str]) -> None:
    manifest = kit.base_manifest()
    for step, parents in zip(manifest["steps"], edges, strict=True):
        step["depends_on"] = parents
    assert refused(manifest) == found


def _set_tool(manifest: Manifest) -> None:
    manifest["steps"][1]["tool"] = "documents.delete"


def _set_pointer(manifest: Manifest) -> None:
    manifest["steps"][0]["outputs"][0]["path"] = "/missing"


def _set_type(manifest: Manifest) -> None:
    manifest["steps"][0]["outputs"][0]["type"] = "integer"


def _optional_member(manifest: Manifest) -> None:
    manifest["tools"]["documents.extract"]["output_schema"]["required"] = ["text_key"]


def _number_as_file(manifest: Manifest) -> None:
    schema = manifest["tools"]["documents.summarise"]["output_schema"]
    schema["properties"]["summary_key"] = {"type": "integer"}


def _scalar_final(manifest: Manifest) -> None:
    manifest["outputs"][0].update(from_step="extract", from_output="text")


def _unknown_final(manifest: Manifest) -> None:
    manifest["outputs"][0]["from_output"] = "missing"


@pytest.mark.parametrize(
    ("edit", "found"),
    [
        (_set_tool, ("unknown_reference", "/steps/1/tool")),
        (_set_pointer, ("bad_reference", "/steps/0/outputs/0/path")),
        (_optional_member, ("bad_reference", "/steps/0/outputs/0/path")),
        (_set_type, ("type_mismatch", "/steps/0/outputs/0/type")),
        (_number_as_file, ("type_mismatch", "/steps/1/outputs/0/type")),
        (_scalar_final, ("type_mismatch", "/outputs/0/from_output")),
        (_unknown_final, ("unknown_reference", "/outputs/0/from_output")),
    ],
)
def test_tools_and_outputs_are_checked(
    edit: Callable[[Manifest], None], found: tuple[str, str]
) -> None:
    manifest = kit.base_manifest()
    edit(manifest)
    assert refused(manifest) == found


@pytest.mark.parametrize(
    ("path", "accepted"),
    [("/a~1b/0", True), ("/a~1b/1", False), ("/a~1b/00", False), ("/a~1b/-", False)],
)
def test_pointers_reach_only_items_that_always_exist(path: str, accepted: bool) -> None:
    manifest = kit.base_manifest()
    schema = manifest["tools"]["documents.summarise"]["output_schema"]
    schema["properties"]["a/b"] = {**STRINGS, "minItems": 1}
    schema["required"].append("a/b")
    manifest["steps"][1]["outputs"][0]["path"] = path
    if accepted:
        kit.run(manifest)
    else:
        assert refused(manifest) == ("bad_reference", "/steps/1/outputs/0/path")


# ── nothing from the package runs ─────────────────────────────────────────

_WATCH = """
import base64, json, sys
sys.path[:0] = sys.argv[1:3]
import mcp_template_kit as kit

def once():
    manifest = kit.base_manifest()
    evil = b"raise SystemExit('package code ran')"
    names = ("__init__.py", "setup.py", "conftest.py", "documents.py", "__main__.py")
    files = [(f"{kit.ROOT}/{name}", evil) for name in names]
    archive = kit.zip_bytes([kit.manifest_entry(manifest), *files])
    data, archive = kit.seal(manifest, archive)
    seen.clear()
    kit.convert.convert_template(kit.verify(data, archive), kit.CONTEXT)
    return list(seen)

seen = []
sys.addaudithook(lambda name, args: seen.append(name))
once()  # the standard library's own lazy imports happen here
path = list(sys.path)
events = once()
print(json.dumps({"events": events, "path_kept": path == sys.path,
                  "loaded": [m for m in ("documents", "setup") if m in sys.modules]}))
"""


def test_conversion_imports_runs_and_opens_nothing() -> None:
    here = Path(__file__).resolve().parent
    out = subprocess.run(
        [sys.executable, "-I", "-c", _WATCH, str(here), str(here.parent / "src")],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    result = json.loads(out.stdout)
    assert result["loaded"] == [] and result["path_kept"]
    watched = ("import", "exec", "compile", "open", "subprocess.", "os.", "socket.", "ctypes.")
    assert [name for name in result["events"] if name.startswith(watched)] == []
