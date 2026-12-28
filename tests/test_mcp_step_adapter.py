"""Typed MCP argument resolution and the fail-closed execution boundary."""

from __future__ import annotations

import builtins
import subprocess
from typing import Any

import pytest
from umrs.pipeline_sdk.step import StepContext, StepResult
from umrs.pipeline_sdk.templates.mcp_step import (
    MCPBrokerUnavailable,
    MCPStep,
    MCPStepError,
    project_outputs,
    resolve_arguments,
    resolve_supplied_values,
)


def _ctx(
    parameters: dict[str, Any] | None = None,
    parents: dict[str, StepResult] | None = None,
    config: dict[str, Any] | None = None,
) -> StepContext:
    return StepContext(
        s3=None,
        input_bucket="input",
        input_keys=[],
        output_bucket="output",
        config={"_workflow_params": parameters or {}, **(config or {})},
        parent_results=parents or {},
    )


def _config(arguments: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "server_id": "example-mcp",
        "tool": "documents.summarise",
        "arguments": arguments or {"text": {"$param": "text"}},
        "output_projections": [
            {"name": "text", "type": "string", "path": "/text"},
            {"name": "text_file", "type": "file", "path": "/text_key"},
        ],
    }


def test_nested_arguments_use_only_named_parameters_and_declared_parent_values() -> None:
    parent = StepResult(
        output_keys=["out/text.txt"],
        extra={
            "mcp_outputs": {"text": "extracted", "text_file": "out/text.txt"},
            "mcp_file_outputs": ["text_file"],
        },
    )
    ctx = _ctx(
        {"language": "en", "source_files": ["in/b.pdf", "in/a.pdf"]},
        {"extract": parent},
    )
    arguments = {
        "options": {
            "language": {"$param": "language"},
            "text": {"$step": "extract", "output": "text"},
        },
        "files": [{"$input": "source_files"}, {"$step": "extract", "output": "text_file"}],
        "literal": {"enabled": True, "count": 2},
    }

    assert resolve_arguments(arguments, ctx) == {
        "options": {"language": "en", "text": "extracted"},
        "files": [["in/b.pdf", "in/a.pdf"], "out/text.txt"],
        "literal": {"enabled": True, "count": 2},
    }


def test_supplied_value_helper_is_pure_and_preserves_file_order() -> None:
    supplied = {"source_files": ["z.pdf", "a.pdf"], "language": "en"}
    arguments = {"files": {"$input": "source_files"}, "language": {"$param": "language"}}

    first = resolve_supplied_values(arguments, supplied)
    second = resolve_supplied_values(arguments, supplied)

    assert first == second == {"files": ["z.pdf", "a.pdf"], "language": "en"}
    assert supplied == {"source_files": ["z.pdf", "a.pdf"], "language": "en"}


def test_projection_is_deterministic_and_returns_native_file_output_keys() -> None:
    projections = [
        {"name": "summary_file", "type": "file", "path": "/summary_key"},
        {"name": "text", "type": "string", "path": "/nested/text"},
        {"name": "escaped", "type": "string", "path": "/a~1b/~0key"},
        {"name": "text_file", "type": "file", "path": "/text_key"},
    ]
    tool_result = {
        "summary_key": "out/summary.txt",
        "nested": {"text": "hello"},
        "a/b": {"~key": "escaped"},
        "text_key": "out/text.txt",
    }

    first = project_outputs(tool_result, projections)
    second = project_outputs(tool_result, projections)

    assert first.to_dict() == second.to_dict()
    assert first.output_keys == ["out/summary.txt", "out/text.txt"]
    assert first.extra == {
        "mcp_outputs": {
            "summary_file": "out/summary.txt",
            "text": "hello",
            "escaped": "escaped",
            "text_file": "out/text.txt",
        },
        "mcp_file_outputs": ["summary_file", "text_file"],
    }


def test_empty_declared_string_output_is_valid() -> None:
    result = project_outputs(
        {"text": ""},
        [{"name": "text", "type": "string", "path": "/text"}],
    )

    assert result.output_keys == []
    assert result.extra["mcp_outputs"] == {"text": ""}


def test_projected_parent_file_must_be_declared_and_native() -> None:
    parent = project_outputs(
        {"text": "hello", "text_key": "out/text.txt"},
        [
            {"name": "text", "type": "string", "path": "/text"},
            {"name": "text_file", "type": "file", "path": "/text_key"},
        ],
    )
    ctx = _ctx(parents={"extract": parent})

    assert resolve_arguments({"file": {"$step": "extract", "output": "text_file"}}, ctx) == {
        "file": "out/text.txt"
    }
    with pytest.raises(MCPStepError) as caught:
        resolve_arguments({"file": {"$step": "extract", "output": "other"}}, ctx)
    assert caught.value.code == "undeclared_parent_output"


def test_declared_parent_file_must_be_present_in_native_output_keys() -> None:
    parent = project_outputs(
        {"text": "hello", "text_key": "out/text.txt"},
        [
            {"name": "text", "type": "string", "path": "/text"},
            {"name": "text_file", "type": "file", "path": "/text_key"},
        ],
    )
    parent.output_keys.clear()
    ctx = _ctx(parents={"extract": parent})

    with pytest.raises(MCPStepError) as caught:
        resolve_arguments({"file": {"$step": "extract", "output": "text_file"}}, ctx)

    assert caught.value.code == "unavailable_parent_output"
    assert resolve_arguments({"text": {"$step": "extract", "output": "text"}}, ctx) == {
        "text": "hello"
    }


def test_legacy_scalar_parent_needs_no_file_type_metadata() -> None:
    for output_keys in ([], ["out/unrelated.txt"]):
        parent = StepResult(
            output_keys=output_keys,
            extra={"mcp_outputs": {"text": "hello", "empty": ""}},
        )
        ctx = _ctx(parents={"extract": parent})

        assert resolve_arguments(
            {
                "text": {"$step": "extract", "output": "text"},
                "empty": {"$step": "extract", "output": "empty"},
            },
            ctx,
        ) == {"text": "hello", "empty": ""}


def test_parent_without_declared_output_types_fails_closed_for_native_key() -> None:
    parent = StepResult(
        output_keys=["out/file.txt"],
        extra={"mcp_outputs": {"file": "out/file.txt"}},
    )

    with pytest.raises(MCPStepError) as caught:
        resolve_arguments(
            {"file": {"$step": "extract", "output": "file"}},
            _ctx(parents={"extract": parent}),
        )

    assert caught.value.code == "unavailable_parent_output"


def test_parent_output_keys_are_not_an_undeclared_all_files_fan_in() -> None:
    parent = StepResult(output_keys=["out/secret.txt"], extra={"mcp_outputs": {"text": "ok"}})
    ctx = _ctx(parents={"extract": parent})

    with pytest.raises(MCPStepError) as caught:
        resolve_arguments({"file": {"$step": "extract", "output": "secret"}}, ctx)

    assert caught.value.code == "undeclared_parent_output"


@pytest.mark.parametrize(
    ("value", "code"),
    [
        ({"$param": "missing"}, "missing_parameter"),
        ({"$input": "missing"}, "missing_parameter"),
        ({"$step": "absent", "output": "text"}, "unavailable_parent"),
        ({"$step": "extract", "output": "missing"}, "undeclared_parent_output"),
        ({"$param": "language", "extra": "en"}, "wrong_reference_shape"),
        ({"$step": "extract"}, "wrong_reference_shape"),
        ({"$input": 3}, "wrong_reference_shape"),
        ({"$unknown": "language"}, "wrong_reference_shape"),
    ],
)
def test_bad_or_unavailable_references_are_structured(value: Any, code: str) -> None:
    parent = StepResult(output_keys=[], extra={"mcp_outputs": {"text": "ok"}})
    ctx = _ctx({"language": "en"}, {"extract": parent})

    with pytest.raises(MCPStepError) as caught:
        resolve_arguments({"argument": value}, ctx)

    assert caught.value.code == code
    assert caught.value.path == "/arguments/argument"
    assert caught.value.to_dict()["reason"]


def test_missing_or_wrongly_typed_file_keys_fail_before_projection_or_execution() -> None:
    with pytest.raises(MCPStepError) as caught:
        resolve_supplied_values({"files": {"$input": "files"}}, {"files": ["ok", 3]})
    assert caught.value.code == "non_string_file_key"

    with pytest.raises(MCPStepError) as caught:
        project_outputs(
            {"key": 3},
            [{"name": "file", "type": "file", "path": "/key"}],
        )
    assert caught.value.code == "non_string_file_key"


@pytest.mark.parametrize("pointer", ["key", "/bad~2escape", "/missing", "/items/01", "/items/-"])
def test_malformed_or_unavailable_pointers_are_structured(pointer: str) -> None:
    with pytest.raises(MCPStepError) as caught:
        project_outputs(
            {"key": "value", "items": ["zero"]},
            [{"name": "value", "type": "string", "path": pointer}],
        )

    assert caught.value.code in {"malformed_pointer", "unavailable_output"}
    assert caught.value.path == "/output_projections/0/path"


def test_oversized_array_index_is_a_structured_pointer_error() -> None:
    pointer = "/items/" + "9" * 5000
    with pytest.raises(MCPStepError) as caught:
        project_outputs(
            {"items": ["zero"]},
            [{"name": "value", "type": "string", "path": pointer}],
        )

    assert caught.value.code in {"malformed_pointer", "unavailable_output"}
    assert caught.value.path == "/output_projections/0/path"


def test_oversized_projected_number_is_a_structured_type_error() -> None:
    with pytest.raises(MCPStepError) as caught:
        project_outputs(
            {"number": 10**10000},
            [{"name": "number", "type": "number", "path": "/number"}],
        )

    assert caught.value.code == "wrong_type"
    assert caught.value.path == "/output_projections/0"


def test_parent_output_keys_must_be_native_string_keys() -> None:
    parent = StepResult(
        output_keys=[3],
        extra={"mcp_outputs": {"file": "out/file.txt"}},
    )
    with pytest.raises(MCPStepError) as caught:
        resolve_arguments(
            {"file": {"$step": "extract", "output": "file"}},
            _ctx(parents={"extract": parent}),
        )
    assert caught.value.code == "non_string_file_key"


def test_run_validates_then_refuses_trusted_execution_without_imports_or_subprocesses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    step = MCPStep()
    step.setup(_config())
    ctx = _ctx({"text": "supplied"})
    real_import = builtins.__import__

    def no_execution_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "subprocess" or name.startswith(("mcp", "requests", "httpx")):
            raise AssertionError(f"execution import attempted: {name}")
        return real_import(name, *args, **kwargs)

    def no_subprocess(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("subprocess attempted")

    monkeypatch.setattr(builtins, "__import__", no_execution_import)
    monkeypatch.setattr(subprocess, "run", no_subprocess)
    monkeypatch.setattr(subprocess, "Popen", no_subprocess)

    with pytest.raises(MCPBrokerUnavailable) as caught:
        step.run(ctx)

    assert caught.value.code == "trusted_broker_unavailable"
    assert "no tool was executed" in caught.value.reason


def test_run_does_not_apply_a_missing_parameter_default() -> None:
    step = MCPStep()
    step.setup(_config({"top_k": {"$param": "top_k"}}))

    with pytest.raises(MCPStepError) as caught:
        step.run(_ctx())

    assert caught.value.code == "missing_parameter"
