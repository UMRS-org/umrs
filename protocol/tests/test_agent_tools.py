"""The stdlib-only manifest projection is shared without a client framework."""

import pytest

from umrs_protocol.agent_tools import basic_argument_problem, build_operations

MANIFEST = {
    "operations": [
        {
            "operation_id": "workflow_run",
            "tool": "workflow_run",
            "risk": "elevated",
            "taint": "none",
            "scope": "mcp-eligible",
            "method": "POST",
            "path": "/umrs/workflows/{workflow_name}/trigger",
        },
        {
            "operation_id": "workflow_commit",
            "tool": "job_commit",
            "risk": "elevated",
            "taint": "none",
            "scope": "companion-only",
            "method": "POST",
            "path": "/umrs/workflows/{workflow_name}/commit",
        },
    ]
}


def _openapi():
    body = {
        "type": "object",
        "properties": {
            "parameters": {"type": "object"},
            "grant_id": {"type": "string"},
            "intent": {"type": "string"},
            "signature": {"type": "string"},
        },
        "required": ["parameters", "signature"],
    }
    operation = {
        "summary": "Trigger workflow",
        "parameters": [
            {
                "in": "path",
                "name": "workflow_name",
                "required": True,
                "schema": {"type": "string"},
            },
            {"in": "header", "name": "x-verified-hmac", "schema": {"type": "string"}},
        ],
        "requestBody": {"content": {"application/json": {"schema": body}}},
    }
    return {
        "paths": {"/umrs/workflows/{workflow_name}/trigger": {"post": operation}},
        "components": {"schemas": {}},
    }


def test_elevated_projection_closes_schema_and_removes_authorization_material():
    operations, skipped = build_operations(MANIFEST, _openapi(), max_risk="elevated")
    assert skipped == {}
    operation = operations[0]
    assert operation.name == "workflow_run"
    assert set(operation.input_schema["properties"]) == {"workflow_name", "parameters"}
    assert operation.input_schema["additionalProperties"] is False
    assert operation.input_schema["required"] == ["workflow_name", "parameters"]


def test_safe_profile_and_companion_scope_cannot_execute():
    operations, skipped = build_operations(MANIFEST, _openapi())
    assert operations == []
    assert "workflow_run" in skipped
    assert not any(operation.name == "workflow_commit" for operation in operations)


def test_reserved_parameter_excludes_an_operation_instead_of_rerouting():
    spec = _openapi()
    operation = spec["paths"]["/umrs/workflows/{workflow_name}/trigger"]["post"]
    operation["parameters"].append(
        {"in": "query", "name": "signature", "schema": {"type": "string"}}
    )
    operations, skipped = build_operations(MANIFEST, spec, max_risk="elevated")
    assert operations == []
    assert "not agent-settable" in skipped["workflow_run"]


def test_path_encoding_and_basic_prechecks():
    operations, _ = build_operations(MANIFEST, _openapi(), max_risk="elevated")
    operation = operations[0]
    path, query, body = operation.split({"workflow_name": "a/b c", "parameters": {"x": 1}})
    assert path == "/gw/workflows/a%2Fb%20c/trigger"
    assert query == {}
    assert body == {"parameters": {"x": 1}}
    assert "missing required" in basic_argument_problem(operation, {})
    assert "unexpected argument" in basic_argument_problem(operation, {"other": 1})
    with pytest.raises(ValueError, match="not a valid path value"):
        operation.split({"workflow_name": "..", "parameters": {}})


def test_unfiltered_mode_preserves_r4s_legacy_privileged_surface():
    manifest = {"operations": [{**MANIFEST["operations"][0], "risk": "privileged"}]}
    operations, skipped = build_operations(manifest, _openapi(), max_risk=None)
    assert [operation.name for operation in operations] == ["workflow_run"]
    assert skipped == {}
    _, skipped = build_operations(manifest, _openapi(), max_risk="elevated")
    assert "workflow_run" in skipped
