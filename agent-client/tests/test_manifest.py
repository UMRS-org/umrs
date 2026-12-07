"""The standalone adapter consumes only the generated UMRS manifest."""

from umrs_mcp.manifest import (
    _agent_body_fields,
    argument_problem,
    build_operation,
    build_operations,
    load_contract,
)


def _operations(max_risk="safe"):
    return build_operations(*load_contract(), max_risk=max_risk)


def test_safe_profile_excludes_mutation_and_companion_only_operations():
    operations, skipped = _operations()
    names = {operation.name for operation in operations}
    assert {
        "agent_brief",
        "model_list",
        "model_details",
        "endpoint_list",
        "endpoint_status",
        "workflow_list",
        "workflow_describe",
        "workflow_plan",
        "job_events",
    } <= names
    assert not {"workflow_run", "workflow_cancel", "job_cancel", "job_retry"} & names
    assert not {"workflow_commit", "rag_upload", "model_get"} & names
    assert "workflow_run" in skipped


def test_elevated_profile_uses_existing_names():
    operations, _ = _operations("elevated")
    names = {operation.name for operation in operations}
    assert {"workflow_run", "workflow_cancel", "job_cancel", "job_retry"} <= names
    assert "job_commit" not in names


def test_input_schema_is_closed_and_nested():
    operations, _ = _operations("elevated")
    run = next(operation for operation in operations if operation.name == "workflow_run")
    assert run.input_schema["additionalProperties"] is False
    assert run.input_schema["properties"]["parameters"]["type"] == "object"
    assert "grant_id" not in run.input_schema["properties"]


def test_discovery_schemas_hide_legacy_identity_inputs():
    operations, _ = _operations()
    hidden = {"user_id", "project_memberships", "authorization", "x-project-id"}
    for operation in operations:
        assert not hidden & set(operation.input_schema["properties"]), operation.name


def test_signing_fields_are_filtered_even_if_a_future_contract_contains_them():
    manifest, openapi = load_contract()
    trigger = openapi["components"]["schemas"]["WorkflowTriggerRequest"]["properties"]
    for name in ("grant_id", "intent", "signature"):
        trigger[name] = {"type": "string"}
    row = next(row for row in manifest["operations"] if row["operation_id"] == "workflow_run")
    op = openapi["paths"][row["path"]][row["method"].lower()]
    operation = build_operation(row, op, openapi["components"]["schemas"])
    assert not {"grant_id", "intent", "signature"} & set(operation.input_schema["properties"])


def test_bad_arguments_are_rejected_before_split_or_http():
    operations, _ = _operations()
    describe = next(operation for operation in operations if operation.name == "workflow_describe")
    assert "unexpected argument" in argument_problem(describe, {"ghost": 1})
    assert "missing required argument" in argument_problem(describe, {})
    assert argument_problem(describe, {"workflow_name": "relax"}) is None


def test_path_values_cannot_escape_the_route():
    operations, _ = _operations()
    describe = next(operation for operation in operations if operation.name == "workflow_describe")
    path, _, _ = describe.split({"workflow_name": "a/b c"})
    assert path.endswith("/workflows/a%2Fb%20c")
    try:
        describe.split({"workflow_name": ".."})
    except ValueError as exc:
        assert "not a valid path value" in str(exc)
    else:
        raise AssertionError("dot-dot path segment unexpectedly accepted")


def test_schema_types_are_enforced_before_http():
    operations, _ = _operations()
    describe = next(operation for operation in operations if operation.name == "workflow_describe")
    problem = argument_problem(describe, {"workflow_name": 42})
    assert "type validation" in problem


def test_generated_operation_enums_reject_invalid_filters_before_http():
    """Exercise the enum shape emitted by FastAPI without requiring regenerated mirrors."""
    filters = {
        "scope": ["system", "project", "user"],
        "model_type": ["llm", "embedding", "vision", "reranker", "ocr", "vlm"],
        "status": ["staging", "available", "deprecated"],
    }
    operation = build_operation(
        {
            "operation_id": "model_list",
            "method": "GET",
            "path": "/umrs/models",
            "risk": "safe",
            "taint": "none",
            "tool": "model_list",
        },
        {
            "parameters": [
                {
                    "in": "query",
                    "name": name,
                    "required": False,
                    "schema": {
                        "anyOf": [
                            {"type": "string", "enum": values},
                            {"type": "null"},
                        ]
                    },
                }
                for name, values in filters.items()
            ]
        },
        {},
    )

    for name, values in filters.items():
        assert operation.input_schema["properties"][name]["enum"] == values
        problem = argument_problem(operation, {name: "invented"})
        assert "failed enum validation" in problem
        assert argument_problem(operation, {name: values[0]}) is None


def test_real_response_provenance_is_preserved_while_trigger_inputs_stay_filtered():
    _, openapi = load_contract()
    schemas = openapi["components"]["schemas"]
    expected = {
        "WorkflowCommitResponse": {"intent_id", "grant_id", "run_spec_id"},
        "WorkflowPlanResponse": {"requires_intent", "grant_id"},
        "WorkflowTriggerResponse": {"intent_id", "grant_id", "run_spec_id"},
    }
    for name, fields in expected.items():
        assert fields <= set(schemas[name]["properties"])
    assert not {"grant_id", "intent", "signature"} & set(
        schemas["WorkflowTriggerRequest"]["properties"]
    )


def test_reserved_body_fields_are_filtered_from_every_operation():
    body = {
        "type": "object",
        "properties": {
            "parameters": {"type": "object"},
            "grant_id": {"type": "string"},
            "intent": {"type": "string"},
            "signature": {"type": "string"},
        },
        "required": ["parameters", "grant_id", "intent", "signature"],
    }
    fields, required = _agent_body_fields(body)
    assert set(fields) == {"parameters"}
    assert required == ["parameters"]


def test_reserved_query_input_excludes_the_operation():
    manifest, openapi = load_contract()
    row = next(row for row in manifest["operations"] if row["operation_id"] == "workflow_plan")
    op = openapi["paths"][row["path"]][row["method"].lower()]
    op.setdefault("parameters", []).append(
        {"in": "query", "name": "signature", "schema": {"type": "string"}}
    )
    _, skipped = build_operations(manifest, openapi)
    assert "not agent-settable" in skipped["workflow_plan"]
