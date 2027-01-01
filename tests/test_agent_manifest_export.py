"""Canonical UMRS-owned generic-agent contract generation (ADR-124 A2)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from umrs import agent_manifest as manifest
from umrs.agent_mcp import operations as mcp_operations
from umrs.model_registry.models import MODEL_TYPE_VALUES


def test_canonical_artifacts_match_the_umrs_app():
    assert manifest.drifted() == [], "run: python tools/umrs_agent_manifest.py --write"


def test_openapi_operation_ids_are_unique():
    document = manifest.build_openapi()
    operation_ids = [
        operation["operationId"]
        for path_item in document["paths"].values()
        for operation in path_item.values()
        if isinstance(operation, dict) and "operationId" in operation
    ]
    assert len(operation_ids) == len(set(operation_ids))

    download = document["paths"]["/umrs/files/download/{path}"]
    assert download["get"]["operationId"] == (
        "download_file_stream_umrs_files_download__path__get"
    )
    assert download["head"]["operationId"] == (
        "download_file_stream_umrs_files_download__path__head"
    )


@pytest.mark.parametrize("name", [manifest.MANIFEST_NAME, manifest.OPENAPI_NAME])
def test_the_packaged_copy_is_the_canonical_artifact(name):
    """The MCP server reads the copy in its package, not ``contracts/``."""
    packaged = Path(mcp_operations.__file__).parent / "contracts" / name
    assert packaged.read_bytes() == (manifest.OUT_DIR / name).read_bytes(), (
        f"copy contracts/umrs-http/v1/{name} to src/umrs/agent_mcp/contracts/"
    )


@pytest.mark.parametrize("model_type", MODEL_TYPE_VALUES)
def test_the_mcp_model_list_accepts_every_model_type(model_type):
    operations, _skipped = mcp_operations.build_operations(*mcp_operations.load_contract())
    (listing,) = [row for row in operations if row.name == "model_list"]
    assert mcp_operations.argument_problem(listing, {"model_type": model_type}) is None


def test_canonical_allowlist_is_the_generation_input(tmp_path, monkeypatch):
    source = tmp_path / manifest.ALLOWLIST_NAME
    source.write_text(json.dumps({"version": 1, "operations": []}), encoding="utf-8")
    monkeypatch.setattr(manifest, "build_openapi", lambda: {})
    artifacts, problems = manifest.render(allowlist_path=source)
    assert problems == []
    assert json.loads(artifacts[manifest.MANIFEST_NAME]) == {"operations": [], "version": 1}


def test_real_response_provenance_survives_generic_request_filtering():
    document = json.loads((manifest.OUT_DIR / manifest.OPENAPI_NAME).read_text())
    schemas = document["components"]["schemas"]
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


def test_upload_field_keeps_its_omitted_format_across_library_versions():
    """New FastAPI adds file.format; the generic contract omits it."""
    spec = {
        "openapi": "3.1.0",
        "info": {},
        "paths": {
            "/umrs/rag/upload": {
                "post": {
                    "operationId": "rag_upload",
                    "requestBody": {
                        "content": {
                            "multipart/form-data": {
                                "schema": {"$ref": "#/components/schemas/Body_rag_upload"}
                            }
                        }
                    },
                    "responses": {
                        "200": {
                            "content": {
                                "application/json": {
                                    "schema": {"$ref": "#/components/schemas/UploadReceipt"}
                                }
                            }
                        }
                    },
                }
            }
        },
        "components": {
            "schemas": {
                "Body_rag_upload": {
                    "properties": {"file": {"type": "string", "format": "binary"}}
                },
                "UploadReceipt": {"properties": {"status": {"type": "string"}}},
            }
        },
    }
    _, document, problems = manifest.build(
        spec, {"version": 1, "operations": [{"operation_id": "rag_upload"}]}
    )
    assert problems == []
    upload = document["components"]["schemas"]["Body_rag_upload"]
    assert upload["properties"]["file"] == {"type": "string"}


def test_cross_version_comparison_is_not_a_shape_check(monkeypatch):
    committed = json.dumps(
        {
            "info": {"x-generated-with": {"fastapi": "old"}},
            "paths": {"/x": {"post": {"description": "old"}}},
            "components": {"schemas": {"Body": {"properties": {"value": {"description": "old"}}}}},
        }
    )
    changed = json.loads(committed)
    changed["info"]["x-generated-with"]["fastapi"] = "new"
    changed["components"]["schemas"]["Body"]["properties"]["value"]["description"] = "new"
    monkeypatch.setattr(manifest, "generator_versions", lambda: {"fastapi": "new"})
    assert not manifest._same(manifest.OPENAPI_NAME, committed, json.dumps(changed))
    metadata_only = json.loads(committed)
    metadata_only["info"]["x-generated-with"]["fastapi"] = "new"
    assert manifest._same(manifest.OPENAPI_NAME, committed, json.dumps(metadata_only))
