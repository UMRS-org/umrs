"""Canonical UMRS-owned generic-agent contract generation (ADR-124 A2)."""

from __future__ import annotations

import json

from umrs import agent_manifest as manifest


def test_canonical_artifacts_match_the_umrs_app():
    assert manifest.drifted() == [], "run: python tools/umrs_agent_manifest.py --write"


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
