"""The result manifest's wire form (ADR-128 D-3).

``golden/result_manifest.json`` is schema version 1. A failing test is a wire
change that clients see: an added field is allowed (add it to the file), a
renamed or removed one needs a new ``SCHEMA_VERSION``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from umrs_protocol import result_manifest as rm

GOLDEN: dict[str, Any] = json.loads(
    (Path(__file__).parent / "golden" / "result_manifest.json").read_text(encoding="utf-8")
)


def test_golden_manifest_round_trips() -> None:
    manifest = rm.ResultManifest.from_dict(GOLDEN)
    assert manifest.schema_version == rm.SCHEMA_VERSION == 1
    assert manifest.to_dict() == GOLDEN
    checksum = manifest.outputs[0].checksum
    assert checksum is not None and checksum.state in rm.CHECKSUM_STATES
    assert manifest.outputs[1].checksum is None


def test_execution_manifest_round_trip() -> None:
    record = {
        "pipeline_name": "cell-segmentation",
        "pipeline_version": "1.2.0",
        "trigger": "api",
        "tags": {"purpose": "test"},
        "created_at": "2026-12-18T01:05:00+00:00",
        "trace_ids": ["trace-1"],
        "provenance": {"job_id": "job-0001", "spec": {"answer": 42}},
        "model_pins": [{"name": "sam3", "version": "1"}],
        "environment": {"python_version": "3.11", "env_vars": {"offline": "1"}},
        "code_versions": [{"commit_sha": "abc123", "dirty": False}],
    }
    manifest = rm.ResultManifest(
        execution_id="wf-1", status="succeeded", execution_manifest=record
    )
    wire = manifest.to_dict()
    assert wire["execution_manifest"] == record
    assert rm.ResultManifest.from_dict(wire).to_dict() == wire

    newer = json.loads(json.dumps(wire))
    newer["execution_manifest"]["later"] = {"ignored": True}
    assert rm.ResultManifest.from_dict(newer).to_dict() == wire

    absent = rm.ResultManifest.from_dict({"execution_id": "wf-1", "status": "succeeded"})
    assert absent.execution_manifest is None
    assert absent.to_dict()["execution_manifest"] is None


@pytest.mark.parametrize("section", ["source", "models", "steps", "inputs", "outputs"])
def test_fields_of_a_newer_server_are_ignored(section: str) -> None:
    newer = json.loads(json.dumps(GOLDEN))
    newer["later"] = {"x": 1}
    part = newer[section] if section == "source" else newer[section][0]
    part["later"] = 1
    newer["outputs"][0]["checksum"]["later"] = 1
    assert rm.ResultManifest.from_dict(newer).to_dict() == GOLDEN


def test_unknown_values_are_null() -> None:
    wire = rm.ResultManifest.from_dict({"execution_id": "wf-1", "status": "running"}).to_dict()
    assert wire["partial"] is True
    for name in ("project_id", "job_id", "attempt_id", "attempt_no", "error", "next_cursor"):
        assert wire[name] is None
    assert wire["source"] == {"name": None, "version": None, "sha256": None}
    assert wire["outputs"] == [] and wire["outputs_total"] == 0
