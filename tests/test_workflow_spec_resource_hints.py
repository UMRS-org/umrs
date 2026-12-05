"""Unit tests for the optional routing/resource hint fields on StepSpec.

These guard the back-compat invariants:
  * existing workflow.json without hints round-trips byte-stable
  * hints round-trip when present
  * unknown capability tags warn but don't fail
  * unknown model_type fails validation
"""

from __future__ import annotations

import json
import logging

import pytest
from umrs.pipeline_sdk.workflow import (
    KNOWN_CAPABILITY_TAGS,
    KNOWN_MODEL_TYPES,
    StepSpec,
)


def test_legacy_step_round_trips_without_new_fields():
    """A spec that doesn't declare hints must round-trip without leaking
    default-empty routing fields into the JSON shape."""

    raw = {
        "name": "embed",
        "entrypoint": "umrs.pipeline_sdk.templates.llm_step:LLMStep",
        "config": {"model": "rivault-llm-static"},
    }
    spec = StepSpec.from_dict(raw)
    spec.validate()

    out = spec.to_dict()
    # No hint keys must appear when defaults are unchanged.
    assert "requires" not in out
    assert "model" not in out
    assert "lora" not in out
    assert "model_type" not in out
    assert "routing_hints" not in out

    # And the original keys are preserved exactly.
    assert out == {
        "name": "embed",
        "entrypoint": "umrs.pipeline_sdk.templates.llm_step:LLMStep",
        "config": {"model": "rivault-llm-static"},
    }


def test_step_with_hints_round_trips():
    raw = {
        "name": "vision_dense",
        "entrypoint": "umrs.pipeline_sdk.templates.vision_step:VisionStep",
        "config": {"mode": "dense"},
        "requires": ["vision", "gpu"],
        "model": "vlm-large",
        "lora": "planner_v1",
        "model_type": "vision",
        "routing_hints": {"latency": "high"},
    }
    spec = StepSpec.from_dict(raw)
    spec.validate()
    assert spec.requires == ["vision", "gpu"]
    assert spec.model == "vlm-large"
    assert spec.lora == "planner_v1"
    assert spec.model_type == "vision"
    assert spec.routing_hints == {"latency": "high"}

    out = spec.to_dict()
    assert out["requires"] == ["vision", "gpu"]
    assert out["model"] == "vlm-large"
    assert out["lora"] == "planner_v1"
    assert out["model_type"] == "vision"
    assert out["routing_hints"] == {"latency": "high"}


def test_unknown_capability_tag_warns_but_validates(caplog):
    spec = StepSpec(
        name="exotic",
        entrypoint="pkg.mod:Cls",
        requires=["vision", "fancy_new_thing"],
    )
    with caplog.at_level(logging.WARNING, logger="umrs.pipeline_sdk.workflow"):
        spec.validate()  # must NOT raise
    msgs = " ".join(r.getMessage() for r in caplog.records)
    assert "fancy_new_thing" in msgs


def test_invalid_requires_shape_raises():
    spec = StepSpec(
        name="bad",
        entrypoint="pkg.mod:Cls",
        requires=["", "  vision  "],  # empty string is rejected
    )
    with pytest.raises(ValueError, match="requires must be a list"):
        spec.validate()


def test_invalid_model_type_raises():
    spec = StepSpec(
        name="bad",
        entrypoint="pkg.mod:Cls",
        model_type="speech",
    )
    with pytest.raises(ValueError, match="model_type must be one of"):
        spec.validate()


def test_known_model_type_validates():
    for mt in sorted(KNOWN_MODEL_TYPES):
        spec = StepSpec(
            name=f"step_{mt}",
            entrypoint="pkg.mod:Cls",
            model_type=mt,
        )
        spec.validate()


def test_known_capability_tags_present():
    # Sanity: at least the tags advertised by the plan are present so that
    # the reference workflow doesn't trigger the unknown-tag warning.
    for tag in ("vision", "tool_calling", "structured_output", "gpu"):
        assert tag in KNOWN_CAPABILITY_TAGS


def test_endpoint_round_trip_byte_stable():
    """A step's endpoint block (2026-12-05) survives load -> dump -> load,
    defaults omitted, so a registered spec does not grow on every save."""
    raw = {
        "name": "seg",
        "entrypoint": "steps:Seg",
        "config": {},
        "model_type": "vision",
        "endpoint": {"serve": "2h", "start": "after_gate", "keep": "window", "variant": "128k"},
    }
    first = StepSpec.from_dict(raw).to_dict()
    assert first["endpoint"] == {
        "serve": 7200,
        "start": "after_gate",
        "keep": "window",
        "variant": "128k",
    }
    second = StepSpec.from_dict(json.loads(json.dumps(first))).to_dict()
    assert json.dumps(second) == json.dumps(first)
    defaults = StepSpec.from_dict({**raw, "endpoint": {"keep": "run"}}).to_dict()
    assert defaults["endpoint"] == {}


def test_absent_endpoint_not_emitted():
    spec = StepSpec.from_dict({"name": "s", "entrypoint": "m:C", "config": {}})
    assert spec.endpoint is None
    assert "endpoint" not in spec.to_dict()


def test_malformed_endpoint_refused_at_load_by_name():
    with pytest.raises(ValueError, match=r"Step 's': endpoint.keep"):
        StepSpec.from_dict({"name": "s", "entrypoint": "m:C", "endpoint": {"keep": "x"}})


_NO_PROTOCOL_PROBE = """
import sys
sys.path.insert(0, sys.argv[1])
sys.modules["umrs_protocol"] = None  # the step image ships no umrs_protocol
import umrs.pipeline_sdk
from umrs.pipeline_sdk.workflow import StepSpec
spec = StepSpec.from_dict({"name": "s", "entrypoint": "m:C"})
assert spec.endpoint is None and "endpoint" not in spec.to_dict()
print("ok")
"""


def test_the_step_image_closure_needs_no_protocol():
    """``import umrs.pipeline_sdk`` loads this module on a compute node, whose
    step image carries umrs without umrs_protocol (Containerfile.step)."""
    import subprocess
    import sys
    from pathlib import Path

    # From this file, not ``umrs.__file__``: in the parent repo's UMRS lane
    # ``umrs`` can resolve as a namespace package whose ``__file__`` is None.
    src = str(Path(__file__).resolve().parents[1] / "src")
    out = subprocess.run(
        [sys.executable, "-c", _NO_PROTOCOL_PROBE, src],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert out.stdout.strip() == "ok", out.stderr


def test_validate_refuses_endpoint_on_gate():
    spec = StepSpec.from_dict({"name": "g", "gate": True, "endpoint": {}})
    with pytest.raises(ValueError, match="gate step carries no endpoint"):
        spec.validate()
