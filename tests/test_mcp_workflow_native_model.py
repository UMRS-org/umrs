"""A converted MCP template is a valid native workflow (ADR-136).

umrs_protocol never imports umrs, so its converter is checked against the
native model here, on the protocol's golden contribution.
"""

from __future__ import annotations

import base64
import importlib.util
import json
from pathlib import Path
from typing import Any

import jsonschema
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from umrs.api.workflows import WorkflowTriggerRequest, _validate_params_against_schema
from umrs.pipeline_sdk.dag import DAGScheduler
from umrs.pipeline_sdk.step import StepContext
from umrs.pipeline_sdk.workflow import ExecutionMode, WorkflowDefinition
from umrs.server.workflow_runner import _assemble_step_config

from umrs_protocol.mcp_workflow_convert import (
    MCP_STEP_ENTRYPOINT,
    ConversionContext,
    ConversionResult,
    convert_template,
)
from umrs_protocol.mcp_workflow_template import (
    TemplateError,
    VerifiedTemplate,
    attestation_bytes,
    verify_template,
)

GOLDEN: dict[str, Any] = json.loads(
    (
        Path(__file__).resolve().parents[1] / "protocol/tests/golden/mcp_workflow_template.json"
    ).read_text(encoding="utf-8")
)
PRIVATE = Ed25519PrivateKey.from_private_bytes(bytes(range(32)))
SOURCE = {"type": "uploaded", "path": "templates/document_summary"}


def _ed25519(key: bytes, signature: bytes, message: bytes) -> bool:
    Ed25519PublicKey.from_public_bytes(key).verify(signature, message)
    return True


def _verified(signer: Ed25519PrivateKey) -> VerifiedTemplate:
    manifest = json.loads(json.dumps(GOLDEN["contribution"]))
    signature = signer.sign(attestation_bytes(manifest))
    proof = manifest["package"]["verification"]
    proof["signature"] = base64.b64encode(signature).decode("ascii")
    return verify_template(
        json.dumps(manifest).encode(),
        base64.b64decode(GOLDEN["archive_b64"]),
        trusted_keys={"site-a-key-v1": PRIVATE.public_key().public_bytes_raw()},
        verify_signature=_ed25519,
    )


def _convert() -> ConversionResult:
    return convert_template(_verified(PRIVATE), ConversionContext(SOURCE, "1.0.0"))


def test_a_real_ed25519_signature_is_checked() -> None:
    assert _verified(PRIVATE)
    with pytest.raises(TemplateError) as caught:
        _verified(Ed25519PrivateKey.from_private_bytes(bytes(32)))
    assert caught.value.code == "signature_invalid"


def test_the_native_model_reads_the_definition(tmp_path: Path) -> None:
    result = _convert()
    path = tmp_path / "workflow.json"
    path.write_bytes(result.workflow_json)
    workflow = WorkflowDefinition.from_file(path)  # validates
    emitted = result.umrs_definition
    back = workflow.to_dict()
    for name in ("name", "version", "description", "source", "output"):
        assert back[name] == emitted[name]
    for ours, theirs in zip(emitted["steps"], back["steps"], strict=True):
        staged = {k: v for k, v in ours.pop("stage_inputs").items() if v}
        assert theirs.pop("stage_inputs", {}) == staged
        assert theirs == ours
    assert DAGScheduler(workflow.steps).execution_levels() == [[0], [1]]


def test_the_run_schema_is_valid_json_schema() -> None:
    schema = _convert().umrs_definition["parameter_schema"]
    jsonschema.Draft202012Validator.check_schema(schema)
    jsonschema.validate({"language": "en", "source_files": ["a/b.pdf"]}, schema)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({"language": "en", "source_files": [], "x": 1}, schema)


def test_the_result_cannot_run_yet() -> None:
    """Item 3 supplies the adapter; item 4 still has no trusted broker rail."""
    module_name, _, class_name = MCP_STEP_ENTRYPOINT.partition(":")
    assert importlib.util.find_spec(module_name) is not None
    module = importlib.import_module(module_name)
    adapter = getattr(module, class_name)()
    result = _convert()
    step = next(step for step in result.umrs_definition["steps"] if step["name"] == "extract")
    config = _assemble_step_config(
        step, {"language": "en", "source_files": ["a/b.pdf"]}
    )
    adapter.setup(config)
    ctx = StepContext(
        s3=None,
        input_bucket="input",
        input_keys=[],
        output_bucket="output",
        config=config,
    )
    with pytest.raises(module.MCPBrokerUnavailable) as caught:
        adapter.run(ctx)
    assert caught.value.code == "trusted_broker_unavailable"
    result = _convert()
    assert "execution_mode" not in result.umrs_definition
    workflow = WorkflowDefinition.from_dict(result.umrs_definition)
    assert workflow.execution_mode is ExecutionMode.IN_PROCESS


def test_nothing_applies_a_parameter_default_yet() -> None:
    """``top_k`` has a default and fills a required argument. Items 3 and 4
    must apply the default; the one that does changes this test."""
    native = _convert().umrs_definition
    assert native["parameter_schema"]["properties"]["top_k"]["default"] == 5
    sent = {"language": "en", "source_files": ["a/b.pdf"]}
    params = WorkflowTriggerRequest(parameters=sent).resolved_params()
    _validate_params_against_schema(params, native["parameter_schema"])  # accepted
    step = next(step for step in native["steps"] if step["name"] == "summarise")
    config = _assemble_step_config(step, params)
    assert config["arguments"]["top_k"] == {"$param": "top_k"}
    assert "top_k" not in config and "top_k" not in config["_workflow_params"]
