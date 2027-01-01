"""Tests for serializable launcher runtime metadata."""

import hashlib
import inspect

from umrs.orchestrator import launcher_stack


def _expected_fingerprint(metadata):
    fingerprint_input = "|".join(
        metadata[key]
        for key in (
            "sif_sha256",
            "vllm_version",
            "cuda_version",
            "flashinfer_version",
            "triton_version",
            "python_version",
        )
    )
    return hashlib.sha256(fingerprint_input.encode()).hexdigest()[:16]


def _assert_remote_probe_removed():
    assert not hasattr(launcher_stack.LauncherStack, "discover")
    source = inspect.getsource(launcher_stack)
    assert "singularity exec" not in source
    assert "_LAUNCHER_STACK_PROBE" not in source
    assert "SSHControlManager" not in source
    assert "_sh_quote" not in source


def test_stack_metadata_round_trip_without_remote_probe():
    metadata = {
        "sif_path": "/images/mini-rivault.sif",
        "sif_sha256": "a" * 64,
        "vllm_version": "0.11.0",
        "torch_version": "2.8.0",
        "cuda_version": "12.8",
        "python_version": "3.12.3",
        "flashinfer_version": "0.3.1",
        "triton_version": "3.4.0",
        "available_tool_parsers": ["hermes", "llama3_json"],
        "available_reasoning_parsers": ["deepseek_r1"],
        "probe_error": None,
    }
    expected_fingerprint = _expected_fingerprint(metadata)

    stack = launcher_stack.LauncherStack.from_dict(metadata)
    serialized = stack.to_dict()
    restored = launcher_stack.LauncherStack.from_dict(serialized)

    assert serialized == {**metadata, "fingerprint": expected_fingerprint}
    assert restored == stack
    assert restored.to_dict() == serialized
    assert restored.fingerprint == expected_fingerprint
    assert restored.has_parser("hermes")
    assert not restored.has_parser("missing")
    assert restored.has_reasoning_parser("deepseek_r1")
    assert not restored.has_reasoning_parser("missing")

    _assert_remote_probe_removed()
