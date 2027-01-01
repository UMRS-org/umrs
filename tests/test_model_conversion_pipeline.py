"""Focused tests for digest-verified model conversion result manifests."""

import hashlib
import io
import json
import os
import signal
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from umrs.model_registry import conversion as conversion_module
from umrs.model_registry.conversion import (
    MAX_RESULT_MANIFEST_BYTES,
    ConversionConfig,
    ConversionExecutionError,
    ConversionPipeline,
    ConversionType,
)

SOURCE_BYTES = b"source model bytes"
SOURCE_SHA256 = hashlib.sha256(SOURCE_BYTES).hexdigest()
OUTPUT_SHA256 = "b" * 64
OTHER_SHA256 = "c" * 64


def _config() -> ConversionConfig:
    return ConversionConfig(
        conversion_type=ConversionType.AWQ,
        output_name="converted-model",
        bits=4,
    )


def _outputs() -> list[dict[str, object]]:
    return [
        {"path": "weights/model.bin", "sha256": OUTPUT_SHA256, "size_bytes": 128},
        {"path": "config.json", "sha256": OTHER_SHA256, "size_bytes": 32},
    ]


def _build(
    config: ConversionConfig | None = None,
    source_sha256: str = SOURCE_SHA256,
    outputs: object = None,
) -> dict[str, object]:
    return ConversionPipeline.build_result_manifest(
        config or _config(),
        source_sha256,
        _outputs() if outputs is None else outputs,
    )


def _compact_json(manifest: dict[str, object]) -> str:
    return json.dumps(manifest, sort_keys=True, separators=(",", ":"))


def test_manifest_contains_complete_config_and_sorted_output_identities():
    config = _config()

    manifest = ConversionPipeline.build_result_manifest(config, SOURCE_SHA256, reversed(_outputs()))

    assert manifest == {
        "schema_version": 1,
        "config": config.to_dict(),
        "source_sha256": SOURCE_SHA256,
        "outputs": [
            {"path": "config.json", "sha256": OTHER_SHA256, "size_bytes": 32},
            {
                "path": "weights/model.bin",
                "sha256": OUTPUT_SHA256,
                "size_bytes": 128,
            },
        ],
    }
    assert _compact_json(manifest) == _compact_json(_build(outputs=reversed(_outputs())))


def test_manifest_serialization_is_deterministic_and_input_order_independent():
    first = _build(outputs=_outputs())
    second = _build(outputs=list(reversed(_outputs())))

    assert first == second
    assert _compact_json(first) == _compact_json(second)
    assert _compact_json(first) == _compact_json(_build())


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(
            lambda: _build(config=replace(_config(), bits=8)),
            id="conversion-parameter",
        ),
        pytest.param(lambda: _build(source_sha256=OTHER_SHA256), id="source-digest"),
        pytest.param(
            lambda: _build(
                outputs=[
                    {
                        "path": "weights/model.bin",
                        "sha256": OTHER_SHA256,
                        "size_bytes": 128,
                    },
                    *_outputs()[1:],
                ]
            ),
            id="output-digest",
        ),
        pytest.param(
            lambda: _build(
                outputs=[
                    {
                        "path": "weights/model.bin",
                        "sha256": OUTPUT_SHA256,
                        "size_bytes": 129,
                    },
                    *_outputs()[1:],
                ]
            ),
            id="output-size",
        ),
        pytest.param(
            lambda: _build(
                outputs=[
                    {
                        "path": "weights/renamed.bin",
                        "sha256": OUTPUT_SHA256,
                        "size_bytes": 128,
                    },
                    *_outputs()[1:],
                ]
            ),
            id="output-path",
        ),
    ],
)
def test_every_conversion_identity_input_changes_manifest(change):
    assert _compact_json(change()) != _compact_json(_build())


@pytest.mark.parametrize("outputs", [[], (), iter(())])
def test_manifest_rejects_empty_outputs(outputs):
    with pytest.raises(ValueError, match="at least one output"):
        _build(outputs=outputs)


@pytest.mark.parametrize(
    "path",
    [
        "/absolute/model.bin",
        "C:/absolute/model.bin",
        "../model.bin",
        "weights/../model.bin",
        r"weights\model.bin",
    ],
)
def test_manifest_rejects_ambiguous_output_paths(path):
    outputs = _outputs()
    outputs[0]["path"] = path

    with pytest.raises(ValueError):
        _build(outputs=outputs)


def test_manifest_rejects_duplicate_output_paths():
    outputs = _outputs()
    outputs[1]["path"] = outputs[0]["path"]

    with pytest.raises(ValueError, match="duplicate"):
        _build(outputs=outputs)


@pytest.mark.parametrize(
    "digest",
    ["", "a" * 63, "a" * 65, "A" * 64, "g" * 64, None],
)
def test_manifest_rejects_malformed_source_digests(digest):
    with pytest.raises(ValueError, match="source_sha256"):
        _build(source_sha256=digest)


@pytest.mark.parametrize(
    "digest",
    ["", "b" * 63, "b" * 65, "B" * 64, "g" * 64, None],
)
def test_manifest_rejects_malformed_output_digests(digest):
    outputs = _outputs()
    outputs[0]["sha256"] = digest

    with pytest.raises(ValueError, match="output sha256"):
        _build(outputs=outputs)


@pytest.mark.parametrize("size", [-1, 1.5, "128", True, None])
def test_manifest_rejects_invalid_output_sizes(size):
    outputs = _outputs()
    outputs[0]["size_bytes"] = size

    with pytest.raises(ValueError, match="size_bytes"):
        _build(outputs=outputs)


@pytest.mark.parametrize("entry", ["model.bin", None, 42, ["model.bin"]])
def test_manifest_rejects_non_mapping_output_entries(entry):
    with pytest.raises(ValueError, match="must be a mapping"):
        _build(outputs=[entry])


def test_manifest_builder_does_not_open_source_or_output_files(tmp_path, monkeypatch):
    source = tmp_path / "source.bin"
    output = tmp_path / "output.bin"
    source.write_bytes(b"source")
    output.write_bytes(b"output")

    def fail_open(*args, **kwargs):
        raise AssertionError("manifest builder attempted to open a file")

    monkeypatch.setattr(Path, "open", fail_open)
    monkeypatch.setattr("builtins.open", fail_open)

    manifest = _build(
        outputs=[{"path": output.name, "sha256": OUTPUT_SHA256, "size_bytes": 6}],
    )

    assert source.exists()
    assert output.exists()
    assert manifest["source_sha256"] == SOURCE_SHA256
    assert manifest["outputs"][0]["path"] == output.name


def _manifest_for_bytes(path: str, content: bytes) -> dict[str, object]:
    return _build(
        outputs=[
            {
                "path": path,
                "sha256": hashlib.sha256(content).hexdigest(),
                "size_bytes": len(content),
            }
        ]
    )


def test_result_manifest_verifier_requires_nonempty_unique_outputs(tmp_path):
    output_root = tmp_path / "outputs"
    output_root.mkdir()
    content = b"weights"
    (output_root / "model.bin").write_bytes(content)
    manifest = _manifest_for_bytes("model.bin", content)
    output = manifest["outputs"][0]

    manifest["outputs"] = []
    with pytest.raises(ValueError, match="at least one output"):
        ConversionPipeline.verify_result_manifest(manifest, output_root, SOURCE_SHA256)

    manifest["outputs"] = [output, dict(output)]
    with pytest.raises(ValueError, match=r"duplicate conversion output path: model\.bin"):
        ConversionPipeline.verify_result_manifest(manifest, output_root, SOURCE_SHA256)

    other_content = b"configuration"
    (output_root / "config.json").write_bytes(other_content)
    manifest["outputs"] = [
        output,
        {
            "path": "config.json",
            "sha256": hashlib.sha256(other_content).hexdigest(),
            "size_bytes": len(other_content),
        },
    ]
    ConversionPipeline.verify_result_manifest(manifest, output_root, SOURCE_SHA256)


def test_result_manifest_verifier_rejects_a_tampered_output(tmp_path):
    output_root = tmp_path / "outputs"
    output_path = output_root / "weights" / "model.bin"
    output_path.parent.mkdir(parents=True)
    original = b"original weights"
    output_path.write_bytes(original)
    manifest = _manifest_for_bytes("weights/model.bin", original)

    ConversionPipeline.verify_result_manifest(manifest, output_root, SOURCE_SHA256)

    output_path.write_bytes(b"tampered")
    with pytest.raises(
        ValueError, match=r"weights/model\.bin.*sha256 digest mismatch"
    ):
        ConversionPipeline.verify_result_manifest(manifest, output_root, SOURCE_SHA256)


def test_result_manifest_verifier_rejects_a_missing_output(tmp_path):
    output_root = tmp_path / "outputs"
    output_root.mkdir()
    manifest = _manifest_for_bytes("weights/model.bin", b"missing")

    with pytest.raises(ValueError, match=r"weights/model\.bin.*missing"):
        ConversionPipeline.verify_result_manifest(manifest, output_root, SOURCE_SHA256)


def test_result_manifest_verifier_rejects_symlink_output(tmp_path):
    output_root = tmp_path / "outputs"
    output_root.mkdir()
    content = b"converted weights"
    (output_root / "target.bin").write_bytes(content)
    (output_root / "model.bin").symlink_to("target.bin")
    manifest = _manifest_for_bytes("model.bin", content)

    with pytest.raises(ValueError, match=r"model\.bin.*symbolic link"):
        ConversionPipeline.verify_result_manifest(manifest, output_root, SOURCE_SHA256)


def test_result_manifest_verifier_rejects_symlinked_output_parent(tmp_path):
    output_root = tmp_path / "outputs"
    output_root.mkdir()
    content = b"converted weights"
    (output_root / "actual").mkdir()
    (output_root / "actual" / "model.bin").write_bytes(content)
    (output_root / "weights").symlink_to("actual", target_is_directory=True)
    manifest = _manifest_for_bytes("weights/model.bin", content)

    with pytest.raises(ValueError, match=r"weights/model\.bin.*symbolic link"):
        ConversionPipeline.verify_result_manifest(manifest, output_root, SOURCE_SHA256)


def test_result_manifest_verifier_rejects_symlink_outside_output_root(tmp_path):
    output_root = tmp_path / "outputs"
    output_root.mkdir()
    content = b"outside weights"
    outside = tmp_path / "outside.bin"
    outside.write_bytes(content)
    (output_root / "model.bin").symlink_to(outside)
    manifest = _manifest_for_bytes("model.bin", content)

    with pytest.raises(ValueError, match=r"model\.bin.*symbolic link"):
        ConversionPipeline.verify_result_manifest(manifest, output_root, SOURCE_SHA256)


def test_result_manifest_verifier_rejects_a_size_mismatch(tmp_path):
    output_root = tmp_path / "outputs"
    output_root.mkdir()
    content = b"weights"
    (output_root / "model.bin").write_bytes(content)
    manifest = _manifest_for_bytes("model.bin", content)
    manifest["outputs"][0]["size_bytes"] = len(content) + 1

    with pytest.raises(ValueError, match=r"model\.bin.*size mismatch"):
        ConversionPipeline.verify_result_manifest(manifest, output_root, SOURCE_SHA256)


def test_result_manifest_verifier_rejects_a_path_escaping_the_output_root(tmp_path):
    output_root = tmp_path / "outputs"
    output_root.mkdir()
    content = b"outside"
    (tmp_path / "outside.bin").write_bytes(content)
    manifest = _manifest_for_bytes("model.bin", content)
    manifest["outputs"][0]["path"] = "../outside.bin"

    with pytest.raises(ValueError, match="parent segments"):
        ConversionPipeline.verify_result_manifest(manifest, output_root, SOURCE_SHA256)


def test_result_manifest_verifier_rejects_a_source_digest_mismatch(tmp_path):
    output_root = tmp_path / "outputs"
    output_root.mkdir()
    content = b"weights"
    (output_root / "model.bin").write_bytes(content)
    manifest = _manifest_for_bytes("model.bin", content)

    with pytest.raises(ValueError, match="source_sha256"):
        ConversionPipeline.verify_result_manifest(manifest, output_root, OTHER_SHA256)


@pytest.mark.parametrize(
    "config",
    [
        replace(_config(), bits=3),
        replace(_config(), group_size=0),
        replace(_config(), conversion_type=ConversionType.GPTQ, bits=16),
        replace(_config(), conversion_type=ConversionType.GPTQ, group_size=-1),
        replace(
            _config(),
            conversion_type=ConversionType.GPTQ,
            gptq_damp_percent=0,
        ),
        replace(
            _config(),
            conversion_type=ConversionType.GPTQ,
            gptq_damp_percent=float("nan"),
        ),
        replace(
            _config(),
            conversion_type=ConversionType.GPTQ,
            gptq_damp_percent=1.1,
        ),
        replace(_config(), conversion_type=ConversionType.GPTQ, gptq_sym="symmetric"),
        replace(_config(), conversion_type=ConversionType.MERGE_LORA),
        replace(
            _config(),
            conversion_type=ConversionType.MERGE_LORA,
            lora_adapter_path="adapter",
            lora_scale=0,
        ),
        replace(
            _config(),
            conversion_type=ConversionType.MERGE_LORA,
            lora_adapter_path="adapter",
            lora_scale=float("inf"),
        ),
        replace(
            _config(),
            conversion_type=ConversionType.MERGE_LORA,
            lora_adapter_path="adapter",
            lora_scale=float("nan"),
        ),
    ],
)
def test_invalid_quantization_parameters_are_refused_before_command_generation(config):
    command = None
    with pytest.raises(ValueError):
        command = ConversionPipeline.generate_container_command(config)
    assert command is None


def test_valid_conversion_parameters_keep_existing_commands():
    assert ConversionPipeline.validate_conversion(ConversionType.AWQ, "fp16")
    assert ConversionPipeline.generate_container_command(_config()) == [
        "python",
        "-m",
        "model_converter",
        "awq",
        "--bits",
        "4",
        "--group-size",
        "128",
        "--version",
        "gemm",
    ]
    merge_config = replace(
        _config(),
        conversion_type=ConversionType.MERGE_LORA,
        lora_adapter_path="adapter",
        lora_scale=0.5,
    )
    assert ConversionPipeline.generate_container_command(merge_config) == [
        "python",
        "-m",
        "model_converter",
        "merge-lora",
        "--adapter",
        "adapter",
        "--scale",
        "0.5",
    ]


def test_lora_manifest_serialization_does_not_require_a_command_adapter_path():
    config = ConversionConfig(conversion_type=ConversionType.MERGE_LORA)
    manifest = ConversionPipeline.build_result_manifest(
        config,
        SOURCE_SHA256,
        [{"path": "model.bin", "sha256": OUTPUT_SHA256, "size_bytes": 1}],
    )
    assert manifest["config"]["conversion_type"] == "merge_lora"
    with pytest.raises(ValueError, match="adapter path"):
        ConversionPipeline.generate_container_command(config)


@pytest.mark.parametrize(
    ("field", "value", "conversion_type", "message"),
    [
        ("bits", 3, ConversionType.AWQ, "bits"),
        ("bits", True, ConversionType.AWQ, "bits"),
        ("bits", 4.0, ConversionType.AWQ, "bits"),
        ("group_size", 0, ConversionType.AWQ, "group_size"),
        ("group_size", -1, ConversionType.GPTQ, "group_size"),
        ("group_size", True, ConversionType.AWQ, "group_size"),
        ("group_size", 128.0, ConversionType.AWQ, "group_size"),
        ("awq_version", "invalid", ConversionType.AWQ, "awq_version"),
        ("awq_version", None, ConversionType.AWQ, "awq_version"),
        ("gptq_damp_percent", 0, ConversionType.GPTQ, "gptq_damp_percent"),
        ("gptq_damp_percent", float("nan"), ConversionType.GPTQ, "gptq_damp_percent"),
        ("gptq_damp_percent", float("inf"), ConversionType.GPTQ, "gptq_damp_percent"),
        ("gptq_damp_percent", True, ConversionType.GPTQ, "gptq_damp_percent"),
        ("gguf_type", "not-a-type", ConversionType.GGUF, "gguf_type"),
        ("gguf_vocab_type", "not-a-vocab", ConversionType.GGUF, "gguf_vocab_type"),
        ("min_gpu_memory_gb", 0, ConversionType.AWQ, "min_gpu_memory_gb"),
        ("min_gpu_memory_gb", -1, ConversionType.AWQ, "min_gpu_memory_gb"),
        ("min_gpu_memory_gb", float("nan"), ConversionType.AWQ, "min_gpu_memory_gb"),
        ("min_gpu_memory_gb", float("inf"), ConversionType.AWQ, "min_gpu_memory_gb"),
        ("min_gpu_memory_gb", True, ConversionType.AWQ, "min_gpu_memory_gb"),
        ("min_gpu_memory_gb", "24", ConversionType.AWQ, "min_gpu_memory_gb"),
        ("estimated_time_minutes", 0, ConversionType.AWQ, "estimated_time_minutes"),
        ("estimated_time_minutes", -1, ConversionType.AWQ, "estimated_time_minutes"),
        ("estimated_time_minutes", True, ConversionType.AWQ, "estimated_time_minutes"),
        ("estimated_time_minutes", 1.5, ConversionType.AWQ, "estimated_time_minutes"),
        ("estimated_time_minutes", "60", ConversionType.AWQ, "estimated_time_minutes"),
    ],
)
def test_conversion_config_rejects_invalid_quantization_parameters(
    field, value, conversion_type, message
):
    config = replace(_config(), conversion_type=conversion_type, **{field: value})

    with pytest.raises(ValueError, match=message):
        config.validate()
    with pytest.raises(ValueError, match=message):
        ConversionPipeline.generate_container_command(config)


def test_conversion_config_rejects_invalid_serialized_values():
    data = _config().to_dict()
    data["min_gpu_memory_gb"] = False
    with pytest.raises(ValueError, match="min_gpu_memory_gb"):
        ConversionConfig.from_dict(data)

    config = replace(_config(), estimated_time_minutes=0)
    with pytest.raises(ValueError, match="estimated_time_minutes"):
        config.to_dict()


def test_conversion_resource_estimate_is_deterministic_and_documents_assumptions(
    monkeypatch,
):
    def fail_io(*args, **kwargs):
        raise AssertionError("resource estimation must not perform I/O or subprocesses")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_bytes", fail_io)
        patch.setattr(Path, "stat", fail_io)
        first = ConversionPipeline.estimate_resources(
            ConversionType.AWQ,
            source_size_bytes=10 * 1024**3,
            parameter_count=7_000_000_000,
        )
        second = ConversionPipeline.estimate_resources(
            ConversionType.AWQ,
            source_size_bytes=10 * 1024**3,
            parameter_count=7_000_000_000,
        )

    assert first == second
    assert first["requires_gpu"] is True
    assert first["gpu_required"] is True
    assert first["estimated_memory_gb"] > 0
    assert first["min_gpu_memory_gb"] >= first["estimated_memory_gb"]
    assert first["estimated_time_minutes"] > 0
    assert first["estimated_output_size_bytes"] == 10 * 1024**3 // 4


def test_conversion_resource_estimate_documents_assumptions():
    estimate = ConversionPipeline.estimate_resources(
        ConversionType.AWQ,
        source_size_bytes=10 * 1024**3,
        parameter_count=7_000_000_000,
    )

    assert estimate["assumptions"] == {
        "source_size_bytes": 10 * 1024**3,
        "parameter_count": 7_000_000_000,
        "working_copy_bytes_per_parameter": 4,
        "memory_safety_factor": 1.2,
        "fixed_overhead_gib": 2,
        "time_base_minutes_per_10_gib": 60,
        "hardware_performance_measured": False,
    }


def test_conversion_resource_estimate_honors_configured_lower_bounds():
    configured = replace(
        _config(),
        min_gpu_memory_gb=100,
        estimated_time_minutes=300,
    ).estimate_resources(
        source_size_bytes=10 * 1024**3,
        parameter_count=7_000_000_000,
    )

    assert configured["min_gpu_memory_gb"] == 100
    assert configured["estimated_time_minutes"] == 300


@pytest.mark.parametrize("conversion_type", [ConversionType.AWQ, ConversionType.GPTQ])
def test_conversion_resource_estimate_uses_configured_quantization_bits(conversion_type):
    source_size_bytes = 10 * 1024**3
    inputs = {
        "source_size_bytes": source_size_bytes,
        "parameter_count": 7_000_000_000,
    }
    four_bit = replace(_config(), conversion_type=conversion_type, bits=4)
    eight_bit = replace(_config(), conversion_type=conversion_type, bits=8)

    four_estimate = four_bit.estimate_resources(**inputs)
    eight_estimate = eight_bit.estimate_resources(**inputs)

    assert four_estimate["estimated_output_size_bytes"] == source_size_bytes // 4
    assert eight_estimate["estimated_output_size_bytes"] == source_size_bytes // 2
    assert eight_estimate["estimated_memory_gb"] > four_estimate["estimated_memory_gb"]
    assert eight_estimate["estimated_time_minutes"] > four_estimate["estimated_time_minutes"]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("source_size_bytes", 0),
        ("source_size_bytes", True),
        ("source_size_bytes", float("nan")),
        ("parameter_count", 0),
        ("parameter_count", -1),
        ("parameter_count", True),
        ("parameter_count", 1.5),
    ],
)
def test_conversion_resource_estimate_rejects_invalid_inputs(field, value):
    inputs = {"source_size_bytes": 1024, "parameter_count": 100}
    inputs[field] = value
    with pytest.raises(ValueError, match=field):
        ConversionPipeline.estimate_resources(ConversionType.AWQ, **inputs)


def test_offline_manifest_rejects_boolean_schema_version():
    typed_manifest = _build()
    typed_manifest["schema_version"] = True
    decoded_manifest = json.loads(json.dumps(typed_manifest))

    with pytest.raises(ValueError, match="schema_version"):
        ConversionPipeline.validate_result_manifest(decoded_manifest, _config(), SOURCE_SHA256)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("keep_original", 1),
        ("use_exllama", 1),
        ("desc_act", 0),
        ("gptq_sym", 1),
        ("gpu_required", 1),
    ],
)
def test_offline_manifest_rejects_numeric_boolean_config_fields(field, value):
    typed_manifest = _build()
    typed_manifest["config"][field] = value
    decoded_manifest = json.loads(json.dumps(typed_manifest))

    with pytest.raises(ValueError, match=field):
        ConversionPipeline.validate_result_manifest(decoded_manifest, _config(), SOURCE_SHA256)


def test_offline_manifest_accepts_exact_json_types():
    decoded_manifest = json.loads(json.dumps(_build()))

    ConversionPipeline.validate_result_manifest(decoded_manifest, _config(), SOURCE_SHA256)


@pytest.mark.parametrize(
    ("section", "field", "value"),
    [
        ("config", "bits", 4.0),
        ("config", "min_gpu_memory_gb", 24),
        ("outputs", "size_bytes", 128.0),
    ],
)
def test_offline_manifest_nested_type_mismatches_name_the_field(section, field, value):
    typed_manifest = _build()
    if section == "outputs":
        typed_manifest[section][0][field] = value
    else:
        typed_manifest[section][field] = value
    decoded_manifest = json.loads(json.dumps(typed_manifest))

    with pytest.raises(ValueError, match=field):
        ConversionPipeline.validate_result_manifest(decoded_manifest, _config(), SOURCE_SHA256)


def test_offline_conversion_command_uses_explicit_executable_and_paths(
    tmp_path, monkeypatch
):
    config = _config()
    executable = tmp_path / "converter bin;$(id)"
    source = tmp_path / "source model;echo & 'quoted'"
    output_dir = tmp_path / "converted model;echo & 'quoted'"

    def fail_io(*args, **kwargs):
        raise AssertionError("offline command generation must not perform file I/O")

    monkeypatch.setattr(Path, "open", fail_io)
    monkeypatch.setattr(Path, "read_bytes", fail_io)
    monkeypatch.setattr(Path, "write_bytes", fail_io)

    command = ConversionPipeline.generate_offline_command(
        config,
        source_path=source,
        output_dir=output_dir,
        source_sha256=SOURCE_SHA256,
        converter_executable=executable,
    )

    assert isinstance(command, list)
    assert command == [
        str(executable),
        *ConversionPipeline.generate_container_command(config)[3:],
        "--input",
        str(source),
        "--output",
        str(output_dir),
        "--source-sha256",
        SOURCE_SHA256,
        "--result-manifest",
        str(output_dir / "result_manifest.json"),
    ]


@pytest.mark.parametrize("executable", [None, "", " \t\n"])
def test_offline_conversion_command_requires_an_explicit_executable(executable):
    with pytest.raises(ValueError, match="converter_executable"):
        ConversionPipeline.generate_offline_command(
            _config(),
            source_path="source",
            output_dir="output",
            source_sha256=SOURCE_SHA256,
            converter_executable=executable,
        )


def test_offline_conversion_command_has_no_default_executable():
    with pytest.raises(ValueError, match="converter_executable"):
        ConversionPipeline.generate_offline_command(
            _config(),
            source_path="source",
            output_dir="output",
            source_sha256=SOURCE_SHA256,
        )


@pytest.mark.parametrize(
    "config",
    [
        replace(_config(), conversion_type="awq"),
        replace(_config(), bits=3),
        replace(_config(), conversion_type=ConversionType.MERGE_LORA),
    ],
)
def test_offline_conversion_command_reuses_conversion_validation(config):
    with pytest.raises(ValueError):
        ConversionPipeline.generate_offline_command(
            config,
            source_path="source",
            output_dir="output",
            source_sha256=SOURCE_SHA256,
            converter_executable="model-converter",
        )


def test_offline_conversion_command_reuses_source_digest_validation():
    with pytest.raises(ValueError, match="source_sha256"):
        ConversionPipeline.generate_offline_command(
            _config(),
            source_path="source",
            output_dir="output",
            source_sha256="not-a-digest",
            converter_executable="model-converter",
        )


def test_merge_qlora_command_includes_adapter_and_scale(tmp_path):
    config = ConversionConfig(
        conversion_type=ConversionType.MERGE_QLORA,
        output_name="merged-qlora",
        lora_adapter_path="adapters/qlora",
        lora_scale=0.75,
    )
    source = tmp_path / "source"
    output_dir = tmp_path / "output"

    command = ConversionPipeline.generate_offline_command(
        config,
        source_path=source,
        output_dir=output_dir,
        source_sha256=SOURCE_SHA256,
        converter_executable="model-converter",
    )

    assert ConversionPipeline.generate_container_command(config) == [
        "python",
        "-m",
        "model_converter",
        "merge_qlora",
        "--adapter_path",
        "adapters/qlora",
        "--lora_scale",
        "0.75",
    ]

    assert command == [
        "model-converter",
        "merge_qlora",
        "--adapter_path",
        "adapters/qlora",
        "--lora_scale",
        "0.75",
        "--input",
        str(source),
        "--output_path",
        str(output_dir),
        "--source-sha256",
        SOURCE_SHA256,
        "--result-manifest",
        str(output_dir / "result_manifest.json"),
    ]

    invalid_configs = [
        replace(config, lora_adapter_path=adapter_path) for adapter_path in (None, "")
    ]
    invalid_configs.extend(
        replace(config, lora_scale=scale)
        for scale in (0, -1, float("nan"), float("inf"), float("-inf"))
    )
    for invalid_config in invalid_configs:
        with pytest.raises(ValueError):
            ConversionPipeline.generate_offline_command(
                invalid_config,
                source_path=source,
                output_dir=output_dir,
                source_sha256=SOURCE_SHA256,
                converter_executable="model-converter",
            )


def _assert_offline_execution_error(execute, stage, **overrides):
    with pytest.raises(ConversionExecutionError, match=stage) as caught:
        execute(**overrides)
    assert caught.value.stage == stage
    return caught.value


def _write_valid_offline_result(config, source_sha256, argv, files):
    output_dir = Path(argv[argv.index("--output") + 1])
    outputs = []
    for relative_path, contents in files.items():
        output = output_dir / relative_path
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(contents)
        outputs.append(
            {
                "path": relative_path,
                "sha256": hashlib.sha256(contents).hexdigest(),
                "size_bytes": len(contents),
            }
        )
    manifest = ConversionPipeline.build_result_manifest(config, source_sha256, outputs)
    manifest_path = Path(argv[argv.index("--result-manifest") + 1])
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


def _offline_executor(config, source_path, output_dir):
    Path(source_path).write_bytes(SOURCE_BYTES)

    def execute(**overrides):
        options = {
            "source_path": source_path,
            "output_dir": output_dir,
            "source_sha256": SOURCE_SHA256,
            "converter_executable": "model converter;not-a-shell",
            "timeout_seconds": 12.5,
        }
        options.update(overrides)
        return ConversionPipeline.execute_offline(config, **options)

    return execute


def test_offline_conversion_rejects_source_digest_mismatch_before_execution(tmp_path):
    source = tmp_path / "source"
    output_dir = tmp_path / "output"
    execute = _offline_executor(_config(), source, output_dir)
    source.write_bytes(SOURCE_BYTES + b" tampered")
    calls = []

    def forbidden_runner(*args, **kwargs):
        calls.append((args, kwargs))

    error = _assert_offline_execution_error(
        execute, "source_verification", runner=forbidden_runner
    )

    assert "source_sha256" in str(error)
    assert calls == []


def test_offline_conversion_rejects_symlinked_source(tmp_path):
    source = tmp_path / "source"
    output_dir = tmp_path / "output"
    execute = _offline_executor(_config(), source, output_dir)
    source_target = tmp_path / "source-target"
    source.rename(source_target)
    source.symlink_to(source_target)
    calls = []

    def forbidden_runner(*args, **kwargs):
        calls.append((args, kwargs))

    error = _assert_offline_execution_error(
        execute, "source_verification", runner=forbidden_runner
    )

    assert "symbolic link" in str(error)
    assert calls == []


def test_offline_conversion_accepts_matching_source_digest(tmp_path):
    source = tmp_path / "source"
    output_dir = tmp_path / "output"
    execute = _offline_executor(_config(), source, output_dir)
    calls = []
    manifests = []

    def fake_runner(argv, *, timeout):
        calls.append((argv, timeout))
        manifests.append(
            _write_valid_offline_result(
                _config(), SOURCE_SHA256, argv, {"model.bin": b"converted weights"}
            )
        )
        return SimpleNamespace(returncode=0)

    result = execute(runner=fake_runner)

    assert result == manifests[0]
    assert result["source_sha256"] == SOURCE_SHA256
    assert len(calls) == 1
    assert calls[0][1] == 12.5


class _FakeOfflineProcess:
    def __init__(self):
        self.stdout = io.BytesIO(b"converted")
        self.stderr = io.BytesIO(b"")
        self.returncode = 0
        self.timeout = None
        self.killed = False

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.stdout.close()
        self.stderr.close()

    def wait(self, *, timeout):
        self.timeout = timeout
        return self.returncode

    def kill(self):
        self.killed = True
        self.returncode = -9


def _assert_offline_process_call(processes, expected_argv):
    process = processes[0]
    assert process.argv == expected_argv
    assert process.kwargs == {
        "shell": False,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": False,
        "start_new_session": True,
    }
    assert process.timeout == 7.5
    assert not process.killed


def test_offline_timeout_kills_converter_process_group(tmp_path, monkeypatch):
    class TimeoutProcess(_FakeOfflineProcess):
        def __init__(self):
            super().__init__()
            self.pid = 4242
            self.wait_calls = []
            self.reaped = False

        def wait(self, *, timeout=None):
            self.wait_calls.append(timeout)
            if timeout is not None:
                raise subprocess.TimeoutExpired("model-converter", timeout)
            self.reaped = True
            return -signal.SIGKILL

    process = TimeoutProcess()
    killed_groups = []

    def fake_popen(argv, **kwargs):
        process.argv = argv
        process.kwargs = kwargs
        return process

    monkeypatch.setattr(conversion_module.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(
        os,
        "killpg",
        lambda pid, sig: killed_groups.append((pid, sig)),
    )
    execute = _offline_executor(_config(), tmp_path / "source", tmp_path / "output")

    error = _assert_offline_execution_error(execute, "timeout", timeout_seconds=7.5)

    assert "exceeded 7.5 seconds" in str(error)
    assert killed_groups == [(process.pid, signal.SIGKILL)]
    assert process.kwargs["start_new_session"] is True
    assert process.wait_calls == [7.5, None]
    assert process.reaped
    assert not process.killed


def test_offline_timeout_without_process_groups_uses_direct_kill(tmp_path, monkeypatch):
    class TimeoutProcess(_FakeOfflineProcess):
        def __init__(self):
            super().__init__()
            self.pid = 4242
            self.reaped = False

        def wait(self, *, timeout=None):
            if timeout is not None:
                raise subprocess.TimeoutExpired("model-converter", timeout)
            self.reaped = True
            return self.returncode

    process = TimeoutProcess()

    def fake_popen(_argv, **_kwargs):
        return process

    def unsupported_killpg(_pid, _sig):
        raise NotImplementedError

    monkeypatch.setattr(conversion_module.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(os, "killpg", unsupported_killpg)
    execute = _offline_executor(_config(), tmp_path / "source", tmp_path / "output")

    error = _assert_offline_execution_error(execute, "timeout", timeout_seconds=7.5)

    assert isinstance(error.__cause__, subprocess.TimeoutExpired)
    assert process.killed
    assert process.reaped


def test_offline_conversion_backend_writes_verified_manifest(tmp_path, monkeypatch):
    config = _config()
    source = tmp_path / "source model;not-a-shell"
    source.write_bytes(SOURCE_BYTES)
    output_dir = tmp_path / "converted model;not-a-shell"
    expected_argv = ConversionPipeline.generate_offline_command(
        config,
        source_path=source,
        output_dir=output_dir,
        source_sha256=SOURCE_SHA256,
        converter_executable="model converter;not-a-shell",
    )
    calls = []
    manifests = []
    completed = SimpleNamespace(returncode=0, stdout="converted", stderr="")

    def execute(**overrides):
        options = {
            "source_path": source,
            "output_dir": output_dir,
            "source_sha256": SOURCE_SHA256,
            "converter_executable": "model converter;not-a-shell",
            "timeout_seconds": 12.5,
            "runner": None,
        }
        options.update(overrides)
        return ConversionPipeline.execute_offline(config, **options)

    def fake_runner(argv, *, timeout):
        calls.append((argv, timeout))
        manifests.append(
            _write_valid_offline_result(
                config, SOURCE_SHA256, argv, {"model.bin": b"converted weights"}
            )
        )
        return completed

    assert execute(runner=fake_runner) == manifests[-1]
    assert calls == [(expected_argv, 12.5)]

    processes = []

    def fake_popen(argv, **kwargs):
        calls.append((argv, kwargs))
        manifests.append(
            _write_valid_offline_result(
                config, SOURCE_SHA256, argv, {"model.bin": b"converted weights"}
            )
        )
        process = _FakeOfflineProcess()
        process.argv = argv
        process.kwargs = kwargs
        processes.append(process)
        return process

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    assert execute(timeout_seconds=7.5) == manifests[-1]
    _assert_offline_process_call(processes, expected_argv)
    for error in (subprocess.TimeoutExpired(expected_argv, 12.5), TimeoutError("late")):
        def timeout_runner(_argv, *, timeout, error=error):
            raise error

        _assert_offline_execution_error(execute, "timeout", runner=timeout_runner)

    invalid_results = [
        SimpleNamespace(returncode=1),
        SimpleNamespace(),
        SimpleNamespace(returncode="0"),
        SimpleNamespace(returncode=0.0),
        SimpleNamespace(returncode=True),
    ]
    for result in invalid_results:
        _assert_offline_execution_error(
            execute,
            "execution",
            runner=lambda *_args, _result=result, **_kwargs: _result,
        )

    def failing_runner(_argv, *, timeout):
        raise RuntimeError("runner broke")

    _assert_offline_execution_error(execute, "execution", runner=failing_runner)

    forbidden_calls = []

    def forbidden_runner(*args, **kwargs):
        forbidden_calls.append((args, kwargs))
        raise AssertionError("invalid configuration invoked the converter")

    monkeypatch.setattr(subprocess, "run", forbidden_runner)
    for timeout in (0, -1, float("nan"), float("inf"), True, "1", None):
        _assert_offline_execution_error(
            execute, "configuration", timeout_seconds=timeout, runner=forbidden_runner
        )

    _assert_offline_execution_error(execute, "configuration", runner=object())
    assert forbidden_calls == []


def test_offline_converter_output_is_bounded(tmp_path, monkeypatch):
    limit = 32
    monkeypatch.setattr(conversion_module, "MAX_OFFLINE_CONVERTER_OUTPUT_BYTES", limit)
    config = _config()
    source = tmp_path / "source"
    output_dir = tmp_path / "output"
    converter = tmp_path / "converter.py"
    converter.write_text(
        f"#!{sys.executable}\n"
        "import os\n"
        "from pathlib import Path\n"
        "import sys\n"
        "import time\n"
        "args = sys.argv\n"
        "source = Path(args[args.index('--input') + 1])\n"
        "sizes = [int(value) for value in source.read_text().split(',')]\n"
        "os.write(1, b'x' * sizes[0])\n"
        "os.write(2, b'y' * sizes[1])\n"
        "time.sleep(sizes[2])\n",
        encoding="utf-8",
    )
    converter.chmod(0o755)
    execute = _offline_executor(config, source, output_dir)
    source_contents = f"{limit},{limit},0".encode()
    source.write_bytes(source_contents)
    source_sha256 = hashlib.sha256(source_contents).hexdigest()
    argv = ConversionPipeline.generate_offline_command(
        config,
        source_path=source,
        output_dir=output_dir,
        source_sha256=source_sha256,
        converter_executable=converter,
    )
    manifest = _write_valid_offline_result(
        config, source_sha256, argv, {"model.bin": b"converted weights"}
    )
    assert execute(
        converter_executable=converter,
        timeout_seconds=5,
        source_sha256=source_sha256,
    ) == manifest

    for stream_name, sizes in (("stdout", (limit + 1, 0)), ("stderr", (0, limit + 1))):
        source_contents = f"{sizes[0]},{sizes[1]},5".encode()
        source.write_bytes(source_contents)
        error = _assert_offline_execution_error(
            execute,
            "execution",
            converter_executable=converter,
            timeout_seconds=2,
            source_sha256=hashlib.sha256(source_contents).hexdigest(),
        )
        assert f"converter {stream_name} exceeds {limit} bytes" in str(error)


def test_offline_conversion_requires_an_injected_converter(tmp_path):
    calls = []

    def forbidden_runner(*args, **kwargs):
        calls.append((args, kwargs))

    execute = _offline_executor(_config(), tmp_path / "source", tmp_path / "output")
    _assert_offline_execution_error(
        execute, "configuration", converter_executable=None, runner=forbidden_runner
    )
    assert calls == []


def test_offline_conversion_rejects_unsupported_conversion_before_execution(tmp_path):
    calls = []

    def forbidden_runner(*args, **kwargs):
        calls.append((args, kwargs))

    config = replace(_config(), conversion_type="unsupported")
    execute = _offline_executor(config, tmp_path / "source", tmp_path / "output")
    error = _assert_offline_execution_error(
        execute, "validation", runner=forbidden_runner
    )
    assert "conversion_type" in str(error)
    assert calls == []


def test_offline_conversion_rejects_conversion_missing_from_support_matrix(
    tmp_path, monkeypatch
):
    monkeypatch.delitem(ConversionPipeline.SUPPORTED_CONVERSIONS, ConversionType.AWQ)
    calls = []

    def forbidden_runner(*args, **kwargs):
        calls.append((args, kwargs))

    execute = _offline_executor(_config(), tmp_path / "source", tmp_path / "output")
    error = _assert_offline_execution_error(
        execute, "validation", runner=forbidden_runner
    )
    assert "unsupported conversion type" in str(error)
    assert calls == []


@pytest.mark.parametrize("manifest_kind", ["missing", "unreadable", "array", "string", "null"])
def test_offline_conversion_rejects_missing_or_invalid_manifests(tmp_path, manifest_kind):
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    manifest_path = output_dir / "result_manifest.json"
    if manifest_kind == "unreadable":
        manifest_path.mkdir()

    def fake_runner(argv, *, timeout):
        if manifest_kind in {"array", "string", "null"}:
            value = {"array": [], "string": "not an object", "null": None}[manifest_kind]
            manifest_path.write_text(json.dumps(value), encoding="utf-8")
        return SimpleNamespace(returncode=0)

    execute = _offline_executor(_config(), tmp_path / "source", output_dir)
    _assert_offline_execution_error(execute, "manifest", runner=fake_runner)


def test_offline_conversion_rejects_symlinked_result_manifest(tmp_path):
    output_dir = tmp_path / "output"

    def fake_runner(argv, *, timeout):
        _write_valid_offline_result(
            _config(), SOURCE_SHA256, argv, {"model.bin": b"converted weights"}
        )
        manifest_path = Path(argv[argv.index("--result-manifest") + 1])
        manifest_target = tmp_path / "manifest-target.json"
        manifest_path.rename(manifest_target)
        manifest_path.symlink_to(manifest_target)
        return SimpleNamespace(returncode=0)

    execute = _offline_executor(_config(), tmp_path / "source", output_dir)
    error = _assert_offline_execution_error(execute, "manifest", runner=fake_runner)
    assert "symbolic link" in str(error)


def test_offline_rejects_oversized_result_manifest(tmp_path):
    output_dir = tmp_path / "output"

    def fake_runner(argv, *, timeout):
        manifest = _write_valid_offline_result(
            _config(), SOURCE_SHA256, argv, {"model.bin": b"converted weights"}
        )
        manifest_path = Path(argv[argv.index("--result-manifest") + 1])
        encoded = json.dumps(manifest).encode("utf-8")
        manifest_path.write_bytes(encoded + b" " * (MAX_RESULT_MANIFEST_BYTES + 1 - len(encoded)))
        return SimpleNamespace(returncode=0)

    execute = _offline_executor(_config(), tmp_path / "source", output_dir)
    error = _assert_offline_execution_error(execute, "manifest", runner=fake_runner)
    assert "exceeds" in str(error)
    assert str(MAX_RESULT_MANIFEST_BYTES) in str(error)


@pytest.mark.parametrize(
    ("field", "value"),
    [("schema_version", True), ("keep_original", 1)],
)
def test_offline_conversion_rejects_manifest_json_type_confusion(tmp_path, field, value):
    output_dir = tmp_path / "output"
    output_dir.mkdir()

    def fake_runner(argv, *, timeout):
        manifest = _write_valid_offline_result(
            _config(), SOURCE_SHA256, argv, {"model.bin": b"converted weights"}
        )
        target = manifest if field == "schema_version" else manifest["config"]
        target[field] = value
        Path(argv[argv.index("--result-manifest") + 1]).write_text(
            json.dumps(manifest), encoding="utf-8"
        )
        return SimpleNamespace(returncode=0)

    execute = _offline_executor(_config(), tmp_path / "source", output_dir)
    error = _assert_offline_execution_error(execute, "manifest", runner=fake_runner)
    assert field in str(error)


@pytest.mark.parametrize("failure", ["missing", "digest", "size"])
def test_offline_conversion_rejects_unverified_outputs(tmp_path, failure):
    output_dir = tmp_path / "output"
    output_dir.mkdir()

    def fake_runner(argv, *, timeout):
        if failure == "missing":
            manifest = ConversionPipeline.build_result_manifest(
                _config(),
                SOURCE_SHA256,
                [{"path": "model.bin", "sha256": OTHER_SHA256, "size_bytes": 1}],
            )
            Path(argv[argv.index("--result-manifest") + 1]).write_text(
                json.dumps(manifest), encoding="utf-8"
            )
        else:
            manifest = _write_valid_offline_result(
                _config(), SOURCE_SHA256, argv, {"model.bin": b"converted weights"}
            )
            output = manifest["outputs"][0]
            if failure == "digest":
                output["sha256"] = OTHER_SHA256
            else:
                output["size_bytes"] += 1
            Path(argv[argv.index("--result-manifest") + 1]).write_text(
                json.dumps(manifest), encoding="utf-8"
            )
        return SimpleNamespace(returncode=0)

    execute = _offline_executor(_config(), tmp_path / "source", output_dir)
    error = _assert_offline_execution_error(
        execute, "output_verification", runner=fake_runner
    )
    assert failure in str(error)


def test_offline_conversion_rejects_hardlinked_output(tmp_path):
    output_dir = tmp_path / "output"

    def fake_runner(argv, *, timeout):
        _write_valid_offline_result(
            _config(), SOURCE_SHA256, argv, {"model.bin": b"converted weights"}
        )
        os.link(output_dir / "model.bin", tmp_path / "outside-model.bin")
        return SimpleNamespace(returncode=0)

    execute = _offline_executor(_config(), tmp_path / "source", output_dir)
    error = _assert_offline_execution_error(
        execute, "output_verification", runner=fake_runner
    )

    assert "hard link" in str(error)


def _swap_before_the_digest(monkeypatch, swap):
    """Run ``swap`` after the path checks and before the output is opened."""
    original = conversion_module._file_sha256_and_size

    def swapped(*args):
        swap()
        return original(*args)

    monkeypatch.setattr(conversion_module, "_file_sha256_and_size", swapped)


def _offline_with_output(tmp_path, name, output_dir):
    def fake_runner(argv, *, timeout):
        _write_valid_offline_result(
            _config(), SOURCE_SHA256, argv, {name: b"converted weights"}
        )
        return SimpleNamespace(returncode=0)

    return _offline_executor(_config(), tmp_path / "source", output_dir), fake_runner


@pytest.mark.parametrize("walks", [True, False], ids=["walk", "recheck"])
@pytest.mark.parametrize("linked", ["weights/model.bin", "weights"], ids=["file", "parent"])
def test_offline_conversion_rejects_output_replaced_by_symlink_after_validation(
    tmp_path, monkeypatch, linked, walks
):
    output_dir = tmp_path / "output"
    outside = tmp_path / "outside" / linked
    (tmp_path / "outside" / "weights").mkdir(parents=True)
    (tmp_path / "outside" / "weights" / "model.bin").write_bytes(b"converted weights")

    def swap():
        (output_dir / linked).rename(tmp_path / "original")
        (output_dir / linked).symlink_to(outside)

    _swap_before_the_digest(monkeypatch, swap)
    if not walks:
        monkeypatch.setattr(conversion_module, "_walks_without_links", lambda: False)
    execute, runner = _offline_with_output(tmp_path, "weights/model.bin", output_dir)
    error = _assert_offline_execution_error(execute, "output_verification", runner=runner)

    assert "symbolic link" in str(error)


def test_recheck_refuses_a_link_that_was_put_back(tmp_path, monkeypatch):
    """Opened through a link, and the real file is back before the recheck."""
    root, outside = tmp_path.resolve() / "output", tmp_path / "outside.bin"
    root.mkdir()
    for path in (root / "model.bin", outside):
        path.write_bytes(b"converted weights")
    opened = os.open

    monkeypatch.setattr(
        conversion_module.os, "open", lambda _path, flags: opened(outside, flags)
    )
    with pytest.raises(ValueError, match="changed while it was opened"):
        conversion_module._open_and_recheck(root, "model.bin")


@pytest.mark.parametrize("walks", [True, False], ids=["walk", "recheck"])
def test_offline_conversion_accepts_a_root_below_a_linked_directory(
    tmp_path, monkeypatch, walks
):
    (tmp_path / "data").mkdir()
    (tmp_path / "home").symlink_to(tmp_path / "data")
    if not walks:
        monkeypatch.setattr(conversion_module, "_walks_without_links", lambda: False)
    execute, runner = _offline_with_output(
        tmp_path, "weights/model.bin", tmp_path / "home" / "output"
    )

    assert execute(runner=runner)["outputs"][0]["path"] == "weights/model.bin"
