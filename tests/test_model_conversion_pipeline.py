"""Focused tests for digest-verified model conversion result manifests."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest
from umrs.model_registry.conversion import (
    ConversionConfig,
    ConversionPipeline,
    ConversionType,
)

SOURCE_SHA256 = "a" * 64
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
