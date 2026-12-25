"""ADR-110 I2a: inspect a step-image docker archive as untrusted data."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import tarfile
from dataclasses import dataclass, field
from typing import Any

import pytest
from umrs.step_images import archive


@dataclass
class _Member:
    name: str
    data: bytes = b""
    mode: int = 0o644
    kind: bytes = tarfile.REGTYPE
    link: str = ""
    pax: dict[str, str] = field(default_factory=dict)


@dataclass
class _Image:
    layers: list[bytes] = field(default_factory=list)
    layer_names: list[str] = field(default_factory=list)
    architecture: str = "amd64"
    labels: dict[str, str] = field(
        default_factory=lambda: {
            "org.umrs.step-contract": "1",
            "org.umrs.step-payload": "json",
        }
    )
    config: dict[str, Any] | None = None
    manifest: Any = None
    config_bytes: bytes | None = None
    manifest_bytes: bytes | None = None
    extra: list[_Member] = field(default_factory=list)


def _layer(*members: _Member) -> bytes:
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w", format=tarfile.USTAR_FORMAT) as tar:
        for member in members:
            _add(tar, member)
    return output.getvalue()


def _add(tar: tarfile.TarFile, member: _Member) -> None:
    info = tarfile.TarInfo(member.name)
    info.mode = member.mode
    info.type = member.kind
    info.linkname = member.link
    info.pax_headers = member.pax
    info.size = len(member.data) if member.kind == tarfile.REGTYPE else 0
    data = io.BytesIO(member.data) if member.kind == tarfile.REGTYPE else None
    tar.addfile(info, data)


def _diff_id(layer: bytes) -> str:
    return "sha256:" + hashlib.sha256(layer).hexdigest()


def _layer_names(image: _Image) -> list[str]:
    return image.layer_names or [f"layer-{index}.tar" for index in range(len(image.layers))]


def _archive_diff_ids(image: _Image, names: list[str]) -> list[str]:
    return [
        _diff_id(gzip.decompress(layer) if name.endswith((".tar.gz", ".tgz")) else layer)
        for name, layer in zip(names, image.layers, strict=True)
    ]


def _archive_config_bytes(image: _Image, diff_ids: list[str]) -> bytes:
    if image.config_bytes is not None:
        return image.config_bytes
    config = image.config or {
        "architecture": image.architecture,
        "config": {"Labels": image.labels},
        "rootfs": {"type": "layers", "diff_ids": diff_ids},
    }
    return json.dumps(config, separators=(",", ":")).encode()


def _archive_manifest_bytes(image: _Image, config_name: str, names: list[str]) -> bytes:
    if image.manifest_bytes is not None:
        return image.manifest_bytes
    manifest = image.manifest or [{"Config": config_name, "Layers": names}]
    return json.dumps(manifest, separators=(",", ":")).encode()


def _archive(image: _Image) -> tuple[bytes, list[str]]:
    names = _layer_names(image)
    diff_ids = _archive_diff_ids(image, names)
    config_bytes = _archive_config_bytes(image, diff_ids)
    config_name = hashlib.sha256(config_bytes).hexdigest() + ".json"
    manifest_bytes = _archive_manifest_bytes(image, config_name, names)
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w", format=tarfile.PAX_FORMAT) as tar:
        _add(tar, _Member("manifest.json", manifest_bytes))
        _add(tar, _Member(config_name, config_bytes))
        for name, layer in zip(names, image.layers, strict=True):
            _add(tar, _Member(name, layer))
        for member in image.extra:
            _add(tar, member)
    return output.getvalue(), diff_ids


def _good() -> tuple[bytes, list[str]]:
    return _archive(
        _Image(
            layers=[
                _layer(_Member("base.txt", b"platform")),
                _layer(_Member("opt/payload.json", b"{}")),
            ]
        )
    )


def _repair_tar_checksum(raw: bytearray, offset: int) -> None:
    raw[offset + 148 : offset + 156] = b"        "
    checksum = sum(raw[offset : offset + 512])
    raw[offset + 148 : offset + 156] = f"{checksum:06o}\0 ".encode("ascii")


def _solaris_pax_archive() -> tuple[bytes, list[str]]:
    data, ids = _archive(
        _Image(
            layers=[_layer()],
            extra=[_Member("extra.txt", b"x", pax={"comment": "x" * 8192})],
        )
    )
    offset = data.find(b"././@PaxHeader")
    assert offset >= 0
    raw = bytearray(data)
    raw[offset + 156 : offset + 157] = tarfile.SOLARIS_XHDTYPE
    _repair_tar_checksum(raw, offset)
    return bytes(raw), ids


def _gnu_sparse_archive() -> tuple[bytes, list[str]]:
    data, ids = _archive(_Image(layers=[_layer()]))
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as tar:
        end = max(member.offset_data + (member.size + 511) // 512 * 512 for member in tar)
    info = tarfile.TarInfo("sparse")
    info.type = tarfile.GNUTYPE_SPARSE
    info.size = 0
    header = bytearray(info.tobuf(format=tarfile.GNU_FORMAT))
    header[482] = 1  # The GNU sparse extension flag.
    _repair_tar_checksum(header, 0)
    extensions = bytearray(20 * 512)
    for offset in range(0, 19 * 512, 512):
        extensions[offset + 504] = 1
    return data[:end] + header + extensions + data[end:], ids


def _reject(image: _Image, reason: str, *, bases: list[list[str]] | None = None) -> None:
    data, diff_ids = _archive(image)
    default_bases = [diff_ids[:1]] if len(diff_ids) > 1 else [diff_ids]
    result = archive.check_archive(data, "amd64", bases if bases is not None else default_bases)
    assert result.status == "rejected", result
    assert reason in result.reasons, result
    assert result.size == len(data)


def _assert_verified_image() -> None:
    data, diff_ids = _good()
    result = archive.check_archive(io.BytesIO(data), "amd64", [diff_ids])
    assert (result.status, result.verified) == ("verified", True)
    assert result.image_id and len(result.image_id) == 64
    assert (result.diff_ids, result.architecture) == (diff_ids, "amd64")
    assert (result.size, result.reasons) == (len(data), [])
    assert result.to_dict()["status"] == "verified"


def _assert_metadata_refusals() -> None:
    _reject(_Image(layers=[_layer()], architecture="arm64"), "architecture")
    _reject(_Image(layers=[_layer()], labels={"org.umrs.step-contract": "1"}), "step_payload")
    _reject(
        _Image(layers=[_layer()], labels={"org.umrs.step-payload": "json"}),
        "step_contract",
    )
    _reject(
        _Image(
            layers=[_layer()],
            labels={"org.umrs.step-contract": "1", "org.umrs.step-payload": "text"},
        ),
        "step_payload",
    )
    _reject(_Image(layers=[_layer()]), "base_diff_ids", bases=[["sha256:" + "0" * 64]])
    _reject(_Image(layers=[_layer()], manifest=[{}, {}]), "image_count")


def _assert_structure_refusals() -> None:
    _reject(_Image(layers=[_layer()], manifest_bytes=b"{"), "invalid_json")
    _reject(_Image(layers=[_layer()], config_bytes=b"{"), "invalid_json")
    _reject(_Image(layers=[_layer()], layer_names=["layer.tar.zst"]), "layer_compression")
    _reject(_Image(layers=[_layer()], extra=[_Member("manifest.json", b"{}")]), "duplicate_member")


def _assert_bad_layer_hash() -> None:
    bad_hash = _Image(layers=[_layer(_Member("payload", b"one"))])
    bad_data, ids = _archive(bad_hash)
    changed = bad_data.replace(b"one", b"two")
    assert changed != bad_data
    checked = archive.check_archive(changed, "amd64", [ids])
    assert checked.status == "rejected"
    assert "layer_hash" in checked.reasons


def _assert_added_layer_refusals() -> None:
    _reject(_Image(layers=[_layer(), _layer(_Member("dev/zero", kind=tarfile.CHRTYPE))]), "device_node")
    _reject(_Image(layers=[_layer(), _layer(_Member("bin/su", mode=0o4755))]), "setuid")
    _reject(_Image(layers=[_layer(), _layer(_Member("bin/sg", mode=0o2755))]), "setgid")
    _reject(_Image(layers=[_layer(), _layer(_Member("../outside", b"x"))]), "path_escape")
    _reject(
        _Image(layers=[_layer(), _layer(_Member("link", kind=tarfile.SYMTYPE, link="../../outside"))]),
        "link_escape",
    )
    _reject(_Image(layers=[_layer(), _layer(_Member("etc/ID_RSA", b"secret"))]), "secret_name")
    _reject(_Image(layers=[_layer(), _layer(_Member("a", b"x"), _Member("a", b"y"))]), "duplicate_member")


def _minimal_tar(data: bytes) -> bytes:
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as tar:
        last = tar.getmembers()[-1]
    end = last.offset + 512 + ((last.size + 511) // 512) * 512
    return data[:end] + b"\0" * 1024


def _assert_truncated_refusals() -> None:
    data, diff_ids = _good()
    truncated = data[: len(data) // 2]
    checked = archive.check_archive(truncated, "amd64", [diff_ids])
    assert checked.status == "rejected"
    assert "truncated" in checked.reasons
    assert checked.size == len(truncated)
    minimal = _minimal_tar(data)
    assert archive.check_archive(minimal, "amd64", [diff_ids]).status == "verified"
    for cut in (1, 512, 1024):
        checked = archive.check_archive(minimal[:-cut], "amd64", [diff_ids])
        assert checked.status == "rejected"
        assert "truncated" in checked.reasons


def test_verified_image_and_each_refusal_reason() -> None:
    _assert_verified_image()
    _assert_metadata_refusals()
    _assert_structure_refusals()
    _assert_bad_layer_hash()
    _assert_added_layer_refusals()
    _assert_truncated_refusals()


def test_metadata_refusal_reasons() -> None:
    _assert_metadata_refusals()


def test_structure_refusal_reasons() -> None:
    _assert_structure_refusals()


def test_added_layer_refusal_reasons() -> None:
    _assert_added_layer_refusals()


def test_truncated_refusal_reasons() -> None:
    _assert_truncated_refusals()


def test_gzip_layers_and_compressed_bomb(monkeypatch: pytest.MonkeyPatch) -> None:
    plain = _layer(_Member("payload", b"json"))
    compressed = gzip.compress(plain)
    data, ids = _archive(_Image(layers=[compressed], layer_names=["layer.tar.gz"]))
    result = archive.check_archive(data, "amd64", [ids])
    assert result.status == "verified", result

    monkeypatch.setattr(archive, "MAX_UNPACKED_BYTES", 128)
    bomb = gzip.compress(b"0" * 4096)
    data, ids = _archive(_Image(layers=[bomb], layer_names=["layer.tar.gz"]))
    result = archive.check_archive(data, "amd64", [ids])
    assert result.status == "rejected"
    assert "unpacked_size" in result.reasons


def test_tgz_layer_name_is_accepted() -> None:
    plain = _layer(_Member("payload", b"json"))
    data, ids = _archive(_Image(layers=[gzip.compress(plain)], layer_names=["rootfs.tgz"]))
    result = archive.check_archive(data, "amd64", [ids])
    assert result.status == "verified", result


def test_limits_and_bad_input_are_results(monkeypatch: pytest.MonkeyPatch) -> None:
    data, ids = _good()
    monkeypatch.setattr(archive, "MAX_MEMBERS", 1)
    result = archive.check_archive(data, "amd64", [ids])
    assert result.status == "rejected"
    assert "member_count" in result.reasons

    monkeypatch.setattr(archive, "MAX_MEMBERS", 100_000)
    monkeypatch.setattr(archive, "MAX_METADATA_BYTES", 1)
    result = archive.check_archive(data, "amd64", [ids])
    assert result.status == "rejected"
    assert "metadata_size" in result.reasons

    for bad in (b"", b"not a tar", data[:100]):
        result = archive.check_archive(bad, "amd64", [ids])
        assert result.status == "rejected"
        assert result.reasons


def test_base_layers_are_not_scanned_as_added_layers() -> None:
    base = _layer(_Member("device", kind=tarfile.CHRTYPE), _Member("setuid", mode=0o4755))
    added = _layer(_Member("payload", b"ok"))
    data, ids = _archive(_Image(layers=[base, added]))
    result = archive.check_archive(data, "amd64", [[ids[0]]])
    assert result.status == "verified", result


def test_non_finite_json_is_rejected() -> None:
    layer = _layer()
    config = {
        "architecture": "amd64",
        "config": {"Labels": {"org.umrs.step-contract": "1", "org.umrs.step-payload": "json"}},
        "rootfs": {"type": "layers", "diff_ids": [_diff_id(layer)]},
        "extra": None,
    }
    for value in (b"NaN", b"Infinity", b"-Infinity", b"1e999"):
        raw = json.dumps(config).replace('"extra": null', '"extra": ' + value.decode()).encode()
        _reject(_Image(layers=[layer], config_bytes=raw), "invalid_json")


def test_pax_metadata_is_charged_to_the_metadata_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    image = _Image(
        layers=[_layer()],
        extra=[_Member("extra.txt", b"x", pax={"comment": "x" * 8192})],
    )
    data, ids = _archive(image)
    monkeypatch.setattr(archive, "MAX_METADATA_BYTES", 2048)
    result = archive.check_archive(data, "amd64", [ids])
    assert result.status == "rejected"
    assert "metadata_size" in result.reasons


def test_solaris_pax_metadata_is_charged_to_the_metadata_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data, ids = _solaris_pax_archive()
    monkeypatch.setattr(archive, "MAX_METADATA_BYTES", 2048)
    result = archive.check_archive(data, "amd64", [ids])
    assert result.status == "rejected"
    assert "metadata_size" in result.reasons


def test_gnu_sparse_metadata_is_charged_to_the_metadata_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data, ids = _gnu_sparse_archive()
    monkeypatch.setattr(archive, "MAX_METADATA_BYTES", 2048)
    result = archive.check_archive(data, "amd64", [ids])
    assert result.status == "rejected"
    assert "metadata_size" in result.reasons
