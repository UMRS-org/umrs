"""Inspect a docker-archive step image without loading or running it.

The input is the tar produced by ``podman save --format docker-archive``.
Only the Python standard library is used.  The outer archive and every layer
are read as streams; metadata and decompressed layer data have hard limits.
No member is extracted to a filesystem and no image runtime is invoked.

A result is returned for both good and bad input.  ``status`` is ``verified``
only when the archive has one image with the requested architecture and step
labels, its layers extend one of the supplied platform diff-id lists, and all
layer hashes and added-layer safety checks pass.  Otherwise it is
``rejected`` and ``reasons`` contains stable, machine-readable reason codes.
"""

from __future__ import annotations

import fnmatch
import gzip
import hashlib
import io
import json
import math
import os
import re
import stat
import tarfile
import zlib
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import IO, Any

# Keep this list in the same order and with the same shell-glob meaning as
# deploy/_common/stage_step_image.sh.  Matching is case-insensitive here and
# in the stager (which lowercases both the basename and the patterns).
SCAN_PATTERNS = (
    "env.*",
    "*.env",
    ".env",
    ".env.*",
    "s3cfg",
    "s3cfg_*",
    ".s3cfg",
    "id_*",
    "*.pem",
    "*.key",
    ".netrc",
    "credentials",
    "credentials.*",
    ".git-credentials",
)

# These are deliberately constants rather than settings: an archive is
# untrusted input, and a caller must not accidentally disable the resource
# boundary by omitting an option.  Tests may monkeypatch them to small values.
MAX_MEMBERS = 100_000
MAX_METADATA_BYTES = 4 * 1024 * 1024
MAX_UNPACKED_BYTES = 8 * 1024 * 1024 * 1024
_CHUNK = 1024 * 1024
_HEX64 = re.compile(r"[0-9a-fA-F]{64}\Z")
_ABSOLUTE_PATH = re.compile(r"^[A-Za-z]:")
_FATAL_REASONS = frozenset({"member_count", "metadata_size", "unpacked_size"})
_EXTENDED_METADATA_TYPES = frozenset(
    {
        tarfile.XHDTYPE,
        tarfile.XGLTYPE,
        tarfile.SOLARIS_XHDTYPE,
        tarfile.GNUTYPE_LONGNAME,
        tarfile.GNUTYPE_LONGLINK,
        tarfile.GNUTYPE_SPARSE,
    }
)
_LAYER_TYPES = frozenset(
    {
        tarfile.REGTYPE,
        tarfile.AREGTYPE,
        tarfile.DIRTYPE,
        tarfile.SYMTYPE,
        tarfile.LNKTYPE,
        tarfile.CHRTYPE,
        tarfile.BLKTYPE,
        tarfile.FIFOTYPE,
    }
)


@dataclass
class ArchiveResult:
    """The outcome and the identity metadata read from an archive."""

    status: str = "rejected"
    image_id: str = ""
    diff_ids: list[str] = field(default_factory=list)
    architecture: str = ""
    size: int = 0
    reasons: list[str] = field(default_factory=list)

    @property
    def verified(self) -> bool:
        """Whether every archive and policy check passed."""
        return self.status == "verified"

    @property
    def ok(self) -> bool:
        """Short alias for :attr:`verified`."""
        return self.verified

    @property
    def size_bytes(self) -> int:
        """The input archive size, for callers using the stager's spelling."""
        return self.size

    @property
    def reason(self) -> str | None:
        """The first reason, convenient for a log line."""
        return self.reasons[0] if self.reasons else None

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-serialisable result data."""
        return {
            "status": self.status,
            "image_id": self.image_id,
            "diff_ids": list(self.diff_ids),
            "architecture": self.architecture,
            "size": self.size,
            "reasons": list(self.reasons),
        }

    as_dict = to_dict

    def __bool__(self) -> bool:
        return self.verified


class _Reject(Exception):
    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


@dataclass
class _Budget:
    members: int = 0
    metadata: int = 0
    unpacked: int = 0

    def member(self, name: Any, linkname: Any = "") -> None:
        self.members += 1
        if self.members > MAX_MEMBERS:
            raise _Reject("member_count")
        self.add_metadata(len(str(name or "")) + len(str(linkname or "")))

    def add_metadata(self, amount: int) -> None:
        self.metadata += amount
        if self.metadata > MAX_METADATA_BYTES:
            raise _Reject("metadata_size")

    def add_unpacked(self, amount: int) -> None:
        self.unpacked += amount
        if self.unpacked > MAX_UNPACKED_BYTES:
            raise _Reject("unpacked_size")


@dataclass
class _LayerReport:
    digest: str = ""
    error: str = ""
    security: list[str] = field(default_factory=list)
    structural: list[str] = field(default_factory=list)


@dataclass
class _OuterContents:
    metadata: dict[str, bytes] = field(default_factory=dict)
    layers: dict[str, _LayerReport] = field(default_factory=dict)
    names: set[str] = field(default_factory=set)
    reasons: list[str] = field(default_factory=list)


class _CountingReader:
    """A bounded-read wrapper which never closes the caller's stream."""

    def __init__(self, source: IO[bytes]) -> None:
        self.source = source
        self.count = 0

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0 or size > _CHUNK:
            size = _CHUNK
        data = self.source.read(size)
        if data is None:
            return b""
        if not isinstance(data, (bytes, bytearray)):
            raise OSError("archive stream returned non-bytes")
        data = bytes(data)
        self.count += len(data)
        return data

    def close(self) -> None:
        # The outer tar owns the underlying stream, not this adapter.
        return None


class _MetadataChargingReader:
    """Charge GNU sparse extension blocks while tarfile reads them."""

    def __init__(self, source: IO[bytes], budget: _Budget) -> None:
        self.source = source
        self.budget = budget

    def read(self, size: int = -1) -> bytes:
        data = self.source.read(size)
        self.budget.add_metadata(len(data))
        return data

    def __getattr__(self, name: str) -> Any:
        return getattr(self.source, name)


class _HashingReader:
    """Hash and account for every uncompressed layer byte as it is read."""

    def __init__(self, source: IO[bytes], budget: _Budget) -> None:
        self.source = source
        self.budget = budget
        self.digest = hashlib.sha256()
        self.count = 0

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0 or size > _CHUNK:
            size = _CHUNK
        data = self.source.read(size)
        if data is None:
            return b""
        if not isinstance(data, (bytes, bytearray)):
            raise OSError("layer stream returned non-bytes")
        data = bytes(data)
        self.budget.add_unpacked(len(data))
        self.digest.update(data)
        self.count += len(data)
        return data

    def close(self) -> None:
        return None


def _add(reasons: list[str], reason: str) -> None:
    if reason not in reasons:
        reasons.append(reason)


def _normalise_path(name: Any) -> str | None:
    """Normalise a POSIX archive path, or return None if it escapes root."""
    if not isinstance(name, str) or not name or "\x00" in name or "\\" in name:
        return None
    if name.startswith("/") or _ABSOLUTE_PATH.match(name):
        return None
    parts = _normalise_parts(name.split("/"))
    return None if parts is None else "/".join(parts)


def _normalise_parts(parts: list[str]) -> list[str] | None:
    normalised: list[str] = []
    for part in parts:
        if part in ("", "."):
            continue
        if part == "..":
            if not normalised:
                return None
            normalised.pop()
        else:
            normalised.append(part)
    return normalised


def _link_escapes(member_name: str, target: Any, *, relative_to_parent: bool) -> bool:
    if not _valid_link_target(target):
        return True
    if target.startswith("/") or _ABSOLUTE_PATH.match(target):
        return True
    parent = _link_parent(member_name, relative_to_parent)
    combined = f"{parent}/{target}" if parent else target
    return _normalise_path(combined) is None


def _link_parent(member_name: str, relative_to_parent: bool) -> str:
    return member_name.rsplit("/", 1)[0] if relative_to_parent and "/" in member_name else ""


def _valid_link_target(target: Any) -> bool:
    return isinstance(target, str) and bool(target) and "\x00" not in target and "\\" not in target


def _secret_name(name: str) -> bool:
    base = name.rstrip("/").rsplit("/", 1)[-1].casefold()
    return any(fnmatch.fnmatchcase(base, pattern.casefold()) for pattern in SCAN_PATTERNS)


def _member_reasons(member: tarfile.TarInfo, name: str | None) -> list[str]:
    reasons = _member_path_reasons(member, name)
    reasons.extend(_member_security_reasons(member, name))
    if member.type not in _LAYER_TYPES:
        _add(reasons, "layer_member_type")
    return reasons


def _member_path_reasons(member: tarfile.TarInfo, name: str | None) -> list[str]:
    reasons: list[str] = []
    if name is None or (not name and not member.isdir()):
        _add(reasons, "path_escape")
    if member.issym() and _link_escapes(name or "", member.linkname, relative_to_parent=True):
        _add(reasons, "link_escape")
    if member.islnk() and _link_escapes("", member.linkname, relative_to_parent=False):
        _add(reasons, "link_escape")
    return reasons


def _member_security_reasons(member: tarfile.TarInfo, name: str | None) -> list[str]:
    reasons: list[str] = []
    if member.ischr() or member.isblk() or member.isfifo():
        _add(reasons, "device_node")
    if not member.issym() and member.mode & stat.S_ISUID:
        _add(reasons, "setuid")
    if not member.issym() and member.mode & stat.S_ISGID:
        _add(reasons, "setgid")
    if _member_secret_name(name):
        _add(reasons, "secret_name")
    return reasons


def _member_secret_name(name: str | None) -> bool:
    return name is not None and _secret_name(name)


def _outer_member_reasons(member: tarfile.TarInfo, name: str | None) -> list[str]:
    """Outer metadata is data too; never let a link or special file through."""
    reasons = _member_reasons(member, name)
    if not member.isreg() and not member.isdir():
        _add(reasons, "member_type")
    return reasons


def _finish_tar(archive: tarfile.TarFile, reader: _CountingReader | _HashingReader) -> None:
    """Require the second zero header and bounded zero record padding."""
    second = archive.fileobj.read(512)
    if len(second) != 512 or any(second):
        raise _Reject("truncated")
    _drain_tar_padding(archive.fileobj)
    if reader.count % 512:
        raise _Reject("truncated")


def _drain_tar_padding(source: IO[bytes]) -> None:
    remaining = 10_240
    while remaining:
        chunk = source.read(min(_CHUNK, remaining + 1))
        if not chunk:
            return
        remaining -= len(chunk)
        if any(chunk):
            raise _Reject("trailing_data")
    raise _Reject("trailing_data")


def _looks_like_layer(name: str) -> bool:
    base = name.rsplit("/", 1)[-1].casefold()
    return base.endswith((".tar", ".tgz")) or base.startswith("layer.") or ".tar." in base


def _compression(name: str) -> str | None:
    base = name.rsplit("/", 1)[-1].casefold()
    if base.endswith(".tar"):
        return "plain"
    if base.endswith((".tar.gz", ".tgz")):
        return "gzip"
    return None


def _read_metadata(member: tarfile.TarInfo, outer: tarfile.TarFile, budget: _Budget) -> bytes:
    if member.size < 0 or member.size > MAX_METADATA_BYTES:
        raise _Reject("metadata_size")
    source = outer.extractfile(member)
    if source is None:
        raise _Reject("archive")
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = source.read(min(_CHUNK, MAX_METADATA_BYTES - total + 1))
        if not chunk:
            break
        total += len(chunk)
        budget.add_metadata(len(chunk))
        if total > MAX_METADATA_BYTES:
            raise _Reject("metadata_size")
        chunks.append(bytes(chunk))
    if total != member.size:
        raise _Reject("truncated")
    return b"".join(chunks)


def _drain_regular(member: tarfile.TarInfo, layer: tarfile.TarFile) -> None:
    if member.size < 0 or member.size > MAX_UNPACKED_BYTES:
        raise _Reject("unpacked_size")
    source = layer.extractfile(member)
    if source is None:
        raise _Reject("invalid_layer")
    total = 0
    while True:
        chunk = source.read(_CHUNK)
        if not chunk:
            break
        total += len(chunk)
    if total != member.size:
        raise _Reject("truncated")


def _layer_error(exc: BaseException) -> str:
    if isinstance(exc, _Reject):
        return exc.reason
    text = str(exc).casefold()
    if isinstance(exc, (EOFError, gzip.BadGzipFile, zlib.error)) or "unexpected end" in text:
        return "truncated"
    if "truncated" in text or "end-of-file" in text:
        return "truncated"
    return "invalid_layer"


def _scan_layer_members(layer: tarfile.TarFile, report: _LayerReport, budget: _Budget) -> None:
    names: set[str] = set()
    for entry in layer:
        budget.member(entry.name, entry.linkname)
        entry_name = _normalise_path(entry.name)
        duplicate_key = entry_name if entry_name is not None else entry.name
        if duplicate_key in names:
            _add(report.structural, "duplicate_member")
        names.add(duplicate_key)
        report.security.extend(_member_reasons(entry, entry_name))
        if entry.isreg():
            _drain_regular(entry, layer)


def _scan_layer(outer: tarfile.TarFile, member: tarfile.TarInfo, name: str, budget: _Budget) -> _LayerReport:
    report = _LayerReport()
    compression = _compression(name)
    if compression is None:
        report.error = "layer_compression"
        return report
    try:
        _scan_layer_stream(outer, member, compression, budget, report)
    except _Reject as exc:
        if exc.reason in _FATAL_REASONS:
            raise
        report.error = exc.reason
    except (tarfile.TarError, EOFError, OSError, ValueError, gzip.BadGzipFile, zlib.error) as exc:
        report.error = _layer_error(exc)
    return report


def _scan_layer_stream(
    outer: tarfile.TarFile,
    member: tarfile.TarInfo,
    compression: str,
    budget: _Budget,
    report: _LayerReport,
) -> None:
    if compression == "plain" and member.size > MAX_UNPACKED_BYTES:
        raise _Reject("unpacked_size")
    extracted = outer.extractfile(member)
    if extracted is None:
        raise _Reject("invalid_layer")
    raw = _CountingReader(extracted)
    compressed: IO[bytes] = gzip.GzipFile(fileobj=raw, mode="rb") if compression == "gzip" else raw
    try:
        hashed = _HashingReader(compressed, budget)
        with tarfile.open(
            fileobj=hashed, mode="r|", tarinfo=_limited_tarinfo(budget)
        ) as layer:
            _scan_layer_members(layer, report, budget)
        # A stream tar stops at its end marker.  Drain the layer so the diff
        # id covers all bytes, including padding and any trailing junk.
        _finish_tar(layer, hashed)
        if raw.count != member.size:
            raise _Reject("truncated")
        report.digest = "sha256:" + hashed.digest.hexdigest()
    finally:
        _close_layer(compressed, raw)


def _close_layer(compressed: IO[bytes] | None, raw: _CountingReader | None) -> None:
    if compressed is not None and compressed is not raw:
        compressed.close()
    if raw is not None:
        raw.close()


def _limited_tarinfo(budget: _Budget) -> type[tarfile.TarInfo]:
    class LimitedTarInfo(tarfile.TarInfo):
        def _proc_member(self, tar):
            if self.type in _EXTENDED_METADATA_TYPES:
                _charge_extended_metadata(self, budget)
            return super()._proc_member(tar)

        def _proc_sparse(self, tar):
            fileobj = tar.fileobj
            tar.fileobj = _MetadataChargingReader(fileobj, budget)
            try:
                return super()._proc_sparse(tar)
            finally:
                tar.fileobj = fileobj

    return LimitedTarInfo


def _charge_extended_metadata(info: tarfile.TarInfo, budget: _Budget) -> None:
    if info.type == tarfile.GNUTYPE_SPARSE:
        return
    budget.member(info.name, info.linkname)
    if info.size < 0 or info.size > MAX_METADATA_BYTES:
        raise _Reject("metadata_size")
    budget.add_metadata(info.size)


def _read_outer(source: IO[bytes], budget: _Budget) -> _OuterContents:
    contents = _OuterContents()
    with tarfile.open(fileobj=source, mode="r|", tarinfo=_limited_tarinfo(budget)) as outer:
        for member in outer:
            budget.member(member.name, member.linkname)
            name = _normalise_path(member.name)
            if name is None or (not name and not member.isdir()):
                _add(contents.reasons, "path_escape")
                continue
            if name in contents.names:
                _add(contents.reasons, "duplicate_member")
                continue
            contents.names.add(name)
            if not member.isreg():
                if not member.isdir():
                    _add(contents.reasons, "invalid_member")
                continue
            if _looks_like_layer(name):
                contents.layers[name] = _scan_layer(outer, member, name, budget)
            else:
                contents.metadata[name] = _read_metadata(member, outer, budget)
    _finish_tar(outer, source)
    return contents


def _json(data: bytes) -> Any:
    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate JSON object key")
            result[key] = value
        return result

    try:
        return json.loads(
            data,
            object_pairs_hook=pairs,
            parse_constant=_invalid_json_constant,
            parse_float=_finite_json_float,
        )
    except (ValueError, TypeError, RecursionError) as exc:
        raise _Reject("invalid_json") from exc


def _invalid_json_constant(value: str) -> None:
    raise ValueError(f"invalid JSON constant: {value}")


def _finite_json_float(value: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("non-finite JSON number")
    return result


def _diff_key(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    value = value.strip()
    digest = value[7:] if value.casefold().startswith("sha256:") else value
    if not _HEX64.fullmatch(digest):
        return None
    return "sha256:" + digest.casefold()


def _platform_lists(value: Any) -> list[tuple[str, ...]]:
    return [_platform_list(item) for item in _platform_items(value)]


def _platform_items(value: Any) -> list[Any]:
    if value is None or isinstance(value, (str, bytes, bytearray)):
        raise _Reject("arguments")
    items = list(value)
    if items and all(isinstance(item, str) for item in items):
        return [items]
    return items


def _platform_list(item: Any) -> tuple[str, ...]:
    if isinstance(item, dict):
        item = item.get("diff_ids")
    if item is None or isinstance(item, (str, bytes, bytearray)):
        raise _Reject("arguments")
    keys = [_diff_key(entry) for entry in list(item)]
    if any(key is None for key in keys):
        raise _Reject("arguments")
    return tuple(key for key in keys if key is not None)


def _architecture_value(primary: Any, aliases: Iterable[Any]) -> str:
    values = [value for value in (primary, *aliases) if value is not None]
    if not values or any(not isinstance(value, str) or not value for value in values):
        raise _Reject("arguments")
    if any(value != values[0] for value in values[1:]):
        raise _Reject("arguments")
    return values[0]


def _layer_paths(layer_names: list[str], result: ArchiveResult) -> list[str]:
    paths: list[str] = []
    for name in layer_names:
        normalised = _normalise_path(name)
        if normalised is None or not normalised:
            _add(result.reasons, "path_escape")
            normalised = ""
        paths.append(normalised)
    return paths


def _manifest_entry(contents: _OuterContents, result: ArchiveResult) -> tuple[dict[str, Any], list[str]] | None:
    raw = contents.metadata.get("manifest.json")
    if raw is None:
        _add(result.reasons, "manifest")
        return None
    entry = _single_manifest_entry(raw, result)
    if entry is None:
        return None
    config_name = entry.get("Config")
    layer_names = entry.get("Layers")
    if not _manifest_fields(config_name, layer_names):
        _add(result.reasons, "manifest")
        return None
    config_path = _normalise_path(config_name)
    if not config_path:
        _add(result.reasons, "path_escape")
        return None
    # Keep the config path on the entry under a private, local key rather than
    # changing the archive's JSON object or trusting an unnormalised lookup.
    entry = dict(entry)
    entry["_umrs_config_path"] = config_path
    return entry, _layer_paths(layer_names, result)


def _single_manifest_entry(raw: bytes, result: ArchiveResult) -> dict[str, Any] | None:
    try:
        manifest = _json(raw)
    except _Reject as exc:
        _add(result.reasons, exc.reason)
        return None
    if not isinstance(manifest, list):
        _add(result.reasons, "manifest")
        return None
    if len(manifest) != 1:
        _add(result.reasons, "image_count")
    if not manifest or not isinstance(manifest[0], dict):
        _add(result.reasons, "manifest")
        return None
    return manifest[0]


def _manifest_fields(config_name: Any, layer_names: Any) -> bool:
    return (
        isinstance(config_name, str)
        and isinstance(layer_names, list)
        and all(isinstance(name, str) for name in layer_names)
    )


def _read_config(contents: _OuterContents, entry: dict[str, Any], result: ArchiveResult) -> dict[str, Any] | None:
    raw = contents.metadata.get(entry["_umrs_config_path"])
    if raw is None:
        _add(result.reasons, "config")
        return None
    result.image_id = hashlib.sha256(raw).hexdigest()
    try:
        config = _json(raw)
    except _Reject as exc:
        _add(result.reasons, exc.reason)
        return None
    if not isinstance(config, dict):
        _add(result.reasons, "config")
        return None
    architecture = config.get("architecture")
    if isinstance(architecture, str):
        result.architecture = architecture
    _check_labels(config, result)
    return config


def _check_labels(config: dict[str, Any], result: ArchiveResult) -> None:
    labels = _config_labels(config)
    if not isinstance(labels, dict) or labels.get("org.umrs.step-contract") != "1":
        _add(result.reasons, "step_contract")
    payload = labels.get("org.umrs.step-payload") if isinstance(labels, dict) else None
    if not _payload_json(payload):
        _add(result.reasons, "step_payload")


def _config_labels(config: dict[str, Any]) -> Any:
    image_config = config.get("config")
    return image_config.get("Labels") if isinstance(image_config, dict) else None


def _payload_json(payload: Any) -> bool:
    return isinstance(payload, str) and "json" in (part.strip() for part in payload.split(","))


def _config_diff_ids(config: dict[str, Any], result: ArchiveResult) -> list[str] | None:
    raw = _raw_diff_ids(config)
    if not isinstance(raw, list):
        _add(result.reasons, "diff_ids")
        return None
    if all(isinstance(value, str) for value in raw):
        result.diff_ids = list(raw)
    keys = [_diff_key(value) for value in raw]
    if any(key is None for key in keys):
        _add(result.reasons, "diff_ids")
        return None
    return [key for key in keys if key is not None]


def _raw_diff_ids(config: dict[str, Any]) -> Any:
    rootfs = config.get("rootfs")
    return rootfs.get("diff_ids") if isinstance(rootfs, dict) else None


def _matching_base(diff_ids: list[str], bases: list[tuple[str, ...]]) -> tuple[int, bool]:
    matches = [len(base) for base in bases if len(diff_ids) >= len(base) and diff_ids[: len(base)] == list(base)]
    return (max(matches), True) if matches else (0, False)


def _check_layer(
    report: _LayerReport,
    index: int,
    diff_ids: list[str],
    base_length: int,
    result: ArchiveResult,
) -> None:
    if report.error:
        _add(result.reasons, report.error)
    elif index < len(diff_ids) and report.digest != diff_ids[index]:
        _add(result.reasons, "layer_hash")
    for reason in report.structural:
        _add(result.reasons, reason)
    if index >= base_length:
        for reason in report.security:
            _add(result.reasons, reason)


def _check_layers(
    contents: _OuterContents,
    layer_names: list[str],
    diff_ids: list[str],
    base_length: int,
    result: ArchiveResult,
) -> None:
    if len(layer_names) != len(diff_ids):
        _add(result.reasons, "layer_count")
    seen: set[str] = set()
    for index, name in enumerate(layer_names):
        if not name:
            continue
        if name in seen:
            _add(result.reasons, "duplicate_member")
            continue
        seen.add(name)
        report = contents.layers.get(name)
        if report is None:
            _add(result.reasons, "layer_compression" if name in contents.metadata else "layer_missing")
            continue
        _check_layer(report, index, diff_ids, base_length, result)
    for name in contents.layers:
        if name not in seen:
            _add(result.reasons, "unreferenced_layer")


def _evaluate(
    contents: _OuterContents,
    wanted_architecture: str,
    bases: list[tuple[str, ...]],
    result: ArchiveResult,
) -> None:
    for reason in contents.reasons:
        _add(result.reasons, reason)
    manifest = _manifest_entry(contents, result)
    if manifest is None:
        return
    entry, layer_names = manifest
    config = _read_config(contents, entry, result)
    if config is None:
        return
    if result.architecture != wanted_architecture:
        _add(result.reasons, "architecture")
    diff_ids = _config_diff_ids(config, result)
    if diff_ids is None:
        return
    base_length, matched = _matching_base(diff_ids, bases)
    if not matched:
        _add(result.reasons, "base_diff_ids")
        # With no trusted prefix every layer is untrusted and must be scanned.
        base_length = 0
    _check_layers(contents, layer_names, diff_ids, base_length, result)


def _source_size(source: Any) -> int:
    if isinstance(source, (bytes, bytearray, memoryview)):
        return len(source)
    if isinstance(source, (str, bytes, os.PathLike)):
        return int(os.stat(source).st_size)
    try:
        position = source.tell()
        end = source.seek(0, os.SEEK_END)
        source.seek(position)
        return max(0, int(end) - int(position))
    except (AttributeError, OSError, TypeError, ValueError):
        return 0


def _open_source(source: Any) -> tuple[IO[bytes], bool, int]:
    size = _source_size(source)
    if isinstance(source, (bytes, bytearray, memoryview)):
        return io.BytesIO(bytes(source)), True, size
    if isinstance(source, (str, os.PathLike)):
        return open(source, "rb"), True, size
    if hasattr(source, "read"):
        return source, False, size
    raise _Reject("archive")


def _archive_exception(exc: BaseException) -> str:
    if isinstance(exc, _Reject):
        return exc.reason
    text = str(exc).casefold()
    if isinstance(exc, (EOFError, gzip.BadGzipFile, zlib.error)) or "unexpected end" in text:
        return "truncated"
    if "truncated" in text or "end-of-file" in text:
        return "truncated"
    return "archive"


def check_archive(
    source: Any,
    architecture: str | None = None,
    platform_diff_ids: Iterable[Iterable[str]] | None = None,
    *,
    arch: str | None = None,
    wanted_arch: str | None = None,
    platform_images: Iterable[Iterable[str]] | None = None,
    base_diff_ids: Iterable[Iterable[str]] | None = None,
) -> ArchiveResult:
    """Check *source* and return an :class:`ArchiveResult`, never raising for input.

    ``source`` may be bytes, a binary file-like object, or a path.  The
    positional form is ``check_archive(source, architecture, platform_diff_ids)``.
    ``arch``/``wanted_arch`` and ``platform_images``/``base_diff_ids`` are
    spelling aliases for callers at the registration boundary.
    """
    result = ArchiveResult()
    handle: IO[bytes] | None = None
    close_handle = False
    counted: _CountingReader | None = None
    try:
        wanted = _architecture_value(architecture, (arch, wanted_arch))
        supplied_bases = platform_diff_ids
        for alias in (platform_images, base_diff_ids):
            if alias is not None:
                if supplied_bases is not None:
                    raise _Reject("arguments")
                supplied_bases = alias
        bases = _platform_lists(supplied_bases)
        handle, close_handle, result.size = _open_source(source)
        counted = _CountingReader(handle)
        contents = _read_outer(counted, _Budget())
        _evaluate(contents, wanted, bases, result)
    except Exception as exc:  # noqa: BLE001 - hostile input is always a result
        _add(result.reasons, _archive_exception(exc))
    finally:
        if counted is not None:
            result.size = counted.count
        if close_handle and handle is not None:
            handle.close()
    if not result.reasons:
        result.status = "verified"
    return result


__all__ = [
    "ArchiveResult",
    "check_archive",
]
