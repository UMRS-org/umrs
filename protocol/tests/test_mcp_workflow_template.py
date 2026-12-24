"""Strict reading of MCP template contributions (ADR-136 D-2 to D-4)."""

from __future__ import annotations

import base64
import io
import json
import stat
import struct
import zipfile
import zlib
from collections.abc import Callable
from typing import Any

import mcp_template_kit as kit
import pytest

from umrs_protocol import mcp_workflow_template as mt

Edit = Callable[[dict[str, Any]], Any]


def refused(call: Callable[[], Any]) -> tuple[str, str]:
    with pytest.raises(mt.TemplateError) as caught:
        call()
    assert set(caught.value.to_dict()) == {"code", "path", "reason"}
    return caught.value.code, caught.value.path


# ── canonical JSON ────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("bits", "text"),
    [  # RFC 8785 appendix B
        ("0000000000000000", "0"),
        ("8000000000000000", "0"),
        ("0000000000000001", "5e-324"),
        ("8000000000000001", "-5e-324"),
        ("7fefffffffffffff", "1.7976931348623157e+308"),
        ("4340000000000000", "9007199254740992"),
        ("4430000000000000", "295147905179352830000"),
        ("44b52d02c7e14af5", "9.999999999999997e+22"),
        ("44b52d02c7e14af6", "1e+23"),
        ("444b1ae4d6e2ef4e", "999999999999999700000"),
        ("444b1ae4d6e2ef50", "1e+21"),
        ("3eb0c6f7a0b5ed8c", "9.999999999999997e-7"),
        ("3eb0c6f7a0b5ed8d", "0.000001"),
        ("41b3de4355555553", "333333333.3333332"),
        ("becbf647612f3696", "-0.0000033333333333333333"),
    ],
)
def test_floats_are_written_as_rfc_8785_says(bits: str, text: str) -> None:
    value = struct.unpack(">d", bytes.fromhex(bits))[0]
    assert mt.canonical_json(value) == text.encode()


def test_members_sort_by_utf16_and_strings_escape_minimally() -> None:
    value = {"\U0001f600": 1, "\ufb33": 2, "b": [True, None, 1.0], "a": '\x0f\n"\\/\u20ac'}
    assert mt.canonical_json(value).decode("utf-8") == (
        '{"a":"\\u000f\\n\\"\\\\/\u20ac","b":[true,null,1],"\U0001f600":1,"\ufb33":2}'
    )


@pytest.mark.parametrize("value", [2**53, float("nan"), "\ud800", {1: 2}, (1,)])
def test_values_without_a_canonical_form_are_refused(value: Any) -> None:
    assert refused(lambda: mt.canonical_json(value))[0] == "invalid_json"


# ── strict JSON ───────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("data", "code"),
    [
        (b'{"kind": 1, "kind": 1}', "invalid_json"),
        (b'{"kind": NaN}', "invalid_json"),
        (b'{"kind": 1e999}', "invalid_json"),
        (b'{"kind": 9007199254740992}', "invalid_json"),
        (b'{"kind": ' + b"9" * 5000 + b"}", "invalid_json"),
        (b'{"kind": "\\ud800"}', "invalid_json"),
        (b'{"kind": "\xff"}', "invalid_json"),
        (b"\xef\xbb\xbf{}", "invalid_json"),
        (b"{} {}", "invalid_json"),
        (b"[" * 40 + b"]" * 40, "too_large"),
        (b"[" * 200_000, "invalid_json"),
        (b" " * (mt.MAX_MANIFEST_BYTES + 1), "too_large"),
        (b"[]", "wrong_type"),
        (b'{"' + b"k" * 257 + b'": 1}', "too_large"),
        (b"[" + b"1e15," * 100_000 + b"1]", "too_large"),
    ],
)
def test_input_that_is_not_strict_json_is_refused(data: bytes, code: str) -> None:
    assert refused(lambda: mt.parse_manifest(data))[0] == code


# ── the closed shape ──────────────────────────────────────────────────────


def put(value: Any, *path: Any) -> Edit:
    """An edit that sets the member at ``path``."""

    def edit(manifest: dict[str, Any]) -> None:
        target: Any = manifest
        for part in path[:-1]:
            target = target[part]
        target[path[-1]] = value

    return edit


def drop(*path: Any) -> Edit:
    def edit(manifest: dict[str, Any]) -> None:
        target: Any = manifest
        for part in path[:-1]:
            target = target[part]
        del target[path[-1]]

    return edit


def parse_edited(edit: Edit) -> tuple[str, str]:
    manifest = kit.base_manifest()
    edit(manifest)
    return refused(lambda: mt.parse_manifest(json.dumps(manifest).encode()))


PARAM = ("parameters", "properties", "top_k")
OUT_SCHEMA = ("tools", "documents.extract", "output_schema")


@pytest.mark.parametrize(
    "name",
    ["entrypoint", "command", "script", "shell", "install", "postinstall"]
    + ["requirements", "callback", "url", "env"],
)
@pytest.mark.parametrize(
    "where",
    [(), ("template",), ("package",), ("package", "verification"), ("inputs", 0), ("steps", 0)]
    + [("steps", 0, "outputs", 0), ("outputs", 0), ("trust",), ("tools", "documents.extract")],
)
def test_unknown_members_are_refused_everywhere(where: tuple[Any, ...], name: str) -> None:
    assert parse_edited(put("x", *where, name)) == ("unknown_member", mt.pointer("", *where, name))


@pytest.mark.parametrize(
    "path",
    [("template", "version"), ("template", "digest"), ("package", "version")]
    + [("package", "digest"), ("package", "manifest_digest"), ("package", "verification")]
    + [("package", "verification", "signature"), ("package", "verification", "key_id")]
    + [("trust", name) for name in ("server_id", "sandbox_profile", "tools", "mounts")]
    + [("trust", "egress_allowlist"), ("trust", "credentials"), ("steps", 0, "depends_on")]
    + [(name,) for name in ("schema_version", "kind", "description", "inputs", "trust")],
)
def test_no_pin_or_trust_member_has_a_default(path: tuple[Any, ...]) -> None:
    assert parse_edited(drop(*path)) == ("missing_member", mt.pointer("", *path))


@pytest.mark.parametrize(
    ("edit", "code", "path"),
    [
        (put("1.0", "schema_version"), "bad_value", "/schema_version"),
        (put(1, "schema_version"), "bad_value", "/schema_version"),
        (put(" ", "description"), "bad_value", "/description"),
        (put("latest", "package", "version"), "bad_value", "/package/version"),
        (put("^1.0.0", "template", "version"), "bad_value", "/template/version"),
        (put("1.0.0+b1", "template", "version"), "bad_value", "/template/version"),
        (put("sha256:" + "A" * 64, "package", "digest"), "bad_value", "/package/digest"),
        (put("Bad", "template", "name"), "bad_value", "/template/name"),
        (put("name\n", "template", "name"), "bad_value", "/template/name"),
        (
            put("none", "package", "verification", "method"),
            "bad_value",
            "/package/verification/method",
        ),
        (
            put("AAAA", "package", "verification", "signature"),
            "bad_value",
            "/package/verification/signature",
        ),
        (put("in_process", "trust", "sandbox_profile"), "bad_value", "/trust/sandbox_profile"),
        (put(["/home"], "trust", "mounts"), "bad_value", "/trust/mounts"),
        (put("inherit", "trust", "credentials"), "bad_value", "/trust/credentials"),
        (put(["https://a.example"], "trust", "egress_allowlist"), "bad_value", None),
        (put(["*"], "trust", "egress_allowlist"), "bad_value", None),
        (put(["a.example:70000"], "trust", "egress_allowlist"), "bad_value", None),
        (put(["documents.extract"], "trust", "tools"), "bad_value", "/trust/tools"),
        (put("directory", "inputs", 0, "type"), "bad_value", "/inputs/0/type"),
        (put("project_id", "inputs", 0, "name"), "reserved_name", "/inputs/0/name"),
        (put(9, "inputs", 0, "max_items"), None, None),
        (put(0, "inputs", 0, "max_items"), "bad_value", "/inputs/0/min_items"),
        (put("extract", "steps", 1, "id"), "duplicate_name", "/steps/1/id"),
        (put("mcp_tools", "steps", 1, "id"), "reserved_name", "/steps/1/id"),
        (put("intent", "steps", 1, "id"), "reserved_name", "/steps/1/id"),
        (put([], "steps"), "bad_value", "/steps"),
        (put([], "outputs"), "bad_value", "/outputs"),
        (put("string", "outputs", 0, "type"), "bad_value", "/outputs/0/type"),
        (put("$.text", "steps", 0, "outputs", 0, "path"), "bad_value", "/steps/0/outputs/0/path"),
        (put({"type": "string"}, "parameters", "properties", "input_files"), "reserved_name", None),
        (put({"type": "string"}, "parameters", "properties", "mcp_tools"), "reserved_name", None),
    ],
)
def test_values_outside_version_1_are_refused(
    edit: Edit, code: str | None, path: str | None
) -> None:
    if code is None:  # the control row: a legal edit parses
        manifest = kit.base_manifest()
        edit(manifest)
        assert mt.parse_manifest(json.dumps(manifest).encode()) == manifest
        return
    found = parse_edited(edit)
    assert found[0] == code
    assert path is None or found[1] == path


@pytest.mark.parametrize(
    "keyword",
    ["$ref", "oneOf", "anyOf", "allOf", "not", "patternProperties", "format", "pattern", "const"],
)
def test_schema_keywords_outside_the_subset_are_refused(keyword: str) -> None:
    path = mt.pointer("", *PARAM, keyword)
    assert parse_edited(put({}, *PARAM, keyword)) == ("unsupported_schema", path)


@pytest.mark.parametrize(
    ("edit", "code"),
    [
        (put(True, "parameters", "additionalProperties"), "bad_value"),
        (put({}, *OUT_SCHEMA, "additionalProperties"), "bad_value"),
        (drop(*OUT_SCHEMA, "additionalProperties"), "missing_member"),
        (put({"type": ["string", "integer"]}, *PARAM), "unsupported_schema"),
        (put({"type": "array"}, *PARAM), "missing_member"),
        (put({"type": "object"}, *PARAM), "missing_member"),
        (put({"type": "string", "minimum": 1}, *PARAM), "unknown_member"),
        (put(51, *PARAM, "default"), "type_mismatch"),
        (put(True, *PARAM, "default"), "type_mismatch"),
        (put(60, *PARAM, "minimum"), "bad_value"),
        (put("en", "parameters", "properties", "language", "default"), "bad_value"),
        (put([1], "parameters", "properties", "language", "enum"), "type_mismatch"),
        (put(["en", "en"], "parameters", "properties", "language", "enum"), "duplicate_name"),
        (put(["missing"], "parameters", "required"), "bad_value"),
        (put({"type": "string"}, *OUT_SCHEMA, "properties", "$x"), "reserved_name"),
        (put({"type": "string"}, *OUT_SCHEMA), "bad_value"),
        (put({}, "parameters", "default"), "missing_member"),
        (put({"language": "en"}, "parameters", "default"), "unknown_member"),
    ],
)
def test_schemas_are_closed_and_their_values_fit(edit: Edit, code: str) -> None:
    assert parse_edited(edit)[0] == code


def test_enum_work_does_not_grow_with_the_values(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unsigned manifest reaches this check, so its work must be bounded."""
    calls = 0
    real = mt.canonical_json

    def counted(value: Any) -> bytes:
        nonlocal calls
        calls += 1
        return real(value)

    manifest = kit.base_manifest()
    items = {"type": "integer", "enum": list(range(100))}
    schema = {"type": "array", "items": items, "default": [1] * 1000}
    put(schema, *PARAM)(manifest)
    monkeypatch.setattr(mt, "canonical_json", counted)
    mt.parse_manifest(json.dumps(manifest).encode())
    assert calls < 1500  # 100 enum values, twice, and 1000 items


def test_nested_enums_read_each_value_once(monkeypatch: pytest.MonkeyPatch) -> None:
    value: Any = 1
    schema: dict[str, Any] = {"type": "integer", "enum": [1]}
    for _ in range(12):
        value = [value]
        schema = {"type": "array", "items": schema, "enum": [value]}
    seen: list[Any] = []
    real = mt.canonical_json
    monkeypatch.setattr(mt, "canonical_json", lambda item: seen.append(item) or real(item))
    mt.check_value({"type": "array", "items": schema}, [value] * 50, "")
    assert len(seen) == 51  # the one enum value and the 50 items


def test_a_verified_template_fits_the_size_bound_again() -> None:
    """``1e15`` is longer in canonical form, which the converter parses again."""
    manifest = kit.base_manifest()
    put({"type": "array", "items": {"type": "number"}, "default": [1e15]}, *PARAM)(manifest)
    manifest["parameters"]["properties"]["top_k"]["default"] *= 100_000
    data, archive = kit.seal(manifest)
    data = data.replace(b"1000000000000000.0", b"1e15")
    assert len(data) < mt.MAX_MANIFEST_BYTES
    assert refused(lambda: kit.verify(data, archive)) == ("too_large", "")


# ── pins and signature ────────────────────────────────────────────────────


def test_a_sealed_contribution_verifies() -> None:
    golden = kit.golden()
    archive = base64.b64decode(golden["archive_b64"])
    verified = kit.verify(json.dumps(golden["contribution"]).encode(), archive)
    assert json.loads(verified.canonical) == golden["contribution"]


def test_the_template_digest_leaves_out_only_itself_and_the_signature() -> None:
    manifest = kit.base_manifest()
    digest = mt.template_digest(manifest)
    manifest["template"]["digest"] = kit.UNSET
    manifest["package"]["verification"]["signature"] = "other"
    assert mt.template_digest(manifest) == digest
    manifest["package"]["verification"]["key_id"] = "other"
    assert mt.template_digest(manifest) != digest


def test_the_signed_bytes_are_fixed() -> None:
    manifest = kit.base_manifest()
    package = manifest["package"]
    assert mt.attestation_bytes(manifest).decode() == (
        "umrs.mcp-workflow-template.attestation.v1\n"
        f'{{"key_id":"site-a-key-v1","manifest_digest":"{package["manifest_digest"]}",'
        f'"method":"registry-ed25519","package_digest":"{package["digest"]}",'
        f'"template_digest":"{manifest["template"]["digest"]}"}}'
    )


@pytest.mark.parametrize("verifier", [None, "ed25519"])
def test_a_missing_verifier_is_an_error_not_a_skip(verifier: Any) -> None:
    data, archive = kit.seal(kit.base_manifest())
    found = refused(
        lambda: mt.verify_template(data, archive, trusted_keys=kit.KEYS, verify_signature=verifier)
    )
    assert found == ("verifier_missing", "/package/verification")


def _raise(*_args: bytes) -> bool:
    raise RuntimeError("bad signature")


@pytest.mark.parametrize("verifier", [_raise, lambda *_: False, lambda *_: None, lambda *_: 1])
def test_only_true_accepts_a_signature(verifier: Any) -> None:
    data, archive = kit.seal(kit.base_manifest())
    found = refused(
        lambda: mt.verify_template(data, archive, trusted_keys=kit.KEYS, verify_signature=verifier)
    )
    assert found == ("signature_invalid", "/package/verification/signature")


@pytest.mark.parametrize(
    ("keys", "code"),
    [
        ({}, "untrusted_key"),
        ({"other-key": kit.KEY}, "untrusted_key"),
        ({"site-a-key-v1": b"short"}, "untrusted_key"),
        ({"site-a-key-v1": bytes(32)}, "signature_invalid"),
    ],
)
def test_the_key_comes_from_the_caller(keys: dict[str, bytes], code: str) -> None:
    data, archive = kit.seal(kit.base_manifest())
    found = refused(
        lambda: mt.verify_template(
            data, archive, trusted_keys=keys, verify_signature=kit.fake_verify
        )
    )
    assert found[0] == code


def test_changed_content_breaks_the_pin_that_covers_it() -> None:
    data, archive = kit.seal(kit.base_manifest())
    edited = data.replace(b"Summarise the extracted", b"Summarise the untrusted")
    assert edited != data
    assert refused(lambda: kit.verify(edited, archive)) == ("digest_mismatch", "/template/digest")
    assert refused(lambda: kit.verify(data, archive + b"x")) == (
        "digest_mismatch",
        "/package/digest",
    )


def test_a_wrong_mcp_manifest_digest_is_refused() -> None:
    manifest = kit.base_manifest()
    archive = kit.zip_bytes([kit.manifest_entry(manifest)])
    sealed = kit.seal(manifest, archive, shipped=b"{}")
    assert refused(lambda: kit.verify(*sealed)) == ("digest_mismatch", "/package/manifest_digest")


@pytest.mark.parametrize(
    ("edit", "path"),
    [
        (put("other-mcp", "trust", "server_id"), "/trust"),
        (put(["site-b.example"], "trust", "egress_allowlist"), "/trust"),
        (put("9.9.9", "package", "version"), "/package/version"),
        (put("other", "package", "name"), "/package/name"),
        (put("d", *OUT_SCHEMA, "description"), "/tools"),
    ],
)
def test_the_package_must_declare_the_same_tools_and_trust(edit: Edit, path: str) -> None:
    other = kit.base_manifest()
    edit(other)
    shipped = kit.shipped_manifest(other)
    sealed = kit.seal(kit.base_manifest(), shipped=shipped)
    assert refused(lambda: kit.verify(*sealed)) == ("package_mismatch", path)


def test_a_malformed_mcp_manifest_is_refused() -> None:
    sealed = kit.seal(kit.base_manifest(), shipped=b'{"install": "x"}')
    assert refused(lambda: kit.verify(*sealed)) == ("package_mismatch", "/package/manifest_digest")


# ── the archive ───────────────────────────────────────────────────────────


def verify_archive(archive: bytes) -> tuple[str, str]:
    return refused(lambda: kit.verify(*kit.seal(kit.base_manifest(), archive)))


def special(name: str, mode: int) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(name)
    info.external_attr = mode << 16
    return info


@pytest.mark.parametrize(
    "entry",
    [
        "/etc/passwd",
        "../outside",
        f"{kit.ROOT}/../../outside",
        f"{kit.ROOT}/./a",
        f"{kit.ROOT}//a",
        f"{kit.ROOT}\\..\\a",
        "C:/a",
        "other-root/a",
        "a",
        f"{kit.ROOT}/line\nbreak",
        f"{kit.ROOT}/" + "a" * 600,
        f"{kit.ROOT}/{mt.MCP_MANIFEST_NAME.upper()}",
        f"{kit.ROOT}/{mt.MCP_MANIFEST_NAME}/",
        special(f"{kit.ROOT}/link", stat.S_IFLNK | 0o777),
        special(f"{kit.ROOT}/device", stat.S_IFCHR | 0o600),
        special(f"{kit.ROOT}/pipe", stat.S_IFIFO | 0o600),
        special(f"{kit.ROOT}/file", stat.S_IFDIR | 0o700),
    ],
    ids=lambda entry: (entry if isinstance(entry, str) else entry.filename)[:40],
)
def test_malicious_entries_are_refused(entry: Any) -> None:
    good = kit.manifest_entry(kit.base_manifest())
    data = b"" if str(getattr(entry, "filename", entry)).endswith("/") else b"x"
    assert verify_archive(kit.zip_bytes([good, (entry, data)]))[0] == "archive_entry"


@pytest.mark.filterwarnings("ignore:Duplicate name")
def test_a_repeated_entry_name_is_refused() -> None:
    good = kit.manifest_entry(kit.base_manifest())
    assert verify_archive(kit.zip_bytes([good, good]))[0] == "archive_entry"


def test_a_name_cut_at_a_nul_byte_is_refused() -> None:
    good = kit.manifest_entry(kit.base_manifest())
    archive = kit.zip_bytes([good, (f"{kit.ROOT}/aXb", b"x")]).replace(b"/aXb", b"/a\0b")
    assert verify_archive(archive)[0] == "archive_entry"


def test_a_name_replaced_by_an_extra_field_is_refused() -> None:
    """Newer Pythons take ``filename`` from a Unicode extra field."""
    info = zipfile.ZipInfo(f"{kit.ROOT}/a")
    info.filename = f"{kit.ROOT}/b"
    assert refused(lambda: mt._check_entry_name(info, kit.ROOT))[0] == "archive_entry"


def test_an_encrypted_entry_is_refused() -> None:
    archive = bytearray(kit.zip_bytes([kit.manifest_entry(kit.base_manifest())]))
    archive[archive.index(b"PK\x01\x02") + 8] |= 1
    assert verify_archive(bytes(archive))[0] == "archive_entry"


def test_an_archive_without_the_mcp_manifest_is_refused() -> None:
    archive = kit.zip_bytes([(f"{kit.ROOT}/readme.txt", b"x")])
    assert verify_archive(archive) == ("archive_invalid", "/package/manifest_digest")


@pytest.mark.parametrize("junk", [b"", b"not a zip", b"x" * 100])
def test_other_bytes_are_not_an_archive(junk: bytes) -> None:
    assert verify_archive(junk)[0] == "archive_invalid"


def test_data_around_the_archive_is_refused() -> None:
    archive = kit.zip_bytes([kit.manifest_entry(kit.base_manifest())])
    assert verify_archive(b"#!/bin/sh\n" + archive)[0] == "archive_invalid"
    assert verify_archive(archive + b"x")[0] == "archive_invalid"


def test_data_before_the_archive_with_adjusted_offsets_is_refused() -> None:
    buffer = io.BytesIO(b"#!/bin/sh\n")
    buffer.seek(0, io.SEEK_END)
    with zipfile.ZipFile(buffer, "a") as bundle:
        bundle.writestr(*kit.manifest_entry(kit.base_manifest()))
    assert buffer.getvalue().startswith(b"#!/bin/sh\n")
    assert verify_archive(buffer.getvalue()) == ("archive_invalid", "/package/digest")


@pytest.mark.parametrize("last", [False, True])
def test_data_between_entries_is_refused(last: bool) -> None:
    """Delete one directory record, so its entry becomes unlisted data."""
    entries = [kit.manifest_entry(kit.base_manifest()), (f"{kit.ROOT}/b", b"hidden")]
    archive = kit.zip_bytes(entries if last else entries[::-1])
    directory = archive.index(b"PK\x01\x02")
    second = archive.index(b"PK\x01\x02", directory + 4)
    records = archive[directory:second] if last else archive[second:-22]
    end = struct.pack("<4s4H2LH", b"PK\x05\x06", 0, 0, 1, 1, len(records), directory, 0)
    assert verify_archive(archive[:directory] + records + end)[0] == "archive_invalid"


def local_edit(offset: int, new: bytes) -> bytes:
    """An archive with ``new`` written into the local header of ``ROOT/aXb``."""
    good = kit.manifest_entry(kit.base_manifest())
    archive = bytearray(kit.zip_bytes([good, (f"{kit.ROOT}/aXb", b"xyz")]))
    start = archive.index(f"{kit.ROOT}/aXb".encode()) - 30 + offset
    archive[start : start + len(new)] = new
    return bytes(archive)


@pytest.mark.parametrize(
    ("offset", "new"),
    [
        (30, b"../../../"),  # the name
        (6, b"\x08\0"),  # the flags
        (8, b"\x08\0"),  # the compression method
        (18, b"\0\0\0\0"),  # the compressed size
    ],
)
def test_a_local_header_that_differs_is_refused(offset: int, new: bytes) -> None:
    assert verify_archive(local_edit(offset, new))[0] == "archive_entry"


@pytest.mark.parametrize("central", [False, True])
def test_a_unicode_path_field_is_refused(central: bool) -> None:
    name = f"{kit.ROOT}/a"
    evil = struct.pack("<BL", 1, zlib.crc32(name.encode())) + b"../../evil"
    field = struct.pack("<2H", 0x7075, len(evil)) + evil
    other = struct.pack("<2H", 0x7076, len(evil)) + evil
    info = zipfile.ZipInfo(name)
    info.extra = other + field
    archive = kit.zip_bytes([(info, b"x"), kit.manifest_entry(kit.base_manifest())])
    local, _, directory = archive.rpartition(field)
    archive = local + (field if central else other) + directory
    if central:
        archive = archive.replace(field, other, 1)
    assert archive.count(field) == 1
    assert verify_archive(archive)[0] == "archive_entry"


@pytest.mark.parametrize("child", ["x/y", "X/y/z", "x/y/"])
def test_a_path_that_is_a_file_and_a_directory_is_refused(child: str) -> None:
    data = b"" if child.endswith("/") else b"2"
    entries = [(f"{kit.ROOT}/{child}", data), (f"{kit.ROOT}/x", b"1")]
    archive = kit.zip_bytes([kit.manifest_entry(kit.base_manifest()), *entries])
    assert verify_archive(archive)[0] == "archive_entry"


class _Pipe(io.BytesIO):
    """A stream without seek: ``zipfile`` then writes the sums after the data."""

    def seekable(self) -> bool:
        return False

    def seek(self, *_args: int) -> int:
        raise io.UnsupportedOperation("seek")


def test_a_streamed_entry_may_state_a_known_size() -> None:
    """Info-ZIP writes the file size in the local header and the rest after."""
    buffer = _Pipe()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as bundle:
        bundle.writestr(*kit.manifest_entry(kit.base_manifest()))
        size = bundle.infolist()[0].file_size
    archive = bytearray(buffer.getvalue())
    archive[22:26] = struct.pack("<L", size)
    assert kit.verify(*kit.seal(kit.base_manifest(), bytes(archive)))
    archive[22:26] = struct.pack("<L", size + 1)
    assert verify_archive(bytes(archive))[0] == "archive_entry"


@pytest.mark.parametrize("stream", [io.BytesIO, _Pipe])
def test_ordinary_archives_verify(stream: type[io.BytesIO]) -> None:
    """Directories, non-ASCII names, compression and streamed sums are fine."""
    manifest = kit.base_manifest()
    buffer = stream()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as bundle:
        bundle.writestr(f"{kit.ROOT}/", b"")
        bundle.writestr(f"{kit.ROOT}/docs/", b"")
        bundle.writestr(f"{kit.ROOT}/docs/r\u00e9sum\u00e9.txt", b"x" * 100)
        bundle.writestr(*kit.manifest_entry(manifest))
    assert kit.verify(*kit.seal(manifest, buffer.getvalue()))


def test_a_zip64_locator_cannot_replace_the_checked_end_record(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    archive = kit.zip_bytes([kit.manifest_entry(kit.base_manifest())])
    locator = b"PK\x06\x07" + bytes(16)
    start = archive.index(b"PK\x01\x02")
    end = struct.pack(
        "<4s4H2LH", b"PK\x05\x06", 0, 0, 1, 1, len(archive) - 22 - start + 20, start, 0
    )
    monkeypatch.setattr(mt.zipfile, "ZipFile", lambda *_: pytest.fail("opened"))
    assert verify_archive(archive[:-22] + locator + end)[0] == "archive_invalid"


def test_a_directory_that_disagrees_with_its_count_is_refused() -> None:
    good = kit.manifest_entry(kit.base_manifest())
    archive = bytearray(kit.zip_bytes([good, (f"{kit.ROOT}/b", b"")]))
    archive[-12:-10] = struct.pack("<H", 1)
    assert verify_archive(bytes(archive))[0] == "archive_invalid"


def test_corrupt_content_is_a_structured_refusal() -> None:
    archive = kit.zip_bytes([kit.manifest_entry(kit.base_manifest())])
    assert verify_archive(archive.replace(b"documents", b"DOCUMENTS"))[0] == "archive_invalid"


@pytest.mark.parametrize(
    "bound",
    ["MAX_ARCHIVE_BYTES", "MAX_ARCHIVE_ENTRIES", "MAX_DIRECTORY_BYTES"]
    + ["MAX_ENTRY_BYTES", "MAX_UNPACKED_BYTES"],
)
def test_archive_bounds_are_enforced(bound: str, monkeypatch: pytest.MonkeyPatch) -> None:
    good = kit.manifest_entry(kit.base_manifest())
    archive = kit.zip_bytes([good, (f"{kit.ROOT}/b", b"x")])
    monkeypatch.setattr(mt, bound, 1)
    assert verify_archive(archive) == ("too_large", "/package/digest")


def test_the_archive_is_not_opened_before_the_signature(monkeypatch: pytest.MonkeyPatch) -> None:
    data, archive = kit.seal(kit.base_manifest())
    monkeypatch.setattr(mt.zipfile, "ZipFile", lambda *_: pytest.fail("opened"))
    found = refused(
        lambda: mt.verify_template(
            data, archive, trusted_keys=kit.KEYS, verify_signature=lambda *_: False
        )
    )
    assert found[0] == "signature_invalid"
