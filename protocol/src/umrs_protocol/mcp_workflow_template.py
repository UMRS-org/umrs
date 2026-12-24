"""MCP-contributed workflow templates: strict parsing and pin checks (ADR-136).

A contribution is two byte strings: the ``mcp_workflow_template`` manifest and
the package archive it pins. ``verify_template`` checks both and returns a
``VerifiedTemplate``, the only input ``mcp_workflow_convert`` takes. Package
content is read as data: nothing is extracted, imported or run.

A refusal is a ``TemplateError`` with a code, a JSON Pointer and a reason.
There are no warnings. This package has no Ed25519 code: the caller passes the
check and the trusted keys, and a missing one is refused, never skipped.

ADR-136 leaves some points open. The strict readings taken here:

- the archive is a ZIP file, every entry under ``<package name>-<version>/``;
  its entries fill it without a gap, and local headers agree with the directory;
- the MCP manifest is ``mcp-manifest.json`` in that directory, an object with
  exactly ``name``, ``version``, ``tools`` and ``trust``; the last two equal
  the contribution's;
- the signature is padded base64 of 64 bytes over ``attestation_bytes``;
- a number must lie within +/-(2**53 - 1), where JSON numbers are exact;
- every object schema states ``properties``, ``required`` and
  ``additionalProperties``; every array schema states ``items``;
- member names starting with ``$`` are kept for references;
- a member name has at most 256 characters, and the size bound of the manifest
  holds for its canonical form too;
- a step id is not ``intent``, which the HPC gate reserves. The gate also
  refuses ids with a dot or over 40 characters; ADR-136 allows them, so they
  pass here and cannot run on that lane;
- an egress entry is a lowercase DNS name, with an optional port.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import io
import json
import math
import re
import stat
import struct
import unicodedata
import zipfile
import zlib
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from .hpc_gate import RESERVED_STEP_NAME

__all__ = [
    "ERROR_CODES",
    "MCP_MANIFEST_NAME",
    "SCHEMA_VERSION",
    "SIGNATURE_METHOD",
    "SignatureVerifier",
    "TemplateError",
    "VerifiedTemplate",
    "attestation_bytes",
    "canonical_json",
    "check_value",
    "is_semver",
    "parse_manifest",
    "pointer",
    "sha256_digest",
    "template_digest",
    "verify_template",
]

SCHEMA_VERSION = "1"
KIND = "mcp_workflow_template"
SIGNATURE_METHOD = "registry-ed25519"
SANDBOX_PROFILE = "mcp-trusted"
MCP_MANIFEST_NAME = "mcp-manifest.json"
#: First line of the signed bytes, so the signature fits no other message.
ATTESTATION_DOMAIN = b"umrs.mcp-workflow-template.attestation.v1\n"

MAX_INT = 2**53 - 1
MAX_DEPTH = 32
#: Every JSON Pointer below a member repeats its name, so names are bounded.
MAX_MEMBER_NAME = 256
MAX_MANIFEST_BYTES = 1 << 20
MAX_ARCHIVE_BYTES = 32 << 20
MAX_ARCHIVE_ENTRIES = 4096
MAX_DIRECTORY_BYTES = 4 << 20
MAX_ENTRY_BYTES = 32 << 20
MAX_UNPACKED_BYTES = 128 << 20
MAX_ENTRY_NAME = 512
MAX_STEPS = 256
#: ``stage_inputs.params`` of a native step holds at most this many names.
MAX_INPUTS = 64

#: Run parameters the platform sets itself; a template cannot declare them.
RESERVED_NAMES = frozenset({"project_id", "mcp_tools", "endpoint_overrides", "bucket"})
#: The one input the native trigger has its own field for.
TRIGGER_INPUT = "input_files"
_RESERVED_STEP_IDS = RESERVED_NAMES | {TRIGGER_INPUT, RESERVED_STEP_NAME}

ERROR_CODES = frozenset(
    {
        "archive_entry",
        "archive_invalid",
        "bad_reference",
        "bad_value",
        "dependency_cycle",
        "digest_mismatch",
        "duplicate_name",
        "invalid_json",
        "missing_edge",
        "missing_member",
        "package_mismatch",
        "reserved_name",
        "signature_invalid",
        "too_large",
        "type_mismatch",
        "unknown_member",
        "unknown_reference",
        "unsupported_schema",
        "untrusted_key",
        "verifier_missing",
        "wrong_type",
    }
)

_NAME_RE = re.compile(r"[a-z][a-z0-9_.-]{0,127}")
_DIGEST_RE = re.compile(r"sha256:[0-9a-f]{64}")
_NUM = r"(?:0|[1-9][0-9]*)"
_PRE = r"(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_SEMVER_RE = re.compile(rf"{_NUM}\.{_NUM}\.{_NUM}(?:-{_PRE}(?:\.{_PRE})*)?")
_POINTER_RE = re.compile(r"(?:/(?:[^~/]|~[01])*)*")
_LABEL = r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
_HOST_RE = re.compile(rf"{_LABEL}(?:\.{_LABEL})*(?::[0-9]{{1,5}})?")

#: ``(public key, signature, message) -> True`` when the signature is good.
SignatureVerifier = Callable[[bytes, bytes, bytes], bool]


class TemplateError(ValueError):
    """One refusal: a stable ``code``, a JSON Pointer ``path`` and a ``reason``."""

    def __init__(self, code: str, path: str, reason: str) -> None:
        if code not in ERROR_CODES:
            raise KeyError(code)
        super().__init__(f"{path or '/'}: {reason} [{code}]")
        self.code = code
        self.path = path
        self.reason = reason

    def to_dict(self) -> dict[str, str]:
        return {"code": self.code, "path": self.path, "reason": self.reason}


def pointer(path: str, *parts: str | int) -> str:
    """``path`` extended by JSON Pointer tokens (RFC 6901)."""
    tokens = (str(part).replace("~", "~0").replace("/", "~1") for part in parts)
    return path + "".join(f"/{token}" for token in tokens)


# ── canonical JSON (RFC 8785) ─────────────────────────────────────────────


def _float_text(value: float) -> str:
    """A float as ECMAScript ``Number.prototype.toString`` writes it."""
    if value == 0:
        return "0"
    parts = Decimal(repr(abs(value))).as_tuple()
    digits = "".join(map(str, parts.digits))
    point = len(digits) + int(parts.exponent)
    digits = digits.rstrip("0")
    sign = "-" if value < 0 else ""
    if 0 < point <= 21:
        whole, rest = digits[:point].ljust(point, "0"), digits[point:]
        return sign + whole + (f".{rest}" if rest else "")
    if -6 < point <= 0:
        return f"{sign}0.{'0' * -point}{digits}"
    rest = f".{digits[1:]}" if len(digits) > 1 else ""
    return f"{sign}{digits[0]}{rest}e{point - 1:+d}"


def _number_text(value: int | float, path: str) -> str:
    if isinstance(value, float):
        if math.isfinite(value):
            return _float_text(value)
        raise TemplateError("invalid_json", path, "a number must be finite")
    if abs(value) > MAX_INT:
        raise TemplateError("invalid_json", path, "an integer is outside +/-(2**53 - 1)")
    return str(value)


def _string_text(value: str, path: str) -> str:
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise TemplateError("invalid_json", path, "a string holds a lone surrogate") from None
    return json.dumps(value, ensure_ascii=False)


def _object_text(value: Mapping[Any, Any], path: str) -> str:
    if not all(isinstance(key, str) for key in value):
        raise TemplateError("invalid_json", path, "a member name must be a string")
    names = {key: _string_text(key, path) for key in value}
    ordered = sorted(names, key=lambda key: key.encode("utf-16-be"))
    return "{" + ",".join(f"{names[k]}:{_text(value[k], pointer(path, k))}" for k in ordered) + "}"


def _text(value: Any, path: str) -> str:
    if value is None or isinstance(value, bool):
        return {None: "null", True: "true", False: "false"}[value]
    if isinstance(value, str):
        return _string_text(value, path)
    if isinstance(value, (int, float)):
        return _number_text(value, path)
    if isinstance(value, dict):
        return _object_text(value, path)
    if isinstance(value, list):
        return "[" + ",".join(_text(v, pointer(path, i)) for i, v in enumerate(value)) + "]"
    raise TemplateError("invalid_json", path, f"{type(value).__name__} is not a JSON value")


def canonical_json(value: Any) -> bytes:
    """The RFC 8785 canonical bytes of a JSON value."""
    return _text(value, "").encode("utf-8")


def sha256_digest(data: bytes) -> str:
    """``sha256:<64 lowercase hex>`` of ``data``."""
    return f"sha256:{hashlib.sha256(data).hexdigest()}"


# ── strict JSON ───────────────────────────────────────────────────────────


def _unique_members(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, value in pairs:
        if len(name) > MAX_MEMBER_NAME:
            reason = f"a member name is over {MAX_MEMBER_NAME} characters"
            raise TemplateError("too_large", "", reason)
        if name in out:
            raise TemplateError("invalid_json", "", f"member {name[:80]!r} appears twice")
        out[name] = value
    return out


def _bounded_int(text: str) -> int:
    if len(text) > 17:  # before int(), whose cost grows with the length
        raise TemplateError("invalid_json", "", "an integer is outside +/-(2**53 - 1)")
    return int(text)


def _refuse_constant(name: str) -> Any:
    raise TemplateError("invalid_json", "", f"{name} is not JSON")


def _check_tree(value: Any, path: str, depth: int) -> None:
    """The depth and number bounds of a parsed value."""
    if depth > MAX_DEPTH:
        raise TemplateError("too_large", path, f"nests deeper than {MAX_DEPTH} levels")
    if isinstance(value, float) and not abs(value) <= MAX_INT:
        raise TemplateError("invalid_json", path, "a number is outside +/-(2**53 - 1)")
    items: Iterable[tuple[Any, Any]] = ()
    if isinstance(value, dict):
        items = value.items()
    elif isinstance(value, list):
        items = enumerate(value)
    for key, item in items:
        _check_tree(item, pointer(path, key), depth + 1)


def _strict_json(data: bytes, what: str) -> Any:
    """Parse JSON bytes: UTF-8, no repeated member, bounded size and depth."""
    if len(data) > MAX_MANIFEST_BYTES:
        raise TemplateError("too_large", "", f"{what} is over {MAX_MANIFEST_BYTES} bytes")
    try:
        value = json.loads(
            data.decode("utf-8"),
            object_pairs_hook=_unique_members,
            parse_int=_bounded_int,
            parse_constant=_refuse_constant,
        )
    except TemplateError:
        raise
    except (ValueError, RecursionError) as exc:
        raise TemplateError("invalid_json", "", f"{what} is not strict JSON: {exc}") from None
    _check_tree(value, "", 0)
    # Refuses lone surrogates, with their path. The canonical form can be longer
    # than the input (1e15), and the converter parses it again.
    if len(canonical_json(value)) > MAX_MANIFEST_BYTES:
        reason = f"the canonical form of {what} is over {MAX_MANIFEST_BYTES} bytes"
        raise TemplateError("too_large", "", reason)
    return value


# ── closed shapes ─────────────────────────────────────────────────────────


def _typed(value: Any, kind: type, path: str, what: str) -> Any:
    if not isinstance(value, kind):
        raise TemplateError("wrong_type", path, f"must be {what}")
    return value


def _members(
    value: Any, path: str, required: Iterable[str], optional: Iterable[str] = ()
) -> dict[str, Any]:
    """``value`` as an object with exactly these members."""
    _typed(value, dict, path, "an object")
    needed = set(required)
    for name in sorted(set(value) - needed - set(optional)):
        raise TemplateError("unknown_member", pointer(path, name), "is not a known member")
    for name in sorted(needed - set(value)):
        raise TemplateError("missing_member", pointer(path, name), "is required")
    return value


def _match(value: Any, regex: re.Pattern[str], path: str, what: str) -> str:
    if not isinstance(value, str) or not regex.fullmatch(value):
        raise TemplateError("bad_value", path, f"must be {what}")
    return value


def _name(value: Any, path: str) -> str:
    return _match(value, _NAME_RE, path, "a name matching [a-z][a-z0-9_.-]{0,127}")


def is_semver(value: Any) -> bool:
    """An exact SemVer 2.0 version without build metadata."""
    return isinstance(value, str) and _SEMVER_RE.fullmatch(value) is not None


def _version(value: Any, path: str) -> str:
    return _match(value, _SEMVER_RE, path, "an exact SemVer version without build metadata")


def _digest(value: Any, path: str) -> str:
    return _match(value, _DIGEST_RE, path, "sha256: and 64 lowercase hex digits")


def _constant(value: Any, wanted: Any, path: str) -> None:
    if type(value) is not type(wanted) or value != wanted:
        raise TemplateError("bad_value", path, f"must be {json.dumps(wanted)}")


def _description(value: Any, path: str) -> None:
    if not _typed(value, str, path, "a string").strip():
        raise TemplateError("bad_value", path, "must not be blank")


def _unique(names: Iterable[str], path: str, suffix: str = "") -> None:
    seen: set[str] = set()
    for index, name in enumerate(names):
        if name in seen:
            raise TemplateError(
                "duplicate_name", pointer(path, index) + suffix, f"{name!r} appears twice"
            )
        seen.add(name)


def _array(value: Any, path: str, low: int = 0, high: int = MAX_STEPS) -> list[Any]:
    _typed(value, list, path, "an array")
    if len(value) < low:
        raise TemplateError("bad_value", path, f"needs at least {low} item(s)")
    if len(value) > high:
        raise TemplateError("too_large", path, f"has more than {high} items")
    return value


def _name_list(value: Any, path: str) -> list[str]:
    names = [_name(v, pointer(path, i)) for i, v in enumerate(_array(value, path))]
    _unique(names, path)
    return names


# ── the JSON Schema subset (D-2) ──────────────────────────────────────────

_COMMON = frozenset({"type", "description", "default", "enum"})
_RANGE = frozenset({"minimum", "maximum"})
_OBJECT = frozenset({"properties", "required", "additionalProperties"})
_ARRAY = frozenset({"items", "minItems", "maxItems"})
_KEYWORDS: dict[str, frozenset[str]] = {
    "string": frozenset(),
    "boolean": frozenset(),
    "integer": _RANGE,
    "number": _RANGE,
    "array": _ARRAY,
    "object": _OBJECT,
}
_NEEDED: dict[str, frozenset[str]] = {"array": frozenset({"items"}), "object": _OBJECT}
_ALL_KEYWORDS = _COMMON | _RANGE | _ARRAY | _OBJECT
#: The canonical ``enum`` values by schema identity. One check of one live
#: schema tree fills it, so the work does not grow with the number of values.
_Enums = dict[int, frozenset[bytes]]


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_integer(value: Any) -> bool:
    return _is_number(value) and value == int(value)


_IS_TYPE: dict[str, Callable[[Any], bool]] = {
    "string": lambda value: isinstance(value, str),
    "boolean": lambda value: isinstance(value, bool),
    "integer": _is_integer,
    "number": _is_number,
    "array": lambda value: isinstance(value, list),
    "object": lambda value: isinstance(value, dict),
}


def _check_bounds(schema: Mapping[str, Any], path: str, low: str, high: str) -> None:
    counts = low == "minItems"
    for name in (low, high):
        value = schema.get(name, 0)
        good = _is_integer(value) and value >= 0 if counts else _is_number(value)
        if not good:
            what = "a count" if counts else "a number"
            raise TemplateError("wrong_type", pointer(path, name), f"must be {what}")
    if low in schema and high in schema and schema[low] > schema[high]:
        raise TemplateError("bad_value", pointer(path, low), f"is greater than {high}")


def _check_properties(schema: Mapping[str, Any], path: str, enums: _Enums) -> None:
    _constant(schema["additionalProperties"], False, pointer(path, "additionalProperties"))
    here = pointer(path, "properties")
    properties = _typed(schema["properties"], dict, here, "an object")
    for name in sorted(properties):
        if not name.strip() or name.startswith("$"):
            raise TemplateError("reserved_name", pointer(here, name), "is blank or starts with $")
        _check_schema(properties[name], pointer(here, name), enums)
    listed = pointer(path, "required")
    required = _typed(schema["required"], list, listed, "an array")
    for index, name in enumerate(required):
        if not isinstance(name, str) or name not in properties:
            raise TemplateError("bad_value", pointer(listed, index), "is not a declared property")
        if "default" in properties[name]:
            where = pointer(here, name, "default")
            raise TemplateError("bad_value", where, "a required property has no default")
    _unique(required, listed)


def _check_examples(schema: Mapping[str, Any], path: str, enums: _Enums) -> None:
    """``enum`` values and ``default`` satisfy the schema they are in."""
    if "enum" in schema:
        here = pointer(path, "enum")
        values = _array(schema["enum"], here, low=1)
        _unique([canonical_json(v).decode("utf-8") for v in values], here)
        plain = {key: value for key, value in schema.items() if key != "enum"}
        for index, value in enumerate(values):
            _check_value(plain, value, pointer(here, index), enums)
    if "default" in schema:
        _check_value(schema, schema["default"], pointer(path, "default"), enums)


def _check_schema(schema: Any, path: str, enums: _Enums) -> None:
    """``schema`` uses only the version 1 subset, and is closed."""
    _typed(schema, dict, path, "a schema object")
    for name in sorted(set(schema) - _ALL_KEYWORDS):
        raise TemplateError("unsupported_schema", pointer(path, name), "is not supported")
    kind = schema.get("type")
    if not isinstance(kind, str) or kind not in _KEYWORDS:
        choices = ", ".join(sorted(_KEYWORDS))
        raise TemplateError("unsupported_schema", pointer(path, "type"), f"must be: {choices}")
    needed = _NEEDED.get(kind, frozenset())
    _members(schema, path, needed | {"type"}, _KEYWORDS[kind] | _COMMON)
    _typed(schema.get("description", ""), str, pointer(path, "description"), "a string")
    _check_bounds(schema, path, "minimum", "maximum")
    _check_bounds(schema, path, "minItems", "maxItems")
    if kind == "array":
        _check_schema(schema["items"], pointer(path, "items"), enums)
    if kind == "object":
        _check_properties(schema, path, enums)
    _check_examples(schema, path, enums)


def _object_schema(schema: Any, path: str) -> None:
    _check_schema(schema, path, {})
    _constant(schema["type"], "object", pointer(path, "type"))


def _check_size(schema: Mapping[str, Any], value: Any, path: str) -> None:
    size, low, high = value, "minimum", "maximum"
    if isinstance(value, list):
        size, low, high = len(value), "minItems", "maxItems"
    if low in schema and size < schema[low]:
        raise TemplateError("type_mismatch", path, f"is below {low}")
    if high in schema and size > schema[high]:
        raise TemplateError("type_mismatch", path, f"is above {high}")


def _check_children(schema: Mapping[str, Any], value: Any, path: str, enums: _Enums) -> None:
    if isinstance(value, list):
        for index, item in enumerate(value):
            _check_value(schema["items"], item, pointer(path, index), enums)
    if isinstance(value, dict):
        _members(value, path, schema["required"], schema["properties"])
        for name in sorted(value):
            _check_value(schema["properties"][name], value[name], pointer(path, name), enums)


def _allowed(schema: Mapping[str, Any], enums: _Enums) -> frozenset[bytes]:
    if id(schema) not in enums:
        enums[id(schema)] = frozenset(canonical_json(item) for item in schema["enum"])
    return enums[id(schema)]


def _check_value(schema: Mapping[str, Any], value: Any, path: str, enums: _Enums) -> None:
    if not _IS_TYPE[schema["type"]](value):
        raise TemplateError("type_mismatch", path, f"must be of type {schema['type']}")
    if "enum" in schema:
        if canonical_json(value) not in _allowed(schema, enums):
            raise TemplateError("type_mismatch", path, "is not one of the enum values")
        return  # the schema check found that every enum value fits the rest
    _check_size(schema, value, path)
    _check_children(schema, value, path, enums)


def check_value(schema: Mapping[str, Any], value: Any, path: str) -> None:
    """Refuse ``value`` unless the (already checked) ``schema`` accepts it."""
    _check_value(schema, value, path, {})


# ── the manifest (D-2, D-4) ───────────────────────────────────────────────


def _check_template(value: Any, path: str) -> None:
    template = _members(value, path, ("name", "version", "digest"))
    _name(template["name"], pointer(path, "name"))
    _version(template["version"], pointer(path, "version"))
    _digest(template["digest"], pointer(path, "digest"))


def _check_package(value: Any, path: str) -> None:
    members = ("name", "version", "digest", "manifest_digest", "verification")
    package = _members(value, path, members)
    _name(package["name"], pointer(path, "name"))
    _version(package["version"], pointer(path, "version"))
    _digest(package["digest"], pointer(path, "digest"))
    _digest(package["manifest_digest"], pointer(path, "manifest_digest"))
    here = pointer(path, "verification")
    proof = _members(package["verification"], here, ("method", "key_id", "signature"))
    _constant(proof["method"], SIGNATURE_METHOD, pointer(here, "method"))
    _name(proof["key_id"], pointer(here, "key_id"))
    _signature(proof["signature"], pointer(here, "signature"))


def _signature(value: Any, path: str) -> bytes:
    """The 64 signature bytes; only their one padded base64 form is taken."""
    text = _typed(value, str, path, "a string")
    try:
        raw = base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError):
        raw = b""
    if len(raw) != 64 or base64.b64encode(raw).decode("ascii") != text:
        raise TemplateError("bad_value", path, "must be padded base64 of 64 bytes")
    return raw


def _check_parameters(value: Any, path: str) -> None:
    _object_schema(value, path)
    _members(value, path, _OBJECT | {"type"}, ("description",))
    for name in sorted(value["properties"]):
        where = pointer(path, "properties", name)
        _name(name, where)
        if name in RESERVED_NAMES or name == TRIGGER_INPUT:
            raise TemplateError("reserved_name", where, "is a platform parameter")


def _check_input(value: Any, path: str) -> str:
    optional = ("media_type", "min_items", "max_items")
    item = _members(value, path, ("name", "type", "required"), optional)
    name = _name(item["name"], pointer(path, "name"))
    if name in RESERVED_NAMES:
        raise TemplateError("reserved_name", pointer(path, "name"), "is a platform parameter")
    _constant(item["type"], "file_list", pointer(path, "type"))
    _typed(item["required"], bool, pointer(path, "required"), "true or false")
    _description(item.get("media_type", "-"), pointer(path, "media_type"))
    for low in ("min_items", "max_items"):
        count = item.get(low, 0)
        if not _is_integer(count) or count < 0:
            raise TemplateError("wrong_type", pointer(path, low), "must be a count")
    if item.get("min_items", 0) > item.get("max_items", MAX_INT):
        raise TemplateError("bad_value", pointer(path, "min_items"), "is greater than max_items")
    return name


def _check_inputs(value: Any, path: str) -> None:
    items = _array(value, path, high=MAX_INPUTS)
    names = [_check_input(item, pointer(path, i)) for i, item in enumerate(items)]
    _unique(names, path, "/name")


def _check_tools(value: Any, path: str) -> None:
    for name in sorted(_typed(value, dict, path, "an object")):
        here = pointer(path, name)
        _name(name, here)
        tool = _members(value[name], here, ("input_schema", "output_schema"))
        _object_schema(tool["input_schema"], pointer(here, "input_schema"))
        _object_schema(tool["output_schema"], pointer(here, "output_schema"))


def _check_step_output(value: Any, path: str) -> str:
    output = _members(value, path, ("name", "type", "path"))
    if output["type"] not in [*_KEYWORDS, "file"]:
        raise TemplateError("bad_value", pointer(path, "type"), "is not an output type")
    _match(output["path"], _POINTER_RE, pointer(path, "path"), "a JSON Pointer")
    return _name(output["name"], pointer(path, "name"))


def _check_step(value: Any, path: str) -> str:
    members = ("id", "description", "tool", "depends_on", "arguments", "outputs")
    step = _members(value, path, members)
    name = _name(step["id"], pointer(path, "id"))
    if name in _RESERVED_STEP_IDS:
        raise TemplateError("reserved_name", pointer(path, "id"), "is a platform name")
    _description(step["description"], pointer(path, "description"))
    _name(step["tool"], pointer(path, "tool"))
    _name_list(step["depends_on"], pointer(path, "depends_on"))
    _typed(step["arguments"], dict, pointer(path, "arguments"), "an object")
    here = pointer(path, "outputs")
    outputs = _array(step["outputs"], here)
    names = [_check_step_output(item, pointer(here, i)) for i, item in enumerate(outputs)]
    _unique(names, here, "/name")
    return name


def _check_steps(value: Any, path: str) -> None:
    steps = _array(value, path, low=1)
    _unique([_check_step(step, pointer(path, i)) for i, step in enumerate(steps)], path, "/id")


def _check_output(value: Any, path: str) -> str:
    members = ("name", "type", "from_step", "from_output", "required")
    output = _members(value, path, members)
    _constant(output["type"], "file", pointer(path, "type"))
    _name(output["from_step"], pointer(path, "from_step"))
    _name(output["from_output"], pointer(path, "from_output"))
    _typed(output["required"], bool, pointer(path, "required"), "true or false")
    return _name(output["name"], pointer(path, "name"))


def _check_outputs(value: Any, path: str) -> None:
    items = _array(value, path, low=1)
    names = [_check_output(item, pointer(path, i)) for i, item in enumerate(items)]
    _unique(names, path, "/name")


def _check_egress(value: Any, path: str) -> None:
    hosts = _array(value, path)
    for index, host in enumerate(hosts):
        here = pointer(path, index)
        text = _match(host, _HOST_RE, here, "a lowercase DNS name with an optional port")
        name, _, port = text.partition(":")
        if len(name) > 253 or (port and not 0 < int(port) < 65536):
            raise TemplateError("bad_value", here, "the host name or port is out of range")
    _unique(hosts, path)


def _check_trust(value: Any, path: str) -> None:
    members = ("server_id", "sandbox_profile", "tools", "egress_allowlist", "mounts", "credentials")
    trust = _members(value, path, members)
    _name(trust["server_id"], pointer(path, "server_id"))
    _constant(trust["sandbox_profile"], SANDBOX_PROFILE, pointer(path, "sandbox_profile"))
    _name_list(trust["tools"], pointer(path, "tools"))
    _check_egress(trust["egress_allowlist"], pointer(path, "egress_allowlist"))
    _constant(trust["mounts"], [], pointer(path, "mounts"))
    _constant(trust["credentials"], "none", pointer(path, "credentials"))


_MEMBER_CHECKS: dict[str, Callable[[Any, str], None]] = {
    "schema_version": lambda value, path: _constant(value, SCHEMA_VERSION, path),
    "kind": lambda value, path: _constant(value, KIND, path),
    "template": _check_template,
    "package": _check_package,
    "description": _description,
    "parameters": _check_parameters,
    "inputs": _check_inputs,
    "tools": _check_tools,
    "steps": _check_steps,
    "outputs": _check_outputs,
    "trust": _check_trust,
}


def parse_manifest(data: bytes) -> dict[str, Any]:
    """The contribution manifest in ``data``, if it has the closed version 1 shape.

    This checks the shape only: no pin and no signature. Whether the steps fit
    together is the converter's question."""
    manifest = _members(_strict_json(data, "the manifest"), "", _MEMBER_CHECKS)
    for name, check in _MEMBER_CHECKS.items():
        check(manifest[name], pointer("", name))
    if set(manifest["trust"]["tools"]) != set(manifest["tools"]):
        raise TemplateError("bad_value", "/trust/tools", "must list exactly the members of tools")
    return manifest


# ── pins and signature (D-3) ──────────────────────────────────────────────


def template_digest(manifest: Mapping[str, Any]) -> str:
    """The template digest: canonical bytes without the digest and signature members."""
    package = manifest["package"]
    proof = {k: v for k, v in package["verification"].items() if k != "signature"}
    template = {k: v for k, v in manifest["template"].items() if k != "digest"}
    pinned = {**manifest, "template": template, "package": {**package, "verification": proof}}
    return sha256_digest(canonical_json(pinned))


def attestation_bytes(manifest: Mapping[str, Any]) -> bytes:
    """What the registry key signs: the domain line, then canonical JSON of the pins."""
    package = manifest["package"]
    return ATTESTATION_DOMAIN + canonical_json(
        {
            "key_id": package["verification"]["key_id"],
            "manifest_digest": package["manifest_digest"],
            "method": package["verification"]["method"],
            "package_digest": package["digest"],
            "template_digest": manifest["template"]["digest"],
        }
    )


def _check_digest(actual: str, declared: str, path: str) -> None:
    if actual != declared:
        raise TemplateError("digest_mismatch", path, f"the content hashes to {actual}")


def _check_signature(
    manifest: Mapping[str, Any],
    trusted_keys: Mapping[str, bytes],
    verify_signature: SignatureVerifier | None,
) -> None:
    here = "/package/verification"
    if not callable(verify_signature):
        raise TemplateError("verifier_missing", here, "no Ed25519 check was supplied")
    proof = manifest["package"]["verification"]
    key = trusted_keys.get(proof["key_id"])
    if not isinstance(key, bytes) or len(key) != 32:
        raise TemplateError("untrusted_key", f"{here}/key_id", "names no trusted 32-byte key")
    signature = _signature(proof["signature"], f"{here}/signature")
    try:
        good = verify_signature(key, signature, attestation_bytes(manifest)) is True
    except Exception:  # noqa: BLE001 - libraries report a bad signature in their own way
        good = False
    if not good:
        raise TemplateError("signature_invalid", f"{here}/signature", "does not verify")


# ── the package archive (D-3) ─────────────────────────────────────────────

_END = struct.Struct("<4s4H2LH")
_LOCAL = struct.Struct("<4s5H3L2H")
_UNICODE_PATH = 0x7075
_BAD_ZIP = (
    zipfile.BadZipFile,
    zlib.error,
    struct.error,
    EOFError,
    OSError,
    NotImplementedError,
    RuntimeError,
    ValueError,
)


def _end_record(archive: bytes) -> tuple[int, int]:
    """The entry count and the directory offset, before any entry is read.

    The end record must be the last 22 bytes, directly after the directory,
    and not ZIP64: then ``zipfile`` reads the same record and no more."""
    tail = archive[-_END.size :]
    if len(tail) < _END.size or not tail.startswith(b"PK\x05\x06"):
        raise TemplateError("archive_invalid", "/package/digest", "is not a plain ZIP archive")
    _, _, _, _, count, size, offset, comment = _END.unpack(tail)
    zip64 = archive[-_END.size - 20 :].startswith(b"PK\x06\x07")
    if zip64 or comment or offset + size + _END.size != len(archive):
        raise TemplateError("archive_invalid", "/package/digest", "has extra data or is ZIP64")
    if count > MAX_ARCHIVE_ENTRIES or size > MAX_DIRECTORY_BYTES:
        raise TemplateError("too_large", "/package/digest", "the archive has too many entries")
    return count, offset


def _entry_error(info: zipfile.ZipInfo, reason: str) -> TemplateError:
    name = info.orig_filename[:80]
    return TemplateError("archive_entry", "/package/digest", f"archive entry {name!r} {reason}")


def _check_entry_name(info: zipfile.ZipInfo, root: str) -> None:
    name = info.orig_filename
    if len(name) > MAX_ENTRY_NAME or name != info.filename:
        raise _entry_error(info, "has a name that is too long or ambiguous")
    if "\\" in name or not name.isprintable():
        raise _entry_error(info, "has a backslash or control character in its name")
    parts = name.removesuffix("/").split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise _entry_error(info, "is an absolute path or leaves its directory")
    if parts[0] != root:
        raise _entry_error(info, f"is outside {root}/")


def _check_entry_kind(info: zipfile.ZipInfo) -> None:
    kind = stat.S_IFMT(info.external_attr >> 16)
    if kind not in (0, stat.S_IFDIR if info.is_dir() else stat.S_IFREG):
        raise _entry_error(info, "is a link, a device or another special file")
    if info.flag_bits & 0x41:
        raise _entry_error(info, "is encrypted")
    if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
        raise _entry_error(info, "uses an unsupported compression")
    if info.file_size > MAX_ENTRY_BYTES:
        raise TemplateError("too_large", "/package/digest", "an archive entry is too large")


def _extra_ids(extra: bytes) -> Iterator[int]:
    while len(extra) >= 4:
        kind, size = struct.unpack_from("<2H", extra)
        yield kind
        extra = extra[4 + size :]


def _sums_agree(info: zipfile.ZipInfo, flags: int, sums: list[int]) -> bool:
    """With flag 8 the sums follow the data, and zero here means "not known yet"."""
    unknown = {0} if flags & 8 else set()
    wanted = (info.CRC, info.compress_size, info.file_size)
    return all(ours in {theirs} | unknown for ours, theirs in zip(sums, wanted, strict=True))


def _check_local_header(archive: bytes, info: zipfile.ZipInfo) -> int:
    """Refuse a local header that tells another story; return where the data ends."""
    start = info.header_offset
    magic, _, flags, method, _, _, *sums, name_size, extra_size = _LOCAL.unpack_from(archive, start)
    name_end = start + _LOCAL.size + name_size
    data_start = name_end + extra_size
    name = info.orig_filename.encode("utf-8" if info.flag_bits & 0x800 else "cp437")
    if magic != b"PK\x03\x04" or archive[start + _LOCAL.size : name_end] != name:
        raise _entry_error(info, "has another name in its local header")
    extras = (info.extra, archive[name_end:data_start])
    if any(_UNICODE_PATH in _extra_ids(extra) for extra in extras):
        raise _entry_error(info, "has a second name in an extra field")
    same_kind = (flags, method) == (info.flag_bits, info.compress_type)
    if not same_kind or not _sums_agree(info, flags, sums):
        raise _entry_error(info, "has a local header that differs from the directory")
    return data_start + info.compress_size


def _check_layout(archive: bytes, infos: list[zipfile.ZipInfo], directory: int) -> None:
    """The entries fill the archive from byte 0 to the directory, without a gap."""
    ordered = sorted(infos, key=lambda info: info.header_offset)
    end, trailers = 0, {b""}
    for info in ordered:
        if archive[end : info.header_offset] not in trailers or info.header_offset < end:
            raise TemplateError("archive_invalid", "/package/digest", "has data between entries")
        end, trailers = _check_local_header(archive, info), {b""}
        if info.flag_bits & 8:
            sums = struct.pack("<3L", info.CRC, info.compress_size, info.file_size)
            trailers = {sums, b"PK\x07\x08" + sums}
    if archive[end:directory] not in trailers or directory < end:
        raise TemplateError("archive_invalid", "/package/digest", "has data between entries")


def _check_parents(entries: Mapping[str, zipfile.ZipInfo]) -> None:
    """No entry lies below an entry that is a file."""
    for key, info in entries.items():
        parts = key.split("/")
        for depth in range(1, len(parts)):
            above = entries.get("/".join(parts[:depth]))
            if above is not None and not above.is_dir():
                raise _entry_error(info, "is below a file")


def _check_entries(infos: list[zipfile.ZipInfo], root: str) -> None:
    seen: dict[str, zipfile.ZipInfo] = {}
    for info in infos:
        _check_entry_name(info, root)
        _check_entry_kind(info)
        key = unicodedata.normalize("NFC", info.filename.removesuffix("/")).casefold()
        if key in seen:
            raise _entry_error(info, "appears twice")
        seen[key] = info
    _check_parents(seen)
    if sum(info.file_size for info in infos) > MAX_UNPACKED_BYTES:
        raise TemplateError("too_large", "/package/digest", "the unpacked archive is too large")


def _read_mcp_manifest(archive: bytes, root: str) -> bytes:
    """The bytes of the package's MCP manifest, after every entry was checked."""
    count, directory = _end_record(archive)
    wanted = f"{root}/{MCP_MANIFEST_NAME}"
    with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
        infos = bundle.infolist()
        if len(infos) != count:
            raise TemplateError("archive_invalid", "/package/digest", "has a wrong entry count")
        _check_entries(infos, root)
        _check_layout(archive, infos, directory)
        if wanted not in bundle.namelist():
            raise TemplateError(
                "archive_invalid", "/package/manifest_digest", f"the archive has no {wanted}"
            )
        with bundle.open(wanted) as member:
            return member.read(MAX_MANIFEST_BYTES + 1)


def _mcp_manifest_bytes(archive: bytes, root: str) -> bytes:
    try:
        return _read_mcp_manifest(archive, root)
    except TemplateError:
        raise
    except _BAD_ZIP as exc:
        reason = f"cannot be read: {type(exc).__name__}"
        raise TemplateError("archive_invalid", "/package/digest", reason) from None


def _check_mcp_manifest(data: bytes, manifest: Mapping[str, Any]) -> None:
    """The package declares the same identity, tool schemas and trust."""
    try:
        shipped = _members(
            _strict_json(data, "the MCP manifest"), "", ("name", "version", "tools", "trust")
        )
    except TemplateError as exc:
        reason = f"the package's {MCP_MANIFEST_NAME} is refused: {exc}"
        raise TemplateError("package_mismatch", "/package/manifest_digest", reason) from None
    package = manifest["package"]
    expected = {
        "/package/name": (shipped["name"], package["name"]),
        "/package/version": (shipped["version"], package["version"]),
        "/tools": (shipped["tools"], manifest["tools"]),
        "/trust": (shipped["trust"], manifest["trust"]),
    }
    for path, (theirs, ours) in expected.items():
        if canonical_json(theirs) != canonical_json(ours):
            raise TemplateError(
                "package_mismatch", path, f"differs from the package's {MCP_MANIFEST_NAME}"
            )


@dataclass(frozen=True)
class VerifiedTemplate:
    """A manifest whose pins, signature and package were checked.

    Only ``verify_template`` makes one. It holds bytes, so nothing can change
    the content between the check and the conversion."""

    canonical: bytes


def verify_template(
    data: bytes,
    archive: bytes,
    *,
    trusted_keys: Mapping[str, bytes],
    verify_signature: SignatureVerifier | None,
) -> VerifiedTemplate:
    """Check a contribution: shape, template digest, signature, package, tools.

    ``trusted_keys`` maps key ids to raw 32-byte Ed25519 public keys and comes
    from server policy, never from the package. ``verify_signature`` must
    return ``True``; any other value or an exception refuses the template. The
    archive is not opened before the signature over its digest is good."""
    manifest = parse_manifest(data)
    package = manifest["package"]
    _check_digest(template_digest(manifest), manifest["template"]["digest"], "/template/digest")
    _check_signature(manifest, trusted_keys, verify_signature)
    if len(archive) > MAX_ARCHIVE_BYTES:
        raise TemplateError("too_large", "/package/digest", "the archive is too large")
    _check_digest(sha256_digest(archive), package["digest"], "/package/digest")
    shipped = _mcp_manifest_bytes(archive, f"{package['name']}-{package['version']}")
    _check_digest(sha256_digest(shipped), package["manifest_digest"], "/package/manifest_digest")
    _check_mcp_manifest(shipped, manifest)
    return VerifiedTemplate(canonical=canonical_json(manifest))
