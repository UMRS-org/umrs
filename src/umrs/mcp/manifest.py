"""hatch.json manifest validation — the mcp-trusted start executor's input contract.

The manifest format EXISTS (S8 contract pin; rich examples: the fugaku
and rikyu-hpc packages carry the ADR-061 capabilities block verbatim —
per-server network allowlists, filesystem mounts, auth, dangerous-tool
gating). This module is the SERVER-SIDE validator the MCP_SERVER start
executor consumes when the mcp-trusted sandbox lands: it checks the
manifest's shape and refuses by name — never approximating a malformed
manifest into a launch.
"""

from __future__ import annotations

import re
from typing import Any

#: The one ``capabilities.requires`` kind a launcher can supply:
#: ``credential:<key>``, a key of the server's own sealed credential set.
CREDENTIAL_PREFIX = "credential:"
# A key is one plain word: it becomes a JSON key in the file the instance
# reads, and it can name nothing outside the server's own set (no project,
# no path, no separator).
_CREDENTIAL_KEY = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,62}")
_MISSING = object()

_VALID_TRANSPORTS = frozenset({"stdio", "http"})
# "low" ships on real manifests (rikyu-docs): the registry's own vocabulary.
_VALID_RISK = frozenset({"low", "standard", "privileged"})

# Bounds for strings that are interpreted by the launcher. They apply after
# the same whitespace normalization used by the existing manifest contract.
MAX_STRING_LIST_ENTRIES = 256
MAX_STRING_BYTES = 4096
MAX_NAME_BYTES = 256
MAX_VERSION_BYTES = 256


class ManifestError(ValueError):
    """Named refusal: the manifest is malformed (never approximated)."""


def validate_manifest(data: Any) -> dict[str, Any]:
    """Validate one hatch.json document; return the normalized view.

    Required: name, version, tools (non-empty list of strings).
    capabilities: optional but shape-checked when present — transport,
    risk, network.outbound (list of strings), filesystem.readonly (list),
    approval.dangerous_tools (list, MUST be a subset of tools),
    requires (list of strings; ``credential:<key>`` entries are checked and
    returned as ``credentials``, every other entry as ``unsupported_requires``),
    auth free-form (a named surface, not interpreted here).
    """
    if not isinstance(data, dict):
        raise ManifestError("manifest must be a JSON object")
    name = str(data.get("name") or "").strip()
    _check_utf8_bytes(name, "manifest name", MAX_NAME_BYTES)
    if not name:
        raise ManifestError("manifest requires a non-empty name")
    version = str(data.get("version") or "").strip()
    _check_utf8_bytes(version, "manifest version", MAX_VERSION_BYTES)
    if not version:
        raise ManifestError(f"manifest {name!r} requires a version")
    tools_label = f"manifest {name!r} tools"
    tools = _string_list(data.get("tools"), tools_label)
    _reject_duplicates(tools, tools_label)
    if not tools:
        raise ManifestError(f"manifest {name!r} requires at least one tool")
    caps_raw = _object(
        data.get("capabilities", _MISSING), f"manifest {name!r} capabilities"
    )
    caps: dict[str, Any] = {
        "transport": _choice(
            caps_raw.get("transport", _MISSING),
            "stdio",
            _VALID_TRANSPORTS,
            name,
            "transport",
        ),
        "risk": _choice(
            caps_raw.get("risk", _MISSING), "standard", _VALID_RISK, name, "risk"
        ),
    }
    network = _object(
        caps_raw.get("network", _MISSING), f"manifest {name!r} capabilities.network"
    )
    egress_label = f"manifest {name!r} capabilities.network.outbound"
    caps["egress_allowlist"] = _string_list(network.get("outbound"), egress_label)
    _reject_duplicates(caps["egress_allowlist"], egress_label)
    fs = _object(
        caps_raw.get("filesystem", _MISSING),
        f"manifest {name!r} capabilities.filesystem",
    )
    mounts_label = f"manifest {name!r} capabilities.filesystem.readonly"
    caps["readonly_mounts"] = _string_list(fs.get("readonly"), mounts_label)
    _reject_duplicates(caps["readonly_mounts"], mounts_label)
    caps["dangerous_tools"] = _dangerous_tools(caps_raw, tools, name)
    caps.update(_requires(caps_raw.get("requires"), name))
    return {"name": name, "version": version, "tools": tools, "capabilities": caps}


def _requires(raw: Any, name: str) -> dict[str, list[str]]:
    """``requires`` split by kind. A ``credential:`` entry whose key is not one
    plain word, or that is named twice, is refused: never read as another."""
    label = f"manifest {name!r} capabilities.requires"
    entries = _string_list(raw, label)
    credentials: list[str] = []
    for entry in entries:
        if not entry.startswith(CREDENTIAL_PREFIX):
            continue
        key = entry[len(CREDENTIAL_PREFIX) :]
        if not _CREDENTIAL_KEY.fullmatch(key) or key in credentials:
            raise ManifestError(
                f"manifest {name!r} capabilities.requires {entry!r} is not "
                "'credential:<key>' with a key of letters, digits, '_' and '-', "
                "named once"
            )
        credentials.append(key)
    _reject_duplicates(entries, label)
    return {
        "requires": entries,
        "credentials": credentials,
        "unsupported_requires": [
            entry for entry in entries if not entry.startswith(CREDENTIAL_PREFIX)
        ],
    }


def _object(value: Any, label: str) -> dict[str, Any]:
    """An optional object field ({} when absent); a non-object is refused."""
    if value is _MISSING:
        return {}
    if not isinstance(value, dict):
        raise ManifestError(f"{label} must be an object")
    return value


def _choice(value: Any, default: str, valid: Any, name: str, field: str) -> str:
    if value is _MISSING:
        return default
    if not isinstance(value, str):
        raise ManifestError(f"manifest {name!r} {field} must be a string")
    chosen = value.strip()
    _check_utf8_bytes(chosen, f"manifest {name!r} {field}", MAX_STRING_BYTES)
    if chosen not in valid:
        raise ManifestError(
            f"manifest {name!r} {field} {chosen!r} invalid (one of {sorted(valid)})"
        )
    return chosen


def _dangerous_tools(
    caps_raw: dict[str, Any], tools: list[str], name: str
) -> list[str]:
    """approval.dangerous_tools — must name only declared tools."""
    approval = _object(
        caps_raw.get("approval", _MISSING), f"manifest {name!r} capabilities.approval"
    )
    label = f"manifest {name!r} capabilities.approval.dangerous_tools"
    dangerous = _string_list(approval.get("dangerous_tools"), label)
    unknown = sorted(set(dangerous) - set(tools))
    if unknown:
        raise ManifestError(
            f"manifest {name!r} approval.dangerous_tools names tools absent from tools: {unknown}"
        )
    _reject_duplicates(dangerous, label)
    return dangerous


def _reject_duplicates(entries: list[str], label: str) -> None:
    seen: set[str] = set()
    for entry in entries:
        if entry in seen:
            raise ManifestError(f"{label} contains duplicate entry {entry!r}")
        seen.add(entry)


def _string_list(raw: Any, label: str) -> list[str]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ManifestError(f"{label} must be a list of non-empty strings")
    if len(raw) > MAX_STRING_LIST_ENTRIES:
        raise ManifestError(
            f"{label} has {len(raw)} entries; maximum is {MAX_STRING_LIST_ENTRIES}"
        )
    if not all(isinstance(x, str) and x.strip() for x in raw):
        raise ManifestError(f"{label} must be a list of non-empty strings")
    entries = [str(x).strip() for x in raw]
    for entry in entries:
        _check_utf8_bytes(entry, label, MAX_STRING_BYTES)
    return entries


def _check_utf8_bytes(value: str, label: str, limit: int) -> None:
    if len(value.encode("utf-8")) > limit:
        raise ManifestError(f"{label} exceeds {limit} UTF-8 bytes")
