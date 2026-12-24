"""Builds small, signed MCP template contributions for the ADR-136 tests.

The signature is a stand-in (a SHA-512 over key and message), because this
package has no Ed25519 code; tests/test_mcp_workflow_native_model.py checks the golden
contribution against the native model and a real Ed25519 key.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import io
import json
import zipfile
from pathlib import Path
from typing import Any

from umrs_protocol import mcp_workflow_convert as convert
from umrs_protocol import mcp_workflow_template as template

GOLDEN_PATH = Path(__file__).parent / "golden" / "mcp_workflow_template.json"
KEY = bytes(range(32))
KEYS = {"site-a-key-v1": KEY}
CONTEXT = convert.ConversionContext({"type": "local_path", "path": "."}, "1.0.0")
ROOT = "example-mcp-workflows-2.1.0"
UNSET = "sha256:" + "0" * 64


def golden() -> dict[str, Any]:
    return json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


def base_manifest() -> dict[str, Any]:
    return copy.deepcopy(golden()["contribution"])


def sign(key: bytes, message: bytes) -> bytes:
    return hashlib.sha512(key + message).digest()


def fake_verify(key: bytes, signature: bytes, message: bytes) -> bool:
    return signature == sign(key, message)


def shipped_manifest(manifest: dict[str, Any]) -> bytes:
    package = manifest["package"]
    body = {
        "name": package["name"],
        "version": package["version"],
        "tools": manifest["tools"],
        "trust": manifest["trust"],
    }
    return json.dumps(body, indent=1).encode("utf-8")


Entries = list[tuple[Any, bytes]]


def zip_bytes(entries: Entries) -> bytes:
    """A stored ZIP; an entry is a name or a ready ``ZipInfo``."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as bundle:
        for name, data in entries:
            info = zipfile.ZipInfo(name) if isinstance(name, str) else name
            bundle.writestr(info, data)
    return buffer.getvalue()


def manifest_entry(manifest: dict[str, Any]) -> tuple[str, bytes]:
    return f"{ROOT}/{template.MCP_MANIFEST_NAME}", shipped_manifest(manifest)


def seal(
    manifest: dict[str, Any], archive: bytes | None = None, shipped: bytes | None = None
) -> tuple[bytes, bytes]:
    """Fill the pins and the signature in; return (manifest bytes, archive)."""
    shipped = shipped if shipped is not None else shipped_manifest(manifest)
    if archive is None:
        archive = zip_bytes([(f"{ROOT}/{template.MCP_MANIFEST_NAME}", shipped)])
    package = manifest["package"]
    package["digest"] = template.sha256_digest(archive)
    package["manifest_digest"] = template.sha256_digest(shipped)
    manifest["template"]["digest"] = template.template_digest(manifest)
    signature = sign(KEY, template.attestation_bytes(manifest))
    package["verification"]["signature"] = base64.b64encode(signature).decode("ascii")
    return json.dumps(manifest).encode("utf-8"), archive


def verify(data: bytes, archive: bytes) -> template.VerifiedTemplate:
    return template.verify_template(data, archive, trusted_keys=KEYS, verify_signature=fake_verify)


def run(manifest: dict[str, Any]) -> convert.ConversionResult:
    """Seal, verify and convert ``manifest``."""
    return convert.convert_template(verify(*seal(manifest)), CONTEXT)
