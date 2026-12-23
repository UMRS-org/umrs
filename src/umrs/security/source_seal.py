"""Sealing an external data source's credential to the transfer recipient.

A server-lane data source (``/umrs/sources``) may carry a credential for its
remote: a user name and password, an app password, a token. The API process
seals it at create with the PUBLIC half of the transfer recipient's keypair
and stores only the envelope. The private half is held by the transfer
worker alone, so the API process cannot read a stored credential back.

* The key is its own: ``UMRS_TRANSFER_SEAL_PUBKEY_B64``. It is refused when
  it equals the inference recipient's key (``UMRS_SEAL_PUBKEY_B64``): the two
  recipients never share a keypair.
* The AAD binds who the source belongs to, its id, kind, host, base URL and
  root path (:class:`SourceBinding`). A sealed row moved to another owner,
  source, host or root does not open.
* The plaintext is the credential's fields as canonical JSON. Nothing here
  logs, returns or stores it; a failure message never carries key material.

``unseal_source_credential`` takes the private key as an argument and is for
the transfer worker. This module never reads a private key from the
environment, and no ``umrs.api`` module calls it.
"""

from __future__ import annotations

import base64
import binascii
import json
import os
from dataclasses import dataclass

from .seal import SealedBlob, SealError, seal_bytes, unseal_bytes

TRANSFER_PUBKEY_ENV = "UMRS_TRANSFER_SEAL_PUBKEY_B64"
_INFER_PUBKEY_ENV = "UMRS_SEAL_PUBKEY_B64"
_AAD_DOMAIN = "umrs-data-source-v1"
_AAD_SEP = "\x1f"


@dataclass(frozen=True)
class SourceBinding:
    """What a sealed credential is bound to (the AAD)."""

    principal: str  # "user:<user id>" or "project:<project id>"
    source_id: str
    kind: str
    host: str  # "host:port"
    base_url: str
    root_path: str

    def aad(self) -> bytes:
        parts = (
            _AAD_DOMAIN,
            self.principal,
            self.source_id,
            self.kind,
            self.host,
            self.base_url,
            self.root_path,
        )
        if any(_AAD_SEP in part for part in parts):
            raise SealError("binding field contains the separator")
        return _AAD_SEP.join(parts).encode()


def _raw_key(value: str) -> bytes | None:
    try:
        raw = base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError):
        return None
    return raw if len(raw) == 32 else None


def transfer_pubkey() -> str:
    """The transfer recipient's public key; ``SealError`` when the server has
    none, it is not a 32-byte key, or it is the inference recipient's."""
    value = os.environ.get(TRANSFER_PUBKEY_ENV, "").strip()
    if not value:
        raise SealError(f"{TRANSFER_PUBKEY_ENV} not set")
    raw = _raw_key(value)
    if raw is None:
        raise SealError(f"{TRANSFER_PUBKEY_ENV} is not a base64 X25519 public key")
    infer = _raw_key(os.environ.get(_INFER_PUBKEY_ENV, "").strip())
    if infer is not None and infer == raw:
        raise SealError(
            f"{TRANSFER_PUBKEY_ENV} equals {_INFER_PUBKEY_ENV}: the transfer "
            "recipient needs its own keypair"
        )
    return value


def seal_source_credential(
    credential: dict[str, str], *, pubkey_b64: str, binding: SourceBinding
) -> SealedBlob:
    """Seal *credential* (field name -> value) to the transfer recipient."""
    plaintext = json.dumps(credential, sort_keys=True, separators=(",", ":")).encode()
    return seal_bytes(plaintext, pubkey_b64=pubkey_b64, aad=binding.aad())


def unseal_source_credential(
    blob: SealedBlob, *, privkey_b64: str, binding: SourceBinding
) -> dict[str, str]:
    """The credential's fields, for the transfer worker only (module doc)."""
    plaintext = unseal_bytes(blob, privkey_b64=privkey_b64, aad=binding.aad())
    try:
        fields = json.loads(plaintext)
    except ValueError as exc:
        raise SealError("unseal failed (not a credential envelope)") from exc
    if not isinstance(fields, dict):
        raise SealError("unseal failed (not a credential envelope)")
    return {str(name): str(value) for name, value in fields.items()}


__all__ = [
    "TRANSFER_PUBKEY_ENV",
    "SourceBinding",
    "seal_source_credential",
    "transfer_pubkey",
    "unseal_source_credential",
]
