"""SSH signatures of a FIDO2 security key, as proof of a login (ADR-137 D-11).

The key signs one short text with ``ssh-keygen -Y sign``. The text names this
issuer and its challenge, and the signature has a namespace of its own, so
that a signature made for a job, or for another issuer, is no login. The key
says itself, under its signature, that it was touched and that its PIN was
given. A plain SSH key can say neither and is refused by its type.

Formats: OpenSSH's PROTOCOL.sshsig and PROTOCOL.u2f. Everything is read to the
last byte. The wire reader and the flag bits are those of the HPC gate.
"""

from __future__ import annotations

import base64
import hashlib
from collections.abc import Callable
from dataclasses import dataclass

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric import ec, ed25519
from cryptography.hazmat.primitives.asymmetric.utils import encode_dss_signature
from cryptography.hazmat.primitives.hashes import SHA256
from umrs_protocol.hpc_gate import (
    FLAG_USER_PRESENCE,
    FLAG_USER_VERIFICATION,
    fingerprint,
)
from umrs_protocol.hpc_gate import _Reader as Reader

from .refusal import Refusal

#: Not a namespace of the HPC gate, which signs jobs, grants and controls.
NAMESPACE = "umrs-login-v1"

_ED25519 = "sk-ssh-ed25519@openssh.com"
_ECDSA = "sk-ecdsa-sha2-nistp256@openssh.com"
_HASHES = {"sha256": hashlib.sha256, "sha512": hashlib.sha512}

#: Raises InvalidSignature, or ValueError for a signature that is none.
Verify = Callable[[bytes, bytes], None]


def _refused(detail: str, message: str) -> Refusal:
    return Refusal("key_refused", message, detail=detail)


@dataclass(frozen=True)
class PublicKey:
    fingerprint: str
    application: bytes
    verify: Verify


@dataclass(frozen=True)
class Proof:
    """What a good signature proved: this key, touched, with its PIN."""

    fingerprint: str
    counter: int


@dataclass(frozen=True)
class _Signature:
    key: PublicKey
    namespace: bytes
    hash_name: str
    raw: bytes
    flags: int
    counter: int


def login_text(issuer: str, challenge: str) -> bytes:
    return f"UMRS login\nissuer: {issuer}\nchallenge: {challenge}\n".encode()


def enrolment_text(issuer: str, account: str, challenge: str) -> bytes:
    return (
        f"UMRS security key enrolment\nissuer: {issuer}\n"
        f"account: {account}\nchallenge: {challenge}\n"
    ).encode()


# ── the public key ──────────────────────────────────────────────────────────


def _ed25519_verify(reader: Reader) -> Verify:
    key = ed25519.Ed25519PublicKey.from_public_bytes(reader.string())
    return lambda signature, data: key.verify(signature, data)


def _integer(data: bytes) -> int:
    value = int.from_bytes(data, "big", signed=True)
    if value <= 0 or len(data) > 33:
        raise ValueError("not a part of a P-256 signature")
    return value


def _ecdsa_verify(reader: Reader) -> Verify:
    curve, point = reader.string(), reader.string()
    if curve != b"nistp256" or point[:1] != b"\x04":  # the one spelling OpenSSH writes
        raise ValueError("not a P-256 key")
    key = ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), point)

    def verify(signature: bytes, data: bytes) -> None:
        parts = Reader(signature)
        r, s = _integer(parts.string()), _integer(parts.string())
        parts.end()
        key.verify(encode_dss_signature(r, s), data, ec.ECDSA(SHA256()))

    return verify


_KEY_TYPES = {_ED25519: _ed25519_verify, _ECDSA: _ecdsa_verify}


def _public_key(blob: bytes) -> tuple[str, PublicKey]:
    reader = Reader(blob)
    kind = reader.text()
    if kind not in _KEY_TYPES:
        raise _refused(
            "key_type",
            "Only a FIDO2 security key counts: ssh-keygen -t ed25519-sk or ecdsa-sk",
        )
    verify, application = _KEY_TYPES[kind](reader), reader.string()
    reader.end()
    if not application.startswith(b"ssh:"):
        raise _refused("application", "This security key was not made for SSH")
    return kind, PublicKey(fingerprint(blob), application, verify)


def read_public_key(line: str) -> PublicKey:
    """The one line of an OpenSSH ``.pub`` file."""
    words = line.split()
    try:
        if len(line.strip().splitlines()) != 1 or len(words) < 2:
            raise ValueError("not one line of type and key")
        kind, key = _public_key(base64.b64decode(words[1], validate=True))
        if kind != words[0]:
            raise ValueError("the type is not the key's")
    except ValueError as exc:
        raise _refused("format", "This is not an SSH public key file") from exc
    return key


# ── the signature ───────────────────────────────────────────────────────────


def _parse(encoded: str) -> _Signature:
    reader = Reader(base64.b64decode(encoded, validate=True))
    if reader.take(6) != b"SSHSIG" or reader.u32() != 1:
        raise ValueError("not an SSH signature, version 1")
    kind, key = _public_key(reader.string())
    namespace, reserved, hash_name = reader.string(), reader.string(), reader.text()
    inner = Reader(reader.string())
    reader.end()
    if reserved or hash_name not in _HASHES or inner.text() != kind:
        raise ValueError("not a signature OpenSSH makes with this key")
    raw, flags, counter = inner.string(), inner.byte(), inner.u32()
    inner.end()
    return _Signature(key, namespace, hash_name, raw, flags, counter)


def _string(data: bytes) -> bytes:
    return len(data).to_bytes(4, "big") + data


def _signed_by_key(signature: _Signature, text: bytes) -> bytes:
    """What the key itself signed: its flags and counter around our text."""
    digest = _HASHES[signature.hash_name](text).digest()
    message = b"SSHSIG" + b"".join(
        map(_string, (NAMESPACE.encode(), b"", signature.hash_name.encode(), digest))
    )
    return b"".join(
        (
            hashlib.sha256(signature.key.application).digest(),
            bytes([signature.flags]),
            signature.counter.to_bytes(4, "big"),
            hashlib.sha256(message).digest(),
        )
    )


def _check_flags(flags: int) -> None:
    if not flags & FLAG_USER_PRESENCE:
        raise _refused("no_touch", "The security key was not touched")
    if not flags & FLAG_USER_VERIFICATION:
        raise _refused(
            "no_pin",
            "The security key did not ask for its PIN: make the key with "
            "ssh-keygen -O verify-required",
        )


def check_signature(encoded: str, text: bytes) -> Proof:
    """``encoded`` is the signature file of ``ssh-keygen -Y sign`` without its
    first and last line, in one line. Raises ``key_refused``."""
    try:
        signature = _parse(encoded)
        if signature.namespace != NAMESPACE.encode():
            raise _refused("namespace", "The signature was made for something else")
        signature.key.verify(signature.raw, _signed_by_key(signature, text))
    except InvalidSignature as exc:
        message = "The signature does not fit this login"
        raise _refused("bad_signature", message) from exc
    except ValueError as exc:  # binascii.Error and UnicodeDecodeError are too
        raise _refused("format", "This is not a signature of a security key") from exc
    _check_flags(signature.flags)
    return Proof(signature.key.fingerprint, signature.counter)
