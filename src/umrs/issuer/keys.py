"""Signing keys of the sites (ADR-137 D-2): one Ed25519 key per site.

A private key is a JWK file of its own that only the issuer's user may read.
The site gets the public half in the ``{"keys": [...]}`` form its verifier
reads (``JWT_SITE_KEYS_FILE``).
"""

from __future__ import annotations

import json
import os
import stat
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, Any

import jwt
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from jwt.utils import base64url_decode, base64url_encode

from umrs.shared.site_tokens import SITE_TOKEN_TYPE

if TYPE_CHECKING:
    from collections.abc import Iterable

_MAX_KEY_FILE = 4096


class KeyFileError(ValueError):
    """A key file is missing, open to others or not a key. Never its content."""


@dataclass(frozen=True)
class SigningKey:
    kid: str
    private: Ed25519PrivateKey

    def public_jwk(self) -> dict[str, str]:
        x = base64url_encode(self.private.public_key().public_bytes_raw()).decode()
        return {"kty": "OKP", "crv": "Ed25519", "kid": self.kid, "x": x}

    def sign(self, claims: dict[str, Any]) -> str:
        headers = {"typ": SITE_TOKEN_TYPE, "kid": self.kid}
        return jwt.encode(claims, self.private, algorithm="EdDSA", headers=headers)


def new_key(site: str) -> SigningKey:
    private = Ed25519PrivateKey.generate()
    digest = sha256(private.public_key().public_bytes_raw()).hexdigest()
    return SigningKey(f"{site}-{digest[:16]}", private)


def write_private_key(path: Path, key: SigningKey) -> None:
    """Create ``path`` for its owner only. An existing file is never replaced."""
    d = base64url_encode(key.private.private_bytes_raw()).decode()
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        json.dump({**key.public_jwk(), "d": d}, handle)


def _read_owner_only(path: Path) -> bytes:
    with path.open("rb") as handle:
        info = os.fstat(handle.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise KeyFileError(f"{path} is not a regular file")
        if info.st_uid != os.geteuid():
            raise KeyFileError(f"{path} belongs to another user than the issuer's")
        if stat.S_IMODE(info.st_mode) & 0o077:
            raise KeyFileError(f"{path} is open to other users; it must have mode 0600")
        return handle.read(_MAX_KEY_FILE)


def _signing_key(jwk: dict[str, Any]) -> SigningKey:
    if (jwk["kty"], jwk["crv"]) != ("OKP", "Ed25519"):
        raise ValueError("not an Ed25519 key")
    key = SigningKey(
        jwk["kid"], Ed25519PrivateKey.from_private_bytes(base64url_decode(jwk["d"]))
    )
    if not (isinstance(key.kid, str) and key.kid and key.public_jwk()["x"] == jwk["x"]):
        raise ValueError("the parts do not belong together")
    return key


def read_private_key(path: Path) -> SigningKey:
    try:
        raw = _read_owner_only(path)
    except OSError as exc:
        raise KeyFileError(f"{path} is unreadable: {exc.strerror}") from exc
    try:
        return _signing_key(json.loads(raw))
    except (ValueError, TypeError, KeyError, RecursionError):
        # No cause: it could quote the file.
        raise KeyFileError(f"{path} is not an Ed25519 private key file") from None


def public_key_file(keys: Iterable[SigningKey]) -> str:
    """The content of a site's ``JWT_SITE_KEYS_FILE``."""
    return json.dumps({"keys": [key.public_jwk() for key in keys]}, indent=2) + "\n"
