"""A FIDO2 security key in software, for the tests of ``umrs.issuer.security_key``.

It writes OpenSSH's formats byte by byte (PROTOCOL.sshsig, PROTOCOL.u2f) and
shares no code with what it tests, so it can also write what no real key would.
"""

from __future__ import annotations

import base64
import hashlib
from dataclasses import dataclass, field, replace
from typing import Any

from cryptography.hazmat.primitives.asymmetric import ec, ed25519
from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature
from cryptography.hazmat.primitives.hashes import SHA256
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

SK_ED25519 = "sk-ssh-ed25519@openssh.com"
SK_ECDSA = "sk-ecdsa-sha2-nistp256@openssh.com"
PLAIN = "ssh-ed25519"
TOUCH, PIN = 0x01, 0x04


def string(data: bytes) -> bytes:
    return len(data).to_bytes(4, "big") + data


def mpint(value: int) -> bytes:
    return string(value.to_bytes(value.bit_length() // 8 + 1, "big"))


def _new_private(kind: str) -> Any:
    if kind == SK_ECDSA:
        return ec.generate_private_key(ec.SECP256R1())
    return ed25519.Ed25519PrivateKey.generate()


@dataclass
class SoftKey:
    kind: str = SK_ED25519
    application: bytes = b"ssh:"
    counter: int = 0
    private: Any = field(default=None, repr=False)

    def __post_init__(self) -> None:
        self.private = self.private or _new_private(self.kind)

    @property
    def blob(self) -> bytes:
        public, name = self.private.public_key(), string(self.kind.encode())
        if self.kind == PLAIN:
            return name + string(public.public_bytes(Encoding.Raw, PublicFormat.Raw))
        if self.kind == SK_ECDSA:
            point = public.public_bytes(Encoding.X962, PublicFormat.UncompressedPoint)
            return name + string(b"nistp256") + string(point) + string(self.application)
        raw = public.public_bytes(Encoding.Raw, PublicFormat.Raw)
        return name + string(raw) + string(self.application)

    @property
    def fingerprint(self) -> str:
        digest = base64.b64encode(hashlib.sha256(self.blob).digest()).decode()
        return "SHA256:" + digest.rstrip("=")

    @property
    def line(self) -> str:
        return f"{self.kind} {base64.b64encode(self.blob).decode()} someone@somewhere\n"

    def _raw(self, data: bytes) -> bytes:
        if self.kind != SK_ECDSA:
            return self.private.sign(data)
        r, s = decode_dss_signature(self.private.sign(data, ec.ECDSA(SHA256())))
        return mpint(r) + mpint(s)

    def signature(
        self,
        text: bytes,
        *,
        namespace: str = "umrs-login-v1",
        flags: int = TOUCH | PIN,
        hash_name: str = "sha512",
        reserved: bytes = b"",
        more: bytes = b"",
        claims: dict[str, Any] | None = None,
    ) -> bytes:
        """The SSHSIG blob. ``more`` goes into the signature after the counter;
        ``claims`` are flags or a counter that differ from the signed ones."""
        digest = hashlib.new(hash_name, text).digest()
        parts = (namespace.encode(), b"", hash_name.encode(), digest)
        message = b"SSHSIG" + b"".join(map(string, parts))
        if self.kind == PLAIN:
            inner = string(self.kind.encode()) + string(self._raw(message))
        else:
            signed = hashlib.sha256(self.application).digest() + bytes([flags])
            signed += self.counter.to_bytes(4, "big") + hashlib.sha256(message).digest()
            said = {"flags": flags, "counter": self.counter, **(claims or {})}
            inner = string(self.kind.encode()) + string(self._raw(signed))
            inner += bytes([said["flags"]]) + said["counter"].to_bytes(4, "big")
        head = b"SSHSIG" + (1).to_bytes(4, "big") + string(self.blob)
        tail = (namespace.encode(), reserved, hash_name.encode(), inner + more)
        return head + b"".join(map(string, tail))

    def sign(self, text: bytes, **how: Any) -> str:
        """As the client sends it: base64 in one line. Each use counts."""
        self.counter += 1
        return base64.b64encode(self.signature(text, **how)).decode()

    def with_blob_of(self, other: SoftKey) -> SoftKey:
        """Signs with its own private key and names the other's public key."""
        return replace(_Impostor(self.kind, private=self.private), named=other.blob)


@dataclass
class _Impostor(SoftKey):
    named: bytes = b""

    @property
    def blob(self) -> bytes:
        return self.named
