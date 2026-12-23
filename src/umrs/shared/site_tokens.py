"""Site tokens: short Ed25519 tokens that name the one site they are for (ADR-137).

A token whose header says ``typ: umrs-site+jwt`` is judged by this module only.
It never reaches the shared secret or the identity provider's key set. The
server holds public keys, so it can check a site token and never make one.

Settings, set together or not at all:

- ``JWT_SITE_KEYS_FILE``: ``{"keys": [...]}`` with Ed25519 public JWKs;
- ``JWT_SITE_NAME``: this server's site, or a comma-separated list;
- ``JWT_SITE_ISSUER``: the only accepted ``iss``.

``JWT_SITE_MAX_TTL_SEC`` caps ``exp - iat`` (default 31 days): one to ten ASCII
digits with a value above 0. Blanks around it are ignored, an empty value is
the default, and anything else stops the start. The gateway applies the same
rules; both are tested with the same vectors.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

logger = logging.getLogger(__name__)

SITE_TOKEN_TYPE = "umrs-site+jwt"
CLOCK_TOLERANCE_SEC = 60
DEFAULT_MAX_TTL_SEC = 31 * 86400
KEY_RELOAD_SEC = 30.0


class JWTSettingsError(ValueError):
    """A token setting is wrong. The server refuses to start on it."""


class SiteTokenError(Exception):
    """A refused site token; ``reason`` is one word of the contract."""

    def __init__(self, reason: str) -> None:
        super().__init__(f"Site token refused: {reason}")
        self.reason = reason


@dataclass(frozen=True)
class SiteTokenSettings:
    """What this server accepts. No key file means site tokens are off."""

    keys_file: Path | None = None
    sites: frozenset[str] = frozenset()
    issuer: str = ""
    max_ttl_sec: int = DEFAULT_MAX_TTL_SEC

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> SiteTokenSettings:
        env = os.environ if env is None else env
        keys_file = env.get("JWT_SITE_KEYS_FILE", "").strip()
        names = env.get("JWT_SITE_NAME", "").strip()
        issuer = env.get("JWT_SITE_ISSUER", "").strip()
        max_ttl_sec = _max_ttl(env.get("JWT_SITE_MAX_TTL_SEC", "").strip())
        if not (keys_file or names or issuer):
            return cls(max_ttl_sec=max_ttl_sec)
        sites = comma_list(names)
        if not (keys_file and sites and issuer):
            raise JWTSettingsError(
                "JWT_SITE_KEYS_FILE, JWT_SITE_NAME and JWT_SITE_ISSUER must be set together"
            )
        return cls(Path(keys_file), sites, issuer, max_ttl_sec)


def comma_list(raw: str) -> frozenset[str]:
    return frozenset(item.strip() for item in raw.split(",") if item.strip())


def _max_ttl(raw: str) -> int:
    if not raw:
        return DEFAULT_MAX_TTL_SEC
    # Ten digits are over 300 years; int() itself refuses thousands of them.
    if not (raw.isascii() and raw.isdigit() and len(raw) <= 10 and int(raw) > 0):
        raise JWTSettingsError("JWT_SITE_MAX_TTL_SEC must be a positive whole number")
    return int(raw)


# ── the key file ────────────────────────────────────────────────────────────


def _public_key(entry: object) -> tuple[str, Ed25519PublicKey]:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    from jwt.utils import base64url_decode

    if not isinstance(entry, dict):
        raise JWTSettingsError("a key is not an object")
    if "d" in entry:
        raise JWTSettingsError("it holds a private key; only public keys belong here")
    kid, x = entry.get("kid"), entry.get("x")
    if (entry.get("kty"), entry.get("crv")) != ("OKP", "Ed25519"):
        raise JWTSettingsError("a key is not an Ed25519 public key")
    if not (_is_text(kid) and _is_text(x)):
        raise JWTSettingsError("a key has no kid or no x")
    try:
        return kid, Ed25519PublicKey.from_public_bytes(base64url_decode(x))
    except ValueError as exc:
        raise JWTSettingsError("a key has a malformed x") from exc


def _parse_keys(raw: bytes) -> dict[str, Ed25519PublicKey]:
    document = _json_object(raw)
    entries = document.get("keys") if document else None
    if not isinstance(entries, list) or not entries:
        raise JWTSettingsError('it is not {"keys": [...]} with at least one key')
    keys = dict(_public_key(entry) for entry in entries)
    if len(keys) != len(entries):
        raise JWTSettingsError("two keys have the same kid")
    return keys


class _KeyFile:
    """The keys of one file, read again when an unknown ``kid`` arrives and
    the file has changed, at most once every ``KEY_RELOAD_SEC``.

    Only reading a changed file starts that wait. A look at an unchanged one
    does not, so an invented ``kid`` cannot delay a key rotation."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._keys: dict[str, Ed25519PublicKey] = {}
        self._stamp: tuple[int, int, int] | None = None
        self._read_at = float("-inf")
        self._lock = threading.Lock()

    def load(self) -> None:
        """Read the file now if it changed. Raises and keeps the old keys when it is unusable."""
        with self._lock:
            self._load()

    def find(self, kid: str) -> Ed25519PublicKey | None:
        with self._lock:
            if kid not in self._keys and time.monotonic() - self._read_at >= KEY_RELOAD_SEC:
                try:
                    self._load()
                except JWTSettingsError as exc:
                    logger.error("site token keys not reloaded: %s", exc)
            return self._keys.get(kid)

    def _load(self) -> None:
        try:
            with self._path.open("rb") as handle:
                info = os.fstat(handle.fileno())
                stamp = (info.st_mtime_ns, info.st_size, info.st_ino)
                if stamp == self._stamp:
                    return
                if self._stamp is not None:  # not for the first read
                    self._read_at = time.monotonic()
                keys = _parse_keys(handle.read())
        except OSError as exc:
            raise JWTSettingsError(f"JWT_SITE_KEYS_FILE is unreadable: {exc.strerror}") from exc
        except JWTSettingsError as exc:
            raise JWTSettingsError(f"JWT_SITE_KEYS_FILE is unusable: {exc}") from exc
        self._keys, self._stamp = keys, stamp


_key_files: dict[Path, _KeyFile] = {}


def _key_file(path: Path) -> _KeyFile:
    return _key_files.setdefault(path, _KeyFile(path))


def load_site_keys(settings: SiteTokenSettings) -> None:
    """Read the key file at server start, so an unusable one stops the start."""
    if settings.keys_file is not None:
        _key_file(settings.keys_file).load()


# ── the token ───────────────────────────────────────────────────────────────


def _is_text(value: object) -> bool:
    return isinstance(value, str) and bool(value)


def _is_whole(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _json_object(raw: bytes) -> dict[str, Any] | None:
    try:
        value = json.loads(raw)
    except (ValueError, RecursionError):
        return None
    return value if isinstance(value, dict) else None


def _segment(token: str, index: int) -> bytes | None:
    # PyJWT's own decoder: both paths must read the same header in a token.
    from jwt.utils import base64url_decode

    try:
        return base64url_decode(token.split(".")[index])
    except (ValueError, IndexError):
        return None


def _header(token: str) -> dict[str, Any]:
    return _json_object(_segment(token, 0) or b"") or {}


def is_site_token(token: str) -> bool:
    """Whether the unverified header puts ``token`` in the site-token class."""
    return _header(token).get("typ") == SITE_TOKEN_TYPE


def _checked_kid(token: str) -> str:
    header = _header(token)
    kid = header.get("kid")
    if (
        token.count(".") != 2
        or header.get("typ") != SITE_TOKEN_TYPE
        or header.get("alg") != "EdDSA"
        or "crit" in header
        or "b64" in header
        or not _is_text(kid)
    ):
        raise SiteTokenError("bad_header")
    return kid


def _is_canonical(token: str) -> bool:
    """Whether every segment is the one spelling of its bytes: unpadded, no
    stray characters or bits."""
    from jwt.utils import base64url_encode

    return all(
        base64url_encode(_segment(token, index) or b"") == encoded.encode("ascii", "replace")
        for index, encoded in enumerate(token.split("."))
    )


def _check_signature(token: str, key: Ed25519PublicKey) -> None:
    from cryptography.exceptions import InvalidSignature

    if not _is_canonical(token):
        raise SiteTokenError("bad_signature")
    signed = token.rpartition(".")[0]
    try:
        key.verify(_segment(token, 2) or b"", signed.encode("ascii"))
    except InvalidSignature as exc:
        raise SiteTokenError("bad_signature") from exc


def _checked_claims(token: str) -> dict[str, Any]:
    claims = _json_object(_segment(token, 1) or b"") or {}
    texts = all(_is_text(claims.get(name)) for name in ("iss", "aud", "sub", "jti"))
    if not texts or not all(_is_whole(claims.get(name)) for name in ("iat", "exp")):
        raise SiteTokenError("bad_claims")
    return claims


def _check_context(claims: dict[str, Any], settings: SiteTokenSettings, now: float) -> None:
    """Issuer, site and time. The order is part of the contract."""
    if claims["iss"] != settings.issuer:
        raise SiteTokenError("wrong_issuer")
    if claims["aud"] not in settings.sites:
        raise SiteTokenError("wrong_site")
    if claims["exp"] + CLOCK_TOLERANCE_SEC <= now:
        raise SiteTokenError("expired")
    if claims["iat"] - CLOCK_TOLERANCE_SEC > now:
        raise SiteTokenError("not_yet_valid")
    if claims["exp"] - claims["iat"] > settings.max_ttl_sec:
        raise SiteTokenError("lifetime_too_long")


def verify_site_token(
    token: str, settings: SiteTokenSettings, *, now: float | None = None
) -> dict[str, Any]:
    """The claims of a valid site token; :class:`SiteTokenError` otherwise."""
    if settings.keys_file is None:
        raise SiteTokenError("site_tokens_disabled")
    key = _key_file(settings.keys_file).find(_checked_kid(token))
    if key is None:
        raise SiteTokenError("unknown_key")
    _check_signature(token, key)
    claims = _checked_claims(token)
    _check_context(claims, settings, time.time() if now is None else now)
    return claims


__all__ = [
    "SITE_TOKEN_TYPE",
    "JWTSettingsError",
    "SiteTokenError",
    "SiteTokenSettings",
    "comma_list",
    "is_site_token",
    "load_site_keys",
    "verify_site_token",
]
