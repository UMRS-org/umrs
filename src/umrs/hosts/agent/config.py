"""The agent's identity file, its key file and its server URL.

The file (YAML) names who the host is and where its key is; it holds no
secret. Unknown settings are refused by name, so a setting that would switch
certificate checks off cannot exist. Every refusal is a :class:`ConfigError`
with a ``code``; none of them carries key material.

    server_url   https://…  (http only for a loopback address)
    site         the site the host belongs to
    host_id      the id the admin enrolled
    key_file     ed25519 private key, PEM; mode 0600, owned by this user
    api_prefix   /gw (default): server_url is the HTTPS edge; /umrs: it is the
                 UMRS server itself, on the same machine
    ca_file      optional CA bundle for the server certificate
    allowed_images   the only images this host starts (worker and sidecars)
    session_dir  where the sidecar configuration of a sandbox is written
    stop_sandboxes_on_exit   stop the sandboxes when the agent is told to end
    labels, capacity, isolation   what the heartbeat reports
"""

from __future__ import annotations

import ipaddress
import os
import re
import ssl
import stat
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from umrs.hosts.identity import HOST_ID
from umrs.hosts.inline import EdgeUplink
from umrs.hosts.runtime import INLINE_HOST_ID, SESSION_DIR_ROOT

DEFAULT_CAPACITY = {"cpus": 0, "memory_gb": 0, "max_sessions": 0}
DEFAULT_ISOLATION = {"runtime": "crun", "egress": "squid-only"}
_REQUIRED = ("server_url", "site", "host_id", "key_file")
_OPTIONAL: dict[str, Any] = {
    "api_prefix": "/gw",
    "ca_file": "",
    "allowed_images": (),
    "session_dir": str(SESSION_DIR_ROOT),
    "stop_sandboxes_on_exit": False,
    "labels": {},
    "capacity": DEFAULT_CAPACITY,
    "isolation": DEFAULT_ISOLATION,
}
_TEXT = (
    "server_url",
    "site",
    "host_id",
    "key_file",
    "api_prefix",
    "ca_file",
    "session_dir",
)
EDGE_PREFIX = "/gw"
DIRECT_PREFIX = "/umrs"
# What may stand in the sidecar's nginx configuration as host[:port], path.
_AUTHORITY = re.compile(r"[A-Za-z0-9.-]{1,253}(:[0-9]{1,5})?")
_URL_PATH = re.compile(r"(/[A-Za-z0-9._-]{1,64}){0,8}")
#: Where a system keeps its CA bundle, when Python does not name one.
_CA_BUNDLES = (
    "/etc/ssl/certs/ca-certificates.crt",
    "/etc/pki/tls/certs/ca-bundle.crt",
    "/etc/ssl/cert.pem",
)
_MAPS = ("labels", "capacity", "isolation")


class ConfigError(ValueError):
    """A refused start; ``code`` names the reason."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


@dataclass(frozen=True)
class AgentConfig:
    server_url: str
    site: str
    host_id: str
    key_file: Path
    api_prefix: str = EDGE_PREFIX
    ca_file: str = ""
    allowed_images: frozenset[str] = frozenset()
    session_dir: Path = SESSION_DIR_ROOT
    stop_sandboxes_on_exit: bool = False
    labels: dict[str, Any] = field(default_factory=dict)
    capacity: dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_CAPACITY))
    isolation: dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_ISOLATION))

    @property
    def profile(self) -> dict[str, Any]:
        """The heartbeat body: the whole profile, each time."""
        return {
            "labels": dict(self.labels),
            "capacity": dict(self.capacity),
            "isolation": dict(self.isolation),
        }

    @property
    def uplink(self) -> EdgeUplink | None:
        """The edge the sidecars forward to; None for a direct server, whose
        own addresses then have to be reachable from this machine."""
        if self.api_prefix != EDGE_PREFIX:
            return None
        parts = urlsplit(self.server_url)
        return EdgeUplink(parts.netloc, parts.path.rstrip("/"))

    @property
    def max_sessions(self) -> int:
        """How many sandboxes this host runs at once (0: no limit of its own)."""
        return int(self.capacity.get("max_sessions") or 0)


# ── the server URL ────────────────────────────────────────────────────────


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _has_extras(parts: Any) -> bool:
    return bool(parts.username or parts.password or parts.query or parts.fragment)


def check_server_url(url: str) -> str:
    """``url`` without a trailing slash, or :class:`ConfigError`.

    https always; http only to a loopback address. No user, password, query
    or fragment: a URL is logged, and none of those belongs in one."""
    parts = urlsplit(url)
    host = parts.hostname or ""
    if parts.scheme not in ("https", "http") or not host:
        raise ConfigError("server_url_invalid", "server_url: https://host[:port]")
    if _has_extras(parts):
        raise ConfigError(
            "server_url_invalid", "server_url: no user, password, query or fragment"
        )
    if parts.scheme == "http" and not _is_loopback(host):
        raise ConfigError(
            "server_url_not_https",
            "server_url: http is allowed for a loopback address only",
        )
    return url.rstrip("/")


def check_api_prefix(server_url: str, prefix: str) -> str:
    """``prefix``, when a sidecar can use ``server_url`` with it.

    Through the edge the worker's lease leaves this machine, so the edge is
    https without exception, and only plain names go into the sidecar's
    configuration."""
    if prefix not in (EDGE_PREFIX, DIRECT_PREFIX):
        raise ConfigError("api_prefix_invalid", "api_prefix: /gw or /umrs")
    parts = urlsplit(server_url)
    if prefix == DIRECT_PREFIX:
        if not _is_loopback(parts.hostname or ""):
            raise ConfigError(
                "api_prefix_not_local",
                "api_prefix: /umrs is for a server on this machine only",
            )
        return prefix
    if parts.scheme != "https":
        raise ConfigError(
            "server_url_not_https", "server_url: the edge (api_prefix /gw) is https"
        )
    if not (_AUTHORITY.fullmatch(parts.netloc) and _URL_PATH.fullmatch(parts.path)):
        raise ConfigError(
            "server_url_invalid", "server_url: https://host[:port][/site]"
        )
    return prefix


def ca_bundle(ca_file: str) -> Path:
    """The certificates the sidecars check the edge against."""
    default = ssl.get_default_verify_paths().cafile
    names = (ca_file,) if ca_file else (default, *_CA_BUNDLES)
    for name in filter(None, names):
        if os.access(name, os.R_OK) and Path(name).is_file():
            return Path(name)
    raise ConfigError("ca_file_missing", "no readable CA bundle: set ca_file")


# ── the key file ──────────────────────────────────────────────────────────


def _open_key(path: Path) -> int:
    try:
        return os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except FileNotFoundError:
        raise ConfigError("key_file_missing", f"{path}: no such key file") from None
    except OSError:
        raise ConfigError("key_file_unreadable", f"{path}: cannot be opened") from None


def _check_key_stat(path: Path, info: os.stat_result) -> None:
    if not stat.S_ISREG(info.st_mode):
        raise ConfigError("key_file_unreadable", f"{path}: not a regular file")
    if info.st_uid != os.geteuid():
        raise ConfigError(
            "key_file_owner", f"{path}: must be owned by the user running the agent"
        )
    if stat.S_IMODE(info.st_mode) != 0o600:
        raise ConfigError("key_file_mode", f"{path}: mode must be 0600")


def read_key_bytes(path: Path) -> bytes:
    """The key file's bytes, read from the descriptor whose owner and mode
    were checked (no second look-up by name)."""
    fd = _open_key(path)
    try:
        _check_key_stat(path, os.fstat(fd))
        with os.fdopen(os.dup(fd), "rb") as handle:
            return handle.read(16 * 1024)
    finally:
        os.close(fd)


def load_private_key(path: Path) -> Any:
    """The host's ed25519 private key, or :class:`ConfigError` by name."""
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from cryptography.hazmat.primitives.serialization import load_pem_private_key

    data = read_key_bytes(path)
    try:
        key = load_pem_private_key(data, password=None)
    except (ValueError, TypeError):
        # The parser's own message may quote what it read.
        raise ConfigError(
            "key_file_invalid", f"{path}: not a PEM private key"
        ) from None
    if not isinstance(key, Ed25519PrivateKey):
        raise ConfigError("key_file_invalid", f"{path}: not an ed25519 key")
    return key


def create_private_key(path: Path) -> Any:
    """A new key in a new 0600 file; an existing file is never replaced."""
    from cryptography.hazmat.primitives import serialization

    from umrs.hosts.enroll import generate_host_key

    key = generate_host_key()
    pem = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except OSError:
        raise ConfigError("key_file_unwritable", f"{path}: cannot be created") from None
    with os.fdopen(fd, "wb") as handle:
        handle.write(pem)
    return key


# ── the file ──────────────────────────────────────────────────────────────


def _read_document(path: Path) -> dict[str, Any]:
    import yaml

    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError:
        raise ConfigError("config_unreadable", f"{path}: cannot be read") from None
    except yaml.YAMLError:
        raise ConfigError("config_invalid", f"{path}: not YAML") from None
    if not isinstance(data, dict):
        raise ConfigError("config_invalid", f"{path}: a mapping is expected")
    return data


def _check_names(data: dict[str, Any]) -> None:
    unknown = sorted(str(k) for k in data if k not in (*_REQUIRED, *_OPTIONAL))
    if unknown:
        raise ConfigError("config_unknown_setting", f"unknown setting: {unknown[0]}")
    missing = [name for name in _REQUIRED if not data.get(name)]
    if missing:
        raise ConfigError("config_missing_setting", f"missing setting: {missing[0]}")


def _check_types(merged: dict[str, Any]) -> None:
    for name in _TEXT:
        if not isinstance(merged[name], str):
            raise ConfigError("config_invalid", f"{name}: text is expected")
    for name in _MAPS:
        if not isinstance(merged[name], dict):
            raise ConfigError("config_invalid", f"{name}: a mapping is expected")
    if not isinstance(merged["stop_sandboxes_on_exit"], bool):
        raise ConfigError("config_invalid", "stop_sandboxes_on_exit: true or false")


def _is_image_name(item: Any) -> bool:
    if not isinstance(item, str) or not item or item.startswith("-"):
        return False
    return not any(ch.isspace() for ch in item)


def _images(value: Any) -> frozenset[str]:
    if not isinstance(value, (list, tuple)):
        raise ConfigError("config_invalid", "allowed_images: a list of image names")
    if not all(_is_image_name(item) for item in value):
        raise ConfigError("config_invalid", "allowed_images: not an image name")
    return frozenset(value)


def _check_host(host_id: str) -> str:
    if host_id == INLINE_HOST_ID or not HOST_ID.fullmatch(host_id):
        raise ConfigError("host_id_invalid", "host_id: not an agent host id")
    return host_id


def load_config(path: str | Path) -> AgentConfig:
    """The agent's settings. The key file is checked when it is loaded."""
    source = Path(path)
    data = _read_document(source)
    _check_names(data)
    merged = {**_OPTIONAL, **data}
    _check_types(merged)
    server_url = check_server_url(merged["server_url"])
    return AgentConfig(
        server_url=server_url,
        api_prefix=check_api_prefix(server_url, merged["api_prefix"]),
        site=merged["site"],
        host_id=_check_host(merged["host_id"]),
        key_file=Path(merged["key_file"]),
        ca_file=merged["ca_file"],
        allowed_images=_images(merged["allowed_images"]),
        session_dir=Path(merged["session_dir"]),
        stop_sandboxes_on_exit=merged["stop_sandboxes_on_exit"],
        labels=dict(merged["labels"]),
        capacity={**DEFAULT_CAPACITY, **merged["capacity"]},
        isolation={**DEFAULT_ISOLATION, **merged["isolation"]},
    )


__all__ = [
    "AgentConfig",
    "ConfigError",
    "ca_bundle",
    "check_api_prefix",
    "check_server_url",
    "create_private_key",
    "load_config",
    "load_private_key",
    "read_key_bytes",
]
