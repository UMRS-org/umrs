"""What a claim answer may ask this host to run.

The host does not trust the server's answer. Before any podman call the
assignment is read into the two documents the launch code takes, a
``SandboxConfig`` and a ``WorkerSpec``, and nothing else:

- a field the launch code does not know is refused, so there is no place
  for a podman flag, a mount or a device;
- every image (worker, nginx, squid) must be on this host's own list;
- every value that the launch code writes into a podman argument, a file
  path or a sidecar configuration must have the plain shape of that value;
- the worker's environment cannot replace the variables the runtime sets.

A refusal is an :class:`OfferRefused` whose ``name`` says which rule. The
text names the rule and never the value.
"""

from __future__ import annotations

import ipaddress
import os
import re
from collections.abc import Callable
from dataclasses import MISSING, dataclass, field, fields
from typing import Any

from umrs.hosts.inline import worker_run_args
from umrs.hosts.mcp_launch import McpInstanceConfig
from umrs.hosts.runtime import SandboxConfig, WorkerSpec
from umrs.session_policy.model import PolicyError, normalize_domains

ASSIGNMENT_ID = re.compile(r"asg-[0-9a-f]{32}")
#: Written into container, network and secret names and into a directory.
SESSION_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,62}")
ROLES = ("session",)
MAX_TOKEN_CHARS = 4096
MAX_COMMAND = 64
MAX_ENV = 64
MAX_TEXT = 4096
#: One value of the worker's environment. Larger than an argument: the r4
#: worker is told its web allowlist in one variable, and the server takes
#: 64 domains of up to 253 characters.
MAX_ENV_TEXT = 32 * 1024

_HOST = re.compile(
    r"[A-Za-z0-9](?:[A-Za-z0-9.-]{0,251}[A-Za-z0-9])?|\[[0-9A-Fa-f:]{2,45}\]"
)
_HOST_PORT = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9.-]{0,251}[A-Za-z0-9])?:[0-9]{1,5}")
_PATH = re.compile(r"/[A-Za-z0-9._/-]{0,255}")
_DOMAIN = re.compile(r"[A-Za-z0-9.*-]{1,253}")
_MEMORY = re.compile(r"[1-9][0-9]{0,5}[kmg]")
_CPUS = re.compile(r"[0-9]{1,4}(?:\.[0-9]{1,3})?")
_NAME = re.compile(r"[A-Za-z0-9@._:/+-]{0,128}")
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,127}")


def _runtime_env() -> frozenset[str]:
    """The variables the launch code itself sets for a worker, read from the
    arguments it builds: they are the way out of the sandbox."""
    probe = SandboxConfig("probe", "", (), "", "", "")
    argv = worker_run_args(probe, WorkerSpec(image="probe")).argv
    pairs = [argv[i + 1] for i, arg in enumerate(argv) if arg == "--env"]
    return frozenset(pair.partition("=")[0].upper() for pair in pairs)


RESERVED_ENV = _runtime_env()
_ASSIGNMENT_KEYS = frozenset(
    {"assignment_id", "session_id", "role", "sandbox", "worker", "lease"}
)
_MCP_ASSIGNMENT_KEYS = frozenset({"assignment_id", "role", "job_id", "mcp", "lease"})
_WORKER_KEYS = frozenset({"image", "command", "env", "rail_path"})
_LEASE_KEYS = frozenset({"lease_id", "token", "expires_at", "max_lifetime_at"})
_TUPLES = ("source_ids", "web_allow_domains")
_MCP_INSTANCE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,62}")
_MCP_SERVER_NAME = re.compile(r"[a-z0-9][a-z0-9._-]{0,62}")
_MCP_PINNED_IMAGE = re.compile(r"([A-Za-z0-9][A-Za-z0-9._:/-]*@)?sha256:[0-9a-f]{64}")
_MCP_MOUNT_PATH = re.compile(r"/[A-Za-z0-9._/ -]+")
_MCP_CREDENTIAL_KEY = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,62}")
_MCP_CONFIG_KEYS = frozenset(f.name for f in fields(McpInstanceConfig))
_MCP_REQUIRED = frozenset(
    f.name
    for f in fields(McpInstanceConfig)
    if f.default is MISSING and f.default_factory is MISSING
)


class OfferRefused(ValueError):
    """An assignment this host will not run; ``name`` is the rule."""

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.name = name


@dataclass(frozen=True)
class Offer:
    """A checked assignment. ``token`` is the worker's lease token: it goes
    to the podman secret and nowhere else, and is left out of ``repr``."""

    assignment_id: str
    session_id: str
    cfg: SandboxConfig
    spec: WorkerSpec
    lease_id: str
    token: str = field(repr=False)


@dataclass(frozen=True)
class McpOffer:
    """A checked MCP assignment; its lease token is left out of ``repr``."""

    assignment_id: str
    cfg: McpInstanceConfig
    lease_id: str
    token: str = field(repr=False)

    @property
    def instance_id(self) -> str:
        return self.cfg.instance_id

    @property
    def attempt_id(self) -> str:
        return self.cfg.attempt_id


# ── shapes ────────────────────────────────────────────────────────────────


def _is_int(value: Any, low: int, high: int) -> bool:
    return (
        isinstance(value, int) and not isinstance(value, bool) and low <= value <= high
    )


def _matches(pattern: re.Pattern[str]) -> Callable[[Any], bool]:
    return lambda value: isinstance(value, str) and bool(pattern.fullmatch(value))


def _empty_or(check: Callable[[Any], bool]) -> Callable[[Any], bool]:
    return lambda value: value == "" or check(value)


def _list_of(check: Callable[[Any], bool], most: int) -> Callable[[Any], bool]:
    return lambda value: (
        isinstance(value, list) and len(value) <= most and all(check(v) for v in value)
    )


def _one_of(*allowed: str) -> Callable[[Any], bool]:
    return lambda value: isinstance(value, str) and value in allowed


def _int_in(low: int, high: int) -> Callable[[Any], bool]:
    return lambda value: _is_int(value, low, high)


def _never(_value: Any) -> bool:
    """A field the launch code gained and this guard has no rule for yet."""
    return False


def _is_subnet(value: Any) -> bool:
    """A private IPv4 network for one sandbox, never a route to everywhere."""
    if not isinstance(value, str):
        return False
    try:
        net = ipaddress.ip_network(value, strict=True)
    except ValueError:
        return False
    return net.version == 4 and net.is_private and 16 <= net.prefixlen <= 30


def _is_address(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    try:
        ipaddress.ip_address(value)
    except ValueError:
        return False
    return True


def _is_label(value: Any) -> bool:
    return isinstance(value, str) and len(value) <= 256 and value.isprintable()


def _is_path(value: Any) -> bool:
    return _matches(_PATH)(value) and ".." not in value


_SHAPES: dict[str, Callable[[Any], bool]] = {
    "session_id": _matches(SESSION_ID),
    # Not used on the host: the lease is the server's.
    "owner": _is_label,
    "project": _is_label,
    "source_ids": _list_of(_is_label, 64),
    "default_source_id": _is_label,
    "subnet": _is_subnet,
    "infer_host": _matches(_HOST),
    "infer_port": _int_in(1, 65535),
    "web_policy": _one_of("public", "allowlist", "none"),
    "web_allow_domains": _list_of(_matches(_DOMAIN), 512),
    "infer_uplink": _one_of("https", "http"),
    "internal_ca_path": _is_path,
    "infer_resolve_via": _empty_or(_is_address),
    "lease_seconds": _int_in(1, 366 * 86_400),
    "max_lifetime_seconds": _int_in(1, 366 * 86_400),
    "worker_memory": _matches(_MEMORY),
    "worker_cpus": _matches(_CPUS),
    # Never root inside the sandbox.
    "worker_uid": _int_in(1, 2**31 - 1),
    "gateway_host": _empty_or(_matches(_HOST)),
    "umrs_host": _empty_or(_matches(_HOST)),
    "rail_upstream": _empty_or(_matches(_HOST_PORT)),
    "rail_port": _int_in(1, 65535),
}
_IMAGE_FIELDS = ("nginx_image", "squid_image")
_SHAPES.update(dict.fromkeys(_IMAGE_FIELDS, lambda value: isinstance(value, str)))
_REQUIRED = frozenset(
    f.name
    for f in fields(SandboxConfig)
    if f.default is MISSING and f.default_factory is MISSING
)


# ── the documents ─────────────────────────────────────────────────────────


def _mapping(value: Any, name: str, keys: frozenset[str]) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise OfferRefused(f"{name}_invalid")
    if not set(value) <= keys:
        raise OfferRefused(f"{name}_field_unknown")
    return value


def _image(value: Any, allowed: frozenset[str], name: str) -> str:
    if not isinstance(value, str) or value not in allowed:
        raise OfferRefused(name)
    return value


def read_sandbox(document: Any, allowed: frozenset[str]) -> SandboxConfig:
    """The ``SandboxConfig`` of a claim answer, every field checked."""
    known = frozenset(f.name for f in fields(SandboxConfig))
    data = _mapping(document, "sandbox", known)
    if not _REQUIRED <= set(data):
        raise OfferRefused("sandbox_field_missing")
    for name, value in data.items():
        if not _SHAPES.get(name, _never)(value):
            raise OfferRefused(f"{name}_invalid")
    plain = {k: tuple(v) if k in _TUPLES else v for k, v in data.items()}
    cfg = SandboxConfig(**plain)
    # Read from the config, so a default image is checked like a sent one.
    for name in _IMAGE_FIELDS:
        _image(getattr(cfg, name), allowed, "sidecar_image_not_allowed")
    return cfg


def _text(value: Any, most: int = MAX_TEXT) -> bool:
    return (
        isinstance(value, str)
        and len(value) <= most
        and not any(ch in value for ch in "\x00\r\n")
    )


def _env_pair(pair: Any) -> tuple[str, str]:
    if not (isinstance(pair, list) and len(pair) == 2):
        raise OfferRefused("env_invalid")
    if not _text(pair[1], MAX_ENV_TEXT):
        raise OfferRefused("env_invalid")
    name = pair[0]
    if not _matches(_ENV_NAME)(name):
        raise OfferRefused("env_invalid")
    if name.upper() in RESERVED_ENV:
        raise OfferRefused("env_reserved")
    return name, pair[1]


def read_worker(document: Any, allowed: frozenset[str]) -> WorkerSpec:
    """The ``WorkerSpec`` of a claim answer: an allowed image, its
    arguments, its environment and the rail path."""
    data = _mapping(document, "worker", _WORKER_KEYS)
    image = _image(data.get("image"), allowed, "image_not_allowed")
    command = data.get("command", [])
    if not _list_of(_text, MAX_COMMAND)(command):
        raise OfferRefused("command_invalid")
    env = data.get("env", [])
    if not isinstance(env, list) or len(env) > MAX_ENV:
        raise OfferRefused("env_invalid")
    rail_path = data.get("rail_path", "")
    if not _empty_or(_is_path)(rail_path):
        raise OfferRefused("rail_path_invalid")
    return WorkerSpec(
        image=image,
        command=tuple(command),
        env=tuple(_env_pair(pair) for pair in env),
        rail_path=rail_path,
    )


def _lease(document: Any) -> tuple[str, str]:
    data = _mapping(document, "lease", _LEASE_KEYS)
    lease_id, token = data.get("lease_id"), data.get("token")
    if not _matches(_NAME)(lease_id) or not lease_id:
        raise OfferRefused("lease_invalid")
    if not isinstance(token, str) or not 0 < len(token) <= MAX_TOKEN_CHARS:
        raise OfferRefused("lease_invalid")
    return lease_id, token


def assignment_id_of(document: Any) -> str:
    """The assignment's id when it has the shape of one, else ''."""
    value = document.get("assignment_id") if isinstance(document, dict) else None
    return value if _matches(ASSIGNMENT_ID)(value) else ""


def _mcp_value(value: Any, name: str, pattern: re.Pattern[str]) -> str:
    if not _matches(pattern)(value):
        raise OfferRefused(f"{name}_invalid")
    return value


def _mcp_cpus(value: Any) -> str:
    if not isinstance(value, str) or not _CPUS.fullmatch(value) or float(value) <= 0:
        raise OfferRefused("cpus_invalid")
    return value


def _mcp_image(value: Any, allowed: frozenset[str], name: str) -> str:
    if not isinstance(value, str) or not _MCP_PINNED_IMAGE.fullmatch(value):
        raise OfferRefused(f"{name}_invalid")
    if value not in allowed:
        refusal = (
            "image_not_allowed" if name == "image" else "sidecar_image_not_allowed"
        )
        raise OfferRefused(refusal)
    return value


def _mcp_strings(value: Any, name: str, check: Callable[[Any], bool]) -> list[str]:
    if (
        not isinstance(value, list)
        or len(value) > 256
        or not all(check(v) for v in value)
    ):
        raise OfferRefused(f"{name}_invalid")
    return value


def _mcp_egress(value: Any) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise OfferRefused("egress_invalid")
    try:
        return tuple(normalize_domains(value, "mcp.egress"))
    except PolicyError:
        raise OfferRefused("egress_invalid") from None


def _mcp_mounts(value: Any) -> tuple[str, ...]:
    paths = _mcp_strings(value, "readonly_mounts", _matches(_MCP_MOUNT_PATH))
    if len(set(paths)) != len(paths):
        raise OfferRefused("readonly_mounts_invalid")
    if any(os.path.normpath(path) != path for path in paths):
        raise OfferRefused("readonly_mounts_invalid")
    return tuple(paths)


def _mcp_credentials(value: Any) -> tuple[str, ...]:
    keys = _mcp_strings(value, "credentials", _matches(_MCP_CREDENTIAL_KEY))
    if len(set(keys)) != len(keys):
        raise OfferRefused("credentials_invalid")
    return tuple(keys)


def _mcp_proxy_image(
    value: Any, allowed: frozenset[str], egress: tuple[str, ...]
) -> str:
    if value == "":
        if egress:
            raise OfferRefused("proxy_image_invalid")
        return ""
    return _mcp_image(value, allowed, "proxy_image")


def read_mcp_config(document: Any, allowed: frozenset[str]) -> McpInstanceConfig:
    """Read the bounded MCP launch document, never a URL or auth config."""
    data = _mapping(document, "mcp", _MCP_CONFIG_KEYS)
    if not _MCP_REQUIRED <= set(data):
        raise OfferRefused("mcp_field_missing")
    instance_id = _mcp_value(data.get("instance_id"), "instance_id", _MCP_INSTANCE_ID)
    attempt_id = _mcp_value(data.get("attempt_id"), "attempt_id", _MCP_INSTANCE_ID)
    server_name = _mcp_value(data.get("server_name"), "server_name", _MCP_SERVER_NAME)
    image = _mcp_image(data.get("image"), allowed, "image")
    egress = _mcp_egress(data.get("egress", []))
    mounts = _mcp_mounts(data.get("readonly_mounts", []))
    proxy_image = _mcp_proxy_image(data.get("proxy_image", ""), allowed, egress)
    credentials = _mcp_credentials(data.get("credentials", []))
    memory = _mcp_value(data.get("memory", "2g"), "memory", _MEMORY)
    cpus = _mcp_cpus(data.get("cpus", "1"))
    pids = data.get("pids", 512)
    if not _is_int(pids, 1, 65536):
        raise OfferRefused("pids_invalid")
    return McpInstanceConfig(
        instance_id=instance_id,
        attempt_id=attempt_id,
        server_name=server_name,
        image=image,
        egress=egress,
        readonly_mounts=mounts,
        proxy_image=proxy_image,
        credentials=credentials,
        memory=memory,
        cpus=cpus,
        pids=pids,
    )


def read_mcp_offer(document: Any, allowed: frozenset[str]) -> McpOffer:
    """Read a ``role=mcp`` claim without changing the session offer contract."""
    data = _mapping(document, "assignment", _MCP_ASSIGNMENT_KEYS)
    assignment_id = assignment_id_of(data)
    if not assignment_id:
        raise OfferRefused("assignment_id_invalid")
    if data.get("role") != "mcp":
        raise OfferRefused("role_not_served")
    cfg = read_mcp_config(data.get("mcp"), allowed)
    if data.get("job_id") != cfg.instance_id:
        raise OfferRefused("job_mismatch")
    lease_id, token = _lease(data.get("lease"))
    return McpOffer(assignment_id, cfg, lease_id, token)


def read_offer(document: Any, allowed: frozenset[str]) -> Offer:
    """A claim answer's ``assignment`` as an :class:`Offer`, or
    :class:`OfferRefused` naming the first rule it breaks."""
    data = _mapping(document, "assignment", _ASSIGNMENT_KEYS)
    assignment_id = assignment_id_of(data)
    if not assignment_id:
        raise OfferRefused("assignment_id_invalid")
    if data.get("role") not in ROLES:
        raise OfferRefused("role_not_served")
    cfg = read_sandbox(data.get("sandbox"), allowed)
    if data.get("session_id") != cfg.session_id:
        raise OfferRefused("session_mismatch")
    spec = read_worker(data.get("worker"), allowed)
    lease_id, token = _lease(data.get("lease"))
    return Offer(assignment_id, cfg.session_id, cfg, spec, lease_id, token)


__all__ = [
    "ASSIGNMENT_ID",
    "RESERVED_ENV",
    "SESSION_ID",
    "McpOffer",
    "Offer",
    "OfferRefused",
    "assignment_id_of",
    "read_mcp_config",
    "read_mcp_offer",
    "read_offer",
    "read_sandbox",
    "read_worker",
]
