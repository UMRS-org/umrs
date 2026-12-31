"""MCP server instances on the inline host runtime (ADR-098 D-10, SH-M2).

``InlineMcpRuntime`` is ``InlineHostRuntime`` with a second kind of sandbox:
one container per ``MCP_SERVER`` job, in the ``mcp-trusted`` profile
(ADR-061). It uses the same podman runner, cgroup limits, squid proxy and
teardown as a session; there is no second launcher.

What an instance gets comes from the site only, never from a registry row a
project can write: the image from ``site.yaml``, the manifest from the site's
manifest directory. Egress and mounts are exactly the manifest's.

Credentials: a manifest may name keys of the server's own sealed credential
set (``capabilities.requires: ["credential:<key>"]``; the registry row of the
job's project, never another project's or a global row's). The executor opens
exactly those keys for the start and this launcher hands them to podman on
stdin as one podman secret, mounted read-only in the instance at
``CREDENTIALS_PATH`` as a JSON object ``{key: value}``. The secret leaves
podman's store as soon as the instance is created (podman copies it into the
container, and that copy goes with the container); a failed start and every
removal delete it too. A value is never in an argument, an environment
variable, a file of this server, a log line or an error text. Every other
``requires`` entry is refused by name.

The site file block (off by default: without ``image`` every start answers
``mcp.executor_unavailable``)::

    extra:
      hosts:
        mcp:
          image: registry.example.org/mcp-trusted@sha256:<64 hex>
          manifests: /etc/umrs/mcp-manifests   # <server name>/hatch.json
          proxy_image: registry.example.org/squid@sha256:<64 hex>

Setting owner: the ADR-098 hosts maintainer. End date: 2027-06-30, or earlier
when SH-M3 moves these images to the ``images`` block of ADR-098 D-8.

What the image must do: run as a non-root user on a read-only root, serve the
server named by ``MCP_SERVER_NAME`` over HTTP on ``0.0.0.0:$MCP_PORT``, and
answer ``GET /health``. When ``MCP_CREDENTIALS_FILE`` is set, it reads its
credentials from that file (mode 0444, owned by root: the instance runs one
server and nothing else).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from umrs.hosts.inline import (
    InlineHostRuntime,
    TeardownError,
    render_allowlist_file,
    render_squid_conf,
    squid_run_args,
)
from umrs.hosts.runtime import (
    SESSION_DIR_ROOT,
    PodmanRunner,
    ProvisionStepError,
    SandboxConfig,
    WorkerSpec,
    default_podman_runner,
)
from umrs.mcp.credential_seal import InstanceCredentials
from umrs.mcp.manifest import ManifestError, validate_manifest
from umrs.session_policy.model import PolicyError, normalize_domains

EXECUTOR_UNAVAILABLE = "mcp.executor_unavailable"
MANIFEST_REFUSED = "mcp.manifest_refused"
LAUNCH_FAILED = "mcp.launch_failed"
CREDENTIAL_UNAVAILABLE = "mcp.credential_unavailable"

INSTANCE_PORT = 8000
#: Soft and hard file-descriptor limit of every MCP instance.
INSTANCE_NOFILE_LIMIT = 1024
#: The only host address an instance is published on.
PUBLISH_HOST = "127.0.0.1"
ATTEMPT_LABEL = "umrs.mcp.attempt"
#: Where an instance finds its credentials (a podman secret mount).
CREDENTIALS_PATH = "/run/secrets/mcp-credentials"

_PINNED_IMAGE = re.compile(r"([A-Za-z0-9][A-Za-z0-9._:/-]*@)?sha256:[0-9a-f]{64}")
_SERVER_NAME = re.compile(r"[a-z0-9][a-z0-9._-]{0,62}")
_INSTANCE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,62}")
_MOUNT_PATH = re.compile(r"/[A-Za-z0-9._/ -]+")


_LAUNCH_ERRORS = (
    ProvisionStepError,
    TeardownError,
    OSError,
    subprocess.SubprocessError,
)
_BAD_ANSWER = (ValueError, LookupError, TypeError)  # not the JSON podman prints


# One launch or removal of a job's resources at a time: an attempt's resources
# are named after its job, so a late removal could delete the next attempt's.
_JOB_LOCKS = tuple(threading.Lock() for _ in range(64))


def _job_lock(instance_id: str) -> threading.Lock:
    return _JOB_LOCKS[hash(instance_id) % len(_JOB_LOCKS)]


class McpLaunchError(RuntimeError):
    """A named refusal; the text starts with ``code``."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


@dataclass(frozen=True)
class McpHostSettings:
    """``site.yaml`` ``extra.hosts.mcp``; empty = the executor is off."""

    image: str = ""
    manifests: str = ""
    proxy_image: str = ""

    @classmethod
    def from_extra(cls, extra: Any) -> McpHostSettings:
        hosts = extra.get("hosts") if isinstance(extra, Mapping) else None
        block = hosts.get("mcp") if isinstance(hosts, Mapping) else None
        if not isinstance(block, Mapping):
            return cls()
        keys = ("image", "manifests", "proxy_image")
        return cls(**{key: str(block.get(key) or "").strip() for key in keys})

    def problem(self) -> str:
        """Why nothing can be launched, or ``""``."""
        if not self.image:
            return "no MCP image is configured (site.yaml extra.hosts.mcp.image)"
        if not _PINNED_IMAGE.fullmatch(self.image):
            return "extra.hosts.mcp.image must be pinned by sha256 digest"
        if not self.manifests:
            return "extra.hosts.mcp.manifests is not configured"
        return ""


@dataclass(frozen=True)
class McpInstanceConfig:
    """One instance's launch inputs (references only, no secrets).

    ``credentials`` are the key names the manifest requires, not values."""

    instance_id: str  # the MCP_SERVER job id
    attempt_id: str
    server_name: str
    image: str
    egress: tuple[str, ...] = ()
    readonly_mounts: tuple[str, ...] = ()
    proxy_image: str = ""
    credentials: tuple[str, ...] = ()
    memory: str = "2g"
    cpus: str = "1"
    pids: int = 512


@dataclass(frozen=True)
class McpInstanceState:
    """What podman says about an instance.

    ``status``: ``running`` | ``exited`` | ``absent`` | ``unknown`` (podman
    did not answer). ``address`` is ``127.0.0.1:<port>`` as podman published
    it, set only while running."""

    status: str
    address: str = ""
    detail: str = ""


# ── the site's manifest ────────────────────────────────────────────────────


def _read_manifest(settings: McpHostSettings, name: str) -> dict[str, Any]:
    if not _SERVER_NAME.fullmatch(name):
        raise McpLaunchError(MANIFEST_REFUSED, f"server name {name!r} is not allowed")
    path = Path(settings.manifests) / name / "hatch.json"
    try:
        view = validate_manifest(json.loads(path.read_text(encoding="utf-8")))
    except FileNotFoundError as exc:
        raise McpLaunchError(
            MANIFEST_REFUSED, f"the site has no manifest for server {name!r}"
        ) from exc
    except (OSError, ManifestError, ValueError) as exc:
        raise McpLaunchError(MANIFEST_REFUSED, str(exc)) from exc
    if view["name"] != name:
        raise McpLaunchError(
            MANIFEST_REFUSED, f"the manifest of {name!r} names {view['name']!r}"
        )
    return view


def _checked_mounts(paths: list[str]) -> tuple[str, ...]:
    for path in paths:
        if not _MOUNT_PATH.fullmatch(path) or os.path.normpath(path) != path:
            raise McpLaunchError(
                MANIFEST_REFUSED, f"read-only mount {path!r} is not a plain path"
            )
    return tuple(paths)


def _checked_egress(domains: list[str], settings: McpHostSettings) -> tuple[str, ...]:
    try:
        allowed = tuple(normalize_domains(domains, "capabilities.network.outbound"))
    except PolicyError as exc:
        raise McpLaunchError(MANIFEST_REFUSED, exc.message) from exc
    if allowed and not _PINNED_IMAGE.fullmatch(settings.proxy_image):
        raise McpLaunchError(
            EXECUTOR_UNAVAILABLE,
            "the manifest declares egress and extra.hosts.mcp.proxy_image is "
            "not a sha256-pinned image",
        )
    return allowed


def instance_config(
    settings: McpHostSettings, *, job_id: str, attempt_id: str, server_name: str
) -> McpInstanceConfig:
    """The launch inputs of ``server_name``, or a named refusal.

    Of ``requires`` this launcher supplies ``credential:<key>`` only; a
    manifest that names anything else is refused rather than started
    without it."""
    if problem := settings.problem():
        raise McpLaunchError(EXECUTOR_UNAVAILABLE, problem)
    caps = _read_manifest(settings, server_name)["capabilities"]
    if caps["unsupported_requires"]:
        raise McpLaunchError(
            MANIFEST_REFUSED,
            f"server {server_name!r} requires {caps['unsupported_requires']}, "
            "which the front-end launcher does not provide (only "
            "'credential:<key>')",
        )
    return McpInstanceConfig(
        instance_id=job_id,
        attempt_id=attempt_id,
        server_name=server_name,
        image=settings.image,
        egress=_checked_egress(caps["egress_allowlist"], settings),
        readonly_mounts=_checked_mounts(caps["readonly_mounts"]),
        proxy_image=settings.proxy_image,
        credentials=tuple(caps["credentials"]),
    )


# ── podman argv and answers ────────────────────────────────────────────────


def instance_run_args(cfg: McpInstanceConfig) -> tuple[str, ...]:
    """The instance container. Limits are always passed: a host that does not
    delegate a cgroup controller refuses the container (ADR-098 host contract)."""
    name = f"mcp-{cfg.instance_id}"
    mounts = tuple(
        arg for path in cfg.readonly_mounts for arg in ("-v", f"{path}:{path}:ro")
    )
    proxy = "http://egress:3128"
    env = {"MCP_SERVER_NAME": cfg.server_name, "MCP_PORT": str(INSTANCE_PORT)}
    if cfg.egress:
        env |= {"HTTPS_PROXY": proxy, "HTTP_PROXY": proxy, "NO_PROXY": "localhost"}
    secret: tuple[str, ...] = ()
    if cfg.credentials:  # the path and the secret's name; the values are in podman
        env |= {"MCP_CREDENTIALS_FILE": CREDENTIALS_PATH}
        mount = f"{_secret_name(cfg.instance_id)},type=mount,target={CREDENTIALS_PATH}"
        secret = ("--secret", f"{mount},mode=0444")
    return (
        *("run", "-d", "--pull", "never", "--name", name, "--network", name),
        *("--label", f"{ATTEMPT_LABEL}={cfg.attempt_id}"),
        *("--publish", f"{PUBLISH_HOST}::{INSTANCE_PORT}"),
        *("--cap-drop", "ALL", "--security-opt", "no-new-privileges"),
        *("--read-only", "--tmpfs", "/tmp:size=1g", "--tmpfs", "/run:size=64m"),
        *("--pids-limit", str(cfg.pids), "--memory", cfg.memory, "--cpus", cfg.cpus),
        *("--ulimit", f"nofile={INSTANCE_NOFILE_LIMIT}:{INSTANCE_NOFILE_LIMIT}"),
        *mounts,
        *secret,
        *(arg for key, value in env.items() for arg in ("--env", f"{key}={value}")),
        cfg.image,
    )


def _json_object(value: Any) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError("podman inspect expected a JSON object")
    return value


def _published_address(container: Mapping[str, Any]) -> str:
    """``127.0.0.1:<port>`` when podman published exactly that, else ``""``."""
    network = _json_object(container.get("NetworkSettings"))
    ports = _json_object(network.get("Ports", {}))
    bindings = ports.get(f"{INSTANCE_PORT}/tcp", [])
    if not isinstance(bindings, list):
        raise TypeError("podman inspect expected port bindings to be an array")
    if len(bindings) != 1:
        return ""
    binding = _json_object(bindings[0])
    if binding.get("HostIp") != PUBLISH_HOST:
        return ""
    port = str(binding.get("HostPort") or "")
    valid = port.isascii() and port.isdecimal() and 1 <= int(port) <= 65535
    return f"{PUBLISH_HOST}:{port}" if valid else ""


def _state_of(container: Any, attempt_id: str) -> McpInstanceState:
    container = _json_object(container)
    config = _json_object(container.get("Config"))
    labels = _json_object(config.get("Labels"))
    if labels.get(ATTEMPT_LABEL) != attempt_id:
        return McpInstanceState("absent", detail="container of another attempt")
    state = _json_object(container.get("State"))
    if not state.get("Running"):
        return McpInstanceState("exited", detail=f"exit code {state.get('ExitCode')}")
    return McpInstanceState("running", address=_published_address(container))


def _no_session_worker(cfg: SandboxConfig) -> WorkerSpec:
    raise RuntimeError(f"the MCP runtime starts no session ({cfg.session_id})")


class InlineMcpRuntime(InlineHostRuntime):
    """The inline host runtime, starting MCP instances instead of sessions."""

    def __init__(
        self,
        podman: PodmanRunner = default_podman_runner,
        session_root: Path = SESSION_DIR_ROOT,
    ) -> None:
        super().__init__(
            None, _no_session_worker, podman=podman, session_root=session_root
        )

    def launch_mcp(
        self, cfg: McpInstanceConfig, credentials: InstanceCredentials | None = None
    ) -> str:
        """Start one instance; returns the address podman published it on.

        ``credentials`` are the opened values of exactly ``cfg.credentials``;
        an instance is never started with fewer or more. A leftover of an
        earlier attempt of the same job goes first. Any failure removes what
        was made and raises :class:`McpLaunchError`."""
        held = credentials.keys if credentials is not None else ()
        if sorted(held) != sorted(cfg.credentials):
            raise McpLaunchError(
                CREDENTIAL_UNAVAILABLE,
                f"server {cfg.server_name!r} starts with the credentials "
                f"{sorted(cfg.credentials)}; {sorted(held)} were opened",
            )
        self._require_podman()
        with _job_lock(cfg.instance_id):
            return self._launch(cfg, credentials)

    def _launch(
        self, cfg: McpInstanceConfig, credentials: InstanceCredentials | None
    ) -> str:
        try:
            self.teardown_mcp(cfg.instance_id)
            self._run_ok("network", "network", "create", "--internal", _name(cfg))
            if cfg.egress:
                self._start_proxy(cfg)
            self._start_instance(cfg, credentials)
            return self._launched_address(cfg)
        except _LAUNCH_ERRORS as exc:
            left = self._undo(cfg.instance_id)
            raise McpLaunchError(LAUNCH_FAILED, f"{str(exc)[:200]}{left}") from exc

    def mcp_state(self, instance_id: str, attempt_id: str) -> McpInstanceState:
        """The instance of ``attempt_id``, read from podman every time."""
        try:
            proc = self._podman("inspect", "--type", "container", f"mcp-{instance_id}")
            if proc.returncode != 0:
                gone = "no such" in (proc.stderr or "").lower()
                return McpInstanceState("absent" if gone else "unknown")
            return _state_of(json.loads(proc.stdout)[0], attempt_id)
        except (OSError, subprocess.SubprocessError, *_BAD_ANSWER):
            return McpInstanceState("unknown")

    def mcp_attempts(self) -> set[str]:
        """The attempts that own a container on this host, running or not."""
        try:
            proc = self._podman(
                *("ps", "-a", "--filter", f"label={ATTEMPT_LABEL}"),
                *("--format", "json"),
            )
            proc.check_returncode()
            rows = json.loads(proc.stdout or "[]") or []
            return {str(row["Labels"][ATTEMPT_LABEL]) for row in rows}
        except (OSError, subprocess.SubprocessError, *_BAD_ANSWER) as exc:
            raise McpLaunchError(
                EXECUTOR_UNAVAILABLE, "podman does not list this server's containers"
            ) from exc

    def teardown_attempt(self, instance_id: str, attempt_id: str) -> None:
        """Remove the attempt's resources; a newer attempt's are left alone.

        Containers of two attempts of one job never exist together (a launch
        first removes everything), so the label decides for all of them."""
        with _job_lock(instance_id):
            state = self.mcp_state(instance_id, attempt_id)
            if state.status == "absent" and state.detail == "container of another attempt":
                return
            if state.status == "unknown":
                # Keep the old fail-closed behaviour when podman cannot
                # identify the instance; a healthy unrelated instance must
                # not suppress cleanup when inspection did succeed.
                attempts = self.mcp_attempts()
                if attempts and attempt_id not in attempts:
                    return
            try:
                self.teardown_mcp(instance_id)
            except _LAUNCH_ERRORS as exc:
                raise McpLaunchError(LAUNCH_FAILED, str(exc)[:200]) from exc

    def teardown_mcp(self, instance_id: str) -> None:
        """Remove the instance, its secret, proxy, network and files (idempotent)."""
        if not _INSTANCE_ID.fullmatch(instance_id):
            raise McpLaunchError(LAUNCH_FAILED, f"bad instance id {instance_id!r}")
        name = f"mcp-{instance_id}"
        self._delete_all(
            name,
            (
                # First, and whatever becomes of the container.
                ("secret", ("secret", "rm", _secret_name(instance_id))),
                ("container", ("rm", "-f", "-t", "2", name)),
                ("proxy", ("rm", "-f", "-t", "2", f"mcp-egress-{instance_id}")),
                ("network", ("network", "rm", name)),
            ),
        )
        self._remove_session_dir(name)

    # ── steps ─────────────────────────────────────────────────────────

    def _undo(self, instance_id: str) -> str:
        """Tear down after a failed start; what is left over, for the reason."""
        try:
            self.teardown_mcp(instance_id)
        except TeardownError as exc:
            return f" (not removed: {', '.join(exc.resources)})"
        return ""

    def _require_podman(self) -> None:
        try:
            answered = self._podman("version").returncode == 0
        except (OSError, subprocess.SubprocessError):
            answered = False
        if not answered:
            raise McpLaunchError(
                EXECUTOR_UNAVAILABLE, "podman does not answer on this server"
            )

    def _start_instance(
        self, cfg: McpInstanceConfig, credentials: InstanceCredentials | None
    ) -> None:
        """Run the container; its credentials are in podman's store only
        while podman creates it."""
        if credentials is None or not cfg.credentials:
            self._run_ok("instance", *instance_run_args(cfg))
            return
        self._create_secret(cfg.instance_id, credentials)
        try:
            self._run_ok("instance", *instance_run_args(cfg))
        finally:
            removal = ("secret", "rm", _secret_name(cfg.instance_id))
            self._delete_all(_name(cfg), (("secret", removal),))

    def _create_secret(
        self, instance_id: str, credentials: InstanceCredentials
    ) -> None:
        """The values go to podman on stdin. What podman answers is not
        repeated: an error text must not be able to carry a value."""
        proc = self._podman(
            *("secret", "create", _secret_name(instance_id), "-"),
            input_text=credentials.payload(),
        )
        if proc.returncode != 0:
            raise ProvisionStepError(
                "secret",
                f"podman did not store the credentials (exit {proc.returncode})",
            )

    def _start_proxy(self, cfg: McpInstanceConfig) -> None:
        """The session squid with the manifest's domains as its allowlist."""
        conf_dir = self._root / _name(cfg)
        conf_dir.mkdir(parents=True, mode=0o700, exist_ok=True)
        rules = SandboxConfig(
            session_id=cfg.instance_id,
            owner="",
            source_ids=(),
            default_source_id="",
            subnet="",
            infer_host="",
            web_policy="allowlist",
            web_allow_domains=cfg.egress,
        )
        (conf_dir / "squid.conf").write_text(render_squid_conf(rules))
        (conf_dir / "squid-allow.txt").write_text(render_allowlist_file(cfg.egress))
        self._run_ok(
            "egress-proxy",
            *("run", "-d", "--pull", "never"),
            *("--name", f"mcp-egress-{cfg.instance_id}"),
            *("--label", f"{ATTEMPT_LABEL}={cfg.attempt_id}"),
            *("--network", f"{_name(cfg)}:alias=egress", "--network", "egress-net"),
            *squid_run_args(conf_dir, cfg.proxy_image, allowlist=True),
        )

    def _launched_address(self, cfg: McpInstanceConfig) -> str:
        state = self.mcp_state(cfg.instance_id, cfg.attempt_id)
        if not state.address:
            raise ProvisionStepError(
                "address", f"instance is {state.status} {state.detail}".strip()
            )
        return state.address


def _name(cfg: McpInstanceConfig) -> str:
    return f"mcp-{cfg.instance_id}"


def _secret_name(instance_id: str) -> str:
    return f"mcp-{instance_id}-credentials"


__all__ = [
    "CREDENTIALS_PATH",
    "CREDENTIAL_UNAVAILABLE",
    "EXECUTOR_UNAVAILABLE",
    "LAUNCH_FAILED",
    "MANIFEST_REFUSED",
    "InlineMcpRuntime",
    "McpHostSettings",
    "McpInstanceConfig",
    "McpInstanceState",
    "McpLaunchError",
    "instance_config",
    "instance_run_args",
]
