"""SH-M2 (ADR-098 D-10): the front-end start executor of ``MCP_SERVER`` jobs.

Podman is a fake that keeps containers in memory; health checks go to a real
HTTP server on loopback, because the address rule is what is tested: only the
address the launcher recorded may be probed, never one a project can name.
"""

from __future__ import annotations

import asyncio
import json
import os
import socket
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from aiohttp import ClientSession, web
from umrs.hosts import janitor
from umrs.hosts.mcp_launch import (
    InlineMcpRuntime,
    McpHostSettings,
    McpInstanceConfig,
    McpInstanceState,
    McpLaunchError,
    instance_config,
    instance_run_args,
)
from umrs.jobs import adapters, mcp_executor
from umrs.jobs import mcp_server as lane
from umrs.jobs.mcp_executor import InstanceSlots, McpFrontExecutor
from umrs.jobs.models import AttemptStatus, JobType
from umrs.shared import project_data_class

IMAGE = "registry.example.org/mcp-trusted@sha256:" + "a" * 64
PROXY = "registry.example.org/squid@sha256:" + "b" * 64


class FakePodman:
    """Keeps containers, networks and secrets; publishes instances on ``port``.

    A secret is what ``secret create`` got on stdin. A container keeps a copy
    of the secrets it mounts (``mounted``), as podman does, and shows its
    environment and secret names, never a secret's content, to ``inspect``."""

    def __init__(self, port: int = 41231, fail: str = "", on_run=None) -> None:
        self.port, self.fail, self.on_run = port, fail, on_run
        self.calls: list[tuple[str, ...]] = []
        self.containers: dict[str, dict] = {}
        self.networks: set[str] = set()
        self.secrets: dict[str, str] = {}
        self.mounted: dict[str, dict[str, str]] = {}
        self._stdin = ""

    def __call__(self, *args: str, **kwargs):
        self.calls.append(args)
        self._stdin = kwargs.get("input_text") or ""
        if self.fail and self.fail in args:
            return self._answer(125, "", f"boom {self.fail}")
        handler = getattr(self, f"_{args[0]}", None)
        return handler(args) if handler else self._answer()

    @staticmethod
    def _answer(code: int = 0, out: str = "", err: str = ""):
        return subprocess.CompletedProcess((), code, out, err)

    def _network(self, args):
        if args[1] == "create":
            self.networks.add(args[-1])
        elif args[-1] not in self.networks:
            return self._answer(1, "", "no such network")
        else:
            self.networks.discard(args[-1])
        return self._answer()

    def _secret(self, args):
        if args[1] == "create" and args[2] in self.secrets:
            return self._answer(125, "", "secret name in use")
        if args[1] == "create":
            self.secrets[args[2]] = self._stdin
        elif self.secrets.pop(args[-1], None) is None:
            return self._answer(1, "", "no such secret")
        return self._answer()

    def _run(self, args):
        labels = dict(a.split("=", 1) for a in _args_after(args, "--label"))
        name = args[args.index("--name") + 1]
        wanted = [a.split(",", 1)[0] for a in _args_after(args, "--secret")]
        if missing := [secret for secret in wanted if secret not in self.secrets]:
            return self._answer(125, "", f"no such secret {missing}")
        self.mounted[name] = {secret: self.secrets[secret] for secret in wanted}
        self.containers[name] = {
            "Config": {"Labels": labels, "Env": _args_after(args, "--env"), "Secrets": wanted},
            "State": {"Running": True, "ExitCode": 0},
            "NetworkSettings": {
                "Ports": {"8000/tcp": [{"HostIp": "127.0.0.1", "HostPort": str(self.port)}]}
            },
        }
        if self.on_run:
            self.on_run()
        return self._answer(out="cid\n")

    def _ps(self, _args):
        labels = [c["Config"]["Labels"] for c in list(self.containers.values())]
        return self._answer(out=json.dumps([{"Labels": found} for found in labels if found]))

    def _rm(self, args):
        if self.containers.pop(args[-1], None) is None:
            return self._answer(1, "", "no such container")
        self.mounted.pop(args[-1], None)
        return self._answer()

    def _inspect(self, args):
        found = self.containers.get(args[-1])
        if found is None:
            return self._answer(125, "", "Error: no such container")
        return self._answer(out=json.dumps([found]))


def _manifest(name: str = "docs", **caps) -> dict:
    return {"name": name, "version": "1.0.0", "tools": ["search"], "capabilities": caps}


@pytest.fixture
def site(tmp_path):
    """``site(manifest)`` writes the site's manifest; returns the settings."""

    def write(manifest: dict | str, *, name: str = "docs", **over) -> McpHostSettings:
        folder = tmp_path / "manifests" / name
        folder.mkdir(parents=True, exist_ok=True)
        text = manifest if isinstance(manifest, str) else json.dumps(manifest)
        (folder / "hatch.json").write_text(text)
        base = {"image": IMAGE, "proxy_image": PROXY, "manifests": str(tmp_path / "manifests")}
        return McpHostSettings(**{**base, **over})

    return write


def _config(settings: McpHostSettings, name: str = "docs") -> McpInstanceConfig:
    return instance_config(settings, job_id="job-1", attempt_id="att-1", server_name=name)


def _row(**over):
    base = {
        "server_id": "mcp-1",
        "name": "docs",
        "url": "https://mcp.example.org",
        "project_id": "p",
        "placement": "frontend",
        "metadata": {},
    }
    return SimpleNamespace(**{**base, **over})


class _Registry:
    def __init__(self, row) -> None:
        self.row = row

    def get_server(self, _server_id):
        return self.row

    def get_server_by_name(self, _name, **_kwargs):
        return self.row


def _job(job_id: str = "job-1", project: str = "p", **spec):
    return SimpleNamespace(
        job_id=job_id,
        user_id="u",
        project_id=project,
        job_type=JobType.MCP_SERVER,
        spec={"server_id": "mcp-1", "project_id": project, **spec},
    )


def _attempt(ref: str = "", age_s: float = 0, attempt_id: str = "att-1"):
    started = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(seconds=age_s)
    return SimpleNamespace(attempt_id=attempt_id, metrics={}, backend_ref=ref, started_at=started)


def _args_after(argv: tuple[str, ...], flag: str) -> list[str]:
    return [argv[i + 1] for i, arg in enumerate(argv) if arg == flag]


# ── off by default ──────────────────────────────────────────────────────────


async def test_without_an_image_a_frontend_start_is_unavailable(tmp_path) -> None:
    podman = FakePodman()
    executor = McpFrontExecutor(None, McpHostSettings(), InlineMcpRuntime(podman, tmp_path))
    backend = lane.McpServerBackend(registry=_Registry(_row()), executor=lambda: executor)
    with pytest.raises(RuntimeError, match=r"^mcp\.executor_unavailable: no MCP image"):
        await backend.submit_job(_job(), _attempt())
    assert podman.calls == []


async def test_a_server_placed_elsewhere_is_only_accounted_for() -> None:
    backend = lane.McpServerBackend(
        registry=_Registry(_row(placement="local")), executor=lambda: pytest.fail("launched")
    )
    assert await backend.submit_job(_job(), _attempt()) == "mcp_server|id=mcp-1"


def test_the_inline_host_offers_the_mcp_role_only_when_configured(monkeypatch, site) -> None:
    monkeypatch.setattr(janitor, "_site_extra", lambda: {})
    assert janitor.inline_roles() == ("session",)
    settings = site(_manifest())
    block = {"image": settings.image, "manifests": settings.manifests}
    monkeypatch.setattr(janitor, "_site_extra", lambda: {"hosts": {"mcp": block}})
    assert janitor.inline_roles() == ("session", "mcp")


# ── the manifest is checked before anything runs ───────────────────────────


@pytest.mark.parametrize(
    ("manifest", "name", "over", "code"),
    [
        ("{not json", "docs", {}, "mcp.manifest_refused"),
        ({"name": "docs"}, "docs", {}, "mcp.manifest_refused"),
        (_manifest("other"), "docs", {}, "mcp.manifest_refused"),
        (_manifest(), "absent", {}, "mcp.manifest_refused"),
        (_manifest(), "../docs", {}, "mcp.manifest_refused"),
        (_manifest(requires=["site-cert"]), "docs", {}, "mcp.manifest_refused"),
        (_manifest(requires=["credential:token", "site-cert"]), "docs", {}, "mcp.manifest_refused"),
        (_manifest(requires=["credential:../token"]), "docs", {}, "mcp.manifest_refused"),
        (_manifest(filesystem={"readonly": ["/data/../etc"]}), "docs", {}, "mcp.manifest_refused"),
        (_manifest(filesystem={"readonly": ["/a:/etc"]}), "docs", {}, "mcp.manifest_refused"),
        (_manifest(network={"outbound": ["*"]}), "docs", {}, "mcp.manifest_refused"),
        (
            _manifest(network={"outbound": ["api.example.org"]}),
            "docs",
            {"proxy_image": ""},
            "mcp.executor_unavailable",
        ),
        (_manifest(), "docs", {"image": "mcp-trusted:latest"}, "mcp.executor_unavailable"),
    ],
)
def test_a_bad_manifest_or_image_is_refused(site, manifest, name, over, code) -> None:
    with pytest.raises(McpLaunchError) as refused:
        _config(site(manifest, **over), name)
    assert refused.value.code == code


def test_duplicate_readonly_mount_destinations_are_refused(
    site, tmp_path, monkeypatch
) -> None:
    manifest = _manifest(
        requires=["credential:token"],
        filesystem={"readonly": ["/data/manuals", "/data/manuals"]},
        network={"outbound": ["api.example.org"]},
    )
    podman = FakePodman()
    executor = McpFrontExecutor(
        None, site(manifest), InlineMcpRuntime(podman, tmp_path)
    )
    monkeypatch.setattr(
        executor, "_admit", lambda _cfg: pytest.fail("instance admission was attempted")
    )
    monkeypatch.setattr(
        executor, "_opened", lambda *_args: pytest.fail("credentials were opened")
    )

    with pytest.raises(McpLaunchError) as refused:
        executor.start(_job(), _attempt(), "docs")

    assert refused.value.code == "mcp.manifest_refused"
    assert podman.calls == []


@pytest.fixture
def declared_runs(site, tmp_path):
    """The ``podman run`` argv per container of a server that declares both."""
    podman = FakePodman()
    network, filesystem = {"outbound": ["api.example.org"]}, {"readonly": ["/data/manuals"]}
    settings = site(_manifest(network=network, filesystem=filesystem))
    address = InlineMcpRuntime(podman, tmp_path / "run").launch_mcp(_config(settings))
    assert address == "127.0.0.1:41231"
    assert ("network", "create", "--internal", "mcp-job-1") in podman.calls
    return {_args_after(c, "--name")[0]: c for c in podman.calls if c[0] == "run"}


def test_an_instance_gets_exactly_the_declared_mounts(declared_runs) -> None:
    instance = declared_runs["mcp-job-1"]
    assert _args_after(instance, "-v") == ["/data/manuals:/data/manuals:ro"]
    assert _args_after(instance, "--network") == ["mcp-job-1"]
    assert _args_after(instance, "--publish") == ["127.0.0.1::8000"]
    assert {"--read-only", "--memory", "--cpus", "--pids-limit"} <= set(instance)
    assert instance[-1] == IMAGE


def test_mcp_instance_container_has_a_read_only_root_and_pid_limit() -> None:
    cfg = McpInstanceConfig(
        instance_id="job-1",
        attempt_id="att-1",
        server_name="docs",
        image=IMAGE,
        egress=(),
        readonly_mounts=("/data/manuals",),
        proxy_image=PROXY,
        credentials=("token",),
    )

    instance = instance_run_args(cfg)

    assert "--read-only" in instance
    assert _args_after(instance, "--security-opt") == ["no-new-privileges"]
    assert _args_after(instance, "--cap-drop") == ["ALL"]
    assert _args_after(instance, "--tmpfs") == ["/tmp:size=1g", "/run:size=64m"]
    assert _args_after(instance, "--pids-limit") == ["512"]
    assert _args_after(instance, "-v") == ["/data/manuals:/data/manuals:ro"]
    assert _args_after(instance, "--secret") == [
        "mcp-job-1-credentials,type=mount,target=/run/secrets/mcp-credentials,"
        "mode=0444"
    ]
    assert instance[-1] == IMAGE


def test_mcp_instance_container_bounds_file_descriptors() -> None:
    cfg = McpInstanceConfig(
        instance_id="job-1",
        attempt_id="att-1",
        server_name="docs",
        image=IMAGE,
        egress=("api.example.org",),
        credentials=("token",),
    )

    instance = instance_run_args(cfg)

    assert _args_after(instance, "--ulimit") == ["nofile=1024:1024"]
    assert _args_after(instance, "--pids-limit") == ["512"]
    assert _args_after(instance, "--memory") == ["2g"]
    assert _args_after(instance, "--cpus") == ["1"]


def test_the_proxy_allows_exactly_the_declared_domains(declared_runs, tmp_path) -> None:
    allowed = tmp_path / "run" / "mcp-job-1" / "squid-allow.txt"
    assert allowed.read_text() == "api.example.org\n"
    proxy = declared_runs["mcp-egress-job-1"]
    assert proxy[-1] == PROXY
    assert _args_after(proxy, "--label") == ["umrs.mcp.attempt=att-1"]  # found by the sweep


def test_no_declared_egress_means_no_proxy(site, tmp_path) -> None:
    podman = FakePodman()
    InlineMcpRuntime(podman, tmp_path).launch_mcp(_config(site(_manifest())))
    run = [c for c in podman.calls if c[0] == "run"]
    assert len(run) == 1
    assert not [arg for arg in run[0] if "PROXY" in arg or arg == "-v"]


def test_a_failed_launch_is_named_and_leaves_nothing(site, tmp_path) -> None:
    podman = FakePodman(fail="run")
    with pytest.raises(McpLaunchError, match=r"^mcp\.launch_failed: instance: boom run"):
        InlineMcpRuntime(podman, tmp_path).launch_mcp(_config(site(_manifest())))
    assert not podman.containers and not podman.networks


def test_a_server_without_podman_is_unavailable(site, tmp_path) -> None:
    def no_podman(*_args, **_kwargs):
        raise FileNotFoundError("podman")

    with pytest.raises(McpLaunchError, match=r"^mcp\.executor_unavailable: podman"):
        InlineMcpRuntime(no_podman, tmp_path).launch_mcp(_config(site(_manifest())))


def test_an_address_other_than_loopback_is_not_recorded(site, tmp_path) -> None:
    podman = FakePodman()
    runtime = InlineMcpRuntime(podman, tmp_path)
    runtime.launch_mcp(_config(site(_manifest())))
    ports = podman.containers["mcp-job-1"]["NetworkSettings"]["Ports"]
    ports["8000/tcp"][0]["HostIp"] = "10.0.0.5"
    assert runtime.mcp_state("job-1", "att-1") == McpInstanceState("running")


@pytest.mark.parametrize("port", [65536, 70000, "１２３４"])
def test_published_address_rejects_out_of_range_and_non_ascii_ports(
    site, tmp_path, port
) -> None:
    podman = FakePodman(port=port)
    runtime = InlineMcpRuntime(podman, tmp_path)

    with pytest.raises(McpLaunchError) as raised:
        runtime.launch_mcp(_config(site(_manifest())))

    assert raised.value.code == "mcp.launch_failed"
    assert "address" in str(raised.value)
    assert not podman.containers and not podman.networks


def test_published_address_accepts_upper_tcp_port_boundary(site, tmp_path) -> None:
    podman = FakePodman(port=65535)
    runtime = InlineMcpRuntime(podman, tmp_path)

    address = runtime.launch_mcp(_config(site(_manifest())))

    assert address == "127.0.0.1:65535"
    assert f"http://{address}" == "http://127.0.0.1:65535"


@pytest.mark.parametrize(
    "container",
    [
        [],
        {"Config": []},
        {
            "Config": {"Labels": {"umrs.mcp.attempt": "att-1"}},
            "State": {"Running": True, "ExitCode": 0},
            "NetworkSettings": [],
        },
    ],
    ids=["container", "config", "network-settings"],
)
def test_malformed_container_inspection_is_unknown(site, tmp_path, container) -> None:
    podman = FakePodman()
    runtime = InlineMcpRuntime(podman, tmp_path)
    runtime.launch_mcp(_config(site(_manifest())))
    assert runtime.mcp_state("job-1", "att-1") == McpInstanceState(
        "running", address="127.0.0.1:41231"
    )

    podman.containers["mcp-job-1"] = container

    assert runtime.mcp_state("job-1", "att-1") == McpInstanceState("unknown")


# ── the address rule ───────────────────────────────────────────────────────


@asynccontextmanager
async def _loopback(redirect: bool = False, status: int = 200):
    """A loopback server; yields (port, the paths it was asked for)."""
    hits: list[str] = []

    async def handler(request: web.Request) -> web.Response:
        hits.append(request.path)
        if redirect and request.path == "/health":
            raise web.HTTPFound(location="/secret")
        return web.json_response({"status": "ok"}, status=status)

    app = web.Application()
    app.router.add_route("*", "/{tail:.*}", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    await web.SockSite(runner, sock).start()
    try:
        yield sock.getsockname()[1], hits
    finally:
        await runner.cleanup()


def _launched(site, tmp_path, port: int):
    """A launched instance: (podman, checker factory by registry row)."""
    podman = FakePodman(port=port)
    settings = site(_manifest())
    runtime = InlineMcpRuntime(podman, tmp_path / "run")
    runtime.launch_mcp(_config(settings))
    executor = McpFrontExecutor(None, settings, runtime)

    def checker(row=None):
        return lane.McpServerStatusChecker(_Registry(row or _row()), executor=lambda: executor)

    return podman, checker


async def test_the_recorded_address_of_a_started_instance_is_probed(site, tmp_path) -> None:
    async with _loopback() as (port, hits):
        _podman, checker = _launched(site, tmp_path, port)
        ref = f"mcp_server|id=mcp-1|instance=127.0.0.1:{port}"
        result = await checker().check_status(_attempt(ref), _job())
    assert (result.status, hits) == ("running", ["/health"])


async def test_the_same_address_registered_by_a_user_is_refused(site, tmp_path) -> None:
    """The address is live and launched by us; naming it in a row, in its
    metadata or in the job spec still opens nothing."""
    async with _loopback() as (port, hits):
        _podman, checker = _launched(site, tmp_path, port)
        address = f"127.0.0.1:{port}"
        row = _row(url=f"http://{address}", metadata={"instance": address, "address": address})
        job = _job(instance=address, address=address)
        result = await checker(row).check_status(_attempt("mcp_server|id=mcp-1"), job)
    assert (result.status, hits) == ("failed", [])
    assert "blocked address" in result.exit_reason


async def test_a_ref_that_podman_does_not_confirm_is_not_probed(site, tmp_path) -> None:
    async with _loopback() as (port, hits):
        podman, checker = _launched(site, tmp_path, port + 1 if port < 65535 else 1)
        ref = f"mcp_server|id=mcp-1|instance=127.0.0.1:{port}"
        other = await checker().check_status(_attempt(ref, attempt_id="att-2"), _job())
        assert list(podman.containers) == ["mcp-job-1"]  # not att-2's to remove
        moved = await checker().check_status(_attempt(ref), _job())
    assert other.exit_reason == "mcp.instance_absent: container of another attempt"
    assert moved.exit_reason.startswith("mcp.instance_address_changed")
    assert hits == [] and not podman.containers


async def test_a_redirect_from_an_instance_is_not_followed(site, tmp_path) -> None:
    async with _loopback(redirect=True) as (port, hits):
        _podman, checker = _launched(site, tmp_path, port)
        ref = f"mcp_server|id=mcp-1|instance=127.0.0.1:{port}"
        await checker().check_status(_attempt(ref), _job())
    assert hits == ["/health"]


@pytest.mark.parametrize(
    ("status", "healthy"),
    [(200, True), (299, True), (302, False), (404, False), (500, False)],
)
@pytest.mark.asyncio
async def test_health_endpoint_requires_a_success_status(status: int, healthy: bool) -> None:
    async with (
        _loopback(redirect=status == 302, status=status) as (port, hits),
        ClientSession() as session,
    ):
        result = await mcp_executor.get_health(session, f"http://127.0.0.1:{port}")
    assert result == (healthy, f"http {status}")
    assert hits == ["/health"]


async def test_a_registered_name_that_rebinds_to_loopback_is_refused(monkeypatch) -> None:
    """First DNS answer public, second one loopback: the connection is refused."""
    monkeypatch.delenv("MCP_URL_ALLOWLIST", raising=False)
    answers = iter(["93.184.216.34"])

    def rebinding(_host, port, *_args, **_kwargs):
        address = next(answers, "127.0.0.1")
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, int(port or 0)))]

    async with _loopback() as (port, hits):
        monkeypatch.setattr(socket, "getaddrinfo", rebinding)
        ok, _detail = await lane._probe_server(f"http://rebind.example.org:{port}")
    assert (ok, hits) == (False, [])


# ── the end of an instance ─────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("age_s", "status"), [(0, "running"), (mcp_executor.START_GRACE.total_seconds() + 5, "failed")]
)
async def test_an_unanswering_instance_fails_after_the_grace(site, tmp_path, age_s, status) -> None:
    with socket.socket() as closed:
        closed.bind(("127.0.0.1", 0))  # bound, not listening: refused
        port = closed.getsockname()[1]
        _podman, checker = _launched(site, tmp_path, port)
        ref = f"mcp_server|id=mcp-1|instance=127.0.0.1:{port}"
        result = await checker().check_status(_attempt(ref, age_s), _job())
    assert result.status == status


async def test_a_future_attempt_start_time_does_not_extend_health_grace(site, tmp_path) -> None:
    with socket.socket() as closed:
        closed.bind(("127.0.0.1", 0))  # bound, not listening: refused
        port = closed.getsockname()[1]
        podman, checker = _launched(site, tmp_path, port)
        ref = f"mcp_server|id=mcp-1|instance=127.0.0.1:{port}"
        result = await checker().check_status(_attempt(ref, age_s=-5), _job())
    assert result.status == "failed"
    assert result.exit_reason.startswith("mcp.instance_unhealthy:")
    assert not podman.containers


@pytest.mark.asyncio
async def test_an_attempt_without_a_start_time_does_not_get_unbounded_health_grace(
    site, tmp_path
) -> None:
    with socket.socket() as closed:
        closed.bind(("127.0.0.1", 0))  # bound, not listening: refused
        port = closed.getsockname()[1]
        podman, checker = _launched(site, tmp_path, port)
        ref = f"mcp_server|id=mcp-1|instance=127.0.0.1:{port}"
        attempt = _attempt(ref)
        attempt.started_at = None
        result = await checker().check_status(attempt, _job())
    assert result.status == "failed"
    assert result.exit_reason.startswith("mcp.instance_unhealthy:")
    assert not podman.containers


async def test_a_dead_instance_is_a_named_failure(site, tmp_path) -> None:
    podman, checker = _launched(site, tmp_path, 41231)
    ref = "mcp_server|id=mcp-1|instance=127.0.0.1:41231"
    podman.containers["mcp-job-1"]["State"] = {"Running": False, "ExitCode": 137}
    exited = await checker().check_status(_attempt(ref), _job())
    assert exited.exit_reason == "mcp.instance_exited: exit code 137"
    podman.fail = "inspect"
    assert (await checker().check_status(_attempt(ref), _job())).status == "unknown"


async def test_a_failure_waits_until_the_container_is_gone(site, tmp_path) -> None:
    """A requeued job frees its slot, so a failed attempt may leave nothing."""
    podman, checker = _launched(site, tmp_path, 41231)
    ref = "mcp_server|id=mcp-1|instance=127.0.0.1:1"
    podman.fail = "rm"
    assert (await checker().check_status(_attempt(ref), _job())).status == "unknown"
    podman.fail = ""
    assert (await checker().check_status(_attempt(ref), _job())).status == "failed"
    assert not podman.containers


# ── the registry ───────────────────────────────────────────────────────────


async def test_a_checker_built_before_the_registry_checks_an_instance(
    site, tmp_path, monkeypatch
) -> None:
    """The server builds the lane before the sidecar installs the registry."""
    monkeypatch.setattr(adapters, "_MCP_REGISTRY", None)
    async with _loopback() as (port, _hits):
        checker = _built_lane(monkeypatch, _launched(site, tmp_path, port)[1])["checker"]
        attempt = _attempt(f"mcp_server|id=mcp-1|instance=127.0.0.1:{port}")
        assert (await checker.check_status(attempt, _job())).status == "unknown"
        adapters.set_mcp_registry(_Registry(_row()))
        assert (await checker.check_status(attempt, _job())).status == "running"


def _built_lane(monkeypatch, checker_factory=None) -> dict:
    from umrs.jobs.store import unregister_process_job_terminal_listener

    services = lane.build_mcp_server_services(adapters._mcp_registry_factory())
    unregister_process_job_terminal_listener(mcp_executor.end_instance)
    if checker_factory is not None:
        executor = checker_factory()._executor_factory
        monkeypatch.setattr(services["checker"], "_executor_factory", executor)
    return services


async def test_a_start_right_after_boot_waits_for_the_registry(monkeypatch) -> None:
    monkeypatch.setattr(adapters, "_MCP_REGISTRY", None)
    monkeypatch.setattr(lane, "_boot_deadline", lambda: time.monotonic() + 10)
    backend = _built_lane(monkeypatch)["backend"]
    row = _row(placement="local")
    asyncio.get_running_loop().call_later(0.3, adapters.set_mcp_registry, _Registry(row))
    assert await backend.submit_job(_job(), _attempt()) == "mcp_server|id=mcp-1"


async def test_a_start_without_a_registry_ends_after_the_boot_wait(monkeypatch) -> None:
    monkeypatch.setattr(adapters, "_MCP_REGISTRY", None)
    monkeypatch.setattr(lane, "_boot_deadline", lambda: 0.0)
    backend = _built_lane(monkeypatch)["backend"]
    assert await backend.submit_job(_job(), _attempt()) == "mcp_server|degraded=no_registry"


class _BrokenRegistry:
    def get_server(self, _server_id):
        raise RuntimeError("connection pool exhausted")


async def test_a_registry_that_does_not_answer_keeps_the_instance(site, tmp_path) -> None:
    podman, checker = _launched(site, tmp_path, 41231)
    broken = checker()
    broken._registry_factory = _BrokenRegistry()
    ref = "mcp_server|id=mcp-1|instance=127.0.0.1:41231"
    assert (await broken.check_status(_attempt(ref), _job())).status == "unknown"
    assert list(podman.containers) == ["mcp-job-1"]


async def test_a_server_that_left_the_registry_loses_its_instance(site, tmp_path) -> None:
    podman, checker = _launched(site, tmp_path, 41231)
    ref = "mcp_server|id=mcp-1|instance=127.0.0.1:41231"
    gone = await checker(_row(project_id="other")).check_status(_attempt(ref), _job())
    assert (gone.status, podman.containers) == ("failed", {})


# ── with the job store (Postgres) ──────────────────────────────────────────


def _db_url() -> str | None:
    env = os.environ
    if env.get("UMRS_TEST_DB_URL") or not env.get("POSTGRES_HOST"):
        return env.get("UMRS_TEST_DB_URL")
    login = f"{env.get('POSTGRES_USER', 'test')}:{env.get('POSTGRES_PASSWORD', 'test')}"
    where = f"{env['POSTGRES_HOST']}:{env.get('POSTGRES_PORT', '5432')}"
    return f"postgresql://{login}@{where}/{env.get('POSTGRES_DB', 'umrs_test')}"


_needs_pg = pytest.mark.skipif(_db_url() is None, reason="no CI-shape Postgres")


@pytest.fixture
def store(monkeypatch):
    from psycopg2.pool import ThreadedConnectionPool
    from umrs.jobs.store import JobStore

    monkeypatch.setenv("UMRS_HOSTS_ENABLED", "false")  # this process's host only
    pool = ThreadedConnectionPool(1, 12, _db_url())
    yield JobStore(pool, f"inst-{uuid.uuid4().hex[:8]}", site_name="site-a")
    pool.closeall()


def _new_attempt(store, project: str, max_attempts: int = 2):
    job_id = store.create_job(
        project_id=project,
        user_id="u",
        job_type=JobType.MCP_SERVER,
        spec={"server_id": "mcp-1", "project_id": project, "n": uuid.uuid4().hex},
        max_attempts=max_attempts,
    )
    store.enqueue_job(job_id)
    attempt_id = store.create_attempt(job_id, "mcp_server")
    return store.get_job(job_id), store.get_attempt(attempt_id)


def _project() -> str:
    return f"proj-{uuid.uuid4().hex[:8]}"


def _claims(store, project: str, count: int, limit: int) -> list[bool]:
    """``count`` starts at once; which ones got a slot."""
    slots = InstanceSlots(store.db_pool, "site-a")
    attempts = [_new_attempt(store, project)[1].attempt_id for _ in range(count)]

    def claim(attempt_id: str) -> bool:
        try:
            slots.claim(attempt_id, project, limit)
        except McpLaunchError as exc:
            assert exc.code == "mcp.max_instances_exceeded"
            return False
        return True

    with ThreadPoolExecutor(count) as workers:
        return list(workers.map(claim, attempts))


@_needs_pg
def test_parallel_starts_never_pass_max_instances(store) -> None:
    project = _project()
    assert sum(_claims(store, project, 8, limit=3)) == 3
    assert sum(_claims(store, project, 2, limit=3)) == 0
    assert sum(_claims(store, _project(), 2, limit=3)) == 2  # another project's cap


@_needs_pg
def test_an_ended_attempt_frees_its_slot(store) -> None:
    project = _project()
    job, attempt = _new_attempt(store, project)
    slots = InstanceSlots(store.db_pool, "site-a")
    slots.claim(attempt.attempt_id, project, 1)
    store.cancel_job(job.job_id)
    slots.claim(_new_attempt(store, project)[1].attempt_id, project, 1)
    with pytest.raises(McpLaunchError, match=r"^mcp\.cancelled"):
        slots.claim(attempt.attempt_id, project, None)


@_needs_pg
@pytest.mark.parametrize("max_attempts", [1, 2])
def test_a_restart_during_a_launch_frees_the_slot(store, max_attempts) -> None:
    """Boot recovery ends the job and leaves its attempt CREATED."""
    from umrs.jobs.reconciler import Reconciler, ReconcileResult

    project = _project()
    job, attempt = _new_attempt(store, project, max_attempts)
    slots = InstanceSlots(store.db_pool, "site-a")
    slots.claim(attempt.attempt_id, project, 1)
    Reconciler(store)._process_stale_attempt(
        attempt.attempt_id, job.job_id, 1, "old", ReconcileResult()
    )
    slots.claim(_new_attempt(store, project)[1].attempt_id, project, 1)


def _executor(store, settings, tmp_path, podman) -> McpFrontExecutor:
    return McpFrontExecutor(store, settings, InlineMcpRuntime(podman, tmp_path / "run"))


def _capped_project(store) -> str:
    """A project whose policy allows one instance."""
    from umrs.session_policy.model import PolicyRule
    from umrs.session_policy.store import PolicyRuleStore

    project = _project()
    rule = PolicyRule("site-a", "project", project, "admin", {"mcp": {"max_instances": 1}})
    PolicyRuleStore(store.db_pool).put(rule)
    return project


@_needs_pg
def test_the_policy_cap_refuses_a_start(store, site, tmp_path) -> None:
    project = _capped_project(store)
    podman = FakePodman()
    executor = _executor(store, site(_manifest()), tmp_path, podman)
    executor.start(*_new_attempt(store, project), "docs")
    with pytest.raises(McpLaunchError, match=r"^mcp\.max_instances_exceeded: 1 of 1"):
        executor.start(*_new_attempt(store, project), "docs")
    assert len(podman.containers) == 1


@_needs_pg
def test_a_sensitive_project_needs_the_isolation_floor(store, site, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(mcp_executor, "sensitive_placement", lambda *_: (True, ""))
    monkeypatch.setattr(janitor, "_site_extra", lambda: {})
    podman = FakePodman()
    executor = _executor(store, site(_manifest()), tmp_path, podman)
    with pytest.raises(McpLaunchError, match=r"^mcp\.no_host: .*isolation"):
        executor.start(*_new_attempt(store, _project()), "docs")
    assert podman.calls == []


@_needs_pg
def test_an_unreadable_class_needs_the_isolation_floor_too(
    store, site, tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(janitor, "_site_extra", lambda: {})
    monkeypatch.setattr(project_data_class, "data_class_for_project", _no_class)
    podman = FakePodman()
    executor = _executor(store, site(_manifest()), tmp_path, podman)
    with pytest.raises(McpLaunchError, match=r"^mcp\.no_host: .*isolation.*database read failed"):
        executor.start(*_new_attempt(store, _project()), "docs")
    assert podman.calls == []


@_needs_pg
def test_an_unregistered_project_starts_on_a_default_front(
    store, site, tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(janitor, "_site_extra", lambda: {})
    podman = FakePodman()
    executor = _executor(store, site(_manifest()), tmp_path, podman)
    executor.start(*_new_attempt(store, _project()), "docs")
    assert len(podman.containers) == 1


def _no_class(_pool, project):
    raise project_data_class.DataClassUnreadable(project, "the database read failed")


@_needs_pg
def test_a_draining_front_starts_no_instance(store, site, tmp_path, monkeypatch) -> None:
    """With the hosts registry on, the registered front decides."""
    from umrs.hosts.registry import HostRegistry

    monkeypatch.setenv("UMRS_HOSTS_ENABLED", "true")
    store.site_name = f"site-{uuid.uuid4().hex[:8]}"
    registry = HostRegistry(store.db_pool, venue=store.site_name)
    registry.register("local", roles=("session", "mcp"))
    executor = _executor(store, site(_manifest()), tmp_path, FakePodman())
    assert executor.start(*_new_attempt(store, _project()), "docs") == "127.0.0.1:41231"
    registry.drain("local")
    with pytest.raises(McpLaunchError, match=r"^mcp\.no_host"):
        executor.start(*_new_attempt(store, _project()), "docs")


@_needs_pg
def test_a_cancel_during_the_launch_leaves_no_container(store, site, tmp_path) -> None:
    job, attempt = _new_attempt(store, _project())
    podman = FakePodman(on_run=lambda: store.cancel_job(job.job_id))
    executor = _executor(store, site(_manifest()), tmp_path, podman)
    with pytest.raises(McpLaunchError, match=r"^mcp\.cancelled"):
        executor.start(job, attempt, "docs")
    assert not podman.containers and not podman.networks


@pytest.fixture
def running_lane(store, site, tmp_path, monkeypatch):
    """The lane as a server wires it: (podman, submit(project) -> job)."""
    from umrs.jobs.service import set_job_service
    from umrs.jobs.store import unregister_process_job_terminal_listener

    settings, podman = site(_manifest()), FakePodman()
    block = {"image": settings.image, "manifests": settings.manifests}
    monkeypatch.setattr(janitor, "_site_extra", lambda: {"hosts": {"mcp": block}})
    monkeypatch.setattr(
        mcp_executor, "InlineMcpRuntime", lambda **_: InlineMcpRuntime(podman, tmp_path / "run")
    )
    set_job_service(SimpleNamespace(job_store=store))
    services = lane.build_mcp_server_services(_Registry(_row(project_id=None)))

    def submit(job, attempt) -> None:
        ref = asyncio.run(services["backend"].submit_job(job, attempt))
        store.mark_attempt_submitted(attempt.attempt_id, ref)

    yield podman, submit
    unregister_process_job_terminal_listener(mcp_executor.end_instance)
    mcp_executor.REAPER.stop()
    set_job_service(None)


def _wait_empty(podman: FakePodman) -> None:
    """The reaper's thread has removed everything."""
    deadline = time.monotonic() + 10
    while (podman.containers or podman.networks) and time.monotonic() < deadline:
        time.sleep(0.02)
    assert not podman.containers and not podman.networks


@_needs_pg
def test_a_cancelled_job_removes_its_instance(store, running_lane) -> None:
    podman, submit = running_lane
    job, attempt = _new_attempt(store, _project())
    submit(job, attempt)
    recorded = store.get_attempt(attempt.attempt_id).backend_ref
    assert recorded == "mcp_server|id=mcp-1|instance=127.0.0.1:41231"
    assert list(podman.containers) == [f"mcp-{job.job_id}"]
    store.cancel_job(job.job_id)
    _wait_empty(podman)


@_needs_pg
def test_ending_a_job_does_not_wait_for_podman(store, running_lane, monkeypatch) -> None:
    """Listeners run on the server's event loop."""
    podman, submit = running_lane
    job, attempt = _new_attempt(store, _project())
    submit(job, attempt)
    remove = podman._rm
    monkeypatch.setattr(podman, "_rm", lambda args: (time.sleep(1), remove(args))[1], raising=False)
    begin = time.monotonic()
    store.cancel_job(job.job_id)
    assert time.monotonic() - begin < 0.9
    _wait_empty(podman)


_CANCEL = """
import sys
from psycopg2.pool import ThreadedConnectionPool
from umrs.jobs.store import JobStore
JobStore(ThreadedConnectionPool(1, 2, sys.argv[1]), site_name="site-a").cancel_job(sys.argv[2])
"""


@_needs_pg
def test_a_cancel_from_another_process_is_swept(store, running_lane, monkeypatch) -> None:
    podman, submit = running_lane
    live, ended = _new_attempt(store, _project()), _new_attempt(store, _project())
    submit(*live)
    submit(*ended)
    podman.containers["mcp-elsewhere"] = {
        "Config": {"Labels": {"umrs.mcp.attempt": "of-another-database"}}
    }
    argv = [sys.executable, "-c", _CANCEL, _db_url(), ended[0].job_id]
    subprocess.run(argv, check=True, timeout=60)
    assert len(podman.containers) == 3
    mcp_executor.InstanceReaper._sweep()
    assert set(podman.containers) == {f"mcp-{live[0].job_id}", "mcp-elsewhere"}


def test_the_reaper_sweeps_without_being_woken(monkeypatch) -> None:
    swept = threading.Event()
    settings = McpHostSettings(image=IMAGE)
    monkeypatch.setattr(mcp_executor, "site_mcp_settings", lambda: settings)
    reaper = mcp_executor.InstanceReaper(interval_s=0.05)
    monkeypatch.setattr(reaper, "_sweep", swept.set)
    reaper.start()
    try:
        assert swept.wait(5)
    finally:
        reaper.stop()


@_needs_pg
def test_a_leftover_container_keeps_its_slot(store, running_lane) -> None:
    """A container podman would not remove still counts; then the slot is free."""
    podman, submit = running_lane
    project = _capped_project(store)
    first, attempt = _new_attempt(store, project)
    submit(first, attempt)
    podman.fail = "rm"
    store.mark_attempt_failed(attempt.attempt_id, "requeued")
    with pytest.raises(McpLaunchError, match=r"^mcp\.max_instances_exceeded: 1 of 1"):
        submit(*_new_attempt(store, project))
    podman.fail = ""
    second, attempt = _new_attempt(store, project)
    submit(second, attempt)
    assert list(podman.containers) == [f"mcp-{second.job_id}"]


@_needs_pg
def test_a_late_removal_spares_the_next_attempt(store, site, tmp_path) -> None:
    podman = FakePodman()
    executor = _executor(store, site(_manifest()), tmp_path, podman)
    job, first = _new_attempt(store, _project())
    executor.start(job, first, "docs")
    store.mark_attempt_failed(first.attempt_id, "requeued")
    second = store.get_attempt(store.create_attempt(job.job_id, "mcp_server"))
    executor.start(job, second, "docs")
    executor._runtime.teardown_attempt(job.job_id, first.attempt_id)
    assert list(podman.containers) == [f"mcp-{job.job_id}"]


@_needs_pg
def test_a_restart_is_attempt_two_with_one_container(store, running_lane) -> None:
    from umrs.jobs.reconciler import Reconciler, ReconcileResult

    podman, submit = running_lane
    job, first = _new_attempt(store, _project())
    submit(job, first)
    boot, result = Reconciler(store), ReconcileResult()
    boot._process_stale_attempt(first.attempt_id, job.job_id, 1, "old", result)
    assert result.requeued_jobs == [job.job_id]
    second = store.get_attempt(store.create_attempt(job.job_id, "mcp_server"))
    submit(job, second)
    assert (second.attempt_no, len(podman.containers)) == (2, 1)
    labels = podman.containers[f"mcp-{job.job_id}"]["Config"]["Labels"]
    assert labels == {"umrs.mcp.attempt": second.attempt_id}
    boot._process_stale_attempt(second.attempt_id, job.job_id, 2, "old", result)
    assert store.get_attempt(second.attempt_id).status == AttemptStatus.LOST
    _wait_empty(podman)
