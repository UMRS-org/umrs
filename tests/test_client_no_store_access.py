"""The client never guesses the object store's address.

Before 2026-12-26 a profile without a store address got
``http://<server>:9000``, and ``umrs login`` wrote that guess into the profile:
an upload then failed on a port the site does not publish. Hermetic: a temp
config dir, no socket, no store.
"""

from __future__ import annotations

import argparse
import io
import json
from types import SimpleNamespace

import client_umrs
import pytest
from umrs.shared import connection_profiles as cp

FRONT = "front.example"


@pytest.fixture(autouse=True)
def _config_dir(tmp_path, monkeypatch):
    _connect_info(monkeypatch, None)
    monkeypatch.setenv("UMRS_CONFIG", str(tmp_path / "cfg"))
    for name in ("URL", "HOST", "PORT"):
        monkeypatch.delenv(f"UMRS_S3_{name}", raising=False)
        monkeypatch.delenv(f"UMRS_MINIO_{name}", raising=False)
    for name in ("UMRS_PROFILE", "UMRS_SERVER_HOST", "UMRS_TUNNEL_MODE"):
        monkeypatch.delenv(name, raising=False)


def _write(host: str = FRONT, *, tunnel: bool = False, **more) -> None:
    path = cp.get_profile_path("p")
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "ssh_tunnel" if tunnel else "direct"
    path.write_text(json.dumps({"name": "p", "mode": mode, "zmq": {"host": host}, **more}))


def _store(host: str = FRONT, **more) -> str | None:
    """The address both readers of a profile give (they must agree)."""
    _write(host, **more)
    resolved = cp.resolve_connection(explicit_profile_name="p").minio_url
    assert cp.load_connection_profile("p").s3_url in (resolved, None)
    return resolved


# ── the profile loader ────────────────────────────────────────────────────


@pytest.mark.parametrize(("host", "tunnel"), [(FRONT, False), (FRONT, True), ("localhost", True)])
def test_a_remote_server_without_an_address_has_none(host, tunnel):
    assert _store(host, tunnel=tunnel) is None


def test_a_server_named_by_a_flag_has_none():
    assert cp.resolve_connection(explicit_server_ip="192.0.2.7").minio_url is None


@pytest.mark.parametrize("host", ["localhost", "127.0.0.1"])
def test_a_server_on_this_machine_keeps_port_9000(host):
    assert _store(host) == f"http://{host}:9000"


def test_an_address_in_the_profile_is_kept():
    named = {"s3_url": "https://store.example"}
    assert _store(services=named) == "https://store.example"


def test_an_ssh_forward_to_the_store_is_an_address():
    forward = {"local_port": 19000, "remote_host": "localhost", "remote_port": 9000}
    ssh = {"local_forwards": [forward]}
    assert _store(tunnel=True, ssh=ssh) == "http://127.0.0.1:19000"


def test_the_environment_is_kept(monkeypatch):
    monkeypatch.setenv("UMRS_S3_HOST", "store.example")
    assert _store() == "http://store.example:9000"


# ── the profiles the client writes ────────────────────────────────────────


def _connect_info(monkeypatch, s3_url: str | None) -> list:
    """The gateway's answer to connect-info (None: the call fails)."""
    calls: list = []

    def urlopen(request, timeout):
        calls.append(request.full_url)
        if s3_url is None:
            raise OSError("no answer")
        return io.BytesIO(json.dumps({"services": {"s3_url": s3_url}}).encode())

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    return calls


def _login(host: str, mode: str = "direct") -> dict:
    args = argparse.Namespace(host=host, mode=mode, profile_name="p", port=5555)
    _name, path = client_umrs._write_login_profile(args, "t", "https://gw.example", "alice")
    return json.loads(path.read_text())["services"]


def test_login_writes_no_guess():
    assert "minio_url" not in _login(FRONT)
    assert _login("127.0.0.1")["minio_url"] == "http://127.0.0.1:9000"


def test_login_writes_the_address_the_server_advertises(monkeypatch):
    calls = _connect_info(monkeypatch, "https://store.example")
    assert _login(FRONT)["minio_url"] == "https://store.example"
    assert calls == ["https://gw.example/gw/ops/connect-info"]
    assert cp.resolve_connection("p").minio_url == "https://store.example"


@pytest.mark.parametrize("mode", ["direct", "ssh_tunnel"])
@pytest.mark.parametrize("url", ["http://localhost:9000", "http://127.0.0.1:9000", "store", ""])
def test_login_ignores_an_address_only_the_server_can_use(monkeypatch, url, mode):
    _connect_info(monkeypatch, url)
    assert "minio_url" not in _login(FRONT, mode)


def test_login_takes_the_port_a_server_on_this_machine_advertises(monkeypatch):
    _connect_info(monkeypatch, "http://localhost:9100")
    assert _login("127.0.0.1")["minio_url"] == "http://localhost:9100"


def _init(monkeypatch, *options: str) -> dict:
    argv = ["umrs", "profile", "init", "--name", "p", "--host", FRONT, "--mode", "direct", *options]
    monkeypatch.setattr("sys.argv", argv)
    with pytest.raises(SystemExit) as done:
        client_umrs.main()
    assert done.value.code == 0
    return json.loads(cp.get_profile_path("p").read_text())["services"]


def test_profile_init_writes_an_address_only_when_given(monkeypatch):
    assert "minio_url" not in _init(monkeypatch)
    given = _init(monkeypatch, "--force", "--minio-url", "https://store.example")
    assert given["minio_url"] == "https://store.example"


# ── the commands that need the store ──────────────────────────────────────


class _Queue:
    closed = False

    def close(self):
        self.closed = True


def _ctx(action: str, s3cfg="", **profile):
    _write(**profile)
    return SimpleNamespace(
        args=SimpleNamespace(action=action, output="json"),
        connection=cp.resolve_connection(explicit_profile_name="p"),
        control_mq=_Queue(),
        user={"username": "alice", "s3_configuration_file": str(s3cfg)},
    )


def _s3cfg(tmp_path, host_base: str):
    path = tmp_path / "s3cfg"
    path.write_text(f"[default]\nhost_base = {host_base}\n")
    return path


@pytest.mark.parametrize(
    ("action", "instead"),
    [
        ("upload_file", "r4 files upload PATH --bucket"),
        ("upload_dir", "--recursive"),
        ("download_results", "r4 files download KEY --bucket"),
        ("knn", "no form that goes through the server yet"),
    ],
)
def test_an_old_command_says_what_works_instead(tmp_path, capsys, action, instead):
    """The s3cfg a server wrote names the server's own loopback address."""
    ctx = _ctx(action, _s3cfg(tmp_path, "127.0.0.1:9000"))
    handler = client_umrs._ACTION_HANDLERS[action]
    assert handler(ctx) == 1
    message = json.loads(capsys.readouterr().out)["message"]
    assert "offers no direct storage access that this client knows of" in message
    assert instead in message and "services.s3_url" in message
    assert ctx.control_mq.closed


def test_a_missing_s3cfg_is_refused_too(tmp_path):
    assert client_umrs._store_refusal(_ctx("knn", tmp_path / "absent"))


@pytest.mark.parametrize(
    ("host_base", "profile"),
    [
        ("store.example", {}),  # the user's own setting
        ("localhost:9000", {"tunnel": True}),  # the user's own tunnel
        ("localhost:9000", {"host": "localhost"}),  # a development server here
        ("localhost:9000", {"services": {"s3_url": "https://store.example"}}),
    ],
)
def test_a_known_address_is_not_refused(tmp_path, host_base, profile):
    ctx = _ctx("upload_file", _s3cfg(tmp_path, host_base), **profile)
    assert client_umrs._store_refusal(ctx) == ""


def test_profile_show_names_the_absence():
    _write()
    text = client_umrs._format_profile_text(cp.resolve_connection("p"), "p", [])
    assert "no direct storage access" in text and ":9000" not in text
