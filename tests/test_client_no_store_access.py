"""The client never guesses the object store's address.

Before 2026-12-26 a profile without a store address got
``http://<server>:9000``, and ``umrs login`` wrote that guess into the profile:
an upload then failed on a port the site does not publish. Hermetic: a temp
config dir, no store. The old data commands run against the real file routes on
loopback, with a valid s3cfg beside them that must stay unread.
"""

from __future__ import annotations

import argparse
import io
import json

import client_umrs
import pytest
from tests.data_commands_support import ALIAS, BUCKET, data_site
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


# ── the old data commands: a local s3cfg is never used ────────────────────


@pytest.fixture
def site(monkeypatch, tmp_path):
    with data_site(monkeypatch, tmp_path) as running:
        yield running


def test_legacy_commands_never_open_a_local_s3cfg(site, tmp_path):
    """A valid s3cfg is there and the store it names would answer: the bytes
    still go over the gateway, and only there."""
    folder = tmp_path / "in"
    folder.mkdir()
    (folder / "a.txt").write_text("one")
    (folder / "b.txt").write_text("two")
    results = tmp_path / "out"
    results.mkdir()
    site.gateway.store.objects[(f"{BUCKET}-output", "r/a.csv")] = b"1"

    assert site.umrs("data", "upload", folder / "a.txt", f"{ALIAS}/one").code == 0
    assert site.umrs("data", "dir-upload", folder, f"{ALIAS}/all").code == 0
    assert site.umrs("data", "download", ALIAS, results).code == 0

    assert site.gateway.store.keys(BUCKET) == ["all/a.txt", "all/b.txt", "one/a.txt"]
    assert (results / "a.csv").read_bytes() == b"1"
    assert site.gateway.count("POST", "/files/upload") == 3
    assert site.gateway.count("GET", "/files/download/") == 1


@pytest.mark.parametrize("server", [[], ["--server-ip", "192.0.2.7"]])
def test_knn_is_refused_by_name(site, tmp_path, server):
    """It has no form on the server: no store, no request and no queue."""
    image = tmp_path / "q.png"
    image.write_bytes(b"png")
    done = site.umrs(*server, "knn", "5", image, ALIAS)
    assert done.code == 1
    assert done.reply["action"] == "knn" and "knn is not available" in done.reply["message"]
    assert site.gateway.requests == [] and site.control.calls == []


@pytest.mark.parametrize("command", ["upload", "dir-upload", "download"])
@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"gateway_url": None}, "needs an https gateway address"),
        ({"gateway_url": "http://front.example"}, "needs an https gateway address"),
        ({"token": None}, "Run `umrs login <token>`"),
        ({"token": "a b"}, "token contains a space"),
        ({"server": ["--server-ip", "192.0.2.7"]}, "not a ZeroMQ server"),
    ],
)
def test_without_the_gateway_nothing_is_sent(site, tmp_path, command, change, message):
    """A usable s3cfg is no reason to go to the store instead."""
    site.change(**change)
    words = [ALIAS, tmp_path] if command == "download" else [tmp_path, ALIAS]
    done = site.umrs("data", command, *words)
    assert done.code == 1 and message in done.reply["message"]
    assert site.gateway.requests == [] and site.control.calls == []
    assert site.control.closed


@pytest.mark.parametrize("command", ["upload", "dir-upload", "download"])
def test_a_refusal_of_the_server_ends_the_command(site, tmp_path, command):
    """Another person's bucket: the server decides, and its answer is shown."""
    site.gateway.user = "mallory"
    (tmp_path / "f.txt").write_text("x")
    source = tmp_path / "f.txt" if command == "upload" else tmp_path
    words = [ALIAS, source] if command == "download" else [source, ALIAS]
    done = site.umrs("data", command, *words)
    assert done.code == 1 and done.reply["status"] == "error"
    assert "is not one of yours or shared with you" in done.reply["message"]
    assert site.gateway.store.objects == {} and site.control.notified == []


def test_profile_show_names_the_absence():
    _write()
    text = client_umrs._format_profile_text(cp.resolve_connection("p"), "p", [])
    assert "no direct storage access" in text and ":9000" not in text
