"""Source catalogue commands use the canonical client's HTTPS transport."""

from __future__ import annotations

import json
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import client_umrs
import pytest
from umrs.client import transport as transport_module
from umrs.client.transport import HTTPResult, TransportConfig

_GATEWAY = "https://gateway.example/site"
_SOURCE = {
    "id": "src-1",
    "kind": "webdav",
    "scope": "user",
    "owner": "alice",
    "project_id": "",
    "name": "Research files",
    "base_url": "https://files.example/remote",
    "root_path": "/data",
    "host": "files.example:443",
    "lane": "server",
    "has_credential": True,
}
_DIRECTORY = {"name": "images", "path": "images", "is_dir": True}
_FILE = {"name": "a.txt", "path": "images/a.txt", "is_dir": False, "size": 12}


class _Gateway:
    def __init__(self):
        self.sent = []
        self.answer = HTTPResult(200, {"status": "ok", "sources": []})

    def open(self, _transport, request, **_kwargs):
        self.sent.append((request.get_method(), request.full_url, request))
        return self.answer


@pytest.fixture
def gateway(monkeypatch):
    fake = _Gateway()
    monkeypatch.setattr(
        transport_module.GatewayTransport,
        "_open",
        lambda self, request, **kwargs: fake.open(self, request, **kwargs),
    )
    return fake


@pytest.fixture
def umrs(monkeypatch, capsys):
    connection = SimpleNamespace(
        gateway_url=_GATEWAY,
        profile_name="test",
        profile_path=None,
        server_host=None,
        control_port=None,
    )
    config_state = SimpleNamespace(
        user=SimpleNamespace(path=None, valid=False),
        s3=SimpleNamespace(path=None, valid=False, source=None),
    )
    monkeypatch.setattr(client_umrs, "resolve_connection", lambda **_kwargs: connection)
    monkeypatch.setattr(client_umrs, "resolve_loaded_config", lambda **_kwargs: config_state)
    monkeypatch.setattr(
        client_umrs,
        "_https_transport",
        lambda ctx: transport_module.GatewayTransport(
            TransportConfig(ctx.connection.gateway_url, "token")
        ),
    )

    def no_zmq(*_args, **_kwargs):
        raise AssertionError("source reads must not open a ZeroMQ socket")

    monkeypatch.setattr(client_umrs, "_open_control_queue", no_zmq)
    monkeypatch.setattr(client_umrs, "MessageQueue", no_zmq)

    class Runner:
        def command(self, *args):
            monkeypatch.setattr(client_umrs.sys, "argv", ["umrs", *args])
            with pytest.raises(SystemExit) as exc:
                client_umrs.main()
            captured = capsys.readouterr()
            return exc.value.code, captured.out + captured.err

    runner = Runner()
    runner.connection = connection
    return runner


def _run_success(umrs, *command):
    code, out = umrs.command(*command)
    assert code == 0
    return out


def test_source_create_uses_https_and_never_sends_a_credential(umrs, gateway):
    created = {
        **_SOURCE,
        "name": "research-files",
        "scope": "project",
        "project_id": "project-1",
        "has_credential": False,
    }
    reply = {"status": "ok", "source": created}
    gateway.answer = HTTPResult(201, reply)
    arguments = (
        "source",
        "create",
        "research-files",
        "--kind",
        "webdav",
        "--base-url",
        created["base_url"],
        "--root-path",
        created["root_path"],
        "--scope",
        "project",
        "--lane",
        "server",
    )
    expected_body = {
        "name": "research-files",
        "kind": "webdav",
        "base_url": created["base_url"],
        "root_path": created["root_path"],
        "scope": "project",
        "lane": "server",
    }

    out = _run_success(umrs, *arguments)

    [(method, url, request)] = gateway.sent
    assert (method, url) == ("POST", f"{_GATEWAY}/gw/sources")
    body = json.loads(request.data)
    assert body == expected_body
    assert not {"credential", "username", "password", "token"}.intersection(body)
    assert "research-files" in out
    assert "src-1" in out

    gateway.sent.clear()
    out = _run_success(umrs, *arguments, "--json")

    assert json.loads(out) == reply
    [(method, url, request)] = gateway.sent
    assert (method, url, json.loads(request.data)) == (
        "POST",
        f"{_GATEWAY}/gw/sources",
        expected_body,
    )


@pytest.mark.parametrize(
    ("answer", "message"),
    [
        (HTTPResult(200, {"status": "ok"}), "not with UMRS data"),
        (HTTPResult(400, {"detail": "source refused"}), "source refused"),
    ],
)
def test_source_create_uses_the_existing_error_path(umrs, gateway, answer, message):
    gateway.answer = answer

    code, out = umrs.command(
        "source",
        "create",
        "research-files",
        "--kind",
        "webdav",
        "--base-url",
        _SOURCE["base_url"],
    )

    assert code == 1
    assert message in out
    [(_method, _url, request)] = gateway.sent
    assert json.loads(request.data) == {
        "name": "research-files",
        "kind": "webdav",
        "base_url": _SOURCE["base_url"],
        "root_path": "/",
        "scope": "user",
    }


def test_source_list_and_tree_commands_use_the_https_api(umrs, gateway):
    gateway.answer = HTTPResult(200, {"status": "ok", "sources": [_SOURCE]})
    out = _run_success(umrs, "source", "list", "--json")

    assert json.loads(out)["sources"] == [_SOURCE]
    method, url, _request = gateway.sent[-1]
    assert method == "GET"
    assert url == f"{_GATEWAY}/gw/sources"

    gateway.answer = HTTPResult(
        200,
        {
            "status": "ok",
            "source_id": "src-1",
            "path": "images/2026",
            "entries": [_DIRECTORY, _FILE],
        },
    )
    out = _run_success(umrs, "source", "tree", "src-1", "--path", "images/2026", "--json")

    assert json.loads(out)["entries"] == [_DIRECTORY, _FILE]
    method, url, _request = gateway.sent[-1]
    assert method == "GET"
    parsed = urlsplit(url)
    assert parsed.path == "/site/gw/sources/src-1/tree"
    assert parse_qs(parsed.query) == {"path": ["images/2026"]}


def test_source_text_output_labels_entries_and_empty_results(umrs, gateway):
    gateway.answer = HTTPResult(200, {"status": "ok", "sources": [_SOURCE]})
    out = _run_success(umrs, "source", "list")
    assert "src-1" in out
    assert "Research files" in out

    gateway.answer = HTTPResult(
        200, {"status": "ok", "source_id": "src-1", "path": "", "entries": [_DIRECTORY, _FILE]}
    )
    out = _run_success(umrs, "source", "tree", "src-1")
    assert "dir" in out
    assert "file" in out
    assert "images/a.txt" in out

    gateway.answer = HTTPResult(200, {"status": "ok", "sources": []})
    out = _run_success(umrs, "source", "list")
    assert "no sources" in out

    gateway.answer = HTTPResult(
        200, {"status": "ok", "source_id": "src-1", "path": "", "entries": []}
    )
    out = _run_success(umrs, "source", "tree", "src-1")
    assert "no entries" in out


def test_source_show_reads_one_source(umrs, gateway):
    source = {**_SOURCE, "id": "src/1"}
    gateway.answer = HTTPResult(200, {"status": "ok", "source": source})

    out = _run_success(umrs, "source", "show", "src/1")

    assert len(gateway.sent) == 1
    method, url, request = gateway.sent[0]
    assert method == "GET"
    assert url == f"{_GATEWAY}/gw/sources/src%2F1"
    assert request.data is None
    for key in ("id", "lane", "scope", "root_path", "has_credential"):
        assert key in out
        assert str(source[key]) in out


def test_source_show_json_preserves_the_reply(umrs, gateway):
    reply = {"status": "ok", "source": _SOURCE, "request_id": "req-source-1"}
    gateway.answer = HTTPResult(200, reply)

    out = _run_success(umrs, "source", "show", "src-1", "--json")

    assert json.loads(out) == reply
    assert len(gateway.sent) == 1


def test_source_show_reports_an_api_error(umrs, gateway):
    gateway.answer = HTTPResult(404, {"detail": "source src-1 not found"})

    code, out = umrs.command("source", "show", "src-1")

    assert code == 1
    assert "source src-1 not found" in out
    assert len(gateway.sent) == 1


def test_source_reads_do_not_fall_back_to_a_named_zmq_server(umrs, gateway):
    code, out = umrs.command("--server-ip", "127.0.0.2", "source", "list")

    assert code == 1
    assert "not a ZeroMQ server" in out
    assert gateway.sent == []


def test_source_delete_tombstones_through_https(umrs, gateway):
    gateway.answer = HTTPResult(
        200, {"status": "ok", "id": "src/1", "tombstoned": True}
    )

    out = _run_success(umrs, "source", "delete", "src/1")

    method, url, request = gateway.sent[0]
    assert method == "DELETE"
    assert url == f"{_GATEWAY}/gw/sources/src%2F1"
    assert request.data is None
    assert "src/1" in out
    assert "tombstoned" in out
    assert "True" in out


def test_source_delete_json_preserves_the_reply(umrs, gateway):
    reply = {"status": "ok", "id": "src-1", "tombstoned": True}
    gateway.answer = HTTPResult(200, reply)

    out = _run_success(umrs, "source", "delete", "src-1", "--json")

    assert json.loads(out) == reply


def test_source_delete_reports_a_missing_source(umrs, gateway):
    gateway.answer = HTTPResult(404, {"detail": "source src-1 not found"})

    code, out = umrs.command("source", "delete", "src-1")

    assert code == 1
    assert "source src-1 not found" in out


def test_source_pull_queues_import(umrs, gateway):
    gateway.answer = HTTPResult(200, {"status": "queued", "job_id": "job-parent", "files": 2})

    out = _run_success(
        umrs,
        "source",
        "pull",
        "src-1",
        "/images/a.txt",
        "/images/b.txt",
        "--bucket",
        "alice-data",
        "--prefix",
        "intake/images",
        "--batch-id",
        "batch-1",
    )

    assert "job-parent" in out
    assert "2" in out
    method, url, request = gateway.sent[0]
    assert method == "POST"
    assert url == f"{_GATEWAY}/gw/sources/src-1/import"
    assert json.loads(request.data) == {
        "paths": ["/images/a.txt", "/images/b.txt"],
        "bucket": "alice-data",
        "prefix": "intake/images",
        "batch_id": "batch-1",
    }

    gateway.answer = HTTPResult(200, {"status": "queued", "job_id": "job-json", "files": 1})
    out = _run_success(
        umrs,
        "source",
        "pull",
        "src-1",
        "/images/a.txt",
        "--bucket",
        "alice-data",
        "--json",
    )
    reply = json.loads(out)
    assert reply["job_id"] == "job-json"
    assert reply["files"] == 1


def test_source_pull_forwards_recursive_flag(umrs, gateway):
    gateway.answer = HTTPResult(
        200, {"status": "queued", "job_id": "job-recursive", "files": 2}
    )

    _run_success(
        umrs,
        "source",
        "pull",
        "src-1",
        "/images",
        "--bucket",
        "alice-data",
        "--recursive",
    )

    method, url, request = gateway.sent[0]
    assert method == "POST"
    assert url == f"{_GATEWAY}/gw/sources/src-1/import"
    assert json.loads(request.data) == {
        "paths": ["/images"],
        "bucket": "alice-data",
        "prefix": "",
        "batch_id": None,
        "recursive": True,
    }


def test_source_pull_reports_import_errors(umrs, gateway):
    gateway.answer = HTTPResult(400, {"detail": "invalid import"})

    code, out = umrs.command(
        "source", "pull", "src-1", "/images/a.txt", "--bucket", "alice-data"
    )

    assert code == 1
    assert "invalid import" in out


@pytest.mark.parametrize(
    "arguments",
    [
        ("source", "pull", "src-1", "--bucket", "alice-data"),
        ("source", "pull", "src-1", "/images/a.txt"),
    ],
)
def test_source_pull_requires_paths_and_bucket(umrs, gateway, arguments):
    code, _out = umrs.command(*arguments)

    assert code == 2
    assert gateway.sent == []
