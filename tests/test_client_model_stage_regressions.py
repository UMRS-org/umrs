"""Preserve the legacy ZeroMQ and local model-download transports."""

from __future__ import annotations

import json
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import client_umrs
import pytest
from umrs.client import transport as transport_module

_GATEWAY = "https://gateway.example/site"
_SERVER_REPLY = {
    "status": "ok",
    "message": "Server-side download started",
    "job_id": "job-zmq-1",
}
_REGISTER_REPLY = {
    "status": "ok",
    "message": "Model registered successfully",
    "model_id": "mdl-zmq-1",
}


def _assert_confined_download(download_path: Path, tmp_path: Path) -> None:
    assert download_path.is_relative_to(tmp_path)
    assert (download_path / "model.bin").read_bytes() == b"local model"


@pytest.fixture
def zmq_client(monkeypatch, tmp_path):
    """Run the real CLI with fake control APIs and no usable HTTP transport."""
    staging_root = tmp_path / "staging"
    monkeypatch.setenv("UMRS_MODEL_STAGING_ROOT", str(staging_root))
    monkeypatch.setenv("UMRS_CONFIG", str(tmp_path / "settings"))
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(
        "huggingface_hub.snapshot_download",
        lambda **_kwargs: pytest.fail("Hugging Face was contacted"),
    )
    connection = SimpleNamespace(
        gateway_url=_GATEWAY,
        profile_name="zmq-test",
        profile_path=None,
        # A non-loopback TEST-NET address is a remote ZeroMQ profile, not the
        # gateway-only loopback placeholder used by gateway login.
        server_host="192.0.2.10",
        control_port=5555,
        tunnel_mode=False,
    )
    monkeypatch.setattr(client_umrs, "resolve_connection", lambda **_kwargs: connection)
    monkeypatch.setattr(client_umrs, "_bootstrap_curve_session_or_exit", lambda *_: None)

    class Queue:
        closed = False

        def close(self):
            self.closed = True

    queue = Queue()
    server_downloads = []
    registrations = []

    class ControlAPI:
        def __init__(self, control_mq, _client_id, admin_token=None):
            assert control_mq is queue
            assert admin_token is None

        def download_model_server_side(self, **fields):
            server_downloads.append(fields)
            return _SERVER_REPLY

        def register_model(self, **fields):
            registrations.append(fields)
            return _REGISTER_REPLY

    monkeypatch.setattr(client_umrs, "_open_control_queue", lambda _connection: queue)
    monkeypatch.setattr(
        client_umrs,
        "_ready_control_queue_or_exit",
        lambda _connection, control_mq, **_kwargs: control_mq,
    )
    monkeypatch.setattr(client_umrs, "UMRSControlAPI", ControlAPI)

    class Runner:
        def command(self, *argv):
            stdout, stderr = StringIO(), StringIO()
            with (
                patch("sys.argv", ["umrs", *argv]),
                redirect_stdout(stdout),
                redirect_stderr(stderr),
                pytest.raises(SystemExit) as stopped,
            ):
                client_umrs.main()
            return stopped.value.code, stdout.getvalue(), stderr.getvalue()

    runner = Runner()
    runner.queue = queue
    runner.server_downloads = server_downloads
    runner.registrations = registrations
    runner.staging_root = staging_root
    return runner


@pytest.fixture
def no_stage_http(monkeypatch):
    """Make an accidental gateway staging request fail the compatibility test."""
    sent = []

    def fail_open(_transport, request):
        sent.append(request)
        pytest.fail("a ZMQ model download must not send a stage HTTP request")

    monkeypatch.setattr(transport_module.GatewayTransport, "_open", fail_open)
    return sent


def test_zmq_server_side_download_uses_control_api_with_explicit_staging_dir(
    zmq_client, no_stage_http, tmp_path
):
    staging_dir = tmp_path / "server-chosen-staging"

    code, out, _err = zmq_client.command(
        "--no-check-server",
        "--output",
        "json",
        "model",
        "download",
        "org/example-model",
        "--name",
        "team-model",
        "--server-side",
        "--scope",
        "project",
        "--project-id",
        "proj-123",
        "--staging-dir",
        str(staging_dir),
    )

    assert code == 0, out
    assert zmq_client.server_downloads == [
        {
            "repo_id": "org/example-model",
            "name": "team-model",
            "scope": "project",
            "project_id": "proj-123",
            "staging_dir": str(staging_dir),
        }
    ]
    assert zmq_client.registrations == []
    assert no_stage_http == []
    assert json.loads(out.splitlines()[-1]) == _SERVER_REPLY
    assert zmq_client.queue.closed


def test_zmq_default_download_uses_local_snapshot_and_registration(
    zmq_client, no_stage_http, monkeypatch, tmp_path
):
    downloads = []

    def snapshot_download(*, repo_id, local_dir, token):
        downloads.append({"repo_id": repo_id, "local_dir": local_dir, "token": token})
        target = Path(local_dir)
        target.mkdir(parents=True, exist_ok=True)
        (target / "model.bin").write_bytes(b"local model")
        return str(target)

    monkeypatch.setattr("huggingface_hub.snapshot_download", snapshot_download)

    code, out, _err = zmq_client.command(
        "--no-check-server",
        "--output",
        "json",
        "model",
        "download",
        "org/example-model",
        "--scope",
        "project",
        "--project-id",
        "proj-123",
    )

    assert code == 0, out
    download_path = zmq_client.staging_root / "example-model"
    assert downloads == [
        {
            "repo_id": "org/example-model",
            "local_dir": str(download_path),
            "token": None,
        }
    ]
    _assert_confined_download(download_path, tmp_path)
    assert zmq_client.registrations == [
        {
            "name": "example-model",
            "path": str(download_path),
            "model_type": "embedding",
            "scope": "project",
            "project_id": "proj-123",
            "description": "Downloaded from org/example-model",
            "huggingface_id": "org/example-model",
        }
    ]
    assert zmq_client.server_downloads == []
    assert no_stage_http == []
    assert json.loads(out.splitlines()[-1]) == _REGISTER_REPLY
    assert zmq_client.queue.closed
