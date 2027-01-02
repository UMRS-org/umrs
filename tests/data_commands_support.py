"""``umrs upload_file``, ``upload_dir`` and ``download_results`` as a user runs
them: ``main()`` with a real user configuration and a valid s3cfg, the real
file routes on loopback, and the two ZeroMQ queues replaced by recorders.

Opening an S3 client, or reading an s3cfg to connect, fails the test.
"""

from __future__ import annotations

import contextlib
import json
from types import SimpleNamespace

import boto3
import client_umrs
import pytest
from tests.client_gateway_support import BUCKET, TOKEN, running_gateway
from umrs.client import errors
from umrs.client.files_http import create_bucket
from umrs.client.transport import GatewayTransport, TransportConfig
from umrs.shared.storage import s3

ALIAS = BUCKET.rsplit(".", 1)[-1]
__all__ = ["ALIAS", "BUCKET", "data_site"]

_S3CFG = """[default]
host_base = store.example
access_key = key
secret_key = secret
bucket_location = us-east-1
use_https = True
"""


class DataQueue:
    """Records each URI; *room* is how many it takes before a send fails."""

    def __init__(self):
        self.sent: list[str] = []
        self.room: int | None = None
        self.closed = False

    def notify_s3(self, uri):
        if self.room is not None and len(self.sent) >= self.room:
            raise RuntimeError("Timeout while sending message")
        self.sent.append(uri)

    def close(self):
        self.closed = True


class ControlQueue:
    """The calls of the client's control queue, answered like the server."""

    def __init__(self):
        self.calls: list[str] = []
        self.data = DataQueue()
        self.notified: list[tuple[int, bool]] = []
        self.accepts = True
        #: PROCESS_OBJECTS statuses of the bucket, one for each question.
        self.statuses = ["Done"]
        self.waits = ["UPDATE"]
        self.closed = False

    def get_data_queue(self, _client_id, **_kwargs):
        self.calls.append("data_queue")
        return self.data

    def notify_server(self, _client_id, _command, count, blocking=False):
        self.calls.append("notify")
        self.notified.append((count, blocking))
        return self.accepts

    def request_status(self, _client_id, _command):
        self.calls.append("status")
        status = self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]
        entry = {"status": status, "work": [{"bucket": BUCKET}]}
        return json.dumps({"status": "ok", "summary": {"data": [entry]}})

    def wait_for_new_data(self, _client_id, _bucket, timeout=60):  # noqa: ARG002
        self.calls.append("wait")
        return self.waits.pop(0)

    def close(self):
        self.closed = True


def _user_config(tmp_path, modality: str, need_output: bool) -> tuple:
    s3cfg = tmp_path / "s3cfg_alice"
    s3cfg.write_text(_S3CFG)
    entry = {
        "modality_name": modality,
        "s3": {
            "bucket_alias": ALIAS,
            "data": {"type": "file", "mime_type": "text/plain"},
            "need_output_bucket": need_output,
        },
        "model": {
            "model_name": "m",
            "vector_size": "3",
            "model_type": "TransformerEncoder",
            "return_type": None,
        },
        "sql": {
            "store_embeddings": "yes",
            "table_name": "words",
            "meta_data": [{"name": "author", "type": "TEXT"}],
        },
    }
    experience = {"xp_name": "demo", "sql_username": "alice", "modalities": [entry]}
    config = tmp_path / "user_alice.json"
    user = {
        "username": "alice",
        "fullname": "Alice Example",
        "s3_configuration_file": str(s3cfg),
        "experiences": [experience],
    }
    config.write_text(json.dumps(user))
    return config, s3cfg


class DataSite:
    """What the tests set, run and read."""

    def __init__(self, gateway, monkeypatch, files):
        self.gateway = gateway
        self.control = ControlQueue()
        self.server: list[str] = []
        self._patch = monkeypatch
        self._files = files
        self._connection = SimpleNamespace(
            gateway_url=gateway.url,
            profile_name="site",
            profile_path=None,
            server_host="front.example",
            control_port=5555,
            minio_url="https://store.example",
            tunnel_mode=False,
        )
        monkeypatch.setattr(client_umrs, "resolve_connection", lambda **_kw: self._connection)
        monkeypatch.setattr(client_umrs, "_try_read_r4_token", lambda _connection: None)
        monkeypatch.setattr(client_umrs, "_bootstrap_curve_session_or_exit", lambda _c: None)
        monkeypatch.setattr(client_umrs, "_open_control_queue", lambda _c: self.control)

    def change(self, *, server=None, token=TOKEN, **connection):
        self.server = server or []
        self._patch.delenv("UMRS_JWT_TOKEN", raising=False)
        if token is not None:
            self._patch.setenv("UMRS_JWT_TOKEN", token)
        for name, value in connection.items():
            setattr(self._connection, name, value)

    def umrs(self, *words):
        """Run one command line; ``reply`` is its last line, read as JSON."""
        config, s3cfg = self._files
        options = ["-c", str(config), "--s3cfg", str(s3cfg), "--output", "json"]
        argv = ["umrs", *options, "--no-check-server", *self.server, *map(str, words)]
        self._patch.setattr(client_umrs.sys, "argv", argv)
        out = _Lines()
        with contextlib.redirect_stdout(out), pytest.raises(SystemExit) as stopped:
            client_umrs.main()
        return SimpleNamespace(
            code=stopped.value.code, out=out.text, reply=json.loads(out.text.splitlines()[-1])
        )


class _Lines:
    def __init__(self):
        self.text = ""

    def write(self, text):
        self.text += text

    def flush(self):
        pass

    def isatty(self):
        return False


def _no_store(*_args, **_kwargs):
    raise AssertionError("the client opened the object store itself")


@contextlib.contextmanager
def data_site(monkeypatch, tmp_path, modality="text_file", need_output=True):
    """A :class:`DataSite` whose bucket exists and belongs to ``alice``."""
    for name in ("UMRS_SERVER_HOST", "UMRS_CONTROL_PORT", "UMRS_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("UMRS_JWT_TOKEN", TOKEN)
    clock = SimpleNamespace(sleep=lambda _seconds: None, monotonic=lambda: 0.0)
    monkeypatch.setattr(errors, "time", clock)
    with running_gateway(monkeypatch) as gateway:
        create_bucket(GatewayTransport(TransportConfig(gateway.url, TOKEN)), "demo", ALIAS)
        gateway.requests.clear()
        for module, name in ((boto3, "client"), (boto3, "Session"), (s3, "connect_to_s3")):
            monkeypatch.setattr(module, name, _no_store)
        yield DataSite(gateway, monkeypatch, _user_config(tmp_path, modality, need_output))
