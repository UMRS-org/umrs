"""Job cancellation and endpoint reads over HTTPS, without any services."""

from __future__ import annotations

import copy
import json
from types import SimpleNamespace
from unittest.mock import MagicMock
from urllib.parse import parse_qs, unquote, urlsplit

import client_umrs
import pytest
from umrs.client import transport as transport_module
from umrs.client.control_commands import build_control_command_parser
from umrs.client.transport import HTTPResult, TransportConfig
from umrs.jobs.models import Job, JobStatus, JobType, RestartPolicy
from umrs.jobs.store import InvalidTransitionError
from umrs.server.job_tracking_handler import DurableJobCommandBackend

_GATEWAY = "https://gateway.example/site"
_RECEIPT = {
    "job_id": "job-1",
    "job_type": "batch_infer",
    "status": "completed",
    "execution_id": None,
    "workflow_version": None,
    "commit_attempt": {"attempt_id": "attempt-1", "attempt_no": 1},
    "outputs": [
        {
            "name": "predictions.jsonl",
            "source_ref": "s3://results/jobs/job-1/predictions.jsonl",
            "ingest": False,
        }
    ],
    "artifacts": [],
    "a2l_artifacts": [],
    "knowledge_jobs": [],
    "knowledge_artifact_ids": [],
    "warnings": [{"section": "artifacts", "reason": "TimeoutError"}],
    "result_manifest": {
        "schema_version": "umrs.result_manifest.v1",
        "execution_id": "job-1",
        "status": "completed",
        "kind": "batch_infer",
        "partial": False,
        "source": {"name": "demo", "version": "1", "sha256": "abc123"},
        "outputs": [
            {
                "key": "predictions",
                "uri": "s3://results/jobs/job-1/predictions.jsonl",
                "role": "final",
                "partial": False,
                "storage": "object_store",
                "checksum": {
                    "value": "a" * 64,
                    "state": "verified",
                    "algorithm": "sha256",
                },
            }
        ],
        "outputs_total": 1,
        "next_cursor": None,
        "truncated": [],
        "warnings": [{"code": "checksum_unknown", "message": "not recorded"}],
    },
}


class _Gateway:
    def __init__(self):
        self.sent = []
        self.answer = HTTPResult(200, {})
        self.downloads = {}

    def open(self, _transport, request, sink=None):
        self.sent.append(request)
        route = urlsplit(request.full_url)
        if "/umrs/files/download/" in route.path:
            query = parse_qs(route.query)
            object_key = unquote(route.path.split("/umrs/files/download/", 1)[1])
            key = (query["bucket"][0], object_key)
            body = self.downloads.get(key, b"")
            if sink is not None:
                sink.write(body)
            return HTTPResult(200, {"size": len(body)})
        return self.answer


@pytest.fixture
def gateway(monkeypatch):
    fake = _Gateway()
    monkeypatch.setattr(
        transport_module.GatewayTransport,
        "_open",
        lambda self, req, _timeout=None, sink=None: fake.open(self, req, sink=sink),
    )
    return fake


@pytest.fixture
def umrs(monkeypatch):
    connection = SimpleNamespace(
        gateway_url=_GATEWAY,
        profile_name="test",
        profile_path=None,
        server_host=None,
        control_port=None,
    )
    monkeypatch.setattr(
        client_umrs,
        "resolve_connection",
        lambda **_kwargs: connection,
    )
    monkeypatch.setattr(client_umrs, "_try_read_r4_token", lambda _name: "token")
    monkeypatch.setattr(client_umrs, "_resolve_session_jwt", lambda _connection: "token")
    real_https_transport = client_umrs._https_transport

    def _transport(ctx):
        if client_umrs._is_job_receipt(ctx.args):
            return real_https_transport(ctx)
        return transport_module.GatewayTransport(
            TransportConfig(ctx.connection.gateway_url, "token")
        )

    monkeypatch.setattr(client_umrs, "_https_transport", _transport)
    for name in ("MessageQueue", "_bootstrap_curve_session_or_exit"):
        monkeypatch.setattr(
            client_umrs, name, lambda *_args, **_kwargs: pytest.fail("ZeroMQ was opened")
        )

    class Runner:
        def command(self, *argv):
            from io import StringIO
            from unittest.mock import patch

            stdout = StringIO()
            with (
                patch("sys.argv", ["umrs", *argv]),
                patch("sys.stdout", stdout),
                pytest.raises(SystemExit) as stopped,
            ):
                client_umrs.main()
            return stopped.value.code, stdout.getvalue()

    return Runner()


def test_job_cancel_uses_the_job_route_and_zeromq_message(umrs, gateway):
    gateway.answer = HTTPResult(
        200,
        {
            "job_id": "job/1",
            "action": "cancel",
            "success": True,
            "message": "Cancellation requested for job job/1",
        },
    )

    code, out = umrs.command("job", "cancel", "job/1")

    assert code == 0
    assert "Cancellation requested for job job/1" in out
    assert len(gateway.sent) == 1
    request = gateway.sent[0]
    assert request.method == "POST"
    assert request.full_url == f"{_GATEWAY}/gw/jobs/job%2F1/cancel"
    assert request.data is None


def test_endpoint_status_has_the_zeromq_job_shape(umrs, gateway):
    job = {
        "job_id": "endpoint-1",
        "job_type": "endpoint_provision",
        "status": "running",
        "project_id": "project-1",
        "attempts": [],
    }
    gateway.answer = HTTPResult(200, job)

    code, out = umrs.command("--output", "json", "endpoint", "status", "endpoint-1")

    reply = json.loads(out)
    assert code == 0
    assert reply["status"] == "ok"
    assert reply["job"] == job
    assert reply["endpoint"] == job
    assert len(gateway.sent) == 1
    request = gateway.sent[0]
    assert request.method == "GET"
    assert request.full_url == f"{_GATEWAY}/gw/jobs/endpoint-1"


@pytest.mark.parametrize(
    "argv",
    [
        ["job", "cancel", "job-1"],
        ["endpoint", "status", "endpoint-1"],
    ],
)
def test_a_network_error_does_not_retry_or_fall_back(
    umrs, gateway, monkeypatch, argv
):
    gateway.answer = HTTPResult(0, {"message": "connection timed out"})
    handler = "_action_job" if argv[0] == "job" else "_action_endpoint"
    monkeypatch.setattr(
        client_umrs,
        handler,
        lambda _ctx: pytest.fail("an HTTPS failure must not fall back to ZeroMQ"),
    )

    code, out = umrs.command(*argv)

    assert code == 1
    assert len(gateway.sent) == 1
    assert "Could not reach the gateway: connection timed out" in out
    if argv[0] == "job":
        assert "cancellation request may have been carried out" in out
        assert "umrs job status job-1" in out


@pytest.mark.parametrize(
    "argv",
    [
        ["job", "cancel", "job-1"],
        ["endpoint", "status", "endpoint-1"],
    ],
)
def test_a_refusal_does_not_retry_or_fall_back(umrs, gateway, monkeypatch, argv):
    gateway.answer = HTTPResult(
        403,
        {"message": "Not allowed."},
        "jobs.not_found",
        "request-1",
    )
    handler = "_action_job" if argv[0] == "job" else "_action_endpoint"
    monkeypatch.setattr(
        client_umrs,
        handler,
        lambda _ctx: pytest.fail("an HTTPS refusal must not fall back to ZeroMQ"),
    )

    code, out = umrs.command(*argv)

    assert code == 1
    assert len(gateway.sent) == 1
    for text in ("Not allowed.", "jobs.not_found", "403", "request-1"):
        assert text in out


def test_job_receipt_reads_native_result_manifest_over_https(umrs, gateway):
    gateway.answer = HTTPResult(200, _RECEIPT)

    code, out = umrs.command("--output", "json", "job", "receipt", "job-1")

    assert code == 0
    request = gateway.sent[0]
    assert request.get_method() == "GET"
    assert request.full_url == f"{_GATEWAY}/umrs/jobs/job-1/receipt"
    parsed = json.loads(out)
    assert parsed["status"] == "ok"
    assert parsed["receipt"]["result_manifest"] == _RECEIPT["result_manifest"]
    assert parsed["receipt"]["outputs"] == _RECEIPT["outputs"]
    assert parsed["receipt"]["warnings"] == _RECEIPT["warnings"]


def test_job_receipt_manifest_prints_native_result(umrs, gateway):
    gateway.answer = HTTPResult(200, _RECEIPT)

    code, out = umrs.command("job", "receipt", "job-1", "--manifest")

    assert code == 0
    assert len(gateway.sent) == 1
    assert gateway.sent[0].full_url == f"{_GATEWAY}/umrs/jobs/job-1/receipt"
    manifest = json.loads(out)
    assert manifest == _RECEIPT["result_manifest"]
    assert (
        manifest["outputs"][0]["uri"],
        manifest["outputs"][0]["checksum"],
        manifest["warnings"],
        manifest["status"],
        manifest["partial"],
    ) == (
        "s3://results/jobs/job-1/predictions.jsonl",
        {"value": "a" * 64, "state": "verified", "algorithm": "sha256"},
        [{"code": "checksum_unknown", "message": "not recorded"}],
        "completed",
        False,
    )
    assert "Job Receipt" not in out
    assert "stored_outputs" not in out


def test_shared_job_receipt_parser_accepts_manifest_option():
    args = build_control_command_parser().parse_args(
        ["job", "receipt", "job-1", "--manifest"]
    )

    assert args.manifest is True


def test_job_receipt_manifest_reports_an_absent_result(umrs, gateway):
    gateway.answer = HTTPResult(200, {**_RECEIPT, "result_manifest": None})

    code, out = umrs.command(
        "--output", "json", "job", "receipt", "job-1", "--manifest"
    )

    assert code == 1
    reply = json.loads(out)
    assert reply["status"] == "error"
    assert reply["code"] == "result_manifest_missing"
    assert reply["message"] == "Job job-1 has no result manifest."
    assert "result_manifest" not in reply


def test_job_receipt_text_names_the_job_and_stored_outputs(umrs, gateway):
    gateway.answer = HTTPResult(200, _RECEIPT)

    code, out = umrs.command("job", "receipt", "job-1")

    assert code == 0
    assert "Job Receipt" in out
    assert "job-1" in out
    assert "predictions.jsonl" in out
    assert "s3://results/jobs/job-1/predictions.jsonl" in out
    assert "batch_infer" in out
    assert "artifacts: TimeoutError" in out
    assert '"result_manifest"' not in out


def _receipt_with_manifest_outputs(outputs):
    receipt = copy.deepcopy(_RECEIPT)
    receipt["result_manifest"]["outputs"] = outputs
    return receipt


def _object_output(key, *, bucket="results"):
    return {"bucket": bucket, "key": key, "storage": "object_store"}


def test_job_receipt_download_saves_manifest_outputs(umrs, gateway, tmp_path):
    gateway.answer = HTTPResult(
        200,
        _receipt_with_manifest_outputs(
            [
                _object_output("jobs/job-1/predictions.jsonl"),
                {
                    "bucket": "run-record",
                    "key": "not-an-object",
                    "storage": "run_record",
                },
                {"bucket": None, "key": None, "storage": None},
                _object_output("nested/summary.txt"),
            ]
        ),
    )
    gateway.downloads = {
        ("results", "jobs/job-1/predictions.jsonl"): b"prediction\n",
        ("results", "nested/summary.txt"): b"summary\n",
    }
    destination = tmp_path / "receipt-files"

    code, out = umrs.command(
        "job", "receipt", "job-1", "--download", str(destination)
    )

    assert code == 0, out
    assert "Downloaded 2 manifest output(s)" in out
    assert (destination / "jobs/job-1/predictions.jsonl").read_bytes() == b"prediction\n"
    assert (destination / "nested/summary.txt").read_bytes() == b"summary\n"
    assert [urlsplit(request.full_url).path for request in gateway.sent] == [
        "/site/umrs/jobs/job-1/receipt",
        "/site/umrs/files/download/jobs/job-1/predictions.jsonl",
        "/site/umrs/files/download/nested/summary.txt",
    ]


def test_job_receipt_download_with_no_object_outputs_is_an_error(umrs, gateway, tmp_path):
    gateway.answer = HTTPResult(
        200,
        _receipt_with_manifest_outputs(
            [{"bucket": "run-record", "key": "result", "storage": "run_record"}]
        ),
    )
    destination = tmp_path / "empty"

    code, out = umrs.command(
        "--output", "json", "job", "receipt", "job-1", "--download", str(destination)
    )

    assert code == 1
    reply = json.loads(out)
    assert reply["code"] == "no_downloadable_outputs"
    assert len(gateway.sent) == 1
    assert not destination.exists()


@pytest.mark.parametrize(
    "outputs",
    [
        [_object_output("good.txt"), _object_output("../escape.txt")],
        [_object_output("same.txt"), _object_output("same.txt", bucket="other")],
    ],
)
def test_job_receipt_download_preflights_unsafe_and_colliding_paths(
    umrs, gateway, tmp_path, outputs
):
    gateway.answer = HTTPResult(200, _receipt_with_manifest_outputs(outputs))
    destination = tmp_path / "preflight"

    code, out = umrs.command(
        "--output", "json", "job", "receipt", "job-1", "--download", str(destination)
    )

    assert code == 1
    reply = json.loads(out)
    assert reply["code"] == "unsafe_path"
    assert len(gateway.sent) == 1
    assert not destination.exists()
    assert not (tmp_path / "escape.txt").exists()


def test_job_receipt_download_preflights_parent_child_collision(umrs, gateway, tmp_path):
    gateway.answer = HTTPResult(
        200,
        _receipt_with_manifest_outputs(
            [_object_output("a"), _object_output("a/b")]
        ),
    )
    destination = tmp_path / "parent-child"

    code, out = umrs.command(
        "job", "receipt", "job-1", "--download", str(destination)
    )

    assert code == 1
    assert "collide" in out
    assert len(gateway.sent) == 1
    assert not destination.exists()


def test_job_receipt_download_refuses_object_without_location(umrs, gateway, tmp_path):
    gateway.answer = HTTPResult(
        200,
        _receipt_with_manifest_outputs(
            [_object_output("valid.txt"), {"storage": "object_store", "key": "missing-bucket"}]
        ),
    )
    destination = tmp_path / "missing-location"

    code, out = umrs.command(
        "job", "receipt", "job-1", "--download", str(destination)
    )

    assert code == 1
    assert "no bucket/key location" in out
    assert len(gateway.sent) == 1
    assert not destination.exists()


def test_job_receipt_download_gateway_refusal_is_reported_once(umrs, gateway, tmp_path):
    gateway.answer = HTTPResult(403, {"error": "forbidden", "message": "receipt refused"})

    code, out = umrs.command(
        "job", "receipt", "job-1", "--download", str(tmp_path / "refused")
    )

    assert code == 1
    assert out.count("receipt refused") == 1
    assert len(gateway.sent) == 1


def test_job_receipt_without_https_returns_the_typed_refusal(
    umrs, gateway, monkeypatch
):
    monkeypatch.setattr(client_umrs, "_get_gateway_url_from_ctx", lambda _ctx: None)

    code, out = umrs.command("--output", "json", "job", "receipt", "job-1")

    assert code == 1
    assert json.loads(out) == {
        "status": "error",
        "message": (
            "job receipt needs an https gateway address in the connection profile. "
            "Run `umrs login <token>` to set one."
        ),
    }
    assert gateway.sent == []


def _action_args(action: str, subcommand: str, **changes):
    values = {
        "action": action,
        "job_action": subcommand if action == "job" else None,
        "endpoint_action": subcommand if action == "endpoint" else None,
        "server_ip": None,
        "control_port": None,
    }
    values.update(changes)
    return SimpleNamespace(**values)


@pytest.mark.parametrize(
    ("action", "subcommand", "has_https_route"),
    [
        ("job", "cancel", True),
        ("endpoint", "status", True),
        ("endpoint", "stop", False),
    ],
)
@pytest.mark.parametrize(
    ("gateway_url", "accepted"),
    [
        (_GATEWAY, True),
        ("http://127.0.0.1:8080", True),
        ("http://gateway.example", False),
        (None, False),
    ],
)
def test_only_equivalent_actions_use_an_accepted_gateway(
    action, subcommand, has_https_route, gateway_url, accepted
):
    args = _action_args(action, subcommand)

    assert client_umrs._action_can_skip_zmq(args, gateway_url) is (
        has_https_route and accepted
    )


@pytest.mark.parametrize(
    ("action", "subcommand"),
    [("job", "cancel"), ("endpoint", "status"), ("endpoint", "stop")],
)
def test_a_named_server_keeps_zeromq(action, subcommand):
    args = _action_args(action, subcommand, server_ip="127.0.0.2")

    assert client_umrs._is_https_action(args, _GATEWAY) is False
    assert client_umrs._action_can_skip_zmq(args, _GATEWAY) is False


def test_completed_endpoint_stop_needs_the_zeromq_cleanup_job():
    """The generic HTTPS cancel route cannot reproduce this state transition."""
    store = MagicMock()
    provision = Job(
        job_id="provision-1",
        project_id="project-1",
        user_id="owner",
        job_type=JobType.ENDPOINT_PROVISION,
        spec={},
        idempotency_key="provision-key",
        status=JobStatus.COMPLETED,
    )
    cleanup = Job(
        job_id="cleanup-1",
        project_id=provision.project_id,
        user_id=provision.user_id,
        job_type=JobType.CLEANUP,
        spec={"target": "endpoint", "job_id": provision.job_id},
        idempotency_key="endpoint-cleanup:provision-1",
    )
    store.cancel_job.side_effect = InvalidTransitionError("already terminal")
    store.create_job.return_value = cleanup.job_id
    store.get_job.side_effect = lambda job_id: {
        provision.job_id: provision,
        cleanup.job_id: cleanup,
    }[job_id]
    store.get_attempts_for_job.return_value = []

    reply = json.loads(
        DurableJobCommandBackend(store).cancel(
            "owner", json.dumps({"job_id": provision.job_id})
        )
    )

    assert reply["status"] == "ok"
    assert reply["target_job_id"] == provision.job_id
    assert reply["job"]["job_id"] == cleanup.job_id
    assert reply["job"]["job_type"] == "cleanup"
    assert reply["job"]["spec"] == {"target": "endpoint", "job_id": provision.job_id}
    store.create_job.assert_called_once_with(
        project_id=provision.project_id,
        user_id=provision.user_id,
        job_type=JobType.CLEANUP,
        spec={"target": "endpoint", "job_id": provision.job_id},
        max_attempts=1,
        restart_policy=RestartPolicy.NEVER,
    )
    store.cancel_job.assert_called_once_with(
        provision.job_id, reason="cancelled by owner"
    )
