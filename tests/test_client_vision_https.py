"""Vision inference commands and their verified-project routes over HTTPS."""

from __future__ import annotations

import json
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import client_umrs
import httpx
import pytest
import umrs.api.vision as vision_api
from fastapi import FastAPI
from fastapi.testclient import TestClient
from umrs.client import transport as transport_module
from umrs.client.transport import HTTPResult, TransportConfig
from umrs.orchestrator.endpoint_registry import EndpointRegistry, EndpointStatus

from umrs_protocol.handshake_hmac import sign_claims

_GATEWAY = "https://gateway.example/site"
_SECRET = "vision-route-test-secret"
_PROJECT = "project-a"


class _Gateway:
    def __init__(self):
        self.sent = []
        self.answer = HTTPResult(200, {"task_id": "task-1", "status": "queued"})

    def open(self, _transport, request):
        self.sent.append(request)
        return self.answer


@pytest.fixture
def gateway(monkeypatch):
    fake = _Gateway()
    monkeypatch.setattr(
        transport_module.GatewayTransport,
        "_open",
        lambda self, request: fake.open(self, request),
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
    monkeypatch.setattr(client_umrs, "resolve_connection", lambda **_kwargs: connection)
    monkeypatch.setattr(
        client_umrs,
        "_https_transport",
        lambda ctx: transport_module.GatewayTransport(
            TransportConfig(ctx.connection.gateway_url, "token")
        ),
    )
    for name in ("MessageQueue", "_bootstrap_curve_session_or_exit"):
        monkeypatch.setattr(
            client_umrs,
            name,
            lambda *_args, **_kwargs: pytest.fail("vision opened ZeroMQ"),
        )

    class Runner:
        def command(self, *args):
            monkeypatch.setattr("sys.argv", ["umrs", *args])
            with pytest.raises(SystemExit) as exited:
                client_umrs.main()
            return exited.value.code, capsys.readouterr().out

    runner = Runner()
    runner.connection = connection
    return runner


def test_vision_submit_posts_the_inference_and_prints_the_reply(umrs, gateway):
    gateway.answer = HTTPResult(
        200, {"task_id": "task-1", "job_id": "vision-1", "status": "queued"}
    )

    code, out = umrs.command(
        "vision",
        "submit",
        "project-a/images/cell.png",
        "--model",
        "sam3",
        "--endpoint-id",
        "vision-1",
        "--adapter",
        "sam3",
        "--config",
        '{"prompt": "cell"}',
        "--output-bucket",
        "vision-results",
        "--ttl-sec",
        "120",
    )

    assert code == 0
    assert len(gateway.sent) == 1
    request = gateway.sent[0]
    assert request.get_method() == "POST"
    assert request.full_url == f"{_GATEWAY}/gw/vision/infer/submit"
    assert json.loads(request.data) == {
        "image_uri": "project-a/images/cell.png",
        "inference_config": {"prompt": "cell"},
        "model": "sam3",
        "endpoint_id": "vision-1",
        "adapter": "sam3",
        "output_bucket": "vision-results",
        "ttl_sec": 120,
    }
    assert "task-1" in out
    assert "vision-1" in out


def test_vision_submit_accepts_the_r4_config_options(umrs, gateway):
    code, out = umrs.command(
        "vision",
        "submit",
        "s3://bucket/project-a/cell.png",
        "--config-json",
        '{"prompt": "cell", "threshold": 0.1}',
        "--config",
        "threshold=0.8",
        "--config",
        "mask=true",
        "--config",
        "count=3",
        "--config",
        "label=none",
    )

    assert code == 0
    assert len(gateway.sent) == 1
    assert json.loads(gateway.sent[0].data)["inference_config"] == {
        "prompt": "cell",
        "threshold": 0.8,
        "mask": True,
        "count": 3,
        "label": None,
    }
    assert "task-1" in out


@pytest.mark.parametrize("action", ["status", "get", "cancel"])
def test_vision_task_commands_use_their_route_and_print_the_reply(umrs, gateway, action):
    gateway.answer = HTTPResult(
        200, {"task_id": "task-1", "status": action, "marker": f"{action}-reply"}
    )

    code, out = umrs.command(
        "vision",
        action,
        "task/1",
        "--model",
        "sam3",
        "--endpoint-id",
        "job-vision",
    )

    assert code == 0
    assert len(gateway.sent) == 1
    request = gateway.sent[0]
    assert request.get_method() == ("POST" if action == "cancel" else "GET")
    url = urlsplit(request.full_url)
    assert url.path == f"/site/gw/vision/infer/{action}"
    assert parse_qs(url.query) == {
        "task_id": ["task/1"],
        "model": ["sam3"],
        "endpoint_id": ["job-vision"],
    }
    assert request.data is None
    assert f"{action}-reply" in out


def test_vision_json_output_contains_the_server_reply(umrs, gateway):
    answer = {"task_id": "task-1", "status": "running", "progress": 0.5}
    gateway.answer = HTTPResult(200, answer)

    code, out = umrs.command("--output", "json", "vision", "status", "task-1")

    assert code == 0
    assert json.loads(out) == {"status": "ok", "reply": answer}


def test_vision_refusal_is_printed_and_fails(umrs, gateway):
    gateway.answer = HTTPResult(
        403,
        {"detail": {"code": "verified.forbidden", "message": "outside the project"}},
        platform_error_code="verified.forbidden",
    )

    code, out = umrs.command("vision", "cancel", "task-1")

    assert code == 1
    assert "outside the project" in out
    assert "verified.forbidden" in out


@pytest.mark.parametrize("gateway_url", [None, "http://gateway.example"])
def test_vision_needs_an_https_gateway(umrs, gateway, gateway_url):
    umrs.connection.gateway_url = gateway_url

    code, out = umrs.command("vision", "status", "task-1")

    assert (code, gateway.sent) == (1, [])
    assert "vision status needs an https gateway address" in out


def test_vision_does_not_fall_back_to_a_named_zeromq_server(umrs, gateway):
    code, out = umrs.command("--server-ip", "127.0.0.2", "vision", "cancel", "task-1")

    assert (code, gateway.sent) == (1, [])
    assert "asks the gateway of the profile" in out


def test_top_level_help_lists_vision(umrs):
    code, out = umrs.command("--help")

    assert code == 0
    assert "vision" in out


class _S3Config:
    bucket = "umrs-files"
    default_ttl = 3600
    max_ttl = 86400

    def get_client(self):
        return object()


def _registry() -> EndpointRegistry:
    registry = EndpointRegistry()
    endpoint = registry.register(
        project_id=_PROJECT,
        model="sam3",
        job_id="job-vision",
        host="node-a",
        port=3001,
        backend="slurm",
        metadata={
            "model_type": "vision",
            "serving_backend": "bentoml",
            "service_kind": "bentoml_vision",
            "service_url": "http://node-a:3001",
            "vision_adapter": "sam3",
        },
    )
    endpoint.status = EndpointStatus.READY
    return registry


def _verified_headers(project=_PROJECT):
    return {
        "X-User-ID": "alice",
        "X-Verified-Project-ID": project,
        "X-Verified-Is-Admin": "false",
        "X-Verified-HMAC": sign_claims(_SECRET, "alice", project, False),
    }


@pytest.fixture
def vision_app(monkeypatch):
    monkeypatch.setenv("UMRS_AUTH_MODE", "strict")
    monkeypatch.setenv("UMRS_HANDSHAKE_HMAC_SECRET", _SECRET)
    monkeypatch.setattr(vision_api, "generate_presigned_get", lambda *_args, **_kwargs: "get-url")
    monkeypatch.setattr(vision_api, "generate_presigned_put", lambda *_args, **_kwargs: "put-url")
    calls = []

    async def fake_request(endpoint, method, path, **kwargs):
        calls.append((endpoint.project_id, method, path, kwargs))
        return httpx.Response(200, json={"task_id": "task-1", "status": "ok"})

    monkeypatch.setattr(vision_api, "_request_endpoint", fake_request)
    app = FastAPI()
    app.include_router(vision_api.router)
    app.dependency_overrides[vision_api.get_registry] = _registry
    app.dependency_overrides[vision_api.get_s3_config] = _S3Config
    with TestClient(app) as client:
        yield client, calls
    app.dependency_overrides.clear()


def _route_request(client, action, headers):
    path = f"/umrs/vision/infer/{action}"
    if action == "submit":
        return client.post(
            path,
            headers=headers,
            json={"image_uri": "project-a/images/cell.png", "model": "sam3"},
        )
    method = client.post if action == "cancel" else client.get
    return method(path, headers=headers, params={"task_id": "task-1"})


@pytest.mark.parametrize("action", ["submit", "status", "get", "cancel"])
def test_vision_routes_refuse_a_raw_header_for_another_project(vision_app, action):
    client, calls = vision_app
    headers = {**_verified_headers(), "X-Project-ID": "project-b"}

    response = _route_request(client, action, headers)

    assert response.status_code == 403
    assert calls == []


@pytest.mark.parametrize("action", ["submit", "status", "get", "cancel"])
def test_vision_routes_use_the_verified_project(vision_app, action):
    client, calls = vision_app

    response = _route_request(client, action, _verified_headers())

    assert response.status_code == 200
    assert len(calls) == 1
    assert calls[0][0] == _PROJECT
