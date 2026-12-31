"""The durable model-staging request over the existing HTTPS transport."""

from __future__ import annotations

import json
from typing import Any

import pytest
from umrs.client import model_http
from umrs.client.transport import GatewayTransport, TransportConfig

_GATEWAY = "https://gateway.example/site"
_TOKEN = "test-token"
_STAGE_REQUEST = {
    "huggingface_id": "org/example-model",
    "name": "team-model",
    "scope": "project",
    "model_type": "llm",
    "project_id": "proj-123",
    "description": "Qwen 7B for our project",
    "serving_profile": {"tensor_parallel_size": 2},
}
_STAGE_REPLY = {
    "job_id": "job-stage-123",
    "message": "Model staging initiated",
    "model_name": "team-model",
    "target_scope": "project",
}


class _Response:
    def __init__(
        self,
        status: int,
        body: Any,
        *,
        code: str | None = None,
        request_id: str | None = None,
    ):
        self.status = status
        self.headers = {
            key: value
            for key, value in {
                "x-platform-error-code": code,
                "x-request-id": request_id,
            }.items()
            if value is not None
        }
        self._body = json.dumps(body).encode()

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def read(self):
        return self._body


class _Opener:
    def __init__(self, *responses: _Response):
        self.responses = list(responses)
        self.requests = []

    def open(self, request, timeout):
        self.requests.append((request, timeout))
        return self.responses.pop(0)


def _client(*responses: _Response) -> tuple[GatewayTransport, _Opener]:
    opener = _Opener(*responses)
    transport = GatewayTransport(TransportConfig(_GATEWAY, _TOKEN))
    transport._opener = opener
    return transport, opener


def test_stage_posts_durable_model_download():
    transport, opener = _client(_Response(202, _STAGE_REPLY))

    reply = model_http.stage(transport, **_STAGE_REQUEST)

    assert reply == {"status": "ok", **_STAGE_REPLY}
    assert len(opener.requests) == 1
    request, timeout = opener.requests[0]
    assert timeout == transport.config.timeout
    assert (request.method, request.full_url) == (
        "POST",
        f"{_GATEWAY}/gw/models/stage",
    )
    assert request.get_header("Authorization") == f"Bearer {_TOKEN}"
    assert json.loads(request.data) == _STAGE_REQUEST


def test_stage_keeps_http_error_reply():
    transport, opener = _client(
        _Response(
            409,
            {"detail": {"code": "models.conflict", "message": "Model already exists"}},
            code="models.conflict",
            request_id="req-stage-1",
        )
    )

    reply = model_http.stage(transport, **_STAGE_REQUEST)

    assert reply == {
        "status": "error",
        "message": "Model already exists",
        "code": "models.conflict",
        "http_status": 409,
        "request_id": "req-stage-1",
    }
    assert len(opener.requests) == 1


@pytest.mark.parametrize("body", [{"message": "missing job id"}, ["not", "a", "dict"]])
def test_stage_rejects_malformed_success_reply(body):
    transport, _opener = _client(_Response(202, body, request_id="req-stage-2"))

    reply = model_http.stage(transport, **_STAGE_REQUEST)

    assert reply == {
        "status": "error",
        "message": "The gateway answered, but not with UMRS data. "
        "Check the gateway address of the profile.",
        "code": "unexpected_reply",
        "http_status": 202,
        "request_id": "req-stage-2",
    }


def test_register_list_and_info_helpers_keep_their_contracts():
    entry = {
        "name": "linear-demo",
        "model_type": "script",
        "scope": "project",
        "storage_ref": "/models/linear-demo",
    }
    model = {"model_id": "mdl-123", **entry, "status": "available"}
    transport, opener = _client(
        _Response(201, model),
        _Response(200, {"models": [model], "total": 1}),
        _Response(200, model),
    )

    registered = model_http.register(transport, entry)
    listed = model_http._science_models(transport)
    info = model_http.info(transport, "mdl-123")

    assert registered == {"status": "ok", **model}
    assert listed == [model]
    assert info == {
        "status": "ok",
        **{key: value for key, value in model.items() if key != "status"},
        "model_status": "available",
    }
    assert [(request.method, request.full_url) for request, _timeout in opener.requests] == [
        ("POST", f"{_GATEWAY}/gw/models"),
        (
            "GET",
            f"{_GATEWAY}/gw/models?model_type=science&limit=1000&offset=0",
        ),
        ("GET", f"{_GATEWAY}/gw/models/mdl-123"),
    ]
    assert json.loads(opener.requests[0][0].data) == entry
