"""The administrator's model certification evidence command over HTTPS."""

from __future__ import annotations

import json
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

import client_umrs
import pytest
from umrs.client import transport as transport_module
from umrs.client.transport import HTTPResult

_GATEWAY = "https://gateway.example/site"
_MODEL_ID = "mdl-a/b c"
_CERTIFICATION = {
    "cert_id": "cert-1",
    "model_id": _MODEL_ID,
    "launcher_fingerprint": "launcher-sha256",
    "sif_version": "1.2.3",
    "sif_sha256": "abc123",
    "certified_config": {"context_length": 8192},
    "smoke_test_passed": True,
    "smoke_test_duration_ms": 123.5,
    "smoke_test_output_hash": "deadbeef",
    "smoke_test_prompt": "Say hello",
    "smoke_test_messages": [{"role": "user", "content": "Say hello"}],
    "certified_at": "2026-12-30T12:00:00+00:00",
    "expires_at": None,
    "tester": "alice",
    "notes": "Externally tested",
    "smoke_test_result": {
        "passed": True,
        "duration_ms": 123.5,
        "output_hash": "deadbeef",
        "prompt": "Say hello",
        "messages": [{"role": "user", "content": "Say hello"}],
    },
}


class _Gateway:
    def __init__(self):
        self.sent = []
        self.answer = HTTPResult(201, _CERTIFICATION)
        self.model_rows = [{"model_id": _MODEL_ID, "name": "model-a"}]

    def open(self, _transport, request):
        self.sent.append(request)
        if request.full_url.startswith(f"{_GATEWAY}/gw/models?"):
            return HTTPResult(
                200, {"models": self.model_rows, "total": len(self.model_rows)}
            )
        return self.answer


@pytest.fixture
def gateway(monkeypatch):
    fake = _Gateway()
    monkeypatch.setattr(
        transport_module.GatewayTransport,
        "_open",
        lambda self, req: fake.open(self, req),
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
        client_umrs, "resolve_connection", lambda **_kwargs: connection
    )
    monkeypatch.setattr(client_umrs, "_try_read_r4_token", lambda _name: "token")
    monkeypatch.setattr(
        client_umrs, "_resolve_session_jwt", lambda _connection: "token"
    )
    for name in ("MessageQueue", "_bootstrap_curve_session_or_exit"):
        monkeypatch.setattr(
            client_umrs,
            name,
            lambda *_args, **_kwargs: pytest.fail("ZeroMQ was opened"),
        )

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

    return Runner()


def _required_args(model_id=_MODEL_ID):
    return (
        "model",
        "certify",
        model_id,
        "--launcher-fingerprint",
        "launcher-sha256",
    )


def test_model_certify_records_evidence_over_https(umrs, gateway):
    code, out, err = umrs.command(
        "--output",
        "json",
        *_required_args(),
        "--sif-version",
        "1.2.3",
        "--sif-sha256",
        "abc123",
        "--certified-config",
        '{"context_length": 8192}',
        "--smoke-test-passed",
        "--smoke-test-duration-ms",
        "123.5",
        "--smoke-test-output-hash",
        "deadbeef",
        "--smoke-test-prompt",
        "Say hello",
        "--smoke-test-messages",
        '[{"role": "user", "content": "Say hello"}]',
        "--tester",
        "alice",
        "--notes",
        "Externally tested",
    )

    assert (code, err) == (0, "")
    assert json.loads(out) == {"status": "ok", **_CERTIFICATION}
    assert len(gateway.sent) == 1
    request = gateway.sent[0]
    assert request.method == "POST"
    assert request.full_url == (
        f"{_GATEWAY}/gw/models/mdl-a%2Fb%20c/certifications"
    )
    assert json.loads(request.data) == {
        "launcher_fingerprint": "launcher-sha256",
        "sif_version": "1.2.3",
        "sif_sha256": "abc123",
        "certified_config": {"context_length": 8192},
        "smoke_test_passed": True,
        "smoke_test_duration_ms": 123.5,
        "smoke_test_output_hash": "deadbeef",
        "smoke_test_prompt": "Say hello",
        "smoke_test_messages": [{"role": "user", "content": "Say hello"}],
        "tester": "alice",
        "notes": "Externally tested",
    }


def test_model_certify_text_names_the_record_without_printing_evidence(
    umrs, gateway
):
    record = {
        **_CERTIFICATION,
        "model_id": "mdl-safe",
        "cert_id": "cert-safe",
        "launcher_fingerprint": "launcher-secret",
        "smoke_test_passed": False,
        "smoke_test_prompt": "prompt-secret",
        "notes": "notes-secret",
    }
    gateway.answer = HTTPResult(201, record)

    code, out, _err = umrs.command(
        "model",
        "certify",
        "mdl-safe",
        "--launcher-fingerprint",
        "launcher-secret",
        "--smoke-test-prompt",
        "prompt-secret",
        "--notes",
        "notes-secret",
    )

    assert code == 0
    assert "mdl-safe" in out
    assert "cert-safe" in out
    assert record["certified_at"] in out
    assert "launcher-secret" not in out
    assert "prompt-secret" not in out
    assert "notes-secret" not in out
    assert json.loads(gateway.sent[0].data) == {
        "launcher_fingerprint": "launcher-secret",
        "sif_version": "",
        "sif_sha256": "",
        "certified_config": {},
        "smoke_test_passed": False,
        "smoke_test_duration_ms": 0.0,
        "smoke_test_output_hash": "",
        "smoke_test_prompt": "prompt-secret",
        "smoke_test_messages": [],
        "tester": "",
        "notes": "notes-secret",
    }


def test_model_certify_forwards_expiry_evidence(umrs, gateway):
    expires_at = "2027-01-02T03:04:05+05:30"
    certification = {**_CERTIFICATION, "expires_at": expires_at}
    gateway.answer = HTTPResult(201, certification)

    code, out, err = umrs.command(
        "--output", "json", *_required_args(), "--expires-at", expires_at
    )

    assert (code, err) == (0, "")
    assert json.loads(out) == {"status": "ok", **certification}
    assert len(gateway.sent) == 1
    request = gateway.sent[0]
    assert request.method == "POST"
    assert request.full_url == (
        f"{_GATEWAY}/gw/models/mdl-a%2Fb%20c/certifications"
    )
    assert json.loads(request.data)["expires_at"] == expires_at


@pytest.mark.parametrize("arguments", [("--expires-at",), ("--expires-at", "soon")])
def test_model_certify_rejects_missing_or_malformed_expiry(
    umrs, gateway, arguments
):
    code, out, err = umrs.command(*_required_args(), *arguments)

    assert (code, out) == (2, "")
    assert "--expires-at" in err
    assert gateway.sent == []


def test_model_certify_requires_a_launcher_fingerprint(umrs, gateway):
    code, _out, err = umrs.command("model", "certify", "mdl-1")

    assert code == 2
    assert "--launcher-fingerprint" in err
    assert gateway.sent == []


def test_model_certify_rejects_ambiguous_smoke_test_result(umrs, gateway):
    code, _out, err = umrs.command(
        *_required_args(), "--smoke-test-passed", "--smoke-test-failed"
    )

    assert code == 2
    assert "not allowed with argument" in err
    assert gateway.sent == []


@pytest.mark.parametrize(
    ("option", "value", "message"),
    [
        ("--certified-config", "[]", "certified-config must decode to a JSON object"),
        (
            "--smoke-test-messages",
            "{}",
            "smoke-test-messages must decode to a JSON array of objects",
        ),
        (
            "--smoke-test-messages",
            '["not an object"]',
            "smoke-test-messages must decode to a JSON array of objects",
        ),
    ],
)
def test_model_certify_validates_json_evidence(
    umrs, gateway, option, value, message
):
    code, out, _err = umrs.command(
        "--output", "json", *_required_args(), option, value
    )

    assert code == 1
    assert message in json.loads(out)["message"]
    assert gateway.sent == []


def test_model_certify_http_error_is_typed_and_not_retried(umrs, gateway, monkeypatch):
    gateway.answer = HTTPResult(
        403,
        {
            "detail": {
                "error": "forbidden",
                "message": "Only administrators can record model certifications",
            }
        },
        "forbidden",
        "req-1",
    )
    monkeypatch.setattr(
        client_umrs,
        "_action_model",
        lambda _ctx: pytest.fail("an HTTPS failure must not fall back to ZeroMQ"),
    )

    code, out, _err = umrs.command("--output", "json", *_required_args())

    reply = json.loads(out)
    assert code == 1
    assert reply["status"] == "error"
    assert reply["code"] == "forbidden"
    assert reply["http_status"] == 403
    assert reply["request_id"] == "req-1"
    assert len(gateway.sent) == 1


def test_model_certify_without_https_returns_the_typed_refusal(
    umrs, gateway, monkeypatch
):
    monkeypatch.setattr(client_umrs, "_get_gateway_url_from_ctx", lambda _ctx: None)

    code, out, _err = umrs.command("--output", "json", *_required_args())

    reply = json.loads(out)
    assert code == 1
    assert reply["status"] == "error"
    assert "https gateway address" in reply["message"]
    assert gateway.sent == []


def _assert_show_request(umrs, gateway, cert_id, path):
    code, out, err = umrs.command(
        "--output", "json", "model", "certification", "show", _MODEL_ID, cert_id
    )

    assert (code, err) == (0, "")
    assert len(gateway.sent) == 1
    request = gateway.sent[-1]
    assert request.method == "GET"
    assert request.full_url == path
    assert request.data is None
    return out


def _assert_show_text(umrs, gateway, cert_id, record):
    code, out, err = umrs.command(
        "model", "certification", "show", _MODEL_ID, cert_id
    )

    assert (code, err) == (0, "")
    assert cert_id in out
    assert _MODEL_ID in out
    assert record["certified_at"] in out
    assert record["launcher_fingerprint"] not in out
    assert record["smoke_test_prompt"] not in out
    assert record["notes"] not in out
    assert len(gateway.sent) == 2


def _assert_invalidate_request(umrs, gateway, cert_id, path, reason):
    code, out, err = umrs.command(
        "--output",
        "json",
        "model",
        "certification",
        "invalidate",
        _MODEL_ID,
        cert_id,
        "--reason",
        reason,
    )

    assert (code, err) == (0, "")
    assert len(gateway.sent) == 3
    request = gateway.sent[-1]
    assert request.method == "POST"
    assert request.full_url == f"{path}/invalidate"
    assert json.loads(request.data) == {"reason": reason}
    return out


def _assert_invalidate_output(out, record, cert_id, reason, invalidated_at):
    reply = json.loads(out)
    assert reply["cert_id"] == cert_id
    assert reply["invalidated_at"] == invalidated_at
    assert reply["invalidated_reason"] == reason
    assert reply["smoke_test_prompt"] == record["smoke_test_prompt"]


def _assert_invalidate_text(umrs, gateway, cert_id, reason):
    code, out, err = umrs.command(
        "model", "certification", "invalidate", _MODEL_ID, cert_id, "--reason", reason
    )

    assert (code, err) == (0, "")
    assert reason in out
    assert len(gateway.sent) == 4


def _assert_empty_reasons(umrs, gateway, cert_id):
    for empty_reason in ("", " \t\n"):
        code, out, _err = umrs.command(
            "--output",
            "json",
            "model",
            "certification",
            "invalidate",
            _MODEL_ID,
            cert_id,
            "--reason",
            empty_reason,
        )
        reply = json.loads(out)
        assert code == 1
        assert reply["status"] == "error"
        assert reply["code"] == "invalidation_reason_required"
        assert "reason" in reply["message"]
        assert len(gateway.sent) == 4


def _assert_http_error(umrs, gateway, monkeypatch, cert_id):
    gateway.answer = HTTPResult(
        403,
        {"detail": {"error": "forbidden", "message": "Administrator required"}},
        "forbidden",
        "req-certification",
    )
    monkeypatch.setattr(
        client_umrs,
        "_action_model",
        lambda _ctx: pytest.fail("an HTTPS failure must not fall back to ZeroMQ"),
    )
    code, out, _err = umrs.command(
        "--output", "json", "model", "certification", "show", _MODEL_ID, cert_id
    )

    reply = json.loads(out)
    assert code == 1
    assert reply["status"] == "error"
    assert reply["code"] == "forbidden"
    assert reply["http_status"] == 403
    assert reply["request_id"] == "req-certification"
    assert len(gateway.sent) == 5


def test_model_certification_show_and_invalidate_over_https(umrs, gateway, monkeypatch):
    cert_id = "cert/a b"
    record = {**_CERTIFICATION, "cert_id": cert_id}
    path = f"{_GATEWAY}/gw/models/mdl-a%2Fb%20c/certifications/cert%2Fa%20b"
    gateway.answer = HTTPResult(200, record)

    out = _assert_show_request(umrs, gateway, cert_id, path)
    assert json.loads(out) == {"status": "ok", **record}
    _assert_show_text(umrs, gateway, cert_id, record)

    reason = "Superseded by newer evidence"
    invalidated_at = "2026-12-31T12:00:00+00:00"
    gateway.answer = HTTPResult(
        200,
        {
            **record,
            "invalidated_at": invalidated_at,
            "invalidated_reason": reason,
        },
    )
    out = _assert_invalidate_request(umrs, gateway, cert_id, path, reason)
    _assert_invalidate_output(out, record, cert_id, reason, invalidated_at)
    _assert_invalidate_text(umrs, gateway, cert_id, reason)
    _assert_empty_reasons(umrs, gateway, cert_id)
    _assert_http_error(umrs, gateway, monkeypatch, cert_id)


def _certification_list_records():
    return [
        _CERTIFICATION,
        {
            **_CERTIFICATION,
            "cert_id": "cert-old",
            "expires_at": "2026-12-31T12:00:00+00:00",
            "invalidated_at": "2026-12-30T13:00:00+00:00",
            "invalidated_reason": "Superseded by newer evidence",
        },
    ]


def _assert_certification_list_json(
    umrs, gateway, records, path, *arguments, query=""
):
    code, out, err = umrs.command(
        "--output",
        "json",
        "model",
        "certification",
        "list",
        _MODEL_ID,
        "--limit",
        "2",
        "--offset",
        "1",
        *arguments,
    )
    assert (code, err) == (0, "")
    assert len(gateway.sent) == 2
    lookup = gateway.sent[0]
    assert lookup.method == "GET"
    assert lookup.full_url == (
        f"{_GATEWAY}/gw/models?model_type=science&limit=1000&offset=0"
    )
    request = gateway.sent[-1]
    assert request.method == "GET"
    assert request.full_url == f"{path}?limit=2&offset=1{query}"
    assert request.data is None
    assert json.loads(out) == {"status": "ok", "certifications": records}


def _assert_certification_list_text(umrs, gateway, path, *arguments, query=""):
    code, out, err = umrs.command(
        "model", "certification", "list", _MODEL_ID, *arguments
    )
    assert (code, err, len(gateway.sent), gateway.sent[-1].full_url) == (
        0,
        "",
        4,
        f"{path}?limit=100&offset=0{query}",
    )
    for value in (
        "cert-1",
        "cert-old",
        "True",
        "2026-12-31T12:00:00+00:00",
    ):
        assert value in out
    for value in (
        "Say hello",
        "Externally tested",
        "deadbeef",
        "Superseded by newer evidence",
    ):
        assert value not in out
    assert all(len(line) <= 350 for line in out.splitlines())


def _assert_empty_certification_list(umrs, gateway):
    gateway.answer = HTTPResult(200, [])
    code, out, err = umrs.command("model", "certification", "list", _MODEL_ID)
    assert (code, err) == (0, "")
    assert len(gateway.sent) == 6
    assert "No model certification evidence found." in out
    code, out, err = umrs.command(
        "--output", "json", "model", "certification", "list", _MODEL_ID
    )
    assert (code, err) == (0, "")
    assert json.loads(out) == {
        "status": "ok",
        "certifications": [],
    }
    assert len(gateway.sent) == 8


def _assert_bounded_certification_list_text(umrs, gateway):
    oversized = "x" * 500
    gateway.answer = HTTPResult(
        200,
        [
            {
                "cert_id": oversized,
                "certified_at": oversized,
                "smoke_test_passed": False,
                "expires_at": oversized,
                "invalidated_at": oversized,
            }
        ],
    )

    code, out, err = umrs.command("model", "certification", "list", _MODEL_ID)

    assert (code, err) == (0, "")
    assert "False" in out
    assert oversized not in out
    assert all(len(line) <= 350 for line in out.splitlines())
    assert len(gateway.sent) == 10


def test_model_certification_list_over_https(umrs, gateway):
    records = _certification_list_records()
    path = f"{_GATEWAY}/gw/models/mdl-a%2Fb%20c/certifications"
    gateway.answer = HTTPResult(200, records)

    _assert_certification_list_json(umrs, gateway, records, path)
    _assert_certification_list_text(umrs, gateway, path)
    _assert_empty_certification_list(umrs, gateway)
    _assert_bounded_certification_list_text(umrs, gateway)


def test_model_certification_list_active_only_over_https(umrs, gateway):
    records = _certification_list_records()
    gateway.answer = HTTPResult(200, records)

    code, out, err = umrs.command(
        "--output",
        "json",
        "model",
        "certification",
        "list",
        _MODEL_ID,
        "--active-only",
    )

    assert (code, err) == (0, "")
    assert json.loads(out) == {"status": "ok", "certifications": records}
    assert len(gateway.sent) == 2
    request = gateway.sent[-1]
    assert request.method == "GET"
    assert request.full_url == (
        f"{_GATEWAY}/gw/models/mdl-a%2Fb%20c/certifications"
        "?limit=100&offset=0&active_only=true"
    )


def test_model_certification_list_filters_launcher_fingerprint_over_https(
    umrs, gateway
):
    records = _certification_list_records()
    path = f"{_GATEWAY}/gw/models/mdl-a%2Fb%20c/certifications"
    fingerprint = "launcher/a b+c"
    gateway.answer = HTTPResult(200, records)

    _assert_certification_list_json(
        umrs,
        gateway,
        records,
        path,
        "--launcher-fingerprint",
        fingerprint,
        query="&launcher_fingerprint=launcher%2Fa+b%2Bc",
    )
    _assert_certification_list_text(
        umrs,
        gateway,
        path,
        "--launcher-fingerprint",
        fingerprint,
        query="&launcher_fingerprint=launcher%2Fa+b%2Bc",
    )


def test_model_certification_list_combines_launcher_fingerprint_and_active_only(
    umrs, gateway
):
    records = _certification_list_records()
    fingerprint = "launcher/a b+c"
    gateway.answer = HTTPResult(200, records)

    code, out, err = umrs.command(
        "--output",
        "json",
        "model",
        "certification",
        "list",
        _MODEL_ID,
        "--active-only",
        "--launcher-fingerprint",
        fingerprint,
    )

    assert (code, err) == (0, "")
    assert json.loads(out) == {"status": "ok", "certifications": records}
    assert len(gateway.sent) == 2
    request = gateway.sent[-1]
    assert request.method == "GET"
    assert request.full_url == (
        f"{_GATEWAY}/gw/models/mdl-a%2Fb%20c/certifications"
        "?limit=100&offset=0&active_only=true"
        "&launcher_fingerprint=launcher%2Fa+b%2Bc"
    )


def test_model_certification_list_refuses_an_ambiguous_name(umrs, gateway):
    gateway.model_rows = [
        {"model_id": "mdl-one", "name": "shared", "scope": "user"},
        {"model_id": "mdl-two", "name": "shared", "scope": "shared"},
    ]

    code, out, err = umrs.command(
        "--output", "json", "model", "certification", "list", "shared"
    )

    assert (code, err) == (1, "")
    reply = json.loads(out)
    assert reply["status"] == "error"
    assert reply["code"] == "model_ambiguous"
    assert "mdl-one" in reply["message"]
    assert "mdl-two" in reply["message"]
    assert len(gateway.sent) == 1


def test_model_certification_list_keeps_http_errors_typed(umrs, gateway):
    gateway.answer = HTTPResult(
        403,
        {"detail": {"error": "forbidden", "message": "Administrator required"}},
        "forbidden",
        "req-certification-list",
    )

    code, out, err = umrs.command(
        "--output", "json", "model", "certification", "list", _MODEL_ID
    )

    assert (code, err) == (1, "")
    assert json.loads(out) == {
        "status": "error",
        "message": "Administrator required",
        "code": "forbidden",
        "http_status": 403,
        "request_id": "req-certification-list",
    }
    assert len(gateway.sent) == 2


def test_model_certification_list_without_https_returns_the_typed_refusal(
    umrs, gateway, monkeypatch
):
    monkeypatch.setattr(client_umrs, "_get_gateway_url_from_ctx", lambda _ctx: None)

    code, out, err = umrs.command(
        "--output", "json", "model", "certification", "list", _MODEL_ID
    )

    assert (code, err) == (1, "")
    reply = json.loads(out)
    assert reply["status"] == "error"
    assert "https gateway address" in reply["message"]
    assert gateway.sent == []
