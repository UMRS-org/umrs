"""Strict saved-envelope validation and one-shot interactive plan commit."""

import http.client
import io
import json
from datetime import datetime, timezone

import pytest
import umrs.agent_mcp.workflow_commit as workflow_commit_module
from umrs.agent_mcp.config import MCPConfig
from umrs.agent_mcp.http import GatewayTransport, HTTPResult
from umrs.agent_mcp.workflow_commit import (
    MAX_PLAN_FILE_BYTES,
    PlanCommitError,
    commit_saved_plan,
    load_saved_plan,
)

DIGEST = "a" * 64
PLAN_ID = f"plan-{DIGEST[:24]}"
FUTURE = "2999-01-01T00:00:00Z"
BASELINE_SIGNED_FIELDS = (
    "project_id",
    "user_id",
    "workflow_name",
    "version",
    "source_sha256",
    "parameters",
    "input_files",
    "lane",
    "partition",
    "account",
    "gpu_steps",
    "max_wall_seconds",
    "max_gpu_hours",
    "expires_at",
)


class TTYText(io.StringIO):
    def isatty(self):
        return True


class RecordingClient:
    def __init__(self, result=None, exception=None):
        self.result = result or HTTPResult(200, {"execution_id": "exec-1"})
        self.exception = exception
        self.calls = []

    def request(self, method, path, **kwargs):
        self.calls.append((method, path, kwargs))
        if self.exception is not None:
            raise self.exception
        return self.result


def plan_envelope():
    signed = {
        "project_id": "demo",
        "user_id": "alice",
        "workflow_name": "a/b c",
        "version": "v1",
        "source_sha256": "b" * 64,
        "parameters": {"message": "line one\nline two"},
        "input_files": [],
        "lane": "inproc",
        "partition": None,
        "account": None,
        "gpu_steps": 0,
        "max_wall_seconds": 60,
        "max_gpu_hours": 0.0,
        "expires_at": FUTURE,
        "future_signed_field": {"preserve": ["all", "values"]},
    }
    result = {
        "status": "ok",
        "plan_id": PLAN_ID,
        "digest": DIGEST,
        "expires_at": FUTURE,
        "signed": signed,
        "workflow_name": signed["workflow_name"],
        "version": "v1",
        "source_sha256": signed["source_sha256"],
        "steps": [
            {
                "name": "unsafe\u001b[31m\nname",
                "lane": "inproc",
                "gate": False,
                "gpu": False,
                "gpus": 0,
                "attempt_seconds": 60,
                "attempts": 1,
                "max_wall_seconds": 60,
            }
        ],
        "lane": "inproc",
        "partition": None,
        "account": None,
        "gpu_steps": 0,
        "max_wall_seconds": 60,
        "max_gpu_hours": 0.0,
        "quota": {"active_units": 0, "max_units": 2},
        "auto_commit_max_gpu_hours": None,
        "require_plan": True,
        "auto_commit_allowed": False,
        "requires_intent": False,
        "grant_id": None,
    }
    return {
        "ok": True,
        "http_status": 200,
        "platform_error_code": None,
        "request_id": "request-unverified",
        "result": result,
    }


def write_json(tmp_path, value=...):
    path = tmp_path / "plan.json"
    documented = plan_envelope() if value is ... else value
    path.write_text(json.dumps(documented), encoding="utf-8")
    return path


def assert_refusal(tmp_path, value, code):
    with pytest.raises(PlanCommitError) as caught:
        load_saved_plan(write_json(tmp_path, value))
    assert caught.value.code == code


def test_loads_only_the_standalone_envelope_and_preserves_signed_extensions(tmp_path):
    plan = load_saved_plan(write_json(tmp_path))
    assert plan.signed["future_signed_field"] == {"preserve": ["all", "values"]}
    assert plan.commit_path == "/umrs/workflows/a%2Fb%20c/commit"
    assert plan.request_id == "request-unverified"


@pytest.mark.parametrize(
    ("outer_grant", "signed_grant"),
    [("absent", "absent"), (None, "absent"), ("absent", None), (None, None)],
)
def test_absent_and_null_grants_are_accepted_consistently(tmp_path, outer_grant, signed_grant):
    envelope = plan_envelope()
    for container, value in (
        (envelope["result"], outer_grant),
        (envelope["result"]["signed"], signed_grant),
    ):
        if value == "absent":
            container.pop("grant_id", None)
        else:
            container["grant_id"] = value
    assert load_saved_plan(write_json(tmp_path, envelope)).signed is not None


@pytest.mark.parametrize("location", ["result", "signed"])
def test_every_non_null_grant_is_refused_before_tty_or_http(tmp_path, location):
    envelope = plan_envelope()
    envelope["result"].pop("grant_id", None)
    envelope["result"]["signed"].pop("grant_id", None)
    target = envelope["result"] if location == "result" else envelope["result"]["signed"]
    target["grant_id"] = "grt-not-allowed"
    client = RecordingClient()
    stdin, stderr = TTYText(f"COMMIT {DIGEST}\n"), TTYText()
    return_code = commit_saved_plan(
        write_json(tmp_path, envelope), stdin=stdin, stderr=stderr, client=client
    )
    assert return_code == 2
    assert client.calls == []
    assert stdin.tell() == 0
    assert "plan_grant_forbidden" in stderr.getvalue()


@pytest.mark.parametrize("shape", ["raw", "wrapper", "bare", "list", "null"])
def test_rejects_non_envelope_json_shapes(tmp_path, shape):
    valid = plan_envelope()
    values = {
        "raw": valid["result"],
        "wrapper": {"structured_content": valid, "content": [], "isError": False},
        "bare": {"signed": valid["result"]["signed"], "digest": DIGEST},
        "list": [],
        "null": None,
    }
    assert_refusal(tmp_path, values[shape], "invalid_plan_envelope")


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("ok", False),
        ("http_status", 201),
        ("http_status", True),
        ("platform_error_code", "workflows.plan_required"),
        ("request_id", 7),
    ],
)
def test_rejects_error_or_mistyped_envelopes(tmp_path, key, value):
    envelope = plan_envelope()
    envelope[key] = value
    assert_refusal(tmp_path, envelope, "invalid_plan_envelope")


def test_rejects_envelope_extra_key_and_truncated_result(tmp_path):
    extra = plan_envelope()
    extra["content"] = "not part of the standalone envelope"
    assert_refusal(tmp_path, extra, "invalid_plan_envelope")
    truncated = plan_envelope()
    del truncated["result"]["steps"]
    assert_refusal(tmp_path, truncated, "invalid_plan_response")


def test_rejects_duplicate_keys_at_any_depth(tmp_path):
    path = tmp_path / "duplicate.json"
    path.write_text('{"ok":true,"ok":true}', encoding="utf-8")
    with pytest.raises(PlanCommitError, match="duplicate JSON key") as caught:
        load_saved_plan(path)
    assert caught.value.code == "duplicate_json_key"
    nested = json.dumps(plan_envelope()).replace(
        '"signed": {', '"signed": {"workflow_name":"first","workflow_name":"second",', 1
    )
    path.write_text(nested, encoding="utf-8")
    with pytest.raises(PlanCommitError, match="duplicate JSON key") as caught:
        load_saved_plan(path)
    assert caught.value.code == "duplicate_json_key"


@pytest.mark.parametrize("number", ["NaN", "Infinity", "-Infinity", "1e999"])
def test_rejects_nonfinite_json_numbers(tmp_path, number):
    path = tmp_path / "nonfinite.json"
    path.write_text('{"number":' + number + "}", encoding="utf-8")
    with pytest.raises(PlanCommitError) as caught:
        load_saved_plan(path)
    assert caught.value.code == "nonfinite_json"


def test_rejects_malformed_non_object_and_oversize_files(tmp_path):
    malformed = tmp_path / "malformed.json"
    malformed.write_text('{"ok":true,', encoding="utf-8")
    with pytest.raises(PlanCommitError) as caught:
        load_saved_plan(malformed)
    assert caught.value.code == "invalid_plan_json"
    oversized = tmp_path / "oversized.json"
    oversized.write_bytes(b" " * (MAX_PLAN_FILE_BYTES + 1))
    with pytest.raises(PlanCommitError) as caught:
        load_saved_plan(oversized)
    assert caught.value.code == "plan_file_too_large"


@pytest.mark.parametrize(
    ("field", "value", "code"),
    [
        ("status", "error", "invalid_plan_response"),
        ("digest", "A" * 64, "invalid_plan_response"),
        ("digest", "a" * 63, "invalid_plan_response"),
        ("plan_id", "plan-other", "invalid_plan_response"),
        ("requires_intent", True, "plan_requires_intent"),
        ("requires_intent", 0, "plan_requires_intent"),
        ("requires_intent", None, "plan_requires_intent"),
        ("steps", [{"broken": True}], "invalid_plan_response"),
    ],
)
def test_rejects_invalid_plan_response_fields(tmp_path, field, value, code):
    envelope = plan_envelope()
    if value is None and field == "requires_intent":
        del envelope["result"][field]
    else:
        envelope["result"][field] = value
    assert_refusal(tmp_path, envelope, code)


@pytest.mark.parametrize("field", BASELINE_SIGNED_FIELDS)
def test_every_baseline_signed_field_is_required_before_tty_or_http(tmp_path, field):
    envelope = plan_envelope()
    del envelope["result"]["signed"][field]
    client = RecordingClient()
    stdin, stderr = TTYText(f"COMMIT {DIGEST}\n"), TTYText()
    return_code = commit_saved_plan(
        write_json(tmp_path, envelope), stdin=stdin, stderr=stderr, client=client
    )
    assert return_code == 2
    assert client.calls == []
    assert stdin.tell() == 0
    assert "invalid_plan_response" in stderr.getvalue()
    assert field in stderr.getvalue()


@pytest.mark.parametrize("expires_at", ["2000-01-01T00:00:00", "not-a-time", 7, None])
def test_signed_expiry_must_be_timezone_aware_iso8601(tmp_path, expires_at):
    envelope = plan_envelope()
    envelope["result"]["signed"]["expires_at"] = expires_at
    envelope["result"]["expires_at"] = expires_at
    assert_refusal(tmp_path, envelope, "invalid_plan_response")


def test_terminal_z_expiry_uses_the_python310_iso_subset(tmp_path, monkeypatch):
    class Python310Datetime(datetime):
        @classmethod
        def fromisoformat(cls, value):
            if value.endswith("Z"):
                raise ValueError("Python 3.10 does not accept trailing Z")
            return datetime.fromisoformat(value)

    monkeypatch.setattr(workflow_commit_module, "datetime", Python310Datetime)
    plan = load_saved_plan(write_json(tmp_path))

    assert plan.expires_at.isoformat() == "2999-01-01T00:00:00+00:00"


@pytest.mark.parametrize(
    ("field", "contradiction"),
    [
        ("project_id", "another-project"),
        ("user_id", "another-user"),
        ("workflow_name", "another"),
        ("version", "v2"),
        ("source_sha256", "c" * 64),
        ("parameters", {"message": "changed"}),
        ("input_files", ["changed.txt"]),
        ("expires_at", "2999-01-02T00:00:00Z"),
        ("lane", "hpc"),
        ("partition", "gpu"),
        ("account", "different-account"),
        ("gpu_steps", 1),
        ("max_wall_seconds", 120),
        ("max_gpu_hours", 1.5),
    ],
)
def test_rejects_every_contradictory_duplicated_field(tmp_path, field, contradiction):
    envelope = plan_envelope()
    envelope["result"][field] = contradiction
    assert_refusal(tmp_path, envelope, "plan_contradiction")


def test_local_expiry_is_refused_before_review_or_http(tmp_path, capsys):
    envelope = plan_envelope()
    expired = "2000-01-01T00:00:00Z"
    envelope["result"]["signed"]["expires_at"] = expired
    envelope["result"]["expires_at"] = expired
    client = RecordingClient()
    stdin, stderr = TTYText(f"COMMIT {DIGEST}\n"), TTYText()
    return_code = commit_saved_plan(
        write_json(tmp_path, envelope), stdin=stdin, stderr=stderr, client=client
    )
    assert return_code == 2
    assert client.calls == []
    assert stdin.tell() == 0
    assert "plan_expired" in stderr.getvalue()
    assert ">" not in stderr.getvalue()
    assert capsys.readouterr().out == ""


def test_expiry_is_rechecked_once_after_confirmation(tmp_path):
    path = write_json(tmp_path)
    times = iter([0.0, float(datetime(3000, 1, 1, tzinfo=timezone.utc).timestamp())])
    client = RecordingClient()
    stdin, stderr = TTYText(f"COMMIT {DIGEST}\n"), TTYText()
    return_code = commit_saved_plan(
        path, stdin=stdin, stderr=stderr, client=client, now=lambda: next(times)
    )
    assert return_code == 2
    assert client.calls == []
    assert stdin.tell() > 0
    assert "plan_expired" in stderr.getvalue()


@pytest.mark.parametrize(("stdin_tty", "stderr_tty"), [(False, True), (True, False)])
def test_non_tty_refuses_without_reading_confirmation_or_http(tmp_path, stdin_tty, stderr_tty):
    input_stream = TTYText(f"COMMIT {DIGEST}\n") if stdin_tty else io.StringIO("unread")
    error_stream = TTYText() if stderr_tty else io.StringIO()
    client = RecordingClient()
    return_code = commit_saved_plan(
        write_json(tmp_path), stdin=input_stream, stderr=error_stream, client=client
    )
    assert return_code == 2
    assert input_stream.tell() == 0
    assert client.calls == []
    assert "interactive_terminal_required" in error_stream.getvalue()


@pytest.mark.parametrize(
    "response", ["", f"COMMIT {DIGEST}", "COMMIT wrong\n", f" COMMIT {DIGEST}\n"]
)
def test_eof_or_wrong_confirmation_has_one_prompt_and_no_http(tmp_path, response):
    input_stream, error_stream = TTYText(response), TTYText()
    client = RecordingClient()
    return_code = commit_saved_plan(
        write_json(tmp_path), stdin=input_stream, stderr=error_stream, client=client
    )
    assert return_code == 2
    assert error_stream.getvalue().count("Type exactly COMMIT") == 1
    assert client.calls == []


def test_ctrl_c_returns_130_without_http(tmp_path):
    class InterruptingTTY(TTYText):
        def readline(self):
            raise KeyboardInterrupt

    client = RecordingClient()
    return_code = commit_saved_plan(
        write_json(tmp_path), stdin=InterruptingTTY(), stderr=TTYText(), client=client
    )
    assert return_code == 130
    assert client.calls == []


def test_review_is_escaped_and_success_uses_escaped_route_and_exact_body(
    tmp_path, capsys, monkeypatch
):
    requests = []

    class Response:
        status = 200
        headers = {"x-request-id": "gateway-request"}

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def read(self):
            return json.dumps({"execution_id": "exec-1", "existing_run": True}).encode()

    def open(request, timeout):
        requests.append((request, timeout))
        return Response()

    monkeypatch.setattr("urllib.request.urlopen", open)
    config = MCPConfig(gateway_url="https://edge.example.test", api_key="test-token")
    client = GatewayTransport(config)
    client._opener.open = open
    stderr = TTYText()
    return_code = commit_saved_plan(
        write_json(tmp_path),
        stdin=TTYText(f"COMMIT {DIGEST}\n"),
        stderr=stderr,
        client=client,
    )
    assert (return_code, len(requests)) == (0, 1)
    request, timeout = requests[0]
    assert request.full_url == "https://edge.example.test/gw/workflows/a%2Fb%20c/commit"
    assert timeout == 30
    body = json.loads(request.data)
    assert (
        set(body),
        body["auto"],
        body["signed"]["future_signed_field"],
        "grant_id" in body,
    ) == ({"signed", "digest", "auto"}, False, {"preserve": ["all", "values"]}, False)
    result = json.loads(capsys.readouterr().out)
    assert (result["result"]["existing_run"], result["request_id"]) == (True, "gateway-request")
    rendered = stderr.getvalue()
    expected_signed = json.dumps(
        plan_envelope()["result"]["signed"], sort_keys=True, separators=(",", ":")
    )
    assert expected_signed in rendered
    assert all(
        [
            "\\u001b" in rendered,
            "\\n" in rendered,
            "\u001b" not in rendered,
            "NOT independently covered by digest" in rendered,
            "UNVERIFIED metadata" in rendered,
            "UNVERIFIED intent/grant metadata" in rendered,
            '"requires_intent":false' in rendered,
            '"result_grant_id":null' in rendered,
            '"signed_grant_id":null' in rendered,
            "NOT yet server verified" in rendered,
        ]
    )


def test_gateway_failure_preserves_typed_error_and_request_id(tmp_path, capsys):
    result = HTTPResult(
        403,
        {"detail": "stale"},
        platform_error_code="workflows.plan_stale",
        request_id="request-403",
    )
    client = RecordingClient(result)
    return_code = commit_saved_plan(
        write_json(tmp_path),
        stdin=TTYText(f"COMMIT {DIGEST}\n"),
        stderr=TTYText(),
        client=client,
    )
    assert return_code == 1
    assert len(client.calls) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["platform_error_code"] == "workflows.plan_stale"
    assert payload["request_id"] == "request-403"
    assert "outcome_unknown" not in payload


@pytest.mark.parametrize("status", [500, 502, 504])
def test_http_5xx_is_uncertain_and_preserves_gateway_metadata(tmp_path, capsys, status):
    result = HTTPResult(
        status,
        {"detail": "upstream result unavailable"},
        platform_error_code="gateway.upstream_error",
        request_id=f"request-{status}",
    )
    client = RecordingClient(result)
    return_code = commit_saved_plan(
        write_json(tmp_path),
        stdin=TTYText(f"COMMIT {DIGEST}\n"),
        stderr=TTYText(),
        client=client,
    )
    assert return_code == 1
    assert len(client.calls) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["plan_id"] == PLAN_ID
    assert payload["outcome_unknown"] is True
    assert payload["platform_error_code"] == "gateway.upstream_error"
    assert payload["request_id"] == f"request-{status}"


def test_interrupt_after_dispatch_is_uncertain_and_never_retried(tmp_path, capsys):
    client = RecordingClient(exception=KeyboardInterrupt())
    return_code = commit_saved_plan(
        write_json(tmp_path),
        stdin=TTYText(f"COMMIT {DIGEST}\n"),
        stderr=TTYText(),
        client=client,
    )
    assert return_code == 130
    assert len(client.calls) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["plan_id"] == PLAN_ID
    assert payload["outcome_unknown"] is True
    assert payload["error"]["kind"] == "interrupted_after_dispatch"


def test_transport_failure_is_uncertain_and_never_retried(tmp_path, capsys):
    client = RecordingClient(HTTPResult(0, {"kind": "transport_error"}))
    return_code = commit_saved_plan(
        write_json(tmp_path),
        stdin=TTYText(f"COMMIT {DIGEST}\n"),
        stderr=TTYText(),
        client=client,
    )
    assert return_code == 1
    assert len(client.calls) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["plan_id"] == PLAN_ID
    assert payload["outcome_unknown"] is True


def test_truncated_success_response_is_uncertain_and_never_retried(tmp_path, monkeypatch, capsys):
    class TruncatedResponse:
        status = 200
        headers = {}

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def read(self):
            raise http.client.IncompleteRead(b"{")

    def open(_request, timeout):
        return TruncatedResponse()

    monkeypatch.setattr("urllib.request.urlopen", open)
    client = GatewayTransport(MCPConfig("https://edge.example.test", "test-token"))
    client._opener.open = open
    return_code = commit_saved_plan(
        write_json(tmp_path),
        stdin=TTYText(f"COMMIT {DIGEST}\n"),
        stderr=TTYText(),
        client=client,
    )
    payload = json.loads(capsys.readouterr().out)

    assert (return_code, payload["plan_id"], payload["outcome_unknown"]) == (
        1,
        PLAN_ID,
        True,
    )
    assert payload["error"]["error"] == "connection_failed"


def test_missing_configuration_is_a_clean_typed_local_error(tmp_path, monkeypatch):
    monkeypatch.delenv("UMRS_GATEWAY_URL", raising=False)
    monkeypatch.delenv("UMRS_API_KEY", raising=False)
    monkeypatch.delenv("UMRS_JWT", raising=False)
    monkeypatch.setenv("UMRS_CONFIG", str(tmp_path / "no-profiles"))
    stderr = TTYText()
    return_code = commit_saved_plan(
        write_json(tmp_path), stdin=TTYText(f"COMMIT {DIGEST}\n"), stderr=stderr
    )
    assert return_code == 2
    assert "configuration_error" in stderr.getvalue()
