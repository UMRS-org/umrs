"""``umrs`` commands over HTTPS, through ``main()``: workflow, job, endpoint, bucket."""

from __future__ import annotations

import json
from types import SimpleNamespace

import client_umrs
import pytest
from umrs.client import transport as transport_module
from umrs.client import workflow_http
from umrs.client.transport import HTTPResult, TransportConfig
from umrs.shared import connection_profiles

_GATEWAY = "https://gateway.example/site"
_EXECUTION = {"execution_id": "wf-1", "workflow_name": "wf", "status": "running", "progress": 0.5}
_DESCRIBE = {
    "status": "ok",
    "workflow_name": "team/wf",
    "version": "2.0.0",
    "description": "Fit the model",
    "scope": "project",
    "user_id": "alice",
    "source_sha256": "a" * 64,
    "versions": ["2.0.0", "1.1.0", "1.0.0"],
}


class _Gateway:
    """Answers the next request and records what was sent."""

    def __init__(self):
        self.sent = []
        self.answer = HTTPResult(200, {"status": "ok"})

    def open(self, _transport, request):
        self.sent.append(request)
        return self.answer


@pytest.fixture
def gateway(monkeypatch):
    fake = _Gateway()
    monkeypatch.setattr(
        transport_module.GatewayTransport, "_open", lambda self, req: fake.open(self, req)
    )
    return fake


@pytest.fixture
def umrs(monkeypatch, tmp_path, capsys):
    """Run one ``umrs`` command line; ZeroMQ and the CURVE session are forbidden."""
    for name in ("UMRS_JWT_TOKEN", "UMRS_API_KEY", "UMRS_SERVER_HOST", "UMRS_CONTROL_PORT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    profile = tmp_path / "site.json"
    profile.with_suffix(".token").write_text("file-token\n", encoding="utf-8")
    connection = SimpleNamespace(
        gateway_url=_GATEWAY,
        profile_name="site",
        profile_path=str(profile),
        server_host="127.0.0.1",
        control_port=5555,
        tunnel_mode=False,
        health_check_timeout_ms=10,
    )
    config = SimpleNamespace(
        user=SimpleNamespace(path=None, valid=False),
        s3=SimpleNamespace(path=None, valid=False, source=None),
    )
    monkeypatch.setattr(client_umrs, "resolve_connection", lambda **_kw: connection)
    monkeypatch.setattr(client_umrs, "resolve_loaded_config", lambda **_kw: config)
    for name in ("MessageQueue", "_bootstrap_curve_session_or_exit"):
        monkeypatch.setattr(client_umrs, name, lambda *_a, **_kw: pytest.fail("ZeroMQ was opened"))

    def command(*argv):
        monkeypatch.setattr(client_umrs.sys, "argv", ["umrs", *argv])
        with pytest.raises(SystemExit) as stopped:
            client_umrs.main()
        return stopped.value.code, capsys.readouterr().out

    return SimpleNamespace(command=command, connection=connection, profile=profile)


def test_run_posts_the_parameters_with_the_token_and_no_actor(umrs, gateway, monkeypatch):
    buckets = {"b": SimpleNamespace(path_to_bucket="me.xp.b")}
    monkeypatch.setattr(
        client_umrs,
        "_resolve_workflow_bucket",
        lambda _ctx, alias: buckets[alias].path_to_bucket,
    )
    gateway.answer = HTTPResult(
        200, {"status": "ok", "execution_id": "wf-1", "workflow_name": "wf", "steps": 2}
    )

    code, out = umrs.command("workflow", "run", "wf", "--bucket", "b", "--params", '{"k": 1}')

    assert code == 0
    assert "wf-1" in out
    request = gateway.sent[0]
    assert (request.method, request.full_url) == ("POST", f"{_GATEWAY}/gw/workflows/wf/trigger")
    assert json.loads(request.data) == {"parameters": {"k": 1, "bucket": "me.xp.b"}}
    assert request.get_header("Authorization") == "Bearer file-token"
    assert request.get_header("X-r4-actor") is None


def test_workflow_show_reads_https(umrs, gateway):
    gateway.answer = HTTPResult(200, _DESCRIBE)

    code, out = umrs.command("workflow", "show", "team/wf")

    assert code == 0
    _assert_describe_request(gateway.sent[-1])
    for part in (
        "team/wf",
        "2.0.0",
        "Fit the model",
        "project",
        "alice",
        "a" * 64,
        "available versions",
        "2.0.0, 1.1.0, 1.0.0",
    ):
        assert part in out


def _assert_describe_request(request, version=None):
    url = f"{_GATEWAY}/gw/workflows/team%2Fwf"
    if version is not None:
        url += f"?version={version}"
    assert (request.method, request.full_url, request.data) == ("GET", url, None)


def _assert_describe_json(umrs, gateway, body, *argv):
    gateway.answer = HTTPResult(200, body)
    code, out = umrs.command("--output", "json", *argv)

    assert code == 0
    assert json.loads(out) == body


def test_workflow_versions_reads_the_describe_versions(umrs, gateway):
    selected = {**_DESCRIBE, "version": "1.0.0", "source_sha256": "b" * 64}
    _assert_describe_json(
        umrs, gateway, selected, "workflow", "show", "team/wf", "--version", "1.0.0"
    )
    _assert_describe_request(gateway.sent[-1], "1.0.0")

    gateway.answer = HTTPResult(200, _DESCRIBE)
    code, out = umrs.command("workflow", "versions", "team/wf")

    assert code == 0
    _assert_describe_request(gateway.sent[-1])
    positions = [out.index(version) for version in _DESCRIBE["versions"]]
    assert positions == sorted(positions)

    _assert_describe_json(umrs, gateway, _DESCRIBE, "workflow", "versions", "team/wf")


@pytest.mark.parametrize(
    ("action", "method", "suffix", "body"),
    [
        ("status", "GET", "", {"status": "ok", "execution": _EXECUTION}),
        (
            "results",
            "GET",
            "/results",
            {"status": "ok", "execution_id": "a/b", "execution_status": "succeeded"},
        ),
        ("cancel", "POST", "/cancel", {"status": "ok", "execution": _EXECUTION}),
    ],
)
def test_execution_commands_use_their_route(umrs, gateway, action, method, suffix, body):
    gateway.answer = HTTPResult(200, body)

    code, _out = umrs.command("workflow", action, "a/b")

    request = gateway.sent[0]
    assert code == 0
    assert request.method == method
    assert request.full_url == f"{_GATEWAY}/gw/workflows/executions/a%2Fb{suffix}"


def test_workflow_errors_uses_https(umrs, gateway):
    execution = {
        **_EXECUTION,
        "status": "failed",
        "error": "workflow failed",
        "steps": [{"name": "extract", "status": "failed", "error": "extract failed"}],
    }
    error_logs = [
        {
            "timestamp": "2026-01-01T00:00:00Z",
            "level": "ERROR",
            "source": "step:extract",
            "message": "extract failed",
        }
    ]
    gateway.answer = HTTPResult(
        200,
        {"status": "ok", "execution": execution, "error_logs": error_logs, "count": 1},
    )

    code, out = umrs.command("workflow", "errors", "wf-1", "--tail", "20")

    request = gateway.sent[0]
    assert (code, request.method, request.full_url) == (
        0,
        "GET",
        f"{_GATEWAY}/gw/workflows/executions/wf-1/errors?tail=20",
    )
    for part in ("workflow failed", "Failed Steps", "extract failed", "Error Logs"):
        assert part in out

    code, out = umrs.command("--output", "json", "workflow", "errors", "wf-1", "--tail", "20")

    reply = json.loads(out)
    assert code == 0
    assert reply["execution"] == execution
    assert reply["error_logs"] == error_logs

    gateway.answer = HTTPResult(503, {"message": "temporarily unavailable"})

    code, out = umrs.command("workflow", "errors", "wf-1")

    assert code == 1
    assert "temporarily unavailable" in out


def _workflow_logs_entries():
    return [
        {
            "timestamp": "2026-01-01T00:00:00Z",
            "level": "INFO",
            "source": "workflow",
            "message": "first log",
        },
        {
            "timestamp": "2026-01-01T00:00:01Z",
            "level": "INFO",
            "source": "step:extract",
            "message": "second log",
        },
    ]


def _workflow_logs_answers(logs):
    return iter(
        (
            HTTPResult(
                200,
                {"status": "ok", "execution": _EXECUTION, "logs": logs[:1], "count": 1},
            ),
            HTTPResult(
                200,
                {
                    "status": "ok",
                    "execution": {**_EXECUTION, "status": "succeeded"},
                    "logs": logs,
                    "count": 2,
                },
            ),
        )
    )


def _install_workflow_logs_answers(gateway, monkeypatch, answers):
    def open_next(_transport, request):
        gateway.sent.append(request)
        return next(answers)

    monkeypatch.setattr(gateway, "open", open_next)


def _assert_workflow_logs_read(umrs, gateway, logs):
    code, out = umrs.command("workflow", "logs", "wf-1", "--tail", "20")
    request = gateway.sent[0]
    assert (code, request.method, request.full_url) == (
        0,
        "GET",
        f"{_GATEWAY}/gw/workflows/executions/wf-1/logs?tail=20",
    )
    assert request.get_header("Authorization") == "Bearer file-token"
    assert len(gateway.sent) == 1
    assert "first log" in out and "second log" in out

    code, out = umrs.command("--output", "json", "workflow", "logs", "wf-1", "--tail", "20")
    reply = json.loads(out)
    assert code == 0
    assert reply["execution"] == _EXECUTION
    assert reply["logs"] == logs


def _assert_workflow_logs_follow(code, out, gateway, sleeps):
    assert (code, len(gateway.sent), sleeps) == (0, 2, [0.25])
    assert all(request.full_url.endswith("/logs?tail=20") for request in gateway.sent)
    assert out.count("first log") == 1
    assert out.count("second log") == 1
    assert "Following logs" in out
    assert "Workflow reached terminal state: succeeded" in out


def _assert_workflow_logs_json_follow(code, out, gateway, logs):
    replies = [json.loads(line) for line in out.splitlines()]
    assert code == 0
    assert len(replies) == 2
    assert replies[0]["logs"] == logs[:1]
    assert replies[1]["logs"] == logs[1:]
    assert replies[0]["count"] == 1
    assert replies[1]["count"] == 1
    assert len(gateway.sent) == 2


def test_workflow_logs_uses_https(umrs, gateway, monkeypatch):
    logs = _workflow_logs_entries()
    gateway.answer = HTTPResult(
        200, {"status": "ok", "execution": _EXECUTION, "logs": logs, "count": 2}
    )
    _assert_workflow_logs_read(umrs, gateway, logs)

    gateway.sent.clear()
    _install_workflow_logs_answers(gateway, monkeypatch, _workflow_logs_answers(logs))
    sleeps = []
    monkeypatch.setattr(client_umrs.time, "sleep", sleeps.append)
    code, out = umrs.command(
        "workflow", "logs", "wf-1", "--follow", "--tail", "20", "--interval", "0.25"
    )
    _assert_workflow_logs_follow(code, out, gateway, sleeps)

    gateway.sent.clear()
    _install_workflow_logs_answers(gateway, monkeypatch, _workflow_logs_answers(logs))
    code, out = umrs.command(
        "--output",
        "json",
        "workflow",
        "logs",
        "wf-1",
        "--follow",
        "--tail",
        "20",
        "--interval",
        "0.25",
    )
    _assert_workflow_logs_json_follow(code, out, gateway, logs)


def test_manifest_reads_the_native_result_manifest(umrs, gateway):
    manifest = {
        "schema_version": 1,
        "execution_id": "wf/1",
        "status": "succeeded",
        "partial": False,
        "source": {"workflow_name": "wf"},
        "steps": [{"step": "prepare", "status": "succeeded"}],
        "inputs": [{"bucket": "in", "key": "data/input.txt"}],
        "outputs": [{"bucket": "out", "key": "runs/wf-1/result.txt"}],
        "outputs_total": 1,
        "next_cursor": "next cursor",
    }
    gateway.answer = HTTPResult(200, manifest)

    code, out = umrs.command(
        "--output",
        "json",
        "workflow",
        "manifest",
        "wf/1",
        "--limit",
        "2",
        "--cursor",
        "next cursor",
    )

    assert code == 0
    assert len(gateway.sent) == 1
    request = gateway.sent[0]
    assert (request.method, request.full_url) == (
        "GET",
        f"{_GATEWAY}/gw/workflows/executions/wf%2F1/manifest"
        "?limit=2&cursor=next+cursor",
    )
    assert request.data is None
    reply = json.loads(out)
    assert reply["status"] == "ok"
    assert reply["manifest"] == manifest


def test_manifest_reads_every_page(umrs, gateway, monkeypatch):
    first = {
        "schema_version": 1,
        "execution_id": "wf/1",
        "status": "succeeded",
        "steps": [{"step": "prepare", "status": "succeeded"}],
        "outputs": [{"bucket": "out", "key": "runs/wf-1/first.txt"}],
        "outputs_total": 2,
        "next_cursor": "page 2",
    }
    second = {
        **first,
        "outputs": [{"bucket": "out", "key": "runs/wf-1/second.txt"}],
        "next_cursor": None,
    }
    pages = iter((HTTPResult(200, first), HTTPResult(200, second)))

    def answer(_transport, request):
        gateway.sent.append(request)
        return next(pages)

    monkeypatch.setattr(gateway, "open", answer)

    code, out = umrs.command(
        "--output", "json", "workflow", "manifest", "wf/1", "--all", "--limit", "1"
    )

    assert code == 0
    assert [request.full_url for request in gateway.sent] == [
        f"{_GATEWAY}/gw/workflows/executions/wf%2F1/manifest?limit=1",
        f"{_GATEWAY}/gw/workflows/executions/wf%2F1/manifest?limit=1&cursor=page+2",
    ]
    reply = json.loads(out)
    assert reply["manifest"] == {
        **first,
        "outputs": first["outputs"] + second["outputs"],
        "next_cursor": None,
    }


def test_manifest_all_rejects_a_starting_cursor(umrs, gateway, monkeypatch, capsys):
    monkeypatch.setattr(
        client_umrs.sys,
        "argv",
        ["umrs", "workflow", "manifest", "wf/1", "--all", "--cursor", "page 2"],
    )

    with pytest.raises(SystemExit) as stopped:
        client_umrs.main()

    captured = capsys.readouterr()
    assert stopped.value.code == 2
    assert "not allowed with argument" in captured.err
    assert "--all" in captured.err
    assert "--cursor" in captured.err
    assert gateway.sent == []


def test_manifest_all_returns_a_later_page_error(umrs, gateway, monkeypatch):
    first = {
        "execution_id": "wf/1",
        "outputs": [{"bucket": "out", "key": "runs/wf-1/first.txt"}],
        "next_cursor": "page 2",
    }
    pages = iter(
        (
            HTTPResult(200, first),
            HTTPResult(503, {"detail": "later page unavailable"}),
        )
    )

    def answer(_transport, request):
        gateway.sent.append(request)
        return next(pages)

    monkeypatch.setattr(gateway, "open", answer)

    code, out = umrs.command("workflow", "manifest", "wf/1", "--all")

    assert code == 1
    assert len(gateway.sent) == 2
    assert "later page unavailable" in out


def _assert_workflow_outputs_read(umrs, gateway, outputs):
    gateway.answer = HTTPResult(200, outputs)

    code, out = umrs.command("workflow", "outputs", "run/1")

    assert code == 0
    assert len(gateway.sent) == 1
    request = gateway.sent[0]
    assert (request.method, request.full_url, request.data) == (
        "GET",
        f"{_GATEWAY}/gw/workflows/executions/run%2F1/outputs",
        None,
    )
    for part in ("run/1", "fit", "s3://results/runs/run/1/model.bin"):
        assert part in out

    gateway.sent.clear()
    code, out = umrs.command("--output", "json", "workflow", "outputs", "run/1")

    assert code == 0
    assert len(gateway.sent) == 1
    assert json.loads(out) == outputs


def _assert_workflow_triggers_read(umrs, gateway, triggers):
    gateway.answer = HTTPResult(200, triggers)
    gateway.sent.clear()

    code, out = umrs.command("workflow", "triggers", "team/wf", "--version", "1.2.3")

    assert (code, len(gateway.sent)) == (0, 1)
    request = gateway.sent[0]
    assert (request.method, request.full_url, request.data) == (
        "GET",
        f"{_GATEWAY}/gw/workflows/team%2Fwf/triggers?version=1.2.3",
        None,
    )
    for part in ("team/wf", "1.2.3", "ingest", "object_created", "uploads", "nightly"):
        assert part in out

    unversioned = {**triggers, "version": None}
    gateway.answer = HTTPResult(200, unversioned)
    gateway.sent.clear()
    code, out = umrs.command("--output", "json", "workflow", "triggers", "team/wf")

    assert (code, len(gateway.sent)) == (0, 1)
    assert gateway.sent[0].full_url == f"{_GATEWAY}/gw/workflows/team%2Fwf/triggers"
    assert json.loads(out) == unversioned


def _assert_workflow_read_failures(umrs, gateway):
    for argv in (
        ("workflow", "outputs", "run/1"),
        ("workflow", "triggers", "team/wf"),
    ):
        gateway.answer = HTTPResult(503, {"detail": "temporarily unavailable"})
        gateway.sent.clear()
        code, out = umrs.command(*argv)

        assert code == 1
        assert len(gateway.sent) == 1
        assert "temporarily unavailable" in out
        assert "Workflow Outputs" not in out
        assert "Workflow Triggers" not in out


def _assert_workflow_reads_need_gateway(umrs, gateway):
    umrs.connection.gateway_url = None
    gateway.sent.clear()
    for argv in (
        ("workflow", "outputs", "run/1"),
        ("workflow", "triggers", "team/wf"),
    ):
        code, out = umrs.command(*argv)

        assert code == 1
        assert "needs an https gateway address" in out
        assert gateway.sent == []


@pytest.mark.parametrize("gateway_url", [None, "http://gateway.example"])
@pytest.mark.parametrize(
    ("action", "target"),
    [("outputs", "run/1"), ("triggers", "team/wf"), ("manifest", "wf/1")],
)
def test_workflow_only_reads_require_https_gateway(umrs, gateway, action, target, gateway_url):
    umrs.connection.gateway_url = gateway_url

    code, out = umrs.command("workflow", action, target)

    assert code == 1
    assert "needs an https gateway address" in out
    assert gateway.sent == []


def test_workflow_outputs_and_triggers_over_https(umrs, gateway):
    outputs = {
        "status": "ok",
        "execution_id": "run/1",
        "execution_status": "succeeded",
        "outputs_source": "run_record",
        "outputs": [
            {
                "step": "fit",
                "bucket": "results",
                "key": "runs/run/1/model.bin",
                "provenance": {"producer": "fit"},
                "playback_candidates": [{"bucket": "results", "key": "model.mp4"}],
            }
        ],
        "count": 1,
    }
    _assert_workflow_outputs_read(umrs, gateway, outputs)

    triggers = {
        "status": "ok",
        "workflow_name": "team/wf",
        "version": "1.2.3",
        "trigger_version": None,
        "triggers_disabled": False,
        "adopted_as": None,
        "triggers": [
            {"on": "ingest", "bucket": "uploads", "prefix": "images/"},
            {"event": "object_created", "name": "nightly"},
        ],
    }
    _assert_workflow_triggers_read(umrs, gateway, triggers)
    _assert_workflow_read_failures(umrs, gateway)
    _assert_workflow_reads_need_gateway(umrs, gateway)


def test_cancel_names_the_cancelled_run(umrs, gateway):
    gateway.answer = HTTPResult(200, {"status": "ok", "execution": _EXECUTION})

    assert "Execution 'wf-1' cancelled" in umrs.command("workflow", "cancel", "wf-1")[1]


_RESULTS = {
    "status": "ok",
    "execution_id": "wf-1",
    "execution_status": "succeeded",
    "progress": 1.0,
    "error": None,
    "results": {"steps": {"a": {"n": 3}}, "final": {"score": 7}},
    "artifacts": [{"key": "runs/wf-1/out.csv", "size_bytes": 12}],
}


def test_results_text_shows_status_results_and_artifacts(umrs, gateway):
    gateway.answer = HTTPResult(200, _RESULTS)

    code, out = umrs.command("workflow", "results", "wf-1")

    assert code == 0
    for part in ("succeeded", "steps", "final", "• runs/wf-1/out.csv"):
        assert part in out


def test_results_json_has_the_execution_object(umrs, gateway):
    gateway.answer = HTTPResult(200, _RESULTS)

    _code, out = umrs.command("--output", "json", "workflow", "results", "wf-1")

    reply = json.loads(out)
    assert reply["execution"] == {
        "execution_id": "wf-1",
        "status": "succeeded",
        "progress": 1.0,
        "error": None,
        "results": _RESULTS["results"],
        "artifacts": _RESULTS["artifacts"],
    }
    assert reply["artifacts"] == _RESULTS["artifacts"]


def test_refusal_shows_code_message_and_request_id(umrs, gateway):
    gateway.answer = HTTPResult(
        403,
        {"error_id": "auth.forbidden", "message": "This project requires a plan."},
        "workflows.plan_required",
        "req-7",
    )

    code, out = umrs.command("workflow", "run", "wf")

    assert code == 1
    assert len(gateway.sent) == 1
    for part in ("This project requires a plan.", "workflows.plan_required", "403", "req-7"):
        assert part in out


def test_network_failure_is_an_error_and_not_retried(umrs, gateway):
    gateway.answer = HTTPResult(0, {"error": "connection_failed", "message": "timed out"})

    code, out = umrs.command("--output", "json", "workflow", "run", "wf")

    reply = json.loads(out)
    assert (code, len(gateway.sent)) == (1, 1)
    assert (reply["code"], reply["http_status"]) == ("connection_failed", 0)
    assert "Could not reach the gateway: timed out" in reply["message"]
    assert "The run may have started." in reply["message"]


@pytest.mark.parametrize("body", [{"detail": "<html>sign in</html>"}, [], {"status": "ok"}])
def test_an_answer_that_is_not_umrs_data_is_an_error(umrs, gateway, body):
    gateway.answer = HTTPResult(200, body)

    code, out = umrs.command("workflow", "status", "wf-1")

    assert code == 1
    assert "unexpected_reply" in out


def test_environment_token_wins_over_the_profile_token(umrs, gateway, monkeypatch):
    monkeypatch.setenv("UMRS_JWT_TOKEN", "env-token\n")

    umrs.command("workflow", "status", "wf-1")

    assert gateway.sent[0].get_header("Authorization") == "Bearer env-token"


def test_no_token_is_a_clear_error_and_sends_nothing(umrs, gateway):
    umrs.profile.with_suffix(".token").unlink()

    code, out = umrs.command("workflow", "run", "wf")

    assert code == 1
    assert "No token for the gateway of profile 'site'" in out
    assert "umrs login" in out
    assert gateway.sent == []


def test_bad_params_are_an_error_before_any_request(umrs, gateway):
    code, out = umrs.command("workflow", "run", "wf", "--params", "{bad")

    assert code == 1
    assert "Invalid JSON for params" in out
    assert gateway.sent == []


def test_a_broken_token_is_refused_without_printing_it():
    with pytest.raises(ValueError, match="control character") as refused:
        TransportConfig(_GATEWAY, "abc\ndef")

    assert "abc" not in str(refused.value)


@pytest.mark.parametrize("action", ["run", "status", "results", "cancel"])
@pytest.mark.parametrize(
    ("gateway_url", "skips"),
    [
        (_GATEWAY, True),
        ("http://127.0.0.1:8080", True),
        ("http://gateway.example", False),
        (None, False),
    ],
)
def test_only_a_safe_gateway_address_replaces_zeromq(action, gateway_url, skips):
    args = SimpleNamespace(action="workflow", workflow_action=action)

    assert client_umrs._action_can_skip_zmq(args, gateway_url) is skips


_JOBS = [
    {"job_id": "job-1", "status": "running", "job_type": "benchmark", "project_id": "p1"},
    {"job_id": "job-2", "status": "failed", "job_type": "benchmark", "project_id": "p2"},
]
_WORKFLOWS = [
    {"name": "mine", "user_id": "ann", "steps": []},
    {"name": "shared", "user_id": "bob", "steps": []},
]


@pytest.mark.parametrize(
    ("argv", "path", "body", "shown"),
    [
        (
            ["workflow", "list", "--name", "m"],
            "workflows?name=m",
            {"status": "ok", "workflows": _WORKFLOWS},
            ["mine", "shared"],
        ),
        (
            ["workflow", "executions", "--status", "running"],
            "workflows/executions?status=running&limit=50",
            {"status": "ok", "count": 1, "executions": [_EXECUTION]},
            ["wf-1", "50%"],
        ),
        (
            ["job", "list", "--limit", "5"],
            "jobs?limit=5&offset=0",
            {"jobs": _JOBS, "total": 2, "limit": 5, "offset": 0},
            ["job-1", "job-2"],
        ),
        (["job", "status", "a/b"], "jobs/a%2Fb", _JOBS[0], ["job-1", "running", "p1"]),
        (
            ["endpoint", "list"],
            "jobs?job_type=endpoint_provision&limit=200&offset=0",
            {"jobs": [{**_JOBS[0], "spec": {"model": "m-7"}}], "total": 1},
            ["job-1", "m-7"],
        ),
        (
            ["bucket", "status", "me.xp.b"],
            "buckets/me.xp.b/status",
            {"bucket": "me.xp.b", "pipeline_configured": True, "status": "Running", "waiting": 4},
            ["me.xp.b", "Running", "4", "not known"],
        ),
    ],
)
def test_read_commands_use_their_route(umrs, gateway, argv, path, body, shown):
    gateway.answer = HTTPResult(200, body)

    code, out = umrs.command(*argv)

    request = gateway.sent[0]
    assert code == 0
    assert (request.method, request.full_url) == ("GET", f"{_GATEWAY}/gw/{path}")
    assert request.get_header("X-r4-actor") is None
    for part in shown:
        assert part in out


@pytest.mark.parametrize(
    "argv",
    [
        ["workflow", "list"],
        ["workflow", "executions"],
        ["job", "list"],
        ["job", "status", "job-1"],
        ["endpoint", "list"],
        ["bucket", "status", "b"],
    ],
)
def test_a_refused_read_is_an_error(umrs, gateway, argv):
    gateway.answer = HTTPResult(404, {"message": "Not found."}, "files.not_found", "req-1")

    code, out = umrs.command(*argv)

    assert code == 1
    for part in ("Not found.", "files.not_found", "404", "req-1"):
        assert part in out


_NAMED_SERVERS = [
    (["--server-ip", "127.0.0.2"], {}),
    (["--control-port", "6666"], {}),
    ([], {"UMRS_SERVER_HOST": "127.0.0.2"}),
    ([], {"UMRS_CONTROL_PORT": "6666"}),
]
_WORKFLOW_READS = [
    ["workflow", "list"],
    ["workflow", "show", "wf"],
    ["workflow", "versions", "wf"],
    ["workflow", "executions"],
    ["workflow", "errors", "wf-1"],
    ["workflow", "logs", "wf-1"],
    ["workflow", "manifest", "wf-1"],
    ["workflow", "outputs", "wf-1"],
    ["workflow", "triggers", "wf"],
]
_MISSING_GATEWAY_REMEDY = (
    "needs an https gateway address in the connection profile. "
    "Run `umrs login <token>` to set one."
)
_NAMED_SERVER_REMEDY = (
    "not a ZeroMQ server. Leave out --server-ip, --control-port, "
    "UMRS_SERVER_HOST and UMRS_CONTROL_PORT"
)
_WORKFLOW_READ_REFUSALS = [
    (None, [], {}, _MISSING_GATEWAY_REMEDY),
    ("http://gateway.example", [], {}, _MISSING_GATEWAY_REMEDY),
    *[
        (_GATEWAY, flags, environment, _NAMED_SERVER_REMEDY)
        for flags, environment in _NAMED_SERVERS
    ],
]


@pytest.mark.parametrize("argv", _WORKFLOW_READS)
@pytest.mark.parametrize(
    ("gateway_url", "flags", "environment", "remedy"), _WORKFLOW_READ_REFUSALS
)
def test_workflow_reads_require_https(
    umrs, gateway, monkeypatch, argv, gateway_url, flags, environment, remedy
):
    umrs.connection.gateway_url = gateway_url
    for name, value in environment.items():
        monkeypatch.setenv(name, value)

    code, out = umrs.command(*flags, *argv)

    assert code == 1
    assert f"workflow {argv[1]}" in out
    assert remedy in out
    assert gateway.sent == []


@pytest.mark.parametrize(("flags", "environment"), _NAMED_SERVERS)
@pytest.mark.parametrize(
    "argv",
    [
        ["workflow", "run", "wf"],
        ["workflow", "cancel", "wf-1"],
        ["workflow", "list"],
        ["workflow", "show", "wf"],
        ["workflow", "versions", "wf"],
        ["job", "list"],
        ["endpoint", "list"],
    ],
)
def test_a_named_zeromq_server_is_never_replaced_by_the_gateway(
    umrs, gateway, monkeypatch, argv, flags, environment
):
    for name, value in environment.items():
        monkeypatch.setenv(name, value)

    def zeromq(_connection):
        raise SystemExit("ZeroMQ")

    monkeypatch.setattr(client_umrs, "_bootstrap_curve_session_or_exit", zeromq)

    code, out = umrs.command(*flags, *argv)

    if argv[0] == "workflow" and argv[1] in {"list", "show", "versions"}:
        assert code == 1
        assert "not a ZeroMQ server" in out
    else:
        assert code == "ZeroMQ"
    assert gateway.sent == []


@pytest.mark.parametrize(
    ("address", "environment"),
    [
        ((None, None), {}),
        (("127.0.0.2", None), {}),
        ((None, 6666), {}),
        ((None, None), {"UMRS_SERVER_HOST": "127.0.0.2"}),
        ((None, None), {"UMRS_CONTROL_PORT": "6666"}),
    ],
)
def test_a_named_server_is_what_the_connection_uses(monkeypatch, tmp_path, address, environment):
    """``names_control_server`` follows the sources of ``resolve_connection``."""
    monkeypatch.setenv("UMRS_CONFIG", str(tmp_path))
    for name in ("UMRS_SERVER_HOST", "UMRS_CONTROL_PORT"):
        monkeypatch.delenv(name, raising=False)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    sources = connection_profiles.resolve_connection(None, *address).sources

    named = any(
        sources[key].startswith(("flag:", "env:")) for key in ("server_host", "control_port")
    )
    assert connection_profiles.names_control_server(*address) is named


@pytest.mark.parametrize(("flags", "environment"), _NAMED_SERVERS)
def test_bucket_status_refuses_a_named_zeromq_server(
    umrs, gateway, monkeypatch, flags, environment
):
    for name, value in environment.items():
        monkeypatch.setenv(name, value)

    code, out = umrs.command(*flags, "bucket", "status", "b")

    assert code == 1
    assert "not a ZeroMQ server" in out
    assert gateway.sent == []


@pytest.mark.parametrize(
    ("argv", "sent"),
    [
        (["job", "list", "--limit", "2000", "--offset", "-1"], "limit=1000&offset=0"),
        (["endpoint", "list", "--limit", "2000"], "limit=1000&offset=0"),
        (["workflow", "executions", "--limit", "501"], "limit=50"),
        (["workflow", "executions", "--limit", "0"], "limit=50"),
    ],
)
def test_list_limits_are_those_of_zeromq(umrs, gateway, argv, sent):
    umrs.command(*argv)

    assert gateway.sent[0].full_url.endswith(sent)


def test_job_status_json_keeps_the_job_state_inside_the_job(umrs, gateway):
    gateway.answer = HTTPResult(200, _JOBS[1])

    code, out = umrs.command("--output", "json", "job", "status", "job-2")

    assert code == 0
    assert json.loads(out) == {"status": "ok", "job": _JOBS[1]}


def test_workflow_list_of_one_owner_shows_only_that_owner(umrs, gateway):
    gateway.answer = HTTPResult(200, {"status": "ok", "count": 2, "workflows": _WORKFLOWS})

    _code, out = umrs.command("--output", "json", "workflow", "list", "--user", "bob")

    reply = json.loads(out)
    assert "all_users=true" in gateway.sent[0].full_url
    assert (reply["count"], reply["workflows"]) == (1, [_WORKFLOWS[1]])


def test_job_list_of_one_project_shows_no_other_project(umrs, gateway):
    gateway.answer = HTTPResult(200, {"jobs": _JOBS, "total": 2})

    _code, out = umrs.command("--output", "json", "job", "list", "--project", "p1")

    reply = json.loads(out)
    assert "project_id=p1" in gateway.sent[0].full_url
    assert (reply["total"], reply["jobs"]) == (1, [_JOBS[0]])


def test_executions_refuse_a_project_the_token_decides(umrs, gateway):
    code, out = umrs.command("workflow", "executions", "--project", "p2")

    assert code == 1
    assert "the token names the project" in out
    assert gateway.sent == []


def test_bucket_without_a_pipeline_says_so(umrs, gateway):
    gateway.answer = HTTPResult(200, {"bucket": "b", "pipeline_configured": False, "status": None})

    code, out = umrs.command("bucket", "status", "b")

    assert code == 0
    assert "No pipeline works on this bucket." in out


@pytest.mark.parametrize("gateway_url", [None, "http://gateway.example"])
def test_bucket_status_needs_an_https_gateway(umrs, gateway, gateway_url):
    umrs.connection.gateway_url = gateway_url

    code, out = umrs.command("bucket", "status", "b")

    assert code == 1
    assert "needs an https gateway address" in out
    assert gateway.sent == []


@pytest.mark.parametrize("gateway_url", [None, "http://gateway.example"])
@pytest.mark.parametrize("action", ["show", "versions"])
def test_workflow_describe_needs_an_https_gateway(umrs, gateway, gateway_url, action):
    umrs.connection.gateway_url = gateway_url

    code, out = umrs.command("workflow", action, "wf")

    assert code == 1
    assert "needs an https gateway address" in out
    assert gateway.sent == []


def test_an_open_queue_keeps_the_zeromq_handler(monkeypatch):
    seen = []
    monkeypatch.setattr(client_umrs, "_action_workflow", lambda ctx: seen.append(ctx) or 0)
    ctx = SimpleNamespace(
        args=SimpleNamespace(action="workflow", workflow_action="status"),
        control_mq=object(),
        connection=SimpleNamespace(gateway_url=_GATEWAY),
    )

    assert client_umrs._action_https_entry(ctx) == 0
    assert seen == [ctx]


@pytest.mark.parametrize(
    ("body", "message", "code"),
    [
        ({"detail": "Not found"}, "Not found", None),
        ({"detail": {"code": "x.y", "message": "No"}}, "No", "x.y"),
        ({"details": {"code": "x.y"}, "message": "No", "error_id": "e"}, "No", "x.y"),
        ({"detail": "<html>"}, "The gateway answered HTTP 502 without a message.", None),
        ({}, "The gateway answered HTTP 502 without a message.", None),
        (
            {"detail": [{"loc": ["query", "limit"], "msg": "Too large"}, {"msg": "Bad"}, "x"]},
            "limit: Too large; request: Bad",
            None,
        ),
        ({"detail": []}, "The gateway answered HTTP 502 without a message.", None),
    ],
)
def test_error_bodies_become_one_message_and_code(body, message, code):
    reply = workflow_http.cli_reply("status", HTTPResult(502, body))

    assert (reply["status"], reply["message"], reply["code"]) == ("error", message, code)
