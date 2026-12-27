"""Direct request and reply checks for canonical workflow HTTPS reads."""

from __future__ import annotations

from umrs.client import workflow_http
from umrs.client.transport import HTTPResult


class _Transport:
    def __init__(self) -> None:
        self.calls = []
        self.result = HTTPResult(200, {})

    def request(self, method, path, *, params=None):
        self.calls.append((method, path, params))
        return self.result


def test_workflow_read_helpers_use_canonical_routes():
    transport = _Transport()
    outputs = {
        "execution_id": "run/1",
        "outputs": [{"step_name": "fit", "key": "model"}],
        "count": 1,
    }
    transport.result = HTTPResult(200, outputs)

    result = workflow_http.outputs(transport, "run/1")

    assert transport.calls[-1] == (
        "GET",
        "/umrs/workflows/executions/run%2F1/outputs",
        None,
    )
    assert workflow_http.cli_reply("outputs", result) == {"status": "ok", **outputs}

    triggers = {
        "workflow_name": "team/wf",
        "version": None,
        "triggers": [{"name": "nightly"}],
        "count": 1,
    }
    transport.result = HTTPResult(200, triggers)

    result = workflow_http.triggers(transport, "team/wf")

    assert transport.calls[-1] == (
        "GET",
        "/umrs/workflows/team%2Fwf/triggers",
        None,
    )
    assert workflow_http.cli_reply("triggers", result) == {"status": "ok", **triggers}

    versioned = {**triggers, "version": "1.2.3"}
    transport.result = HTTPResult(200, versioned)

    result = workflow_http.triggers(transport, "team/wf", "1.2.3")

    assert transport.calls[-1] == (
        "GET",
        "/umrs/workflows/team%2Fwf/triggers",
        {"version": "1.2.3"},
    )
    assert workflow_http.cli_reply("triggers", result) == {"status": "ok", **versioned}

    transport.result = HTTPResult(503, {"detail": "temporarily unavailable"}, request_id="req-1")
    results = (
        ("outputs", workflow_http.outputs(transport, "run/1")),
        ("triggers", workflow_http.triggers(transport, "team/wf")),
    )
    expected_error = {
        "status": "error",
        "message": "temporarily unavailable",
        "code": None,
        "http_status": 503,
        "request_id": "req-1",
    }
    for action, result in results:
        assert (result is transport.result, workflow_http.cli_reply(action, result)) == (
            True,
            expected_error,
        )
