"""Server I/O adapters for W2; all transports here are local fakes."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any
from urllib.error import URLError
from urllib.parse import parse_qs, urlsplit
from urllib.request import ProxyHandler

import pytest
from umrs.security_watch.incidents import Incident
from umrs.server.security_watch_composition import (
    AuditedModelTransport,
    GatewayModelTransport,
    IncidentModelService,
    LokiReader,
    TransportAuthError,
    _endpoint_row,
    _job_row,
    _opener,
    build_enricher,
)


class _Response:
    def __init__(self, body: bytes) -> None:
        self.body = body

    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *_args: Any) -> None:
        return None

    def read(self, _limit: int) -> bytes:
        body, self.body = self.body, b""
        return body


class _Opener:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload
        self.calls: list[tuple[Any, float]] = []

    def open(self, request: Any, *, timeout: float) -> _Response:
        self.calls.append((request, timeout))
        return _Response(json.dumps(self.payload).encode())


def _model_response() -> dict[str, Any]:
    return {"model": "chat-test", "choices": []}


def test_model_transport_uses_fixed_service_path_without_proxy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("UNIT_TEST_MODEL_TOKEN", "dummy-not-a-live-token")
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.invalid")
    monkeypatch.setenv("NO_PROXY", "")
    opener = _Opener(_model_response())
    transport = GatewayModelTransport(
        base_url="https://gateway.invalid/gw/llm",
        token_env="UNIT_TEST_MODEL_TOKEN",
        opener=opener,
    )
    result = transport.post("/v1/completions", {"model": "svc-decision"}, timeout=5)

    assert result["model"] == "chat-test"
    assert opener.calls[0][0].full_url == "https://gateway.invalid/gw/llm/v1/completions"
    assert opener.calls[0][1] == 5
    direct = _opener()
    proxies = [handler for handler in direct.handlers if isinstance(handler, ProxyHandler)]
    assert all(handler.proxies == {} for handler in proxies)


def test_model_transport_refuses_missing_auth_direct_urls_and_large_responses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opener = _Opener(_model_response())
    monkeypatch.delenv("UNIT_TEST_MODEL_TOKEN", raising=False)
    transport = GatewayModelTransport(
        base_url="http://127.0.0.1:8080/umrs/llm",
        token_env="UNIT_TEST_MODEL_TOKEN",
        opener=opener,
    )
    with pytest.raises(TransportAuthError):
        transport.post("/v1/completions", {}, timeout=1)
    assert opener.calls == []
    with pytest.raises(ValueError, match="approved service path"):
        GatewayModelTransport(base_url="https://compute.invalid:8000/v1")
    with pytest.raises(ValueError, match="HTTPS"):
        GatewayModelTransport(base_url="http://gateway.internal/gw/llm")

    class Large:
        def __enter__(self) -> Large:
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

        def read(self, _limit: int) -> bytes:
            return b"x" * 1_048_577

    class LargeOpener:
        def open(self, *_args: Any, **_kwargs: Any) -> Large:
            return Large()

    monkeypatch.setenv("UNIT_TEST_MODEL_TOKEN", "dummy-not-a-live-token")
    transport._opener = LargeOpener()
    with pytest.raises(ValueError, match="response_too_large"):
        transport.post("/v1/completions", {}, timeout=1)


def test_loki_builds_one_bounded_job_query_and_never_accepts_selectors() -> None:
    payload = {
        "status": "success",
        "data": {"result": [{"values": [["1", "first"], ["2", "second"]]}]},
    }
    opener = _Opener(payload)
    reader = LokiReader(base_url="https://loki.invalid/loki", opener=opener)
    lines = reader('job-"}\n{app="other', since=1.0, until=2.0, tail=500)
    assert lines == ["first", "second"]
    query = parse_qs(urlsplit(opener.calls[0][0].full_url).query)
    assert query["limit"] == ["12"]
    assert query["start"] == ["1000000000"]
    assert query["query"] == ['{job_id="job-\\"}\\n{app=\\"other"}']


@pytest.mark.parametrize(
    ("failure", "body"),
    [
        pytest.param(URLError("private-transport-detail"), b"", id="url_error"),
        pytest.param(TimeoutError("private-transport-detail"), b"", id="timeout"),
        pytest.param(None, b'{"status":"success","private":', id="malformed_json"),
        pytest.param(None, b"x" * 1_048_577, id="oversized_json"),
        pytest.param(RuntimeError("response_too_large"), b"", id="response_size_error"),
    ],
)
def test_loki_transport_and_payload_failures_are_safe_connection_errors(
    failure: Exception | None, body: bytes
) -> None:
    class Opener:
        def open(self, *_args: Any, **_kwargs: Any) -> _Response:
            if failure is not None:
                raise failure
            return _Response(body)

    reader = LokiReader(base_url="https://loki.invalid/loki", opener=Opener())

    with pytest.raises(ConnectionError) as caught:
        reader(job_id="job-1", since=1.0, until=2.0, tail=12)

    assert str(caught.value) == "loki_unavailable"
    assert caught.value.__suppress_context__


def test_job_and_endpoint_status_projection_excludes_locations_and_specs() -> None:
    job = SimpleNamespace(
        job_id="job-1",
        project_id="p1",
        job_type=SimpleNamespace(value="SCAN"),
        status=SimpleNamespace(value="RUNNING"),
        venue="rccs",
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
        updated_at=None,
    )
    attempt = SimpleNamespace(
        attempt_id="attempt-1",
        attempt_no=1,
        status=SimpleNamespace(value="RUNNING"),
        backend="slurm",
        started_at=None,
        ended_at=None,
        exit_reason="private",
        log_uri="s3://private",
        metrics={"token": "private"},
    )

    class Jobs:
        def get_job(self, _job_id: str) -> Any:
            return job

        def get_attempts_for_job(self, _job_id: str) -> list[Any]:
            return [attempt]

    row = _job_row(Jobs(), "job-1")
    assert row["attempts"][0]["attempt_id"] == "attempt-1"
    assert "private" not in json.dumps(row) and "spec" not in row

    endpoint = SimpleNamespace(
        job_id="job-1",
        project_id="p1",
        model="svc-chat",
        status=SimpleNamespace(value="READY"),
        backend="slurm",
        variant="default",
        created_at=None,
        ready_at=None,
        last_used_at=None,
        host="private-host",
        port=8000,
        error_message="private",
        metadata={"url": "private"},
    )

    class Registry:
        def get_by_job_id(self, _job_id: str) -> Any:
            return endpoint

    projected = _endpoint_row(Registry(), "job-1")
    assert projected["status"] == "READY"
    assert "private" not in json.dumps(projected)


def _incident() -> Incident:
    return Incident(
        incident_id="incident:one",
        venue="rccs",
        rule_id="rule-one",
        rules_version="v1",
        severity="high",
        group_by="actor",
        group="alice",
        event_count=1,
        observation_count=1,
        first_seen=1.0,
        last_seen=2.0,
        evidence_ids=("event-1",),
        incident_day="1970-01-01",
        created_ts=2.0,
    )


def test_successful_model_attempt_audit_has_digest_not_prompt() -> None:
    incident = _incident()
    audits: list[tuple[str, dict[str, Any]]] = []

    class Delegate:
        def post(self, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
            return {"model": "decision-test"}

    transport = AuditedModelTransport(
        Delegate(),
        incident=incident,
        audit=lambda event, row: audits.append((event, dict(row))),
        monotonic=lambda: 1.0,
    )
    response = transport.post(
        "/v1/completions", {"model": "svc-decision", "prompt": "private prompt"}, timeout=1
    )
    assert response["model"] == "decision-test"
    event, row = audits.pop()
    assert (event, row["outcome"], row["model_role"], row["latency_ms"]) == (
        "security.model_call",
        "success",
        "svc-decision",
        0,
    )
    assert len(row["input_digest"]) == 64
    assert "private prompt" not in str(row) and row["model_id"] == "decision-test"


def test_failed_model_attempt_audit_has_stable_code_not_bodies() -> None:
    audits: list[tuple[str, dict[str, Any]]] = []

    class Failing:
        def post(self, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
            raise RuntimeError("private response body")

    transport = AuditedModelTransport(
        Failing(),
        incident=_incident(),
        audit=lambda event, row: audits.append((event, dict(row))),
        monotonic=lambda: 1.0,
    )
    with pytest.raises(RuntimeError):
        transport.post(
            "/v1/completions", {"model": "svc-decision", "prompt": "private prompt"}, timeout=1
        )
    _event, failure = audits.pop()
    assert failure["outcome"] == "denied" and failure["error"] == "transport"
    assert "private prompt" not in str(failure) and "private response body" not in str(failure)


def test_unconfigured_model_service_degrades_before_any_transport() -> None:
    from umrs.security_watch.model_contract import ModelError

    service = IncidentModelService(None, None)
    with pytest.raises(ModelError) as caught:
        service.triage(object(), {})
    assert caught.value.reason == "models_unavailable"


def test_real_triage_contract_runs_three_audited_decision_calls() -> None:
    calls: list[dict[str, Any]] = []
    audits: list[tuple[str, dict[str, Any]]] = []

    class DecisionTransport:
        def post(self, _path: str, payload: dict[str, Any], *, timeout: float) -> dict[str, Any]:
            del timeout
            calls.append(payload)
            return {
                "model": "decision-test",
                "choices": [
                    {
                        "logprobs": {
                            "top_logprobs": [{"A": 0.0, "B": 1.0, "C": 0.0, "D": 0.0, "E": 2.0}]
                        }
                    }
                ],
            }

    service = IncidentModelService(
        DecisionTransport(), lambda event, row: audits.append((event, dict(row)))
    )
    verdict = service.triage(_incident(), {"status": "ok", "severity": "high"})
    assert (verdict.severity, verdict.needs_human, verdict.model_role) == (
        "critical",
        True,
        "svc-decision",
    )
    assert len(calls) == 3 and len(audits) == 3
    assert {call["model"] for call in calls} == {"svc-decision"}


def test_real_investigator_contract_returns_bounded_report() -> None:
    answer = {
        "summary": "Bounded unverified report",
        "who_ids": ["alice"],
        "evidence_ids": ["event-1"],
        "recommended_tier": "T2",
        "limitations": [],
    }

    class FinalTransport:
        def post(self, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
            return {
                "model": "fast-test",
                "choices": [{"message": {"content": json.dumps(answer)}}],
            }

    class Tools:
        def __init__(self) -> None:
            self.initial_calls = 0

        def initial_evidence(self) -> dict[str, Any]:
            self.initial_calls += 1
            return {
                "status": "ok",
                "allowed_job_ids": (),
                "allowed_endpoint_ids": (),
                "triggering_audit": [],
                "limitations": [],
            }

    service = IncidentModelService(FinalTransport(), None)
    verdict = SimpleNamespace(needs_human=True)
    tools = Tools()
    report = service.investigate(_incident(), verdict, tools)
    assert (report.summary, report.recommended_tier, report.model_role) == (
        "Bounded unverified report",
        "T2",
        "svc-fast",
    )
    assert tools.initial_calls == 1


def test_model_response_slow_drip_stops_at_deadline_and_closes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ticks = iter((0.0, 0.5, 1.0, 1.5, 2.0, 2.5))
    monkeypatch.setattr(
        "umrs.server.security_watch_composition.time.monotonic", lambda: next(ticks)
    )
    monkeypatch.setenv("UNIT_TEST_MODEL_TOKEN", "dummy-not-a-live-token")

    class Drip:
        def __init__(self) -> None:
            self.closed = False
            self.reads = 0

        def __enter__(self) -> Drip:
            return self

        def __exit__(self, *_args: Any) -> None:
            self.closed = True

        def read1(self, _limit: int) -> bytes:
            self.reads += 1
            return b"x"

    response = Drip()

    class DripOpener:
        def open(self, *_args: Any, **_kwargs: Any) -> Drip:
            return response

    transport = GatewayModelTransport(
        base_url="http://127.0.0.1/umrs/llm",
        token_env="UNIT_TEST_MODEL_TOKEN",
        opener=DripOpener(),
    )
    with pytest.raises(TimeoutError, match="deadline_exceeded"):
        transport.post("/v1/completions", {}, timeout=2)
    assert response.closed is True and response.reads == 3


def test_rules_only_composition_never_constructs_registry_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from umrs.orchestrator import endpoint_registry

    monkeypatch.setattr(endpoint_registry, "_registry", None)
    monkeypatch.setattr("umrs.api.jobs.get_optional_job_store", lambda: None)

    def forbidden(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("a backend constructor must not run")

    monkeypatch.setattr(endpoint_registry, "get_registry", forbidden)
    monkeypatch.setattr("umrs.orchestrator.registry_backend.get_backend", forbidden)
    enricher = build_enricher(store=SimpleNamespace(), pool=object(), block={}, audit=None)
    tools = enricher.tool_factory(_incident(), "audit_events", {})
    assert "endpoint_status" not in tools._readers
    assert "loki_logs" not in tools._readers
