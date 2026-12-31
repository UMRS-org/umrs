"""Hermetic security-investigation read-tool tests (ADR-088 W2).

No Postgres, Loki or UMRS service is contacted.  The recording connection
checks the read-only transaction ceremony and exposes only fixed audit rows.
Redaction integration is monkeypatched at the same function seams used by the
production module; other tests deliberately make a projector unsafe to prove
that this layer still drops a raw gateway address.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from umrs.security_watch import read_tools
from umrs.security_watch.incidents import Incident
from umrs.security_watch.read_tools import ReadOnlyTools

DB_ERROR = "driver text with db-password=do-not-return"
ADDRESS = "203.0.113.77"


def _incident(
    *,
    group_by: str = "actor",
    group: str = "alice",
    evidence: tuple[str, ...] = ("event-1", "event-2"),
) -> Incident:
    return Incident(
        incident_id="incident-1",
        venue="test",
        rule_id="test-rule",
        rules_version="v1",
        severity="medium",
        group_by=group_by,
        group=group,
        event_count=2,
        observation_count=1,
        first_seen=100.0,
        last_seen=200.0,
        evidence_ids=evidence,
        incident_day="1970-01-01",
        created_ts=210.0,
    )


def _audit_row(
    *, event_id: str = "event-1", details: dict[str, Any] | None = None
) -> tuple[Any, ...]:
    return (
        event_id,
        100.0,
        "auth.failed",
        "alice",
        "project-1",
        "request-1",
        "denied",
        "user",
        {"reason": "bad_token", **(details or {})},
    )


def _gateway_row(
    *,
    event_id: str = "gateway-1",
    path: str = "/umrs/jobs/job-1/status",
    resource_id: str = "job-1",
) -> tuple[Any, ...]:
    return (
        event_id,
        100.0,
        ADDRESS,
        "GET",
        path,
        "alice",
        "job.status",
        resource_id,
        200,
        12,
        345,
    )


class _Cursor:
    def __init__(self, conn: _Connection) -> None:
        self.conn = conn
        self.rows: list[Any] = []
        self.one: Any = None

    def __enter__(self) -> _Cursor:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def execute(self, sql: str, params: Any = None) -> None:
        self.conn.calls.append((sql, params))
        self.one = None
        self.rows = []
        if sql.startswith("SELECT has_table_privilege"):
            self.one = (self.conn.writer,)
        elif sql.startswith("SELECT"):
            if self.conn.explode:
                raise RuntimeError(DB_ERROR)
            self.rows = self.conn.rows_for(sql)

    def fetchone(self) -> Any:
        return self.one

    def fetchall(self) -> list[Any]:
        return self.rows


class _Connection:
    def __init__(
        self,
        *,
        audit: list[Any] | None = None,
        gateway: list[Any] | None = None,
        writer: bool = False,
        autocommit: bool = False,
        explode: bool = False,
    ) -> None:
        self.audit = audit if audit is not None else [_audit_row()]
        self.gateway = gateway if gateway is not None else [_gateway_row()]
        self.writer = writer
        self.autocommit = autocommit
        self.explode = explode
        self.calls: list[tuple[str, Any]] = []
        self.rollbacks = 0

    def cursor(self) -> _Cursor:
        return _Cursor(self)

    def rollback(self) -> None:
        self.rollbacks += 1

    def rows_for(self, sql: str) -> list[Any]:
        if "FROM audit_events" in sql:
            return self.audit
        if "FROM gateway_audit_log" in sql:
            return self.gateway
        raise AssertionError("unexpected SELECT")

    def selects(self) -> list[tuple[str, Any]]:
        return [(sql, params) for sql, params in self.calls if " FROM " in sql]


@pytest.fixture(autouse=True)
def _redaction_seams(monkeypatch: pytest.MonkeyPatch) -> None:
    def audit(value: dict[str, Any]) -> dict[str, Any]:
        projected = dict(value)
        details = value.get("details", {})
        projected["details"] = {
            key: details[key] for key in ("reason", "job_id", "endpoint_id") if key in details
        }
        return projected

    def gateway(value: dict[str, Any]) -> dict[str, Any]:
        projected = dict(value)
        projected["client_ip"] = "<redacted>"
        projected["path"] = str(value["path"]).split("?", 1)[0]
        return projected

    def status(value: dict[str, Any]) -> dict[str, Any]:
        fields = ("job_id", "state", "attempts", "attempt", "error_code")
        return {key: value[key] for key in fields if key in value}

    def logs(values: list[str]) -> list[str]:
        return [line.replace("secret-token", "<redacted>") for line in values]

    monkeypatch.setattr(read_tools, "project_audit_event", audit)
    monkeypatch.setattr(read_tools, "project_gateway_event", gateway)
    monkeypatch.setattr(read_tools, "project_job_status", status)
    monkeypatch.setattr(read_tools, "project_endpoint_status", status)
    monkeypatch.setattr(read_tools, "redact_log_lines", logs)


def _tools(
    source: str, conn: _Connection, incident: Incident | None, **readers: Any
) -> ReadOnlyTools:
    return ReadOnlyTools(
        incident or _incident(group_by="client_ip" if source == "gateway_audit_log" else "actor"),
        source,
        {source: conn, **readers},
        clock=lambda: 300.0,
    )


def test_audit_query_binds_incident_values_and_enforces_read_only_transaction() -> None:
    attack = "event-1'); DELETE FROM audit_events; --"
    conn = _Connection(audit=[_audit_row(event_id=attack)])
    incident = _incident(evidence=(attack,))
    tools = _tools("audit_events", conn, incident)

    result = tools.dispatch("triggering_audit")

    assert result["status"] == "ok"
    sql, params = conn.selects()[0]
    assert "FROM audit_events" in sql
    assert "event_id = ANY(%s)" in sql
    assert attack not in sql
    assert params == [[attack], 40]
    transaction = (
        conn.calls[0][0],
        conn.calls[1][0],
        conn.calls[2][0].startswith("SELECT has_table_privilege"),
        conn.rollbacks,
    )
    assert transaction == (
        "SET TRANSACTION READ ONLY",
        "SET LOCAL statement_timeout = 2000",
        True,
        1,
    )


def test_gateway_query_allows_ids_only_from_incident_and_drops_raw_address() -> None:
    conn = _Connection()
    incident = _incident(group_by="client_ip", group="ipfp:abc", evidence=("gateway-1",))
    tools = _tools("gateway_audit_log", conn, incident)

    result = tools.dispatch("triggering_audit")

    assert result["status"] == "ok"
    assert result["events"][0]["client_ip"] == "<redacted>"
    assert ADDRESS not in json.dumps(result)
    assert tools.allowed_job_ids() == ("job-1",)
    sql, params = conn.selects()[0]
    assert "FROM gateway_audit_log" in sql and "id::text = ANY(%s)" in sql
    assert "gateway-1" not in sql and params[0] == ["gateway-1"]


def test_raw_gateway_address_is_dropped_even_if_projection_is_misconfigured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(read_tools, "project_gateway_event", lambda value: dict(value))
    conn = _Connection()
    incident = _incident(group_by="client_ip", group="ipfp:abc", evidence=("gateway-1",))

    result = _tools("gateway_audit_log", conn, incident).dispatch("triggering_audit")

    assert "client_ip" not in result["events"][0]
    assert ADDRESS not in json.dumps(result)


def test_audit_actor_history_is_group_window_limited_and_excludes_watch_events() -> None:
    conn = _Connection(audit=[_audit_row(event_id=f"event-{index}") for index in range(45)])
    tools = _tools("audit_events", conn, None)

    result = tools.dispatch("actor_history", {"limit": 999})

    assert result["status"] == "ok" and len(result["events"]) == 40
    sql, params = conn.selects()[0]
    assert "WHERE actor = %s" in sql and "event NOT LIKE %s" in sql
    assert "alice" not in sql
    assert params == ["alice", 40.0, 260.0, "security.%", 40]


@pytest.mark.parametrize(
    ("group_by", "expected_column"),
    [("user_id", "user_id"), ("client_ip", "client_ip")],
)
def test_gateway_actor_history_uses_only_matching_incident_group(
    group_by: str, expected_column: str
) -> None:
    conn = _Connection()
    incident = _incident(group_by=group_by, group="ipfp:abc", evidence=("gateway-1",))
    tools = _tools("gateway_audit_log", conn, incident)

    result = tools.dispatch("actor_history", {"limit": 5})

    assert result["status"] == "ok"
    sql, params = conn.selects()[0]
    assert f"WHERE {expected_column} = %s" in sql
    assert "action NOT LIKE %s" in sql
    assert params == ["ipfp:abc", 40.0, 260.0, "security.%", 5]
    assert ADDRESS not in json.dumps(result)


def test_actor_history_is_unavailable_for_unrelated_grouping() -> None:
    conn = _Connection()
    tools = _tools("audit_events", conn, _incident(group_by="details.surface", group="zmq"))

    result = tools.dispatch("actor_history")

    assert result == {"status": "unavailable", "reason": "actor_history_unavailable"}
    assert conn.selects() == []
    assert "actor_history_unavailable" in tools.limitations


@pytest.mark.parametrize("source", ["audit_events", "gateway_audit_log"])
def test_writer_refusal_is_safe_and_rolls_back_before_data_select(source: str) -> None:
    conn = _Connection(writer=True)
    tools = _tools(source, conn, None)

    result = tools.dispatch("triggering_audit")

    assert result == {"status": "error", "reason": "writer_role_refused"}
    assert conn.selects() == []
    assert conn.rollbacks == 1


def test_autocommit_is_refused_without_raw_driver_error() -> None:
    conn = _Connection(autocommit=True)
    tools = _tools("audit_events", conn, None)

    result = tools.dispatch("triggering_audit")

    assert result == {"status": "error", "reason": "transaction_required"}
    assert conn.calls == [] and conn.rollbacks == 1


def test_backend_errors_return_codes_not_raw_database_text() -> None:
    conn = _Connection(explode=True)
    tools = _tools("audit_events", conn, None)

    result = tools.dispatch("triggering_audit")

    assert result == {"status": "error", "reason": "read_failed"}
    assert DB_ERROR not in json.dumps(result)
    assert conn.rollbacks == 1


def test_status_targets_and_attempts_come_from_fixed_audit_details() -> None:
    details = {
        "job_id": "job-1",
        "endpoint_id": "endpoint-1",
        "other_job_id": "foreign-1",
        "jobId": "foreign-2",
        "url": "https://invalid.example/job-3",
    }
    conn = _Connection(audit=[_audit_row(details=details)])
    calls: list[tuple[str, str]] = []

    def status(kind: str) -> Any:
        def read(target: str) -> dict[str, Any]:
            calls.append((kind, target))
            return {
                "job_id": target,
                "state": "running",
                "attempts": [{"attempt": index} for index in range(12)],
                "driver_error": DB_ERROR,
            }

        return read

    tools = _tools(
        "audit_events",
        conn,
        None,
        job_status=status("job"),
        endpoint_status=status("endpoint"),
    )
    assert tools.allowed_job_ids() == ("endpoint-1", "job-1")

    job = tools.dispatch("job_status", {"job_id": "job-1"})
    endpoint = tools.dispatch("endpoint_status", {"job_id": "endpoint-1"})

    assert calls == [("job", "job-1"), ("endpoint", "endpoint-1")]
    assert len(job["job_status"]["attempts"]) == 8
    assert len(endpoint["endpoint_status"]["attempts"]) == 8
    assert DB_ERROR not in json.dumps([job, endpoint])
    assert "foreign-1" not in json.dumps(tools.initial_evidence())


def test_job_endpoint_and_cross_kind_foreign_ids_never_reach_readers() -> None:
    conn = _Connection(audit=[_audit_row(details={"job_id": "job-1", "endpoint_id": "ep-1"})])
    called: list[str] = []
    tools = _tools(
        "audit_events",
        conn,
        None,
        job_status=called.append,
        endpoint_status=called.append,
        loki_logs=lambda **kwargs: called.append(kwargs["job_id"]),
    )

    foreign = tools.dispatch("job_status", {"job_id": "chosen-by-model"})
    cross_kind = tools.dispatch("endpoint_status", {"job_id": "job-1"})
    log_foreign = tools.dispatch("loki_logs", {"job_id": "chosen-by-model"})

    assert foreign["reason"] == "job_not_in_evidence"
    assert cross_kind["reason"] == "endpoint_not_in_evidence"
    assert log_foreign["reason"] == "job_not_in_evidence"
    assert called == []


def test_gateway_target_requires_known_route_and_matching_resource_id() -> None:
    rows = [
        _gateway_row(event_id="g1", path="/umrs/jobs/other/status", resource_id="job-mismatch"),
        _gateway_row(event_id="g2", path="/umrs/workflows/w1", resource_id="job-wrong-route"),
        _gateway_row(event_id="g3", path="/gw/endpoints/ep-1", resource_id="ep-1"),
        _gateway_row(event_id="g4", path="/gw/jobs/job-1", resource_id="job-1"),
        _gateway_row(event_id="g5", path="/gw/jobs/not-an-id", resource_id="bad id"),
    ]
    conn = _Connection(gateway=rows)
    incident = _incident(
        group_by="client_ip", group="ipfp:abc", evidence=tuple(f"g{index}" for index in range(1, 6))
    )
    tools = _tools("gateway_audit_log", conn, incident)
    evidence = tools.initial_evidence()

    assert evidence["allowed_job_ids"] == ("ep-1", "job-1")
    assert evidence["allowed_endpoint_ids"] == ("ep-1",)


def test_model_evidence_subset_cannot_add_sql_or_foreign_ids() -> None:
    conn = _Connection()
    tools = _tools("audit_events", conn, None)
    injected = tools.dispatch("triggering_audit", {"evidence_ids": ["x; DELETE FROM audit_events"]})
    malformed = tools.dispatch("triggering_audit", {"evidence_ids": "event-1", "limit": 40})

    assert injected["reason"] == "evidence_not_allowed"
    assert malformed["reason"] == "invalid_arguments"
    assert conn.calls == []
    assert conn.selects() == []


def test_unconfigured_loki_returns_unavailable_without_transport_or_evidence_read() -> None:
    conn = _Connection()
    tools = _tools("audit_events", conn, None)

    result = tools.dispatch("loki_logs", {"job_id": "anything"})

    assert result == {"status": "unavailable", "reason": "loki_unavailable"}
    assert conn.calls == []
    assert "loki_unavailable" in tools.limitations


def test_loki_connection_failure_is_unavailable() -> None:
    def loki(**_kwargs: Any) -> list[str]:
        raise ConnectionError("private-response-or-transport-detail")

    conn = _Connection(audit=[_audit_row(details={"job_id": "job-1"})])
    tools = _tools("audit_events", conn, None, loki_logs=loki)

    result = tools.dispatch("loki_logs", {"job_id": "job-1"})

    assert result == {"status": "unavailable", "reason": "loki_unavailable"}
    assert "private-response-or-transport-detail" not in json.dumps(result)


def test_loki_rejects_query_injection_and_uses_fixed_bounds_and_projection() -> None:
    conn = _Connection(audit=[_audit_row(details={"job_id": "job-1"})])
    calls: list[dict[str, Any]] = []

    def loki(**kwargs: Any) -> list[Any]:
        calls.append(kwargs)
        injected = {"query": "not-a-log-line"}
        return [injected] + [f"line-{index} secret-token {'x' * 300}" for index in range(30)]

    tools = _tools("audit_events", conn, None, loki_logs=loki)
    injected = tools.dispatch(
        "loki_logs",
        {"job_id": "job-1", "query": '{job_id="foreign"}', "since": "0", "url": "https://bad"},
    )
    result = tools.dispatch("loki_logs", {"job_id": "job-1", "tail": 9999})

    assert injected["reason"] == "invalid_arguments"
    assert calls == [{"job_id": "job-1", "since": 40.0, "until": 260.0, "tail": 200}]
    assert len(result["lines"]) == 12
    assert all(len(line) <= 240 for line in result["lines"])
    assert "secret-token" not in json.dumps(result)
    assert "not-a-log-line" not in json.dumps(result)


def test_fixed_dispatch_and_total_call_cap() -> None:
    conn = _Connection()
    tools = _tools("audit_events", conn, None)

    assert tools.call("not_a_tool")["reason"] == "unknown_tool"
    for _ in range(3):
        assert tools.dispatch("actor_history")["status"] == "ok"
    assert tools.dispatch("actor_history") == {"status": "error", "reason": "tool_call_limit"}
    assert set(read_tools.TOOL_NAMES) == {
        "triggering_audit",
        "actor_history",
        "job_status",
        "endpoint_status",
        "loki_logs",
    }
