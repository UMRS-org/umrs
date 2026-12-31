"""Fixed, read-only investigation evidence tools (ADR-088 W2).

The model may choose one of five tools and a very small argument set.  Every
SQL table, column, predicate and time window is derived here from the incident;
in particular, model text never becomes SQL, LogQL, a label, a URL or a target
id.  Targets for job, endpoint and log reads are extracted from the triggering
rows before any corresponding reader is called.

Database reads use the dedicated reader connection in ``readers``.  Every
transaction is read-only and short-lived, repeats the writer-role check from
:mod:`umrs.security_watch.detectors`, and is rolled back.  Other values under
``readers`` are optional callables: ``job_status(job_id)``,
``endpoint_status(job_id)`` and ``loki_logs(job_id=..., since=..., until=...,
tail=...)``.  Endpoint ids are durable job ids in UMRS, hence the shared
``job_id`` argument.

The redaction module owns the response projections.  Its imports below are
lazy so the deterministic tool boundary can be tested in isolation; there is
no unredacted fallback when that integration is absent.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from umrs.security_watch.detectors import WriterRoleRefused, _refuse_writer
from umrs.security_watch.incidents import Incident

TOOL_NAMES = (
    "triggering_audit",
    "actor_history",
    "job_status",
    "endpoint_status",
    "loki_logs",
)
MAX_CALLS = 4
MAX_ROWS = 40
MAX_ATTEMPTS = 8
MAX_LOG_LINES = 12
MAX_LOG_CHARS = 240
MAX_TAIL = 200
HISTORY_MARGIN_SECONDS = 60.0
STATEMENT_TIMEOUT_MS = 2000

_AUDIT_FIELDS = (
    "event_id",
    "ts",
    "event",
    "actor",
    "project_id",
    "request_id",
    "outcome",
    "scope",
    "details",
)
_GATEWAY_FIELDS = (
    "id",
    "timestamp",
    "client_ip",
    "method",
    "path",
    "user_id",
    "action",
    "resource_id",
    "response_status",
    "duration_ms",
    "bytes_transferred",
)
_AUDIT_SELECT = (
    "SELECT event_id, ts, event, actor, project_id, request_id, outcome, scope, details "
    "FROM audit_events"
)
_GATEWAY_SELECT = (
    "SELECT id::text AS id, EXTRACT(EPOCH FROM timestamp)::double precision AS timestamp, client_ip, "
    "method, path, user_id, action, resource_id, response_status, duration_ms, "
    "bytes_transferred FROM gateway_audit_log"
)
_JOB_ROUTE = re.compile(r"^/(?:gw|umrs)/jobs/([^/?]+)(?:/[^?]*)?(?:\?.*)?$")
_ENDPOINT_ROUTE = re.compile(r"^/(?:gw|umrs)/endpoints/([^/?]+)(?:/[^?]*)?(?:\?.*)?$")
_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:@-]{0,127}$")


@dataclass(frozen=True)
class _Source:
    table: str
    select: str
    fields: tuple[str, ...]
    id_predicate: str
    id_order: str
    time_filter: str


_SOURCES = {
    "audit_events": _Source(
        table="audit_events",
        select=_AUDIT_SELECT,
        fields=_AUDIT_FIELDS,
        id_predicate="event_id = ANY(%s)",
        id_order="ts DESC, event_id DESC",
        time_filter="ts >= %s AND ts <= %s",
    ),
    "gateway_audit_log": _Source(
        table="gateway_audit_log",
        select=_GATEWAY_SELECT,
        fields=_GATEWAY_FIELDS,
        id_predicate="id::text = ANY(%s)",
        id_order="timestamp DESC, id DESC",
        time_filter="timestamp >= to_timestamp(%s) AND timestamp <= to_timestamp(%s)",
    ),
}


class _ToolFailure(Exception):
    def __init__(self, reason: str, status: str = "error") -> None:
        super().__init__(reason)
        self.reason = reason
        self.status = status


def project_audit_event(value: Mapping[str, Any]) -> dict[str, Any]:
    """Lazy integration seam; production always uses the redaction module."""
    from umrs.security_watch.redaction import project_audit_event as project

    return project(value)


def project_gateway_event(value: Mapping[str, Any]) -> dict[str, Any]:
    """Lazy integration seam; production always uses the redaction module."""
    from umrs.security_watch.redaction import project_gateway_event as project

    return project(value)


def project_job_status(value: Mapping[str, Any]) -> dict[str, Any]:
    """Lazy integration seam; production always uses the redaction module."""
    from umrs.security_watch.redaction import project_job_status as project

    return project(value)


def project_endpoint_status(value: Mapping[str, Any]) -> dict[str, Any]:
    """Lazy integration seam; production always uses the redaction module."""
    from umrs.security_watch.redaction import project_endpoint_status as project

    return project(value)


def redact_log_lines(values: Sequence[str]) -> Sequence[str]:
    """Lazy integration seam; production always uses the redaction module."""
    from umrs.security_watch.redaction import redact_log_lines as redact

    return redact(values)


def _bounded_int(value: Any, default: int, maximum: int) -> int:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int):
        raise _ToolFailure("invalid_arguments")
    return max(1, min(value, maximum))


def _row(source: _Source, values: Any) -> dict[str, Any]:
    if isinstance(values, Mapping):
        return {field: values.get(field) for field in source.fields}
    return dict(zip(source.fields, values, strict=True))


def _identifier(value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        return ""
    text = str(value).strip()
    return text if _IDENTIFIER.fullmatch(text) else ""


def _only_keys(arguments: Mapping[str, Any], allowed: frozenset[str]) -> None:
    if set(arguments) - allowed:
        raise _ToolFailure("invalid_arguments")


def _project_gateway(raw: Mapping[str, Any]) -> dict[str, Any]:
    projected = project_gateway_event(raw)
    raw_address = str(raw.get("client_ip") or "")
    shown_address = projected.get("client_ip")
    if (
        raw_address
        and shown_address == raw_address
        and not raw_address.startswith("ipfp:")
    ):
        projected.pop("client_ip", None)
    return {field: projected[field] for field in _GATEWAY_FIELDS if field in projected}


def _project_row(source: str, raw: Mapping[str, Any]) -> dict[str, Any]:
    if source == "gateway_audit_log":
        return _project_gateway(raw)
    projected = project_audit_event(raw)
    return {field: projected[field] for field in _AUDIT_FIELDS if field in projected}


def _gateway_target(row: Mapping[str, Any]) -> tuple[str, str] | None:
    path = str(row.get("path") or "")
    resource_id = _identifier(row.get("resource_id"))
    for kind, route in (("job", _JOB_ROUTE), ("endpoint", _ENDPOINT_ROUTE)):
        match = route.fullmatch(path)
        if match and resource_id and match.group(1) == resource_id:
            return kind, resource_id
    return None


class ReadOnlyTools:
    """Incident-scoped tool dispatcher with no model-controlled query surface."""

    def __init__(
        self,
        incident: Incident,
        evidence_source: str,
        readers: Mapping[str, Any],
        clock: Callable[[], float] = time.time,
    ) -> None:
        if evidence_source not in _SOURCES:
            raise ValueError("unknown security-watch evidence source")
        self.incident = incident
        self.evidence_source = evidence_source
        self._readers = readers
        self._clock = clock
        self._calls = 0
        self._evidence: list[dict[str, Any]] | None = None
        self._evidence_failed = False
        self._job_ids: frozenset[str] = frozenset()
        self._endpoint_ids: frozenset[str] = frozenset()

    @property
    def limitations(self) -> tuple[str, ...]:
        items: list[str] = []
        if self._actor_column() is None:
            items.append("actor_history_unavailable")
        for name in ("job_status", "endpoint_status"):
            if not callable(self._readers.get(name)):
                items.append(f"{name}_unavailable")
        if not callable(self._readers.get("loki_logs")):
            items.append("loki_unavailable")
        if self._evidence_failed:
            items.append("evidence_unavailable")
        return tuple(items)

    def allowed_job_ids(self) -> tuple[str, ...]:
        """Evidence-derived durable job ids (endpoint jobs included), sorted."""
        try:
            self._load_evidence()
        except Exception:  # noqa: BLE001 - callers get no ids and a safe limitation
            self._mark_evidence_failed()
        return tuple(sorted(self._job_ids | self._endpoint_ids))

    def call(
        self, name: str, arguments: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        """Protocol alias for investigator model contracts; caps are shared."""
        return self.dispatch(name, arguments)

    def initial_evidence(self) -> dict[str, Any]:
        """Projected initial prompt data; failures degrade to safe codes only."""
        try:
            events = self._load_evidence()
            status = "ok"
        except Exception:  # noqa: BLE001 - no backend details cross the prompt boundary
            self._mark_evidence_failed()
            events = []
            status = "degraded"
        return {
            "status": status,
            "incident": self.incident.as_dict(),
            "evidence_source": self.evidence_source,
            "triggering_audit": list(events),
            "allowed_job_ids": tuple(sorted(self._job_ids | self._endpoint_ids)),
            "allowed_endpoint_ids": tuple(sorted(self._endpoint_ids)),
            "limitations": self.limitations,
        }

    def dispatch(
        self, name: str, arguments: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        """Dispatch at most four calls; no backend exception text is returned."""
        if self._calls >= MAX_CALLS:
            return {"status": "error", "reason": "tool_call_limit"}
        self._calls += 1
        handlers = {
            "triggering_audit": self._triggering_audit,
            "actor_history": self._actor_history,
            "job_status": self._job_status,
            "endpoint_status": self._endpoint_status,
            "loki_logs": self._loki_logs,
        }
        try:
            if arguments is None:
                arguments = {}
            if not isinstance(arguments, Mapping):
                raise _ToolFailure("invalid_arguments")
            handler = handlers.get(name)
            if handler is None:
                raise _ToolFailure("unknown_tool")
            return handler(arguments)
        except _ToolFailure as exc:
            return {"status": exc.status, "reason": exc.reason}
        except WriterRoleRefused:
            return {"status": "error", "reason": "writer_role_refused"}
        except Exception:  # noqa: BLE001 - tool errors are fixed codes, never driver text
            return {"status": "error", "reason": "read_failed"}

    def _triggering_audit(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        _only_keys(arguments, frozenset({"evidence_ids", "limit"}))
        limit = _bounded_int(arguments.get("limit"), MAX_ROWS, MAX_ROWS)
        requested = arguments.get("evidence_ids")
        selected = self._evidence_subset(requested)
        return {"status": "ok", "events": selected[:limit]}

    def _evidence_subset(self, requested: Any) -> list[dict[str, Any]]:
        ids = self._requested_evidence_ids(requested)
        events = self._load_evidence()
        if ids is None:
            return list(events)
        id_field = "id" if self.evidence_source == "gateway_audit_log" else "event_id"
        return [event for event in events if str(event.get(id_field, "")) in ids]

    def _requested_evidence_ids(self, requested: Any) -> set[str] | None:
        if requested is None:
            return None
        if isinstance(requested, (str, bytes)) or not isinstance(requested, Sequence):
            raise _ToolFailure("invalid_arguments")
        if any(not isinstance(item, str) for item in requested):
            raise _ToolFailure("invalid_arguments")
        foreign = set(requested) - set(self.incident.evidence_ids)
        if len(requested) > MAX_ROWS or foreign:
            raise _ToolFailure("evidence_not_allowed")
        return set(requested)

    def _actor_history(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        _only_keys(arguments, frozenset({"limit"}))
        limit = _bounded_int(arguments.get("limit"), 20, MAX_ROWS)
        column = self._actor_column()
        if column is None:
            raise _ToolFailure("actor_history_unavailable", "unavailable")
        source = _SOURCES[self.evidence_source]
        since, until = self._window()
        action = "event" if self.evidence_source == "audit_events" else "action"
        sql = (
            f"{source.select} WHERE {column} = %s AND {source.time_filter} "
            f"AND {action} NOT LIKE %s ORDER BY {source.id_order} LIMIT %s"
        )
        params = [self.incident.group, since, until, "security.%", limit]
        rows = self._query(sql, params)
        events = [
            _project_row(self.evidence_source, _row(source, row))
            for row in rows[:MAX_ROWS]
        ]
        return {"status": "ok", "events": events}

    def _job_status(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        return self._status_read(arguments, "job")

    def _endpoint_status(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        return self._status_read(arguments, "endpoint")

    def _status_read(self, arguments: Mapping[str, Any], kind: str) -> dict[str, Any]:
        tool = f"{kind}_status"
        _only_keys(arguments, frozenset({"job_id"}))
        reader = self._readers.get(tool)
        if not callable(reader):
            raise _ToolFailure(f"{tool}_unavailable", "unavailable")
        self._load_evidence()
        allowed = self._job_ids if kind == "job" else self._endpoint_ids
        target = self._target(arguments.get("job_id"), allowed, kind)
        raw = reader(target)
        if not isinstance(raw, Mapping):
            raise _ToolFailure("read_failed")
        bounded, attempts = self._bounded_status(raw)
        projector = project_job_status if kind == "job" else project_endpoint_status
        projected = projector(bounded)
        self._project_attempts(projector, projected, attempts)
        return {"status": "ok", "job_id": target, tool: projected}

    @staticmethod
    def _bounded_status(raw: Mapping[str, Any]) -> tuple[dict[str, Any], Any]:
        bounded = dict(raw)
        attempts = bounded.get("attempts")
        if isinstance(attempts, Sequence) and not isinstance(attempts, (str, bytes)):
            bounded["attempts"] = list(attempts[:MAX_ATTEMPTS])
        return bounded, attempts

    @staticmethod
    def _project_attempts(
        projector: Callable[..., Any], projected: dict[str, Any], attempts: Any
    ) -> None:
        if not isinstance(attempts, Sequence) or isinstance(attempts, (str, bytes)):
            return
        projected["attempts"] = [
            projector(attempt)
            for attempt in attempts[:MAX_ATTEMPTS]
            if isinstance(attempt, Mapping)
        ]

    def _loki_logs(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        _only_keys(arguments, frozenset({"job_id", "tail"}))
        tail = _bounded_int(arguments.get("tail"), 100, MAX_TAIL)
        reader = self._readers.get("loki_logs")
        if not callable(reader):
            raise _ToolFailure("loki_unavailable", "unavailable")
        self._load_evidence()
        target = self._target(
            arguments.get("job_id"), self._job_ids | self._endpoint_ids, "job"
        )
        since, until = self._window()
        try:
            raw = reader(job_id=target, since=since, until=until, tail=tail)
        except ConnectionError:
            raise _ToolFailure("loki_unavailable", "unavailable") from None
        lines = self._project_logs(raw)
        return {"status": "ok", "job_id": target, "lines": lines}

    @staticmethod
    def _project_logs(raw: Any) -> list[str]:
        if isinstance(raw, str):
            source = [raw]
        elif isinstance(raw, Iterable):
            source = []
            for line in raw:
                if len(source) >= MAX_LOG_LINES:
                    break
                if isinstance(line, str):
                    source.append(line)
        else:
            raise _ToolFailure("read_failed")
        redacted = redact_log_lines(source)
        if isinstance(redacted, str):
            redacted = [redacted]
        return [line[:MAX_LOG_CHARS] for line in redacted[:MAX_LOG_LINES]]

    @staticmethod
    def _target(value: Any, allowed: frozenset[str], kind: str) -> str:
        if not isinstance(value, str):
            raise _ToolFailure("invalid_arguments")
        if value not in allowed:
            raise _ToolFailure(f"{kind}_not_in_evidence")
        return value

    def _load_evidence(self) -> list[dict[str, Any]]:
        if self._evidence_failed:
            raise _ToolFailure("evidence_unavailable", "unavailable")
        if self._evidence is not None:
            return self._evidence
        source = _SOURCES[self.evidence_source]
        ids = list(self.incident.evidence_ids[:MAX_ROWS])
        sql = f"{source.select} WHERE {source.id_predicate} ORDER BY {source.id_order} LIMIT %s"
        raw_rows = [
            _row(source, row) for row in self._query(sql, [ids, MAX_ROWS])[:MAX_ROWS]
        ]
        self._job_ids, self._endpoint_ids = self._extract_targets(raw_rows)
        self._evidence = [_project_row(self.evidence_source, row) for row in raw_rows]
        return self._evidence

    @staticmethod
    def _extract_targets(
        rows: Sequence[Mapping[str, Any]],
    ) -> tuple[frozenset[str], frozenset[str]]:
        jobs: set[str] = set()
        endpoints: set[str] = set()
        for row in rows:
            if "details" in row:
                details = row.get("details")
                if isinstance(details, Mapping):
                    job_id = _identifier(details.get("job_id"))
                    endpoint_id = _identifier(details.get("endpoint_id"))
                    if job_id:
                        jobs.add(job_id)
                    if endpoint_id:
                        endpoints.add(endpoint_id)
            else:
                target = _gateway_target(row)
                if target is not None:
                    (jobs if target[0] == "job" else endpoints).add(target[1])
        return frozenset(jobs), frozenset(endpoints)

    def _mark_evidence_failed(self) -> None:
        self._evidence_failed = True
        self._evidence = None
        self._job_ids = frozenset()
        self._endpoint_ids = frozenset()

    def _query(self, sql: str, params: Sequence[Any]) -> list[Any]:
        conn = self._readers.get(self.evidence_source)
        if conn is None:
            raise _ToolFailure("evidence_unavailable", "unavailable")
        table = _SOURCES[self.evidence_source].table
        try:
            if getattr(conn, "autocommit", False):
                raise _ToolFailure("transaction_required")
            with conn.cursor() as cur:
                cur.execute("SET TRANSACTION READ ONLY")
                cur.execute(f"SET LOCAL statement_timeout = {STATEMENT_TIMEOUT_MS}")
                _refuse_writer(cur, [table])
                cur.execute(sql, params)
                return cur.fetchall()
        finally:
            conn.rollback()

    def _actor_column(self) -> str | None:
        if self.evidence_source == "audit_events":
            return "actor" if self.incident.group_by == "actor" else None
        if self.incident.group_by in {"user_id", "client_ip"}:
            return self.incident.group_by
        return None

    def _window(self) -> tuple[float, float]:
        since = max(0.0, float(self.incident.first_seen) - HISTORY_MARGIN_SECONDS)
        last = float(self.incident.last_seen)
        until = min(last + HISTORY_MARGIN_SECONDS, max(last, self._clock()))
        return since, until


__all__ = ["MAX_ATTEMPTS", "MAX_CALLS", "TOOL_NAMES", "ReadOnlyTools"]
