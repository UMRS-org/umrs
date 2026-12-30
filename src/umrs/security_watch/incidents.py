"""Durable, ids-only Security Watch incidents (ADR-088 W1, S-D61b).

The audit-reader connection used by ``detectors`` is intentionally not reused
here. Incidents and shadow-action proposals live beside the other UMRS admin
records and are written through the ordinary, pool-backed UMRS store. Neither
table carries request content, IP addresses or model inputs. W2 adds only a
bounded, redacted admin-visible report; shadow rows cannot represent an
executed action and the incident's response tier remains deterministic.
"""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from umrs.audit.security_events import redact_details
from umrs.security_watch.detectors import Hit
from umrs.security_watch.redaction import redact_model_summary
from umrs.shared.pg_calls import PgCalls

if TYPE_CHECKING:
    from umrs.security_watch.model_contract import InvestigationReport, TriageVerdict

ACTIONS = frozenset(
    {
        "revoke_zmq_session",
        "revoke_job_leases",
        "disable_trigger",
        "narrow_endpoint_access",
        "revoke_companion_trust",
    }
)
VERDICTS = ("correct", "wrong", "unclear")
MAX_LABEL_NOTE = 500
MAX_EVIDENCE = 40
MAX_PAGE = 500
_SEVERITY = {
    name: rank
    for rank, name in enumerate(("info", "low", "medium", "high", "critical"))
}
_INCIDENT_COLUMNS = (
    "incident_id, venue, rule_id, rules_version, severity, group_by, group_key, "
    "event_count, observation_count, first_seen, last_seen, evidence_ids, "
    "incident_day, created_ts, tier"
)
_ACTION_COLUMNS = "action_id, incident_id, rule_id, action, target_id, mode, created_ts"
_LABEL_COLUMNS = (
    "label_id, action_id, incident_id, verdict, labelled_by, labelled_ts, note"
)
# One row per action type: would-be actions, first and last of them, and the
# verdict counts of each action's newest label (older labels are kept, unread).
_LABEL_COUNTS = (
    "SELECT a.action, COUNT(*), MIN(a.created_ts), MAX(a.created_ts), "
    "COUNT(*) FILTER (WHERE l.verdict = 'correct'), "
    "COUNT(*) FILTER (WHERE l.verdict = 'wrong'), "
    "COUNT(*) FILTER (WHERE l.verdict = 'unclear') "
    "FROM security_watch_actions a "
    "JOIN security_incidents i ON i.incident_id = a.incident_id "
    "LEFT JOIN (SELECT DISTINCT ON (action_id) action_id, verdict "
    "FROM security_watch_action_labels ORDER BY action_id, label_seq DESC) l "
    "ON l.action_id = a.action_id "
    "WHERE a.mode = 'shadow' AND (%s = '' OR i.venue = %s) "
    "GROUP BY a.action ORDER BY a.action"
)
_ENRICHMENT_COLUMNS = (
    "incident_id, triage_state, triage_misuse, triage_severity, "
    "triage_needs_human, triage_scores, triage_model_role, triage_model_id, "
    "triage_error, triaged_ts, investigation_state, investigation_source, "
    "investigation_summary, investigation_who_ids, investigation_evidence_ids, "
    "investigation_limitations, investigation_recommended_tier, "
    "investigation_model_role, investigation_model_id, investigation_error, "
    "investigated_ts"
)


@dataclass(frozen=True)
class Incident:
    incident_id: str
    venue: str
    rule_id: str
    rules_version: str
    severity: str
    group_by: str
    group: str
    event_count: int
    observation_count: int
    first_seen: float
    last_seen: float
    evidence_ids: tuple[str, ...]
    incident_day: str
    created_ts: float
    tier: str = "T0"

    def as_dict(self) -> dict[str, Any]:
        return {
            "incident_id": self.incident_id,
            "venue": self.venue,
            "rule_id": self.rule_id,
            "rules_version": self.rules_version,
            "severity": self.severity,
            "group_by": self.group_by,
            "group": self.group,
            "event_count": self.event_count,
            "observation_count": self.observation_count,
            "first_seen": self.first_seen,
            "last_seen": self.last_seen,
            "evidence_ids": list(self.evidence_ids),
            "incident_day": self.incident_day,
            "created_ts": self.created_ts,
            "tier": self.tier,
        }


@dataclass(frozen=True)
class Enrichment:
    """W2 model state kept off the external incident notification contract."""

    incident_id: str
    triage_state: str = "not_started"
    triage_misuse: str | None = None
    triage_severity: str | None = None
    triage_needs_human: bool | None = None
    triage_scores: dict[str, Any] | None = None
    triage_model_role: str | None = None
    triage_model_id: str | None = None
    triage_error: str | None = None
    triaged_ts: float | None = None
    investigation_state: str = "not_started"
    investigation_source: str | None = None
    investigation_summary: str | None = None
    investigation_who_ids: tuple[str, ...] = ()
    investigation_evidence_ids: tuple[str, ...] = ()
    investigation_limitations: tuple[str, ...] = ()
    investigation_recommended_tier: str | None = None
    investigation_model_role: str | None = None
    investigation_model_id: str | None = None
    investigation_error: str | None = None
    investigated_ts: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "triage": {
                "state": self.triage_state,
                "misuse": self.triage_misuse,
                "severity": self.triage_severity,
                "needs_human": self.triage_needs_human,
                "scores": self.triage_scores or {},
                "model_role": self.triage_model_role,
                "model_id": self.triage_model_id,
                "error": self.triage_error,
                "ts": self.triaged_ts,
            },
            "investigation": {
                "state": self.investigation_state,
                "source": self.investigation_source,
                "summary": self.investigation_summary,
                "who_ids": list(self.investigation_who_ids),
                "evidence_ids": list(self.investigation_evidence_ids),
                "limitations": list(self.investigation_limitations),
                "recommended_tier": self.investigation_recommended_tier,
                "model_role": self.investigation_model_role,
                "model_id": self.investigation_model_id,
                "error": self.investigation_error,
                "ts": self.investigated_ts,
            },
        }


@dataclass(frozen=True)
class ShadowAction:
    action_id: str
    incident_id: str
    rule_id: str
    action: str
    target_id: str
    created_ts: float
    mode: str = "shadow"

    def as_dict(self) -> dict[str, Any]:
        return {
            "action_id": self.action_id,
            "incident_id": self.incident_id,
            "rule_id": self.rule_id,
            "action": self.action,
            "target_id": self.target_id,
            "mode": self.mode,
            "created_ts": self.created_ts,
        }


@dataclass(frozen=True)
class ActionLabel:
    """One human verdict on one shadow action. Never shown to the watch's model."""

    label_id: str
    action_id: str
    incident_id: str
    verdict: str
    labelled_by: str
    labelled_ts: float
    note: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "label_id": self.label_id,
            "action_id": self.action_id,
            "incident_id": self.incident_id,
            "verdict": self.verdict,
            "labelled_by": self.labelled_by,
            "labelled_ts": self.labelled_ts,
            "note": self.note,
        }


@dataclass(frozen=True)
class LabelCounts:
    """Per action type: would-be actions and the newest label of each."""

    action: str
    would_be_actions: int = 0
    first_shadow_ts: float | None = None
    last_shadow_ts: float | None = None
    correct: int = 0
    wrong: int = 0
    unclear: int = 0


def _label(row: Any) -> ActionLabel:
    return ActionLabel(
        label_id=str(row[0]),
        action_id=str(row[1]),
        incident_id=str(row[2]),
        verdict=str(row[3]),
        labelled_by=str(row[4]),
        labelled_ts=float(row[5]),
        note=str(row[6] or ""),
    )


def _label_counts(row: Any) -> LabelCounts:
    return LabelCounts(
        action=str(row[0]),
        would_be_actions=int(row[1]),
        first_shadow_ts=_optional_float(row[2]),
        last_shadow_ts=_optional_float(row[3]),
        correct=int(row[4]),
        wrong=int(row[5]),
        unclear=int(row[6]),
    )


def clean_label_note(note: Any) -> str:
    """A label's note: at most 500 characters in, redacted, at most 500 kept."""
    text = note if isinstance(note, str) else ""
    if len(text) > MAX_LABEL_NOTE:
        raise ValueError(f"label note exceeds {MAX_LABEL_NOTE} characters")
    return redact_model_summary(text).strip()[:MAX_LABEL_NOTE]


def _safe_id(value: Any) -> str:
    return str(redact_details("security.action", {"target_id": value})["target_id"])


def _json_list(value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        return tuple(str(item) for item in json.loads(value or "[]"))
    return tuple(str(item) for item in (value or []))


def _incident(row: Any) -> Incident:
    day = row[12].isoformat() if hasattr(row[12], "isoformat") else str(row[12])
    return Incident(
        incident_id=str(row[0]),
        venue=str(row[1]),
        rule_id=str(row[2]),
        rules_version=str(row[3]),
        severity=str(row[4]),
        group_by=str(row[5]),
        group=str(row[6]),
        event_count=int(row[7]),
        observation_count=int(row[8]),
        first_seen=float(row[9]),
        last_seen=float(row[10]),
        evidence_ids=tuple(_json_list(row[11])),
        incident_day=day,
        created_ts=float(row[13]),
        tier=str(row[14]),
    )


def _optional_float(value: Any) -> float | None:
    return None if value is None else float(value)


def _json_object(value: Any) -> dict[str, Any]:
    parsed = json.loads(value or "{}") if isinstance(value, str) else (value or {})
    return dict(parsed)


def _enrichment(row: Any) -> Enrichment:
    return Enrichment(
        incident_id=str(row[0]),
        triage_state=str(row[1]),
        triage_misuse=row[2],
        triage_severity=row[3],
        triage_needs_human=row[4],
        triage_scores=_json_object(row[5]),
        triage_model_role=row[6],
        triage_model_id=row[7],
        triage_error=row[8],
        triaged_ts=_optional_float(row[9]),
        investigation_state=str(row[10]),
        investigation_source=row[11],
        investigation_summary=row[12],
        investigation_who_ids=tuple(_json_list(row[13])),
        investigation_evidence_ids=tuple(_json_list(row[14])),
        investigation_limitations=tuple(_json_list(row[15])),
        investigation_recommended_tier=row[16],
        investigation_model_role=row[17],
        investigation_model_id=row[18],
        investigation_error=row[19],
        investigated_ts=_optional_float(row[20]),
    )


def _action(row: Any) -> ShadowAction:
    return ShadowAction(
        action_id=str(row[0]),
        incident_id=str(row[1]),
        rule_id=str(row[2]),
        action=str(row[3]),
        target_id=str(row[4]),
        mode=str(row[5]),
        created_ts=float(row[6]),
    )


def _day(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=UTC).date().isoformat()


def _lock_key(parts: tuple[str, ...]) -> int:
    digest = hashlib.sha256("\x1f".join(parts).encode()).digest()[:8]
    return int.from_bytes(digest, signed=True)


def _clean_hit(hit: Hit) -> Hit:
    evidence = sorted({_safe_id(item) for item in hit.evidence_ids})[:MAX_EVIDENCE]
    return Hit(
        rule_id=hit.rule_id,
        severity=hit.severity,
        group_by=hit.group_by,
        group=_safe_id(hit.group),
        count=hit.count,
        first_ts=hit.first_ts,
        last_ts=hit.last_ts,
        evidence_ids=tuple(evidence),
    )


def _created(venue: str, hit: Hit, rules_version: str, now: float) -> Incident:
    return Incident(
        incident_id=f"incident:{uuid.uuid4().hex}",
        venue=_safe_id(venue),
        rule_id=hit.rule_id,
        rules_version=rules_version,
        severity=hit.severity,
        group_by=hit.group_by,
        group=hit.group,
        event_count=hit.count,
        observation_count=1,
        first_seen=hit.first_ts,
        last_seen=hit.last_ts,
        evidence_ids=hit.evidence_ids,
        incident_day=_day(hit.last_ts),
        created_ts=now,
    )


def _merged(old: Incident, hit: Hit, rules_version: str) -> Incident:
    severity = max((old.severity, hit.severity), key=lambda item: _SEVERITY[item])
    evidence = tuple(sorted({*old.evidence_ids, *hit.evidence_ids})[:MAX_EVIDENCE])
    return Incident(
        **{
            **old.as_dict(),
            "rules_version": rules_version,
            "severity": severity,
            "event_count": hit.count,
            "observation_count": old.observation_count + 1,
            "first_seen": min(old.first_seen, hit.first_ts),
            "last_seen": max(old.last_seen, hit.last_ts),
            "evidence_ids": evidence,
            "group": old.group,
        }
    )


class IncidentStore:
    """Pool/connection-backed incident store; each call ends its transaction."""

    def __init__(self, conn: Any = None, *, pool: Any = None) -> None:
        self._calls = PgCalls(pool=pool, conn=conn, label="security incidents")

    def record_hit(
        self, *, venue: str, rules_version: str, hit: Hit, now: float | None = None
    ) -> tuple[Incident, bool]:
        clean = _clean_hit(hit)
        current = time.time() if now is None else now

        def _work(cur: Any) -> tuple[Incident, bool]:
            key = (
                _safe_id(venue),
                clean.rule_id,
                clean.group_by,
                clean.group,
                _day(clean.last_ts),
            )
            cur.execute("SELECT pg_advisory_xact_lock(%s)", (_lock_key(key),))
            cur.execute(
                f"SELECT {_INCIDENT_COLUMNS} FROM security_incidents "
                "WHERE venue = %s AND rule_id = %s AND group_by = %s "
                "AND group_key = %s AND incident_day = %s FOR UPDATE",
                key,
            )
            row = cur.fetchone()
            incident = (
                _merged(_incident(row), clean, rules_version)
                if row
                else _created(venue, clean, rules_version, current)
            )
            self._save(cur, incident, updating=bool(row))
            return incident, not bool(row)

        return self._calls.run(_work, write=True)

    @staticmethod
    def _save(cur: Any, incident: Incident, *, updating: bool) -> None:
        values = (
            incident.incident_id,
            incident.venue,
            incident.rule_id,
            incident.rules_version,
            incident.severity,
            incident.group_by,
            incident.group,
            incident.event_count,
            incident.observation_count,
            incident.first_seen,
            incident.last_seen,
            json.dumps(incident.evidence_ids),
            incident.incident_day,
            incident.created_ts,
            incident.tier,
        )
        if updating:
            cur.execute(
                "UPDATE security_incidents SET rules_version = %s, severity = %s, "
                "event_count = %s, observation_count = %s, first_seen = %s, "
                "last_seen = %s, evidence_ids = %s::jsonb WHERE incident_id = %s",
                (
                    incident.rules_version,
                    incident.severity,
                    incident.event_count,
                    incident.observation_count,
                    incident.first_seen,
                    incident.last_seen,
                    json.dumps(incident.evidence_ids),
                    incident.incident_id,
                ),
            )
            return
        cur.execute(
            f"INSERT INTO security_incidents ({_INCIDENT_COLUMNS}) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s)",
            values,
        )

    def get(self, incident_id: str) -> Incident | None:
        def _work(cur: Any) -> Any:
            cur.execute(
                f"SELECT {_INCIDENT_COLUMNS} FROM security_incidents WHERE incident_id = %s",
                (incident_id,),
            )
            return cur.fetchone()

        row = self._calls.run(_work)
        return _incident(row) if row else None

    def list(
        self,
        *,
        venue: str = "",
        rule_id: str = "",
        severity: str = "",
        limit: int = 100,
        offset: int = 0,
    ) -> list[Incident]:
        filters = (("venue", venue), ("rule_id", rule_id), ("severity", severity))
        active = [(name, value) for name, value in filters if value]
        clause = " AND ".join(f"{name} = %s" for name, _ in active) or "TRUE"
        values = [value for _, value in active]
        values.append(max(1, min(int(limit), MAX_PAGE)))
        offset = int(offset)
        if offset < 0:
            raise ValueError("offset must be nonnegative")
        values.append(offset)

        def _work(cur: Any) -> list[Any]:
            cur.execute(
                f"SELECT {_INCIDENT_COLUMNS} FROM security_incidents WHERE {clause} "
                "ORDER BY last_seen DESC, incident_id LIMIT %s OFFSET %s",
                values,
            )
            return cur.fetchall()

        return [_incident(row) for row in self._calls.run(_work)]

    def begin_triage(self, incident_id: str, *, now: float) -> bool:
        """Claim the incident's single triage attempt."""

        def _work(cur: Any) -> Any:
            cur.execute(
                "UPDATE security_incidents SET triage_state = 'started', "
                "triaged_ts = %s WHERE incident_id = %s "
                "AND triage_state = 'not_started' RETURNING incident_id",
                (now, incident_id),
            )
            return cur.fetchone()

        return self._calls.run(_work, write=True) is not None

    def complete_triage(
        self, incident_id: str, *, verdict: TriageVerdict, now: float
    ) -> Incident | None:
        """Persist triage and merge its severity without ever lowering it."""

        def _work(cur: Any) -> Any:
            cur.execute(
                f"SELECT {_INCIDENT_COLUMNS} FROM security_incidents "
                "WHERE incident_id = %s AND triage_state = 'started' FOR UPDATE",
                (incident_id,),
            )
            row = cur.fetchone()
            if row is None:
                return None
            incident = _incident(row)
            severity = max(
                (incident.severity, verdict.severity), key=lambda item: _SEVERITY[item]
            )
            cur.execute(
                "UPDATE security_incidents SET severity = %s, triage_state = 'completed', "
                "triage_misuse = %s, triage_severity = %s, triage_needs_human = %s, "
                "triage_scores = %s::jsonb, triage_model_role = %s, triage_model_id = %s, "
                "triage_error = NULL, investigation_recommended_tier = CASE "
                "WHEN %s IS TRUE AND investigation_state = 'completed' THEN 'T2' "
                "ELSE investigation_recommended_tier END, triaged_ts = %s "
                "WHERE incident_id = %s "
                f"RETURNING {_INCIDENT_COLUMNS}",
                (
                    severity,
                    verdict.misuse,
                    verdict.severity,
                    verdict.needs_human,
                    json.dumps(verdict.scores, allow_nan=False),
                    verdict.model_role,
                    verdict.model_id,
                    verdict.needs_human,
                    now,
                    incident_id,
                ),
            )
            return cur.fetchone()

        row = self._calls.run(_work, write=True)
        return _incident(row) if row else None

    def fail_triage(self, incident_id: str, *, reason: str, now: float) -> None:
        state = "rules_only" if reason == "models_unavailable" else "failed"

        def _work(cur: Any) -> None:
            cur.execute(
                "UPDATE security_incidents SET triage_state = %s, triage_error = %s, "
                "triaged_ts = %s WHERE incident_id = %s AND triage_state = 'started'",
                (state, reason, now, incident_id),
            )

        self._calls.run(_work, write=True)

    def enrichment_for(self, incident_id: str) -> Enrichment | None:
        def _work(cur: Any) -> Any:
            cur.execute(
                f"SELECT {_ENRICHMENT_COLUMNS} FROM security_incidents "
                "WHERE incident_id = %s",
                (incident_id,),
            )
            return cur.fetchone()

        row = self._calls.run(_work)
        return _enrichment(row) if row else None

    def begin_investigation(
        self, incident_id: str, *, evidence_source: str, now: float
    ) -> bool:
        """Atomically grant the one investigation attempt to one caller."""
        if evidence_source not in {"audit_events", "gateway_audit_log"}:
            raise ValueError("unknown investigation evidence source")

        def _work(cur: Any) -> Any:
            cur.execute(
                "UPDATE security_incidents SET investigation_state = 'started', "
                "investigation_source = %s, investigated_ts = %s "
                "WHERE incident_id = %s AND investigation_state = 'not_started' "
                "RETURNING incident_id",
                (evidence_source, now, incident_id),
            )
            return cur.fetchone()

        return self._calls.run(_work, write=True) is not None

    def complete_investigation(
        self, incident_id: str, *, report: InvestigationReport, now: float
    ) -> None:
        if len(report.summary) > 2000:
            raise ValueError("investigation summary exceeds 2000 characters")

        def _work(cur: Any) -> None:
            cur.execute(
                "SELECT triage_needs_human FROM security_incidents "
                "WHERE incident_id = %s AND investigation_state = 'started' FOR UPDATE",
                (incident_id,),
            )
            claimed = cur.fetchone()
            if claimed is None:
                return
            recommended = "T2" if claimed[0] else report.recommended_tier
            cur.execute(
                "UPDATE security_incidents SET investigation_state = 'completed', "
                "investigation_summary = %s, investigation_who_ids = %s::jsonb, "
                "investigation_evidence_ids = %s::jsonb, "
                "investigation_limitations = %s::jsonb, "
                "investigation_recommended_tier = %s, investigation_model_role = %s, "
                "investigation_model_id = %s, investigation_error = NULL, "
                "investigated_ts = %s WHERE incident_id = %s "
                "AND investigation_state = 'started'",
                (
                    report.summary,
                    json.dumps(report.who_ids),
                    json.dumps(report.evidence_ids),
                    json.dumps(report.limitations),
                    recommended,
                    report.model_role,
                    report.model_id,
                    now,
                    incident_id,
                ),
            )

        self._calls.run(_work, write=True)

    def fail_investigation(self, incident_id: str, *, reason: str, now: float) -> None:
        state = "unavailable" if reason == "investigation_unavailable" else "failed"

        def _work(cur: Any) -> None:
            cur.execute(
                "UPDATE security_incidents SET investigation_state = %s, "
                "investigation_error = %s, investigated_ts = %s "
                "WHERE incident_id = %s AND investigation_state = 'started'",
                (state, reason, now, incident_id),
            )

        self._calls.run(_work, write=True)

    def record_shadow_action(
        self,
        *,
        incident: Incident,
        action: str,
        target_id: str,
        now: float | None = None,
    ) -> tuple[ShadowAction, bool]:
        if action not in ACTIONS:
            raise ValueError(f"unknown shadow action {action!r}")
        proposed = ShadowAction(
            action_id=f"action:{uuid.uuid4().hex}",
            incident_id=incident.incident_id,
            rule_id=incident.rule_id,
            action=action,
            target_id=_safe_id(target_id),
            created_ts=time.time() if now is None else now,
        )

        def _work(cur: Any) -> tuple[Any, bool]:
            cur.execute(
                f"INSERT INTO security_watch_actions ({_ACTION_COLUMNS}) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s) "
                "ON CONFLICT (incident_id, action, target_id) DO NOTHING "
                f"RETURNING {_ACTION_COLUMNS}",
                (
                    proposed.action_id,
                    proposed.incident_id,
                    proposed.rule_id,
                    proposed.action,
                    proposed.target_id,
                    proposed.mode,
                    proposed.created_ts,
                ),
            )
            row = cur.fetchone()
            if row:
                return row, True
            cur.execute(
                f"SELECT {_ACTION_COLUMNS} FROM security_watch_actions "
                "WHERE incident_id = %s AND action = %s AND target_id = %s",
                (proposed.incident_id, proposed.action, proposed.target_id),
            )
            return cur.fetchone(), False

        row, created = self._calls.run(_work, write=True)
        return _action(row), created

    def actions_for(self, incident_id: str) -> list[ShadowAction]:
        def _work(cur: Any) -> list[Any]:
            cur.execute(
                f"SELECT {_ACTION_COLUMNS} FROM security_watch_actions "
                "WHERE incident_id = %s ORDER BY created_ts, action_id",
                (incident_id,),
            )
            return cur.fetchall()

        return [_action(row) for row in self._calls.run(_work)]

    def label_action(
        self,
        *,
        incident_id: str,
        action_id: str,
        verdict: str,
        labelled_by: str,
        note: str = "",
        now: float | None = None,
    ) -> ActionLabel | None:
        """Append one human label; ``None`` when the incident has no such action.

        Only an INSERT into the label table: the incident, the shadow action and
        every notification stay as they were. An earlier label is superseded for
        the precision read and kept.
        """
        if verdict not in VERDICTS:
            raise ValueError(f"unknown label verdict {verdict!r}")
        if not str(labelled_by or "").strip():
            raise ValueError("a label needs the admin who gave it")
        values = (
            f"label:{uuid.uuid4().hex}",
            verdict,
            _safe_id(str(labelled_by).strip()),
            time.time() if now is None else now,
            clean_label_note(note),
            action_id,
            incident_id,
        )

        def _work(cur: Any) -> Any:
            cur.execute(
                f"INSERT INTO security_watch_action_labels ({_LABEL_COLUMNS}) "
                "SELECT %s, a.action_id, a.incident_id, %s, %s, %s, %s "
                "FROM security_watch_actions a "
                "WHERE a.action_id = %s AND a.incident_id = %s "
                f"RETURNING {_LABEL_COLUMNS}",
                values,
            )
            return cur.fetchone()

        row = self._calls.run(_work, write=True)
        return _label(row) if row else None

    def labels_for(self, incident_id: str) -> list[ActionLabel]:
        """Every label of the incident's actions, oldest first (admin read only)."""

        def _work(cur: Any) -> list[Any]:
            cur.execute(
                f"SELECT {_LABEL_COLUMNS} FROM security_watch_action_labels "
                "WHERE incident_id = %s ORDER BY label_seq",
                (incident_id,),
            )
            return cur.fetchall()

        return [_label(row) for row in self._calls.run(_work)]

    def label_counts(self, *, venue: str = "") -> list[LabelCounts]:
        """Would-be actions and newest-label verdict counts per action type."""

        def _work(cur: Any) -> list[Any]:
            cur.execute(_LABEL_COUNTS, (venue, venue))
            return cur.fetchall()

        return [_label_counts(row) for row in self._calls.run(_work)]
