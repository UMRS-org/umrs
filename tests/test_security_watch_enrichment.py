"""W2 enrichment state machine with in-memory model/store boundaries."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from umrs.security_watch.enrichment import SecurityWatchEnricher
from umrs.security_watch.incidents import Enrichment, Incident
from umrs.security_watch.model_contract import InvestigationReport, ModelError, TriageVerdict

_RANK = {name: index for index, name in enumerate(("info", "low", "medium", "high", "critical"))}


def _incident(severity: str = "medium") -> Incident:
    return Incident(
        incident_id="incident:one",
        venue="rccs",
        rule_id="rule-one",
        rules_version="v1",
        severity=severity,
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


def _verdict(*, severity: str = "low", needs_human: bool = True) -> TriageVerdict:
    return TriageVerdict(
        misuse="unknown",
        severity=severity,
        needs_human=needs_human,
        scores={"confidence": 0.5},
        model_role="svc-chat",
        model_id="chat-test",
    )


def _report() -> InvestigationReport:
    return InvestigationReport(
        summary="Bounded report; no command is executed",
        who_ids=("alice",),
        evidence_ids=("event-1",),
        recommended_tier="T2",
        limitations=("loki_unavailable",),
        model_role="svc-fast",
        model_id="investigator-test",
    )


class _Store:
    def __init__(self, incident: Incident) -> None:
        self.incident = incident
        self.state = Enrichment(incident.incident_id)
        self.triage_claims = 0
        self.investigation_claims = 0

    def begin_triage(self, incident_id: str, *, now: float) -> bool:
        del incident_id, now
        self.triage_claims += 1
        if self.state.triage_state != "not_started":
            return False
        self.state = replace(self.state, triage_state="started")
        return True

    def complete_triage(self, _incident_id: str, *, verdict: Any, now: float) -> Incident:
        del now
        severity = max((self.incident.severity, verdict.severity), key=_RANK.__getitem__)
        self.incident = replace(self.incident, severity=severity)
        self.state = replace(
            self.state,
            triage_state="completed",
            triage_misuse=verdict.misuse,
            triage_severity=verdict.severity,
            triage_needs_human=verdict.needs_human,
            triage_scores=verdict.scores,
            triage_model_role=verdict.model_role,
            triage_model_id=verdict.model_id,
        )
        return self.incident

    def fail_triage(self, _incident_id: str, *, reason: str, now: float) -> None:
        del now
        state = "rules_only" if reason == "models_unavailable" else "failed"
        self.state = replace(self.state, triage_state=state, triage_error=reason)

    def enrichment_for(self, _incident_id: str) -> Enrichment:
        return self.state

    def begin_investigation(self, _incident_id: str, **kwargs: Any) -> bool:
        del kwargs
        self.investigation_claims += 1
        if self.state.investigation_state != "not_started":
            return False
        self.state = replace(self.state, investigation_state="started")
        return True

    def complete_investigation(self, _incident_id: str, *, report: Any, now: float) -> None:
        del now
        self.state = replace(
            self.state,
            investigation_state="completed",
            investigation_summary=report.summary,
            investigation_recommended_tier=report.recommended_tier,
        )

    def fail_investigation(self, _incident_id: str, *, reason: str, now: float) -> None:
        del now
        state = "unavailable" if reason == "investigation_unavailable" else "failed"
        self.state = replace(self.state, investigation_state=state, investigation_error=reason)

    def get(self, _incident_id: str) -> Incident:
        return self.incident


class _Models:
    def __init__(
        self,
        verdict: Any,
        *,
        triage_error: ModelError | None = None,
        investigation_error: ModelError | None = None,
    ) -> None:
        self.verdict = verdict
        self.triage_error = triage_error
        self.investigation_error = investigation_error
        self.triaged = 0
        self.investigated = 0

    def triage(self, _incident: Any, _evidence: Any, **_kwargs: Any) -> Any:
        self.triaged += 1
        if self.triage_error is not None:
            raise self.triage_error
        return self.verdict

    def investigate(self, *_args: Any, **_kwargs: Any) -> InvestigationReport:
        self.investigated += 1
        if self.investigation_error is not None:
            raise self.investigation_error
        return _report()


class _Tools:
    def __init__(self, status: str = "ok") -> None:
        self.status = status

    def initial_evidence(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "incident": _incident().as_dict(),
            "triggering_audit": [],
            "limitations": [],
        }


def _enricher(
    store: _Store, models: _Models, *, evidence_status: str = "ok"
) -> SecurityWatchEnricher:
    tools = _Tools(evidence_status)
    return SecurityWatchEnricher(
        store=store,
        models=models,
        tool_factory=lambda *_args: tools,
        clock=lambda: 100.0,
    )


def test_needs_human_triggers_once_without_lowering_deterministic_severity() -> None:
    store = _Store(_incident())
    models = _Models(_verdict())
    outcome = _enricher(store, models).enrich(
        store.incident, created=True, evidence_source="audit_events", readers={}
    )
    assert (models.triaged, models.investigated, store.investigation_claims) == (1, 1, 1)
    assert (outcome.incident.severity, outcome.incident.tier, outcome.degraded) == (
        "medium",
        "T0",
        (),
    )
    assert store.state.investigation_summary == _report().summary


def test_investigation_failure_is_reported_as_degraded() -> None:
    incident = _incident("high")
    store = _Store(incident)
    models = _Models(
        _verdict(needs_human=False),
        investigation_error=ModelError("investigator_invalid_response"),
    )
    outcome = _enricher(store, models).enrich(
        incident, created=True, evidence_source="audit_events", readers={}
    )

    assert outcome.degraded == ("investigation_failed",)
    assert outcome.incident == incident
    assert (
        outcome.incident.severity,
        outcome.incident.tier,
        outcome.incident.evidence_ids,
    ) == ("high", "T0", ("event-1",))
    assert (
        store.state.investigation_state,
        store.state.investigation_error,
        store.state.investigation_summary,
        store.state.investigation_recommended_tier,
    ) == ("failed", "investigation_failed", None, None)


def test_low_severity_without_needs_human_skips_investigation() -> None:
    store = _Store(_incident("low"))
    models = _Models(_verdict(severity="info", needs_human=False))
    outcome = _enricher(store, models).enrich(
        store.incident, created=True, evidence_source="audit_events", readers={}
    )
    assert (outcome.incident.severity, models.investigated, store.investigation_claims) == (
        "low",
        0,
        0,
    )
    assert outcome.degraded == ()


def test_existing_not_started_recovers_triage_and_never_enriches_twice() -> None:
    store = _Store(_incident("high"))
    models = _Models(_verdict(needs_human=False))
    enricher = _enricher(store, models)
    kwargs = {"created": False, "evidence_source": "audit_events", "readers": {}}
    first = enricher.enrich(store.incident, **kwargs)
    second = enricher.enrich(store.incident, **kwargs)
    assert (models.triaged, models.investigated, store.triage_claims) == (1, 1, 2)
    assert store.investigation_claims == 2
    assert first.degraded == second.degraded == ()


def test_model_outage_records_rules_only_and_deterministic_notification_data() -> None:
    store = _Store(_incident())
    models = _Models(_verdict(), triage_error=ModelError("models_unavailable"))
    outcome = _enricher(store, models).enrich(
        store.incident, created=True, evidence_source="audit_events", readers={}
    )
    assert outcome.incident == store.incident
    assert (outcome.degraded, models.investigated, store.state.triage_state) == (
        ("models_unavailable",),
        0,
        "rules_only",
    )


def test_high_incident_without_models_emits_one_normalized_reason() -> None:
    from umrs.server.security_watch_composition import IncidentModelService

    store = _Store(_incident("high"))
    outcome = _enricher(store, IncidentModelService(None, None)).enrich(
        store.incident, created=True, evidence_source="audit_events", readers={}
    )
    assert outcome.degraded == ("models_unavailable",)
    assert (store.state.triage_state, store.state.investigation_state) == (
        "rules_only",
        "unavailable",
    )


def test_evidence_outage_prevents_model_calls_and_preserves_safe_ids() -> None:
    store = _Store(_incident())
    models = _Models(_verdict())
    outcome = _enricher(store, models, evidence_status="degraded").enrich(
        store.incident, created=True, evidence_source="audit_events", readers={}
    )
    assert (models.triaged, models.investigated, outcome.degraded) == (
        0,
        0,
        ("evidence_failed",),
    )
    assert store.state.triage_error == "evidence_failed"
    assert outcome.incident.evidence_ids == ("event-1",)
