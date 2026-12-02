"""One optional W2 enrichment pass over the existing incident of record.

Deterministic detection always happens first. Triage can only raise severity;
a bounded read-only investigation can only attach report metadata. Neither
result selects a containment target or changes the incident's response tier.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol

from umrs.security_watch.incidents import Enrichment, Incident, IncidentStore
from umrs.security_watch.model_contract import ModelError, TriageVerdict

_INVESTIGATION_SEVERITIES = frozenset({"high", "critical"})
_UNAVAILABLE = frozenset(
    {"unavailable", "timeout", "connect", "transport", "server", "rate_limit"}
)


class ModelService(Protocol):
    def triage(
        self, incident: Incident, evidence: Mapping[str, Any], **kwargs: Any
    ) -> TriageVerdict: ...

    def investigate(self, *args: Any, **kwargs: Any) -> Any: ...


@dataclass(frozen=True)
class EnrichmentOutcome:
    incident: Incident
    degraded: tuple[str, ...] = ()


def _reason(exc: BaseException) -> str:
    """Return only the model layer's stable code, never response/error text."""
    return str(getattr(exc, "reason", "invalid"))


def _triage_failure(exc: BaseException) -> str:
    reason = _reason(exc)
    if "evidence" in reason:
        return "evidence_failed"
    if "auth" in reason:
        return "model_auth_failed"
    if reason == "models_unavailable" or any(part in reason for part in _UNAVAILABLE):
        return "models_unavailable"
    return "triage_invalid"


def _investigation_failure(exc: BaseException) -> str:
    reason = _reason(exc)
    if "evidence" in reason:
        return "evidence_failed"
    if "auth" in reason or any(part in reason for part in _UNAVAILABLE):
        return "investigation_unavailable"
    return "investigation_failed"


def _persisted_verdict(state: Enrichment) -> TriageVerdict | None:
    if state.triage_state != "completed" or state.triage_severity is None:
        return None
    return TriageVerdict(
        misuse=state.triage_misuse or "unknown",
        severity=state.triage_severity,
        needs_human=bool(state.triage_needs_human),
        scores=state.triage_scores or {},
        model_role=state.triage_model_role or "",
        model_id=state.triage_model_id or "",
    )


def _needs_investigation(incident: Incident, state: Enrichment) -> bool:
    return incident.severity in _INVESTIGATION_SEVERITIES or bool(
        state.triage_needs_human
    )


def _initial_evidence(tools: Any) -> Mapping[str, Any]:
    evidence = tools.initial_evidence()
    if not isinstance(evidence, Mapping) or evidence.get("status") != "ok":
        raise ModelError("evidence_failed")
    return evidence


def _append_degraded(reasons: list[str], reason: str | None) -> None:
    if reason and reason not in reasons:
        reasons.append(reason)


class SecurityWatchEnricher:
    """Coordinate model calls and conditional state transitions; no scheduling."""

    def __init__(
        self,
        *,
        store: IncidentStore,
        models: ModelService,
        tool_factory: Callable[[Incident, str, Mapping[str, Any]], Any],
        audit: Any = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.store = store
        self.models = models
        self.tool_factory = tool_factory
        self.audit = audit
        self.clock = clock
        self.stop_event: Any = None

    def _model_kwargs(self) -> dict[str, Any]:
        kwargs = {"audit": self.audit}
        if self.stop_event is not None:
            kwargs["stop_event"] = self.stop_event
        return kwargs

    def enrich(
        self,
        incident: Incident,
        *,
        created: bool,
        evidence_source: str,
        readers: Mapping[str, Any],
    ) -> EnrichmentOutcome:
        """Enrich once, returning the final incident for the first notification."""
        del created  # the atomic claim, not hit creation, decides recovery/eligibility
        degraded: list[str] = []
        current, reason = self._triage_once(incident, evidence_source, readers)
        _append_degraded(degraded, reason)
        state = self.store.enrichment_for(current.incident_id)
        if state is None:
            _append_degraded(degraded, "evidence_failed")
            return EnrichmentOutcome(current, tuple(degraded))
        if _needs_investigation(current, state):
            reason = self._investigate_once(current, state, evidence_source, readers)
            outward = (
                "models_unavailable"
                if reason == "investigation_unavailable"
                else reason
            )
            _append_degraded(degraded, outward)
        return EnrichmentOutcome(
            self.store.get(current.incident_id) or current, tuple(degraded)
        )

    def _triage_once(
        self, incident: Incident, evidence_source: str, readers: Mapping[str, Any]
    ) -> tuple[Incident, str | None]:
        if not self.store.begin_triage(incident.incident_id, now=self.clock()):
            return incident, None
        try:
            tools = self.tool_factory(incident, evidence_source, readers)
            verdict = self.models.triage(
                incident, _initial_evidence(tools), **self._model_kwargs()
            )
        except (ModelError, TimeoutError, ConnectionError) as exc:
            reason = _triage_failure(exc)
            self.store.fail_triage(
                incident.incident_id, reason=reason, now=self.clock()
            )
            return incident, reason
        assessed = self.store.complete_triage(
            incident.incident_id, verdict=verdict, now=self.clock()
        )
        return assessed or self.store.get(incident.incident_id) or incident, None

    def _investigate_once(
        self,
        incident: Incident,
        state: Enrichment,
        evidence_source: str,
        readers: Mapping[str, Any],
    ) -> str | None:
        claimed = self.store.begin_investigation(
            incident.incident_id, evidence_source=evidence_source, now=self.clock()
        )
        if not claimed:
            return None
        try:
            tools = self.tool_factory(incident, evidence_source, readers)
            report = self.models.investigate(
                incident, _persisted_verdict(state), tools, **self._model_kwargs()
            )
        except (ModelError, TimeoutError, ConnectionError) as exc:
            reason = _investigation_failure(exc)
            self.store.fail_investigation(
                incident.incident_id, reason=reason, now=self.clock()
            )
            return reason
        self.store.complete_investigation(
            incident.incident_id, report=report, now=self.clock()
        )
        return None
