"""Fail-open Security Watch runner (ADR-088 D-2/D-5/D-6, S-D61b).

Nothing in this module is on a request path. It reads only through the
read-only detector connections, writes ids-only incidents, and records
shadow-T1 proposals. There is deliberately no containment callback: executing
one is a later W3 capability, not a flag hidden in this runner.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from umrs.audit.security_events import redact_details
from umrs.security_watch.detectors import run_pack
from umrs.security_watch.incidents import ACTIONS, Incident, IncidentStore, ShadowAction
from umrs.security_watch.rules import RulePack
from umrs.security_watch.sinks import Sink, deliver_all

logger = logging.getLogger(__name__)
KILL_SWITCH = "UMRS_SECURITY_WATCH"
INTERVAL_ENV = "UMRS_SECURITY_WATCH_INTERVAL_SEC"
STOP_JOIN_SECONDS = 90.0  # W2 triage/investigation budgets plus sink cleanup
_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}

# W1 store action codes for ADR-088 T1-a..d. An omitted target may come only
# from a rule group whose loaded event schema carries this exact typed id.
_ACTION_TARGET_GROUPS = {
    "revoke_zmq_session": "details.session_id",
    "revoke_job_leases": "details.job_id",
    "disable_trigger": "details.trigger_id",
    "narrow_endpoint_access": "details.endpoint_id",
}


@dataclass(frozen=True)
class WatchSettings:
    venue: str = ""
    enabled: bool = True
    poll_seconds: int = 60


@dataclass(frozen=True)
class ShadowActionPolicy:
    rule_id: str
    action: str
    target_id: str = ""

    def target(self, hit: Any) -> str:
        if self.target_id:
            return self.target_id
        required_group = _ACTION_TARGET_GROUPS[self.action]
        if hit.group_by != required_group:
            raise ValueError(
                "security_watch.shadow_actions action "
                f"{self.action} requires {required_group}, not {hit.group_by}"
            )
        return _checked_target_id(hit.group)


@dataclass(frozen=True)
class WatchPass:
    rules_version: str
    hits: int
    created_incidents: int
    created_shadow_actions: int
    skipped: tuple[str, ...]
    sink_results: Mapping[str, bool]


def _bool(value: Any, name: str) -> bool:
    if isinstance(value, bool):
        return value
    raise ValueError(f"security_watch.{name} must be a boolean")


def _poll_seconds(block: Mapping[str, Any], env: Mapping[str, str]) -> int:
    raw: Any = env.get(INTERVAL_ENV) or block.get("poll_seconds", 60)
    value = int(raw) if str(raw).isdigit() else -1
    if not 15 <= value <= 3600:
        raise ValueError("security_watch.poll_seconds must be an integer in [15, 3600]")
    return value


def watch_settings(
    extra: Mapping[str, Any] | None = None, env: Mapping[str, str] | None = None
) -> WatchSettings:
    """Validated ``extra.security_watch`` plus the process kill switch."""
    environ = os.environ if env is None else env
    block = (extra or {}).get("security_watch") or {}
    if not isinstance(block, Mapping):
        raise TypeError("security_watch must be a mapping")
    unknown = set(block) - {
        "enabled",
        "poll_seconds",
        "sinks",
        "shadow_actions",
        "models",
        "loki",
    }
    if unknown:
        raise ValueError(f"security_watch has unknown keys: {sorted(unknown)}")
    enabled = _bool(block.get("enabled", True), "enabled")
    raw_toggle = environ.get(KILL_SWITCH, "on").strip().lower()
    if raw_toggle not in _TRUE | _FALSE:
        raise ValueError(f"{KILL_SWITCH} must be on or off")
    return WatchSettings(
        enabled=enabled and raw_toggle in _TRUE,
        poll_seconds=_poll_seconds(block, environ),
    )


def _checked_target_id(value: Any) -> str:
    target = str(value or "").strip()
    cleaned = redact_details("security.action", {"target_id": target}).get("target_id")
    if not target or target == "<redacted>" or cleaned != target:
        raise ValueError(
            "security_watch.shadow_actions target_id must be a non-empty, unredacted id"
        )
    return target


def _validate_shadow_policy(policy: ShadowActionPolicy, pack: RulePack) -> None:
    if policy.action not in _ACTION_TARGET_GROUPS:
        raise ValueError(
            "security_watch.shadow_actions action has no typed target schema"
        )
    rule = pack.get(policy.rule_id)
    if rule is None:
        raise ValueError("security_watch.shadow_actions has an unknown rule id")
    if policy.target_id:
        _checked_target_id(policy.target_id)
        return
    required_group = _ACTION_TARGET_GROUPS[policy.action]
    if rule.group_by != required_group:
        raise ValueError(
            "security_watch.shadow_actions action "
            f"{policy.action} requires {required_group} when target_id is omitted"
        )


def _shadow_policy(raw: Any) -> ShadowActionPolicy:
    if not isinstance(raw, Mapping):
        raise TypeError("security_watch.shadow_actions entries must be mappings")
    if set(raw) - {"rule_id", "action", "target_id"}:
        raise ValueError(
            "security_watch.shadow_actions entries need rule_id/action/target_id"
        )
    rule_id = str(raw.get("rule_id") or "").strip()
    action = str(raw.get("action") or "").strip()
    if not rule_id:
        raise ValueError("security_watch.shadow_actions has an empty rule id")
    if action not in ACTIONS:
        raise ValueError("security_watch.shadow_actions has an unknown action")
    if action not in _ACTION_TARGET_GROUPS:
        raise ValueError(
            "security_watch.shadow_actions action has no typed target schema"
        )
    target_id = _checked_target_id(raw["target_id"]) if "target_id" in raw else ""
    return ShadowActionPolicy(rule_id, action, target_id)


def parse_shadow_actions(
    value: Any, pack: RulePack | None = None
) -> tuple[ShadowActionPolicy, ...]:
    """Validated site-selected T1 proposals; none are enabled by default."""
    if value is None:
        return ()
    if not isinstance(value, list):
        raise TypeError("security_watch.shadow_actions must be a list")
    policies = tuple(_shadow_policy(raw) for raw in value)
    if pack is not None:
        for policy in policies:
            _validate_shadow_policy(policy, pack)
    return policies


class SecurityWatchRunner:
    """Background poller; every dependency is injected by the composition layer."""

    def __init__(
        self,
        *,
        pack: RulePack,
        store: IncidentStore,
        settings: WatchSettings,
        source_factories: Mapping[str, Callable[[], Any]],
        sinks: tuple[Sink, ...] = (),
        shadow_actions: tuple[ShadowActionPolicy, ...] = (),
        admin_notice: Callable[[str, Mapping[str, Any]], Any] | None = None,
        audit: Callable[[str, Mapping[str, Any]], Any] | None = None,
        clock: Callable[[], float] = time.time,
        enricher: Any = None,
    ) -> None:
        self.pack = pack
        self.store = store
        self.settings = settings
        self.source_factories = source_factories
        self.sinks = sinks
        for policy in shadow_actions:
            _validate_shadow_policy(policy, pack)
        self.shadow_actions = shadow_actions
        self.admin_notice = admin_notice
        self.audit = audit
        self.clock = clock
        self.enricher = enricher
        self.thread: threading.Thread | None = None
        self._stop = threading.Event()
        if enricher is not None:
            enricher.stop_event = self._stop
        self._degraded: set[str] = set()

    def start(self) -> bool:
        """Start once; ``off`` creates no thread and opens no source connection."""
        if not self.settings.enabled or self.thread is not None:
            return False
        self._stop.clear()
        self.thread = threading.Thread(
            target=self._loop, name="umrs-security-watch", daemon=True
        )
        self.thread.start()
        return True

    def stop(self) -> bool:
        """Stop future passes; retain live state if this pass cannot finish."""
        self._stop.set()
        thread = self.thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=STOP_JOIN_SECONDS)
        if thread is not None and thread.is_alive():
            logger.error("security watch shutdown incomplete: a pass is still active")
            return False
        self.thread = None
        return True

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.run_safely()
            self._stop.wait(self.settings.poll_seconds)

    def _connections(self) -> tuple[dict[str, Any], list[Any]]:
        conns: dict[str, Any] = {}
        try:
            for source, factory in self.source_factories.items():
                conns[source] = factory()
        except Exception:
            for conn in conns.values():
                self._close(conn)
            raise
        return conns, list(conns.values())

    def run_once(self) -> WatchPass:
        """One pass; storage/detection exceptions are for ``run_safely``."""
        conns, opened = self._connections()
        created_incidents = 0
        created_actions = 0
        sink_results: dict[str, bool] = {}
        try:
            result = run_pack(self.pack, conns, now=self.clock())
            for hit in result.hits:
                incident, created = self.store.record_hit(
                    venue=self.settings.venue,
                    rules_version=result.rules_version,
                    hit=hit,
                    now=self.clock(),
                )
                incident = self._enrich_incident(
                    incident, created=created, readers=conns
                )
                created_incidents += int(created)
                if created:
                    sink_results.update(self._incident_created(incident))
                created_actions += self._record_shadow(incident)
            if not conns and self.pack.enabled():
                self._degrade("sources_unavailable")
            return WatchPass(
                rules_version=result.rules_version,
                hits=len(result.hits),
                created_incidents=created_incidents,
                created_shadow_actions=created_actions,
                skipped=result.skipped,
                sink_results=sink_results,
            )
        finally:
            for conn in opened:
                self._close(conn)

    def _enrich_incident(
        self, incident: Incident, *, created: bool, readers: Mapping[str, Any]
    ) -> Incident:
        if self.enricher is None:
            return incident
        rule = self.pack.get(incident.rule_id)
        if rule is None:
            return incident
        try:
            outcome = self.enricher.enrich(
                incident,
                created=created,
                evidence_source=rule.source,
                readers=readers,
            )
        except Exception:  # noqa: BLE001 — deterministic T0 still notifies (D-2)
            self._degrade("enrichment_failed")
            logger.warning("security watch enrichment failed (enrichment_failed)")
            return incident
        for reason in outcome.degraded:
            self._degrade(reason)
        return outcome.incident

    def run_safely(self) -> WatchPass | None:
        """A watch failure never escapes into server startup or a request."""
        try:
            return self.run_once()
        except Exception:  # noqa: BLE001 — D-2: the watch never escapes to admission
            self._degrade("pass_failed")
            logger.warning("security watch pass failed (pass_failed)")
            return None

    def _incident_created(self, incident: Incident) -> Mapping[str, bool]:
        details = {
            "incident_id": incident.incident_id,
            "rule_id": incident.rule_id,
            "severity": incident.severity,
            "tier": incident.tier,
            "evidence_ids": incident.evidence_ids,
            "count": incident.event_count,
        }
        self._emit("security.incident", details)
        self._notice("security.incident", incident.as_dict())
        results = deliver_all(self.sinks, incident.as_dict())
        if not all(results.values()):
            self._degrade("sink_failed")
        return results

    def _record_shadow(self, incident: Incident) -> int:
        created = 0
        by_rule = [
            policy
            for policy in self.shadow_actions
            if policy.rule_id == incident.rule_id
        ]
        for policy in by_rule:
            target = policy.target(incident)
            action, was_created = self.store.record_shadow_action(
                incident=incident,
                action=policy.action,
                target_id=target,
                now=self.clock(),
            )
            created += int(was_created)
            if was_created:
                self._shadow_created(action)
        return created

    def _shadow_created(self, action: ShadowAction) -> None:
        details = {
            "incident_id": action.incident_id,
            "rule_id": action.rule_id,
            "action": action.action,
            "target_id": action.target_id,
            "mode": action.mode,
        }
        self._emit("security.action", details)
        self._notice("security.action", action.as_dict())

    def _degrade(self, reason: str) -> None:
        if reason in self._degraded:
            return
        self._degraded.add(reason)
        self._emit("security.watch_degraded", {"reason": reason, "outcome": "error"})
        self._notice("security.watch_degraded", {"reason": reason})

    def _emit(self, event: str, details: Mapping[str, Any]) -> None:
        self._best_effort(self.audit, event, details)

    def _notice(self, kind: str, details: Mapping[str, Any]) -> None:
        self._best_effort(self.admin_notice, kind, details)

    @staticmethod
    def _best_effort(func: Callable[..., Any] | None, *args: Any) -> None:
        if func is None:
            return
        try:
            func(*args)
        except Exception:  # noqa: BLE001 — observers are outside admission by contract
            logger.warning("security watch observer failed", exc_info=False)

    @staticmethod
    def _close(conn: Any) -> None:
        try:
            conn.close()
        except Exception:  # noqa: BLE001 — close is best effort, never request-facing
            logger.warning("security watch reader close failed", exc_info=False)
