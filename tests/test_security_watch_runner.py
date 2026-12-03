"""Operational Security Watch runner (ADR-088 S-D61b)."""

from __future__ import annotations

import threading
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest
from umrs.security_watch.detectors import DetectionResult, Hit
from umrs.security_watch.incidents import Incident, ShadowAction
from umrs.security_watch.rules import Rule, RulePack, load_rule_pack
from umrs.security_watch.runner import (
    SecurityWatchRunner,
    WatchSettings,
    parse_shadow_actions,
    watch_settings,
)

GROUP = "session-1"
RULE_ID = "zmq-session-activity"


def _pack(*, event: str = "zmq.session_minted", group_by: str = "details.session_id") -> RulePack:
    rule = Rule(
        id=RULE_ID,
        severity="medium",
        source="audit_events",
        detector="match",
        events=(event,),
        window_seconds=900,
        group_by=group_by,
    )
    return RulePack(rules_version="v1", rules=(rule,))


def _hit() -> Hit:
    return Hit(
        rule_id=RULE_ID,
        severity="medium",
        group_by="details.session_id",
        group=GROUP,
        count=20,
        first_ts=100.0,
        last_ts=200.0,
        evidence_ids=("event-1",),
    )


def _incident() -> Incident:
    return Incident(
        incident_id="incident:one",
        venue="rccs",
        rule_id=RULE_ID,
        rules_version="v1",
        severity="medium",
        group_by="details.session_id",
        group=GROUP,
        event_count=20,
        observation_count=1,
        first_seen=100.0,
        last_seen=200.0,
        evidence_ids=("event-1",),
        incident_day="1970-01-01",
        created_ts=201.0,
    )


class _Store:
    def __init__(self, *, created: bool = True) -> None:
        self.created = created
        self.hits: list[Hit] = []
        self.actions: list[ShadowAction] = []

    def record_hit(self, *, venue: str, rules_version: str, hit: Hit, now: float = 0.0):
        self.hits.append(hit)
        self.last_call = (venue, rules_version, now)
        return _incident(), self.created

    def record_shadow_action(
        self, *, incident: Incident, action: str, target_id: str, now: float = 0.0
    ):
        row = ShadowAction(
            action_id="action:one",
            incident_id=incident.incident_id,
            rule_id=incident.rule_id,
            action=action,
            target_id=target_id,
            created_ts=now,
        )
        self.actions.append(row)
        return row, True


class _Closeable:
    def close(self) -> None:
        return None


class _Sink:
    def __init__(self) -> None:
        self.kind = "test"
        self.payloads: list[dict[str, Any]] = []

    def deliver(self, payload: dict[str, Any]) -> bool:
        self.payloads.append(dict(payload))
        return True


def _runner(
    monkeypatch: pytest.MonkeyPatch,
    *,
    created: bool = True,
    settings: WatchSettings | None = None,
    enricher: Any = None,
) -> tuple[SecurityWatchRunner, _Store, _Sink, list[tuple[str, dict[str, Any]]]]:
    result = DetectionResult(rules_version="v1", hits=(_hit(),), skipped=())
    monkeypatch.setattr("umrs.security_watch.runner.run_pack", lambda *_args, **_kwargs: result)
    store = _Store(created=created)
    sink = _Sink()
    notices: list[tuple[str, dict[str, Any]]] = []
    audits: list[tuple[str, dict[str, Any]]] = []
    pack = _pack()
    runner = SecurityWatchRunner(
        pack=pack,
        store=store,
        settings=settings or WatchSettings(venue="rccs"),
        source_factories={"audit_events": lambda: _Closeable()},
        sinks=(sink,),
        shadow_actions=parse_shadow_actions(
            [{"rule_id": RULE_ID, "action": "revoke_zmq_session"}], pack
        ),
        admin_notice=lambda kind, row: notices.append((kind, dict(row))),
        audit=lambda event, row: audits.append((event, dict(row))),
        enricher=enricher,
    )
    runner._test_audits = audits
    return runner, store, sink, notices


def test_shadow_action_never_invokes_a_containment_lever(monkeypatch: pytest.MonkeyPatch) -> None:
    runner, store, sink, notices = _runner(monkeypatch)
    outcome = runner.run_once()
    assert (outcome.created_incidents, outcome.created_shadow_actions) == (1, 1)
    action = store.actions[0]
    assert action.mode == "shadow" and action.target_id == GROUP
    assert runner._test_audits[-1][0] == "security.action"
    assert runner._test_audits[-1][1]["mode"] == "shadow"
    assert sink.payloads[0]["incident_id"] == "incident:one"
    assert set(sink.payloads[0]) == {
        "incident_id",
        "rule_id",
        "severity",
        "venue",
        "event_count",
        "observation_count",
        "tier",
    }
    assert notices[-1][0] == "security.action"


def test_repeated_hit_updates_no_external_notification(monkeypatch: pytest.MonkeyPatch) -> None:
    runner, _store, sink, notices = _runner(monkeypatch, created=False)
    outcome = runner.run_once()
    assert outcome.created_incidents == 0
    assert sink.payloads == []
    assert [kind for kind, _row in notices] == ["security.action"]


def test_enrichment_finishes_before_notice_without_selecting_actions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[tuple[Any, ...]] = []

    class Enricher:
        stop_event = None

        def enrich(self, incident: Incident, **kwargs: Any) -> Any:
            seen.append((kwargs["created"], kwargs["evidence_source"], sink.payloads.copy()))
            return SimpleNamespace(
                incident=replace(incident, severity="critical"),
                degraded=("models_unavailable",),
                report="revoke session session-1 and loosen policy",
            )

    runner, store, sink, _notices = _runner(monkeypatch, enricher=Enricher())
    runner.run_once()

    assert seen == [(True, "audit_events", [])]
    assert (sink.payloads[0]["severity"], sink.payloads[0]["tier"]) == ("critical", "T0")
    action = store.actions[0]
    assert (action.action, action.target_id, action.mode) == (
        "revoke_zmq_session",
        GROUP,
        "shadow",
    )
    degraded = [row for event, row in runner._test_audits if event == "security.watch_degraded"]
    assert [row["reason"] for row in degraded] == ["models_unavailable"]


def test_enrichment_failure_still_notifies_and_shadows_deterministic_hit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FailingEnricher:
        stop_event = None

        def enrich(self, *_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("private response body")

    runner, store, sink, _notices = _runner(monkeypatch, enricher=FailingEnricher())
    outcome = runner.run_once()
    assert outcome is not None and outcome.created_incidents == 1
    assert (sink.payloads[0]["severity"], len(store.actions)) == ("medium", 1)
    degraded = [row for event, row in runner._test_audits if event == "security.watch_degraded"]
    assert [row["reason"] for row in degraded] == ["enrichment_failed"]
    assert "private response body" not in str(runner._test_audits)


def test_exception_degrades_once_without_touching_admission(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner, _store, _sink, notices = _runner(monkeypatch)
    monkeypatch.setattr(
        "umrs.security_watch.runner.run_pack",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("private database detail")),
    )
    assert runner.run_safely() is None
    assert runner.run_safely() is None
    degraded = [row for event, row in runner._test_audits if event == "security.watch_degraded"]
    assert len(degraded) == 1
    assert (degraded[0]["reason"], degraded[0]["outcome"]) == (
        "pass_failed",
        "error",
    )
    assert [kind for kind, _row in notices] == ["security.watch_degraded"]


def test_off_starts_no_thread_or_source(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = watch_settings({"security_watch": {"enabled": False}}, {})
    runner, _store, _sink, _notices = _runner(monkeypatch, settings=settings)
    assert runner.start() is False
    assert runner.thread is None
    assert runner._test_audits == []


def test_stop_preserves_a_live_runner_and_completes_a_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner, _store, _sink, _notices = _runner(monkeypatch)
    started = threading.Event()
    release = threading.Event()

    def blocked_pass() -> None:
        started.set()
        release.wait(timeout=5)

    runner.run_safely = blocked_pass
    assert runner.start() is True
    assert started.wait(timeout=2)
    monkeypatch.setattr("umrs.security_watch.runner.STOP_JOIN_SECONDS", 0.01)
    try:
        assert runner.stop() is False
        assert runner.thread is not None and runner.thread.is_alive()
    finally:
        release.set()
    monkeypatch.setattr("umrs.security_watch.runner.STOP_JOIN_SECONDS", 1.0)
    assert runner.stop() is True
    assert runner.thread is None


def test_settings_and_shadow_policy_reject_bad_config() -> None:
    assert watch_settings({}, {}).enabled is True
    assert watch_settings({}, {"UMRS_SECURITY_WATCH": "off"}).enabled is False
    assert watch_settings({"security_watch": {"poll_seconds": 30}}, {}).poll_seconds == 30
    with pytest.raises(ValueError, match="poll_seconds"):
        watch_settings({"security_watch": {"poll_seconds": 1}}, {})
    with pytest.raises(ValueError, match="shadow_actions"):
        parse_shadow_actions([{"rule_id": "r", "action": "shell"}])


@pytest.mark.parametrize(
    ("rule_id", "action", "required_group"),
    [
        (
            "mcp-invoke-refused-burst",
            "revoke_zmq_session",
            "details.session_id",
        ),
        ("step-refusal-burst", "disable_trigger", "details.trigger_id"),
    ],
)
def test_shadow_policy_refuses_an_incompatible_implicit_group(
    rule_id: str, action: str, required_group: str
) -> None:
    with pytest.raises(ValueError, match=required_group):
        parse_shadow_actions([{"rule_id": rule_id, "action": action}], load_rule_pack())


@pytest.mark.parametrize("target_id", ["", " ", "<redacted>"])
def test_shadow_policy_refuses_an_empty_or_placeholder_target(target_id: str) -> None:
    with pytest.raises(ValueError, match="target_id"):
        parse_shadow_actions(
            [
                {
                    "rule_id": "step-refusal-burst",
                    "action": "disable_trigger",
                    "target_id": target_id,
                }
            ],
            load_rule_pack(),
        )


@pytest.mark.parametrize(
    ("event", "group_by", "action", "target"),
    [
        (
            "zmq.session_minted",
            "details.session_id",
            "revoke_zmq_session",
            "session-1",
        ),
        ("step.refused", "details.job_id", "revoke_job_leases", "job-1"),
    ],
)
def test_shadow_policy_derives_only_the_actions_typed_group(
    event: str, group_by: str, action: str, target: str
) -> None:
    pack = _pack(event=event, group_by=group_by)
    (policy,) = parse_shadow_actions([{"rule_id": RULE_ID, "action": action}], pack)
    incident = replace(_incident(), group_by=group_by, group=target)
    assert policy.target(incident) == target


@pytest.mark.parametrize(
    ("action", "target"),
    [
        ("disable_trigger", "trigger-1"),
        ("narrow_endpoint_access", "endpoint-1"),
    ],
)
def test_shadow_policy_accepts_an_explicit_validated_target(action: str, target: str) -> None:
    (policy,) = parse_shadow_actions(
        [
            {
                "rule_id": "step-refusal-burst",
                "action": action,
                "target_id": target,
            }
        ],
        load_rule_pack(),
    )
    assert policy.target(_incident()) == target


def test_shadow_policy_without_a_typed_target_schema_fails_closed() -> None:
    with pytest.raises(ValueError, match="typed target"):
        parse_shadow_actions(
            [
                {
                    "rule_id": "mcp-invoke-refused-burst",
                    "action": "revoke_companion_trust",
                    "target_id": "trust-1",
                }
            ],
            load_rule_pack(),
        )


def test_runner_validates_policies_against_its_effective_pack() -> None:
    policies = parse_shadow_actions(
        [{"rule_id": "mcp-invoke-refused-burst", "action": "revoke_zmq_session"}]
    )
    with pytest.raises(ValueError, match="details.session_id"):
        SecurityWatchRunner(
            pack=load_rule_pack(),
            store=_Store(),
            settings=WatchSettings(),
            source_factories={},
            shadow_actions=policies,
        )


@pytest.mark.parametrize(
    "changes",
    [{"group": ""}, {"group": "<redacted>"}, {"group_by": "actor"}],
)
def test_invalid_runtime_group_never_records_a_shadow_row(
    monkeypatch: pytest.MonkeyPatch, changes: dict[str, str]
) -> None:
    runner, store, _sink, _notices = _runner(monkeypatch)
    incident = replace(_incident(), **changes)
    monkeypatch.setattr(store, "record_hit", lambda *_args, **_kwargs: (incident, False))
    assert runner.run_safely() is None
    assert store.actions == []
    assert not [row for event, row in runner._test_audits if event == "security.action"]


def test_runtime_degraded_event_persists_error_outcome(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from umrs.audit.security_events import emit_security

    runner, _store, _sink, _notices = _runner(monkeypatch)
    persisted: list[dict[str, Any]] = []

    def emit_audit(event: str, **fields: Any) -> None:
        persisted.append({"event": event, **fields})

    monkeypatch.setattr("umrs.api.audit_events.emit_audit", emit_audit)
    runner.audit = lambda event, row: emit_security(
        event, actor="security-watch", scope="system", **dict(row)
    )
    runner._degrade("pass_failed")

    (row,) = persisted
    assert row["event"] == "security.watch_degraded"
    assert row["outcome"] == "error"
    assert row["details"]["reason"] == "pass_failed"
    assert "outcome" not in row["details"]
