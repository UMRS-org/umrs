"""Security Watch sidecar composition and kill switch (ADR-088 S-D61b)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from umrs.server import http_sidecar


class _Runner:
    instances: list[_Runner] = []

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.started = False
        self.stopped = False
        self.__class__.instances.append(self)

    def start(self) -> bool:
        self.started = True
        return True

    def stop(self) -> None:
        self.stopped = True


@pytest.fixture
def watch_app(monkeypatch: pytest.MonkeyPatch) -> Any:
    _Runner.instances.clear()
    monkeypatch.setattr("umrs.security_watch.runner.SecurityWatchRunner", _Runner)
    monkeypatch.setattr(
        "umrs.orchestrator.site_config.load_site_config",
        lambda: SimpleNamespace(
            name="rccs",
            extra={"security_watch": {"enabled": True, "sinks": {}, "shadow_actions": []}},
        ),
    )
    monkeypatch.setenv("UMRS_SECURITY_WATCH_READER_DSN", "postgresql://reader.invalid/audit")
    monkeypatch.delenv("UMRS_SECURITY_WATCH_EDGE_READER_DSN", raising=False)
    monkeypatch.delenv("UMRS_SECURITY_WATCH", raising=False)
    return SimpleNamespace(state=SimpleNamespace(umrs_db_pool=object()))


def test_kill_switch_constructs_no_runner(watch_app: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("UMRS_SECURITY_WATCH", "off")
    assert http_sidecar._start_security_watch(watch_app) is None
    assert _Runner.instances == []


def test_sidecar_constructs_shadow_only_runner(watch_app: Any) -> None:
    runner = http_sidecar._start_security_watch(watch_app)
    assert runner is _Runner.instances[0]
    assert runner.started is True
    assert runner.kwargs["settings"].enabled is True
    assert set(runner.kwargs["source_factories"]) == {"audit_events"}
    assert runner.kwargs["shadow_actions"] == ()
    assert runner.kwargs["enricher"].models.transport is None
    assert "contain" not in runner.kwargs and "execute" not in runner.kwargs


def test_boot_degraded_audit_has_error_outcome(
    watch_app: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from umrs.api import audit_events

    rows: list[dict[str, Any]] = []
    monkeypatch.setattr(
        audit_events,
        "_audit_store",
        SimpleNamespace(write=lambda row: rows.append(row)),
    )
    monkeypatch.setattr("umrs.platform_notifications.notify", lambda **_kwargs: None)
    watch_app.state.umrs_db_pool = None

    assert http_sidecar._start_security_watch(watch_app) is None
    (row,) = rows
    assert row["event"] == "security.watch_degraded"
    assert row["outcome"] == "error"
    assert row["details"]["reason"] == "store_unavailable"
