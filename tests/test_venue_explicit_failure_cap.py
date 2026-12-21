"""The provision failure cap counts for the venue its caller names (D-47/H-3a)."""

from __future__ import annotations

from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from umrs.api import audit_events
from umrs.api import endpoints as endpoints_api
from umrs.orchestrator import provision_failure_cap as cap
from umrs.orchestrator import service
from umrs.orchestrator.endpoint_registry import (
    STARTING_AT_KEY,
    EndpointStatus,
    RegisteredEndpoint,
)

MODEL = "model"


@pytest.fixture(autouse=True)
def _process_venue_a(monkeypatch):
    monkeypatch.setattr(audit_events, "_audit_store", None)
    monkeypatch.setattr(audit_events, "_audit_buffer", [])
    monkeypatch.setenv("UMRS_CLUSTER", "a")
    for name in ("UMRS_PROVISION_FAILURE_CAP", "UMRS_PROVISION_FAILURE_WINDOW_SEC"):
        monkeypatch.delenv(name, raising=False)


def _request() -> SimpleNamespace:
    return SimpleNamespace(
        project_id="project",
        model=MODEL,
        variant=None,
        requesting_user="alice",
        override_failure_cap=False,
    )


def _stuck(job_id: str) -> RegisteredEndpoint:
    since = datetime.utcnow() - timedelta(hours=1)
    return RegisteredEndpoint(
        project_id="project",
        model=MODEL,
        job_id=job_id,
        host="node",
        port=1,
        status=EndpointStatus.STARTING,
        backend="slurm",
        created_at=since,
        metadata={STARTING_AT_KEY: since.isoformat()},
    )


def _refusal(venue: str) -> cap.CapRefusal | None:
    return cap.check(cap.AttemptKey("project", MODEL, None, venue))


def test_a_reaped_endpoint_counts_for_the_named_venue() -> None:
    for job_id in ("1", "2", "3"):
        assert cap.record_reaped_stuck(_stuck(job_id), "stuck", venue="b", min_starting_sec=60)

    refusal = _refusal("b")
    assert refusal is not None and refusal.key.venue == "b"
    assert _refusal("a") is None


def test_a_finished_provision_counts_for_the_named_venue() -> None:
    for job_id in ("1", "2", "3"):
        service._record_attempt(_request(), job_id, venue="b", ok=False, error="failed")

    assert _refusal("b") is not None
    assert _refusal("a") is None


@pytest.mark.parametrize(("venue", "refused"), [("a", False), ("b", True)])
def test_the_provision_route_refuses_for_the_named_venue(venue: str, refused: bool) -> None:
    key = cap.AttemptKey("project", MODEL, None, "b")
    for job_id in ("1", "2", "3"):
        cap.record_attempt(key, job_id=job_id, ok=False, error="failed")

    def enforce() -> None:
        endpoints_api._enforce_failure_cap(
            _request(), "project", venue=venue, is_admin=False, requesting_user="alice"
        )

    if not refused:
        enforce()
        return
    with pytest.raises(HTTPException) as caught:
        enforce()
    assert caught.value.status_code == 429


def test_the_process_venue_rule_is_unchanged(monkeypatch) -> None:
    assert cap.current_venue() == "a"
    monkeypatch.delenv("UMRS_CLUSTER")
    monkeypatch.setattr(
        "umrs.orchestrator.site_config.load_site_config", lambda: SimpleNamespace(name="site")
    )
    assert cap.current_venue() == "site"
