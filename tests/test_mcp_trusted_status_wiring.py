"""Wiring tests for trusted MCP status from host assignments (D-49.1)."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from umrs.jobs.adapters import create_status_checker
from umrs.jobs.models import JobType
from umrs.orchestrator.durable import DurableOrchestrationService


def test_status_checker_forwards_host_assignment_lookup(monkeypatch):
    lookup = object()
    mcp_checker = object()
    extension_checker = object()
    calls = []

    def build_services(registry_factory, assignment_lookup=None):
        calls.append((registry_factory, assignment_lookup))
        return {"checker": mcp_checker}

    monkeypatch.setattr(
        "umrs.jobs.mcp_server.build_mcp_server_services", build_services
    )

    checker = create_status_checker(
        readiness_poller=MagicMock(),
        registry=MagicMock(),
        assignment_lookup=lookup,
        extension_checkers={"frontend_session": extension_checker},
    )

    assert len(calls) == 1
    assert calls[0][1] is lookup
    assert checker._checkers[JobType.MCP_SERVER] is mcp_checker
    assert checker._checkers[JobType.FRONTEND_SESSION] is extension_checker
    assert JobType.ENDPOINT_PROVISION in checker._checkers


def test_durable_checker_binds_lookup_to_existing_pool_and_venue(monkeypatch):
    pool = object()
    lookup = object()
    status_checker = object()
    registry_calls = []
    work_calls = []
    checker_calls = []

    class Registry:
        def __init__(self, db_pool, *, venue=None):
            registry_calls.append((db_pool, venue))
            self.venue = venue

    class Work:
        def __init__(self, db_pool, *, registry, broker):
            work_calls.append((db_pool, registry, broker))
            self.mcp_assignment = lookup

    def make_checker(**kwargs):
        checker_calls.append(kwargs)
        return status_checker

    job_service = SimpleNamespace(
        site_name="venue-b",
        instance_id="instance-b",
        set_status_checker=MagicMock(),
    )
    monkeypatch.setattr("umrs.hosts.registry.HostRegistry", Registry)
    monkeypatch.setattr("umrs.hosts.work.HostWork", Work)
    monkeypatch.setattr(
        "umrs.orchestrator.durable.create_status_checker", make_checker
    )

    service = DurableOrchestrationService(pool)
    service._set_status_checker(
        job_service,
        SimpleNamespace(
            readiness_poller=MagicMock(), registry=MagicMock(), backend=MagicMock()
        ),
        session_store=MagicMock(),
        session_gc_backend=MagicMock(),
        lanes={},
    )

    assert registry_calls == [(pool, "venue-b")]
    assert len(work_calls) == 1
    work_pool, registry, broker = work_calls[0]
    assert work_pool is pool
    assert isinstance(registry, Registry)
    assert registry.venue == "venue-b"
    assert broker is None
    assert checker_calls[0]["assignment_lookup"] is lookup
    job_service.set_status_checker.assert_called_once_with(status_checker)
