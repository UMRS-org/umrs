"""Venue startup reconciliation stays ordered without freezing the loop."""

from __future__ import annotations

import asyncio
import threading
from unittest.mock import AsyncMock, MagicMock

import pytest
from umrs.jobs import service as service_module
from umrs.jobs.reconciler import ReconcileResult
from umrs.jobs.service import JobService
from umrs.jobs.store import JobStore


def _service_with_loops(monkeypatch, reconcile):
    """Build one venue lane with observable scheduler and monitor starts."""
    monkeypatch.setattr(JobStore, "_ensure_schema", lambda _: None)
    monkeypatch.setattr(service_module, "reconcile_on_startup", reconcile)
    monkeypatch.setattr(
        "umrs.jobs.job_events.install_job_event_listener", lambda: None
    )

    events = []
    scheduler = MagicMock()
    scheduler.start = AsyncMock(side_effect=lambda: events.append("scheduler"))
    monitor = MagicMock()
    monitor.start = AsyncMock(side_effect=lambda: events.append("monitor"))
    monkeypatch.setattr(
        service_module, "Scheduler", MagicMock(return_value=scheduler)
    )
    monkeypatch.setattr(
        service_module, "AttemptMonitor", MagicMock(return_value=monitor)
    )

    service = JobService(MagicMock(), site_name="site-b")
    service.set_backend_factory(MagicMock())
    service.set_status_checker(MagicMock())
    monkeypatch.setattr(
        service, "_recover_model_download_registry", AsyncMock()
    )
    return service, scheduler, monitor, events


def test_blocked_reconciliation_does_not_freeze_event_loop(monkeypatch):
    entered = threading.Event()
    release = threading.Event()
    expected = ReconcileResult()
    reconciled_stores = []

    def blocking_reconcile(job_store):
        reconciled_stores.append(job_store)
        events.append("reconciliation.started")
        entered.set()
        # Bound the worker as a final guard if the event-loop watchdog cannot
        # run because a regression has frozen the loop.
        release.wait(timeout=2)
        events.append("reconciliation.finished")
        return expected

    service, scheduler, monitor, events = _service_with_loops(
        monkeypatch, blocking_reconcile
    )

    async def run_startup():
        startup = asyncio.create_task(service.startup())

        async def wait_for_reconciliation():
            while not entered.is_set():
                await asyncio.sleep(0.001)

        await asyncio.wait_for(wait_for_reconciliation(), timeout=2)
        assert not startup.done()
        assert events == ["reconciliation.started"]

        async def independent_coroutine():
            events.append("independent")

        await asyncio.wait_for(independent_coroutine(), timeout=2)
        assert events == ["reconciliation.started", "independent"]
        scheduler.start.assert_not_awaited()
        monitor.start.assert_not_awaited()

        release.set()
        result = await asyncio.wait_for(startup, timeout=2)
        assert result is expected

    try:
        asyncio.run(run_startup())
    finally:
        release.set()

    assert reconciled_stores == [service.job_store]
    assert reconciled_stores[0].site_name == "site-b"
    assert events == [
        "reconciliation.started",
        "independent",
        "reconciliation.finished",
        "scheduler",
        "monitor",
    ]
    scheduler.start.assert_awaited_once_with()
    monitor.start.assert_awaited_once_with()


def test_reconciliation_exception_starts_no_scheduler_or_monitor(monkeypatch):
    def failing_reconcile(_job_store):
        raise RuntimeError("reconciliation failed")

    service, scheduler, monitor, _events = _service_with_loops(
        monkeypatch, failing_reconcile
    )

    with pytest.raises(RuntimeError, match="reconciliation failed"):
        asyncio.run(service.startup())

    scheduler.start.assert_not_awaited()
    monitor.start.assert_not_awaited()
    assert not service._started
