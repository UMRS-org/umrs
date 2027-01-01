"""Venue-scoped JobService lanes retain the durable primary facade."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

from umrs.jobs.service import JobService
from umrs.jobs.store import JobStore
from umrs.orchestrator import durable


def test_job_service_binds_its_store_to_the_requested_venue():
    service = JobService(MagicMock(), site_name="site-b")

    with (
        patch.object(JobStore, "_ensure_schema"),
        patch("umrs.jobs.service.reconcile_on_startup"),
        patch.object(JobService, "_recover_model_download_registry", new=AsyncMock()),
        patch("umrs.jobs.job_events.install_job_event_listener"),
    ):
        asyncio.run(service.startup())

    assert service._job_store.site_name == "site-b"
    assert service._job_store.umrs_instance_id == service.instance_id


class _Lane:
    def __init__(self, *, site_name=None, job_store=None, **_kwargs):
        self.site_name = site_name
        self.job_store = job_store
        self.instance_id = f"instance-{site_name}"
        self.backend_factory = None
        self.status_checker = None
        self.get_job_with_attempts = MagicMock()
        self.startup = AsyncMock()
        self.shutdown = AsyncMock()

    def set_backend_factory(self, factory):
        self.backend_factory = factory

    def set_status_checker(self, checker):
        self.status_checker = checker

    def set_unclaimable_job_types(self, job_types):
        self.unclaimable_job_types = job_types


def _start_durable_service(venues):
    lanes = []

    def make_lane(**kwargs):
        lane = _Lane(**kwargs)
        lanes.append(lane)
        return lane

    orchestration = MagicMock()
    orchestration.close = AsyncMock()
    backend_factory = MagicMock(name="shared_backend_factory")
    checkers = {}

    def make_checker(*, instance_id, **_kwargs):
        checker = MagicMock(name=f"checker-{instance_id}")
        checkers[instance_id] = checker
        return checker

    service = durable.DurableOrchestrationService(
        db_pool=MagicMock(),
        orchestration_service=orchestration,
        venue_names=venues,
    )
    with (
        patch.object(durable, "JobService", side_effect=make_lane),
        patch.object(durable, "ensure_schema"),
        patch.object(durable, "ensure_model_registry_schema"),
        patch.object(durable, "_session_gc_lane", return_value=(MagicMock(), MagicMock())),
        patch.object(durable, "_extension_lanes", return_value={}),
        patch.object(durable, "create_backend_factory", return_value=backend_factory),
        patch.object(durable, "create_status_checker", side_effect=make_checker),
        patch("umrs.jobs.service.set_job_service") as set_primary,
    ):
        asyncio.run(service.startup())
        set_primary.assert_called_once_with(lanes[0])

    return service, lanes, backend_factory, checkers


def test_durable_service_starts_one_lane_per_configured_venue():
    service, lanes, backend_factory, checkers = _start_durable_service(
        ["site-a", "site-b"]
    )

    assert [lane.site_name for lane in lanes] == ["site-a", "site-b"]
    assert service.job_service is lanes[0]
    assert [lane.backend_factory for lane in lanes] == [
        backend_factory,
        backend_factory,
    ]
    assert [lane.status_checker for lane in lanes] == [
        checkers["instance-site-a"],
        checkers["instance-site-b"],
    ]
    assert lanes[0].startup.await_count == lanes[1].startup.await_count == 1


def test_durable_service_shutdown_stops_every_lane():
    service, lanes, _, _ = _start_durable_service(["site-a", "site-b"])

    asyncio.run(service.shutdown())

    assert [lane.shutdown.await_count for lane in lanes] == [1, 1]
    assert service.job_service is lanes[0]


def test_one_venue_starts_no_duplicate_lane():
    service, lanes, _backend_factory, _checkers = _start_durable_service(["site-a"])

    assert lanes == [service.job_service]
    lanes[0].startup.assert_awaited_once_with()

    asyncio.run(service.shutdown())
    lanes[0].shutdown.assert_awaited_once_with(10.0)
