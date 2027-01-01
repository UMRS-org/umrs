"""Venue-scoped JobService lanes retain the durable primary facade."""

from __future__ import annotations

import asyncio
import logging
from contextlib import contextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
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


@contextmanager
def _configured_durable_service(venues, startup_side_effects=None):
    lanes = []
    startup_side_effects = startup_side_effects or {}

    def make_lane(**kwargs):
        lane = _Lane(**kwargs)
        lane.startup.side_effect = startup_side_effects.get(lane.site_name)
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
        yield service, lanes, backend_factory, checkers, set_primary


def _start_durable_service(venues):
    with _configured_durable_service(venues) as (
        service,
        lanes,
        backend_factory,
        checkers,
        set_primary,
    ):
        asyncio.run(service.startup())
        set_primary.assert_called_once_with(lanes[0])

    return service, lanes, backend_factory, checkers


def test_durable_service_starts_one_lane_per_configured_venue():
    service, lanes, backend_factory, checkers = _start_durable_service(["site-a", "site-b"])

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
    assert asyncio.run(service.startup()) is None
    lanes[0].startup.assert_awaited_once_with()

    asyncio.run(service.shutdown())
    lanes[0].shutdown.assert_awaited_once_with(10.0)


def test_blocked_venue_startup_does_not_block_healthy_lane():
    async def run():
        blocker_entered = asyncio.Event()
        release_blocker = asyncio.Event()
        healthy_started = asyncio.Event()

        async def blocked_startup():
            blocker_entered.set()
            await release_blocker.wait()

        async def healthy_startup():
            healthy_started.set()

        with _configured_durable_service(
            ["site-a", "site-b"],
            {"site-a": blocked_startup, "site-b": healthy_startup},
        ) as (service, lanes, *_):
            startup_task = asyncio.create_task(service.startup())
            try:
                await asyncio.wait_for(blocker_entered.wait(), timeout=1.0)
                await asyncio.wait_for(healthy_started.wait(), timeout=1.0)
                lanes[1].startup.assert_awaited_once_with()
                assert not startup_task.done()
            finally:
                release_blocker.set()
            await asyncio.wait_for(startup_task, timeout=1.0)
            assert service.startup_errors == {}
            await service.shutdown()

    asyncio.run(run())


def test_failed_venue_startup_does_not_block_healthy_lane(caplog):
    error = RuntimeError("site-a backend unavailable")
    with _configured_durable_service(["site-a", "site-b"], {"site-a": error}) as (
        service,
        lanes,
        *_,
    ):
        with caplog.at_level(logging.ERROR, logger=durable.__name__):
            assert asyncio.run(service.startup()) is None

        assert service.startup_errors == {"site-a": error}
        lanes[0].startup.assert_awaited_once_with()
        lanes[1].startup.assert_awaited_once_with()
        assert service.job_service is lanes[0]
        assert service._started
        assert "site-a" in caplog.text
        assert "site-a backend unavailable" in caplog.text
        asyncio.run(service.shutdown())


def test_cancelled_venue_startup_propagates_cancellation():
    with _configured_durable_service(
        ["site-a", "site-b"], {"site-a": asyncio.CancelledError()}
    ) as (service, lanes, *_):
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(service.startup())

        assert service.startup_errors == {}
        assert not service._started
        lanes[1].startup.assert_awaited_once_with()


def test_all_failed_venue_startups_are_recorded_and_raise_first_error():
    errors = [RuntimeError("site-a failed"), RuntimeError("site-b failed")]
    with _configured_durable_service(
        ["site-a", "site-b"],
        dict(zip(["site-a", "site-b"], errors, strict=True)),
    ) as (service, lanes, *_):
        with pytest.raises(RuntimeError) as caught:
            asyncio.run(service.startup())

        assert caught.value is errors[0]
        assert service.startup_errors == dict(zip(["site-a", "site-b"], errors, strict=True))
        assert not service._started
        for lane in lanes:
            lane.startup.assert_awaited_once_with()


def test_one_venue_startup_preserves_original_exception():
    error = RuntimeError("site-a failed")
    with _configured_durable_service(["site-a"], {"site-a": error}) as (service, lanes, *_):
        with pytest.raises(RuntimeError) as caught:
            asyncio.run(service.startup())

        assert caught.value is error
        assert service.startup_errors == {"site-a": error}


def test_shutdown_waits_for_every_venue_after_sibling_failure():
    venues = ["site-a", "site-b", "site-c"]
    error = RuntimeError("site-b shutdown failed")
    service, lanes, _, _ = _start_durable_service(venues)
    release_blocked_lane = asyncio.Event()
    settled = []
    primary_clear_states = []

    async def block_first_lane(timeout):
        assert timeout == 3.0
        await release_blocked_lane.wait()
        settled.append("site-a")

    async def fail_second_lane(timeout):
        assert timeout == 3.0
        settled.append("site-b")
        raise error

    async def finish_last_lane(timeout):
        assert timeout == 3.0
        settled.append("site-c")
        release_blocked_lane.set()

    def clear_primary(job_service):
        assert job_service is None
        primary_clear_states.append(set(settled))

    lanes[0].shutdown.side_effect = block_first_lane
    lanes[1].shutdown.side_effect = fail_second_lane
    lanes[2].shutdown.side_effect = finish_last_lane

    async def shutdown_twice():
        with patch("umrs.jobs.service.set_job_service", side_effect=clear_primary) as clear:
            with pytest.raises(RuntimeError) as caught:
                await service.shutdown(timeout=3.0)

            assert caught.value is error
            assert not service._started
            await service.shutdown(timeout=3.0)
            clear.assert_called_once_with(None)

    asyncio.run(asyncio.wait_for(shutdown_twice(), timeout=1.0))

    for lane in lanes:
        lane.shutdown.assert_awaited_once_with(3.0)
    assert primary_clear_states == [set(venues)]
