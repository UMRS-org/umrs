"""The process-owned durable runtime configures every validated venue lane."""

from __future__ import annotations

import threading
from unittest.mock import AsyncMock, MagicMock, patch

from umrs.config import venues as venue_config
from umrs.jobs.scheduler import Scheduler
from umrs.orchestrator import durable
from umrs.server import durable_job_runtime as runtime_module
from umrs.server.durable_job_runtime import DurableJobRuntime


class _ClaimStore:
    """An empty queue whose claim can be blocked without a database."""

    def __init__(
        self,
        *,
        entered: threading.Event | None = None,
        release: threading.Event | None = None,
        exited: threading.Event | None = None,
        after: threading.Event | None = None,
    ) -> None:
        self.entered = entered
        self.release = release
        self.exited = exited
        self.after = after
        self.claimed = threading.Event()
        self.claims = 0
        self.claim_limits: list[int] = []

    def claim_next_jobs(self, *, limit: int) -> list[str]:
        self.claims += 1
        self.claim_limits.append(limit)
        if self.entered is not None and self.claims == 1:
            self.entered.set()
            self.release.wait(5.0)
            self.exited.set()
        if self.after is None or self.after.is_set():
            self.claimed.set()
        return []


class _Lane:
    """A JobService seam with a real scheduler and an in-memory store."""

    def __init__(self, *, site_name=None, job_store=None, store=None, **_kwargs):
        self.site_name = site_name
        self.job_store = job_store if job_store is not None else store
        self.instance_id = f"instance-{site_name}"
        self.backend_factory = None
        self.status_checker = None
        self.startup_calls = 0
        self.shutdown_calls = 0
        self.get_job_with_attempts = MagicMock()
        self._scheduler = None

    async def startup(self) -> None:
        self.startup_calls += 1
        self._scheduler = Scheduler(
            self.job_store,
            backend_factory=self.backend_factory,
            poll_interval=0.01,
        )
        await self._scheduler.start()

    async def shutdown(self, timeout: float = 10.0) -> None:
        self.shutdown_calls += 1
        if self._scheduler is not None:
            await self._scheduler.stop(timeout)

    def set_backend_factory(self, factory) -> None:
        self.backend_factory = factory

    def set_status_checker(self, checker) -> None:
        self.status_checker = checker

    def set_unclaimable_job_types(self, job_types) -> None:
        self.unclaimable_job_types = job_types


def _write_venues(tmp_path, monkeypatch) -> None:
    for name in ("site-a", "site-b"):
        (tmp_path / f"{name}.yaml").write_text(f"name: {name}\n")
    path = tmp_path / "venues.yaml"
    path.write_text(
        "version: 1\n"
        "venues:\n"
        "  site-a: {site_file: site-a.yaml}\n"
        "  site-b: {site_file: site-b.yaml}\n"
    )
    monkeypatch.setenv(venue_config.VENUES_FILE_ENV, str(path))


def _patch_lane_dependencies(monkeypatch, lanes, stores, events) -> None:
    def make_lane(**kwargs):
        site_name = kwargs["site_name"]
        store = _ClaimStore(**events.get(site_name, {}))
        stores[site_name] = store
        lane = _Lane(store=store, **kwargs)
        lanes.append(lane)
        return lane

    def make_checker(*, instance_id, **_kwargs):
        return MagicMock(name=f"checker-{instance_id}")

    orchestration = MagicMock()
    orchestration.close = AsyncMock()
    monkeypatch.setattr(durable, "OrchestrationService", lambda: orchestration)
    monkeypatch.setattr(durable, "JobService", make_lane)
    monkeypatch.setattr(durable, "ensure_schema", MagicMock())
    monkeypatch.setattr(durable, "ensure_model_registry_schema", MagicMock())
    monkeypatch.setattr(durable, "_session_gc_lane", lambda _pool: (MagicMock(), MagicMock()))
    monkeypatch.setattr(durable, "_extension_lanes", lambda _pool, **_kwargs: {})
    monkeypatch.setattr(durable, "create_backend_factory", lambda **_kwargs: MagicMock())
    monkeypatch.setattr(durable, "create_status_checker", make_checker)
    monkeypatch.setattr("umrs.jobs.service.set_job_service", MagicMock())


def _stop_runtime(runtime) -> None:
    if runtime is not None:
        runtime.shutdown(timeout=3.0)
    venue_config.read_venues.cache_clear()


def test_runtime_can_restrict_its_service_to_one_venue() -> None:
    pool = MagicMock()
    selected_venues = ["site-b"]
    with (
        patch.object(runtime_module, "this_site_name", return_value="site-a") as site_name,
        patch.object(
            runtime_module,
            "venue_map",
            return_value={"site-a": object(), "site-b": object()},
        ) as read_map,
        patch.object(runtime_module, "DurableOrchestrationService") as service_type,
    ):
        DurableJobRuntime(pool, venue_names=selected_venues)
        service_type.assert_called_once_with(
            db_pool=pool, job_store=None, venue_names=selected_venues
        )
        site_name.assert_not_called()
        read_map.assert_not_called()

        service_type.reset_mock()
        DurableJobRuntime(pool)
        service_type.assert_called_once_with(
            db_pool=pool, job_store=None, venue_names=["site-a", "site-b"]
        )
        site_name.assert_called_once_with()
        read_map.assert_called_once_with("site-a")


def test_two_venue_runtime_claims_other_lane_while_one_hangs(tmp_path, monkeypatch) -> None:
    _write_venues(tmp_path, monkeypatch)
    monkeypatch.setattr(runtime_module, "this_site_name", lambda: "site-a")
    venue_config.read_venues.cache_clear()
    entered = threading.Event()
    release = threading.Event()
    exited = threading.Event()
    events = {
        "site-a": {"entered": entered, "release": release, "exited": exited},
        "site-b": {"after": entered},
    }
    lanes = []
    stores = {}
    _patch_lane_dependencies(monkeypatch, lanes, stores, events)
    pool = MagicMock()
    runtime = None

    try:
        with (
            patch.object(runtime_module, "venue_map", wraps=venue_config.venue_map) as read_map,
            patch.object(
                runtime_module,
                "DurableOrchestrationService",
                wraps=durable.DurableOrchestrationService,
            ) as service_type,
        ):
            runtime = DurableJobRuntime(pool)
        read_map.assert_called_once_with("site-a")
        service_type.assert_called_once_with(
            db_pool=pool, job_store=None, venue_names=["site-a", "site-b"]
        )

        runtime.start(timeout=3.0)
        assert entered.wait(1.0), "site-a did not enter its claim"
        assert stores["site-b"].claimed.wait(1.0), "site-b could not claim while site-a was blocked"
        assert not release.is_set()
        assert [lane.site_name for lane in lanes] == ["site-a", "site-b"]
    finally:
        release.set()
        _stop_runtime(runtime)

    assert exited.wait(1.0), "the blocked claim worker did not exit"
    assert [lane.shutdown_calls for lane in lanes] == [1, 1]


def test_missing_venue_file_keeps_single_lane(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv(venue_config.VENUES_FILE_ENV, raising=False)
    monkeypatch.setattr(runtime_module, "this_site_name", lambda: "site-a")
    venue_config.read_venues.cache_clear()
    lanes = []
    stores = {}
    _patch_lane_dependencies(monkeypatch, lanes, stores, {})
    pool = MagicMock()
    runtime = None

    try:
        with patch.object(
            runtime_module,
            "DurableOrchestrationService",
            wraps=durable.DurableOrchestrationService,
        ) as service_type:
            runtime = DurableJobRuntime(pool)
        service_type.assert_called_once_with(db_pool=pool, job_store=None, venue_names=["site-a"])

        backend = runtime.start(timeout=3.0)
        assert backend is runtime.command_backend
        assert stores["site-a"].claimed.wait(1.0)
        assert [lane.site_name for lane in lanes] == ["site-a"]
        assert lanes[0].startup_calls == 1

        runtime.shutdown(timeout=3.0)
        assert lanes[0].shutdown_calls == 1
        assert runtime._thread is None
        pool.closeall.assert_called_once_with()
    finally:
        _stop_runtime(runtime)
