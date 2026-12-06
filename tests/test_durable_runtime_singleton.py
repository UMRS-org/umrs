"""One durable job runtime per process.

STATE JOBS-20261009-001: ``server_umrs.py`` starts the durable runtime, and
the HTTP sidecar's lifespan starts it again — every call built a NEW runtime
(own job store and instance id, scheduler, monitor, boot reconciliation). Two
schedulers dispatched from one database, and the second boot reconciliation
took the first's live attempts for stale ones and requeued them: an understand
job ran twice on the stand-alone stack, and its embed raced the first run.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest
from umrs.extensions import ExtensionError, reset_extension_context
from umrs.extensions.context import ExtensionContext
from umrs.server import durable_job_runtime as djr


class _Runtime:
    built = 0

    def __init__(self, **_kw):
        _Runtime.built += 1
        self._shutdown_called = False
        self.job_store = _kw.get("job_store")

    def start(self, **_kw):
        return object()


@pytest.fixture
def fake_runtime(monkeypatch):
    _Runtime.built = 0
    monkeypatch.delenv("UMRS_DISABLE_DURABLE_RUNTIME", raising=False)
    monkeypatch.setattr(djr, "DurableJobRuntime", _Runtime)
    monkeypatch.setattr(djr, "build_durable_job_db_pool_from_env", lambda: object())
    monkeypatch.setattr(
        djr,
        "JobStore",
        lambda pool: SimpleNamespace(db_pool=pool, umrs_instance_id="direct-test"),
    )
    monkeypatch.setattr(djr, "_upgrade_direct_loop_store", lambda: None)
    monkeypatch.setattr("umrs.api.jobs._job_store", None)
    reset_extension_context(ExtensionContext())
    # _start_new_runtime installs the pool for step-output provenance
    # (MB-S2a); restore the global at teardown so the fake never leaks.
    monkeypatch.setattr("umrs.data_catalog.provenance._pool", None)
    monkeypatch.setattr("umrs.api.catalog_store.init_catalog_meta_store", lambda _p: None)
    monkeypatch.setattr(
        "umrs.orchestrator.detection.detect_backend", lambda: type("D", (), {"backend": "x"})()
    )
    monkeypatch.setattr(djr, "_global_runtime", None)
    yield _Runtime
    reset_extension_context()


def test_a_second_start_reuses_the_running_runtime(fake_runtime):
    first = djr.start_durable_job_runtime_from_env()
    second = djr.start_durable_job_runtime_from_env()
    assert first is second and fake_runtime.built == 1


def test_direct_boot_injects_the_api_store_into_the_runtime(fake_runtime):
    from umrs.api import jobs as jobs_api

    runtime = djr.start_durable_job_runtime_from_env()
    assert runtime is not None
    assert jobs_api.get_optional_job_store() is runtime.job_store


def test_enabled_missing_fails_direct_boot_by_name(fake_runtime, monkeypatch):
    from umrs.extensions import loader

    reset_extension_context()
    monkeypatch.setenv(loader.ENV, "ghost")
    monkeypatch.setattr(loader, "_installed", dict)
    with pytest.raises(ExtensionError, match="ghost"):
        djr.start_durable_job_runtime_from_env()
    assert fake_runtime.built == 0


def test_direct_boot_preserves_an_http_job_store_identity(fake_runtime, monkeypatch):
    from umrs.api import jobs as jobs_api

    existing = SimpleNamespace(db_pool=object())
    monkeypatch.setattr(jobs_api, "_job_store", existing)
    monkeypatch.setattr(
        djr,
        "JobStore",
        lambda _pool: pytest.fail("an HTTP store must not be replaced"),
    )

    runtime = djr.start_durable_job_runtime_from_env()
    assert runtime is not None and runtime.job_store is existing
    assert jobs_api.get_optional_job_store() is existing


def test_combined_boot_reuses_pool_store_and_successful_startups(fake_runtime, monkeypatch):
    from umrs.api import jobs as jobs_api
    from umrs.server import http_sidecar

    pool = object()
    calls: list[object] = []
    events: list[str] = []
    ctx = ExtensionContext().bind("x")
    ctx.add_startup(calls.append)
    reset_extension_context(ctx)
    monkeypatch.setattr(djr, "build_durable_job_db_pool_from_env", lambda: pool)
    monkeypatch.setattr(djr, "_upgrade_direct_loop_store", lambda: events.append("loop-store"))
    original_start = fake_runtime.start

    def checked_start(runtime, **kwargs):
        assert calls == [pool]
        assert events == ["loop-store"]
        return original_start(runtime, **kwargs)

    monkeypatch.setattr(fake_runtime, "start", checked_start)
    runtime = djr.start_durable_job_runtime_from_env()
    assert runtime is not None

    monkeypatch.setattr(
        "umrs.server.job_tracking_handler.build_durable_job_db_pool_from_env",
        lambda: pytest.fail("combined boot must not build a second pool"),
    )
    app = SimpleNamespace(state=SimpleNamespace())
    assert http_sidecar._build_db_pool(app) is pool
    http_sidecar._init_job_store(pool)
    failures = http_sidecar._init_extension_startups(pool)

    assert app.state.umrs_db_pool is pool
    assert jobs_api.get_optional_job_store() is runtime.job_store
    assert (calls, failures) == ([pool], {})


def test_sidecar_without_runtime_keeps_its_own_pool_and_store(monkeypatch):
    from umrs.api import jobs as jobs_api
    from umrs.server import http_sidecar

    pool = object()
    app = SimpleNamespace(state=SimpleNamespace())
    monkeypatch.setattr(djr, "_global_runtime", None)
    monkeypatch.setattr(jobs_api, "_job_store", None)
    monkeypatch.setattr(
        "umrs.server.job_tracking_handler.build_durable_job_db_pool_from_env",
        lambda: pool,
    )
    created = []
    monkeypatch.setattr(
        "umrs.jobs.store.JobStore",
        lambda actual: created.append(actual) or SimpleNamespace(db_pool=actual),
    )

    assert http_sidecar._build_db_pool(app) is pool
    http_sidecar._init_job_store(pool)
    assert created == [pool]
    assert jobs_api.get_optional_job_store().db_pool is pool


def test_concurrent_starts_build_one_runtime(fake_runtime):
    """The main thread and the sidecar thread start it at nearly the same time."""
    results = []
    threads = [
        threading.Thread(target=lambda: results.append(djr.start_durable_job_runtime_from_env()))
        for _ in range(4)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert fake_runtime.built == 1 and len({id(r) for r in results}) == 1


def test_a_shut_down_runtime_is_replaced(fake_runtime):
    first = djr.start_durable_job_runtime_from_env()
    first._shutdown_called = True
    second = djr.start_durable_job_runtime_from_env()
    assert second is not first and fake_runtime.built == 2


def test_direct_loop_store_upgrade_uses_the_sync_postgres_path(monkeypatch):
    from umrs.knowledge.loop_store import LoopStore

    configured: list[str] = []
    monkeypatch.setattr("umrs.api.loop._loop_store", LoopStore.memory())
    monkeypatch.setattr(
        "umrs.api._asyncpg_pool._resolve_knowledge_dsn",
        lambda: ("postgresql://direct/umrs", False),
    )
    monkeypatch.setattr("umrs.api.loop.configure_loop_store_sync", configured.append)

    djr._upgrade_direct_loop_store()
    assert configured == ["postgresql://direct/umrs"]


def test_direct_boot_does_not_replace_the_sidecars_sync_loop_store(monkeypatch):
    monkeypatch.setattr(
        "umrs.api._asyncpg_pool._resolve_knowledge_dsn",
        lambda: ("postgresql://direct/umrs", False),
    )
    monkeypatch.setattr("umrs.api.loop._loop_store", SimpleNamespace(is_memory=False))
    monkeypatch.setattr(
        "umrs.api.loop.configure_loop_store_sync",
        lambda _dsn: pytest.fail("the sidecar's store identity must survive"),
    )

    djr._upgrade_direct_loop_store()


def test_the_opt_out_still_starts_nothing(fake_runtime, monkeypatch):
    monkeypatch.setenv("UMRS_DISABLE_DURABLE_RUNTIME", "1")
    assert djr.start_durable_job_runtime_from_env() is None and fake_runtime.built == 0
