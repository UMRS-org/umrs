"""Availability, grace and drain guards for optional extension durable lanes."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock

import pytest
from fastapi import HTTPException
from tests.fake_pg_pool import FakePool
from umrs import extensions
from umrs.api.jobs import JobCreateRequest, JobSpec, create_job
from umrs.jobs.extension_job_types import (
    build_job_type_lane,
    reset_extension_lane_cache,
)
from umrs.jobs.lanes import ExtensionDrainRequired, UnavailableJobTypeError
from umrs.jobs.models import Job, JobStatus, JobType, RestartPolicy
from umrs.jobs.reconciler import Reconciler, ReconcileResult
from umrs.jobs.scheduler import Scheduler
from umrs.jobs.store import JobStore


@pytest.fixture(autouse=True)
def _isolated_extensions():
    extensions.reset_extension_context()
    reset_extension_lane_cache()
    yield
    extensions.reset_extension_context()
    reset_extension_lane_cache()


def _registered_lane(builder):
    from umrs.extensions.context import ExtensionContext, JobTypeRegistration

    context = ExtensionContext().bind("r4")
    context.add_job_type(
        JobTypeRegistration(value=JobType.FRONTEND_SESSION.value, build_lane=builder)
    )
    extensions.reset_extension_context(context)
    return context


def _new_job(*, aged: bool = False, job_id: str = "job-unavailable") -> Job:
    created = datetime.now(timezone.utc) - (timedelta(seconds=400) if aged else timedelta())
    return Job(
        job_id=job_id,
        job_type=JobType.COMPANION_WORKER,
        project_id="proj-a",
        user_id="alice",
        spec={},
        idempotency_key="",
        status=JobStatus.QUEUED,
        restart_policy=RestartPolicy.NEVER,
        desired_max_attempts=1,
        created_at=created,
        updated_at=created,
    )


def _request(*, fan_out_jobs=None) -> JobCreateRequest:
    return JobCreateRequest(
        project_id="proj-a",
        user_id="alice",
        job_type=JobType.FRONTEND_SESSION.value,
        spec=JobSpec(),
        fan_out_jobs=fan_out_jobs,
    )


@pytest.mark.parametrize("failure", ["disabled", "none", "builder_error", "broken"])
def test_new_rest_extension_submission_fails_without_a_row(failure):
    pool = object()
    if failure == "disabled":
        extensions.reset_extension_context(extensions.ExtensionContext())
    else:

        def builder(_pool):
            if failure == "builder_error":
                raise RuntimeError("injected constructor failure")
            if failure == "broken":
                return object(), None
            return None

        _registered_lane(builder)

    store = MagicMock()
    store.db_pool = pool
    with pytest.raises(HTTPException) as caught:
        asyncio.run(create_job(_request(), store=store))
    assert caught.value.status_code == (400 if failure == "disabled" else 503)
    assert "extension_not_enabled" in caught.value.detail
    store.create_job.assert_not_called()
    store.create_fan_out_graph.assert_not_called()
    store.enqueue_job.assert_not_called()


def test_fan_out_unavailable_child_also_refuses_before_the_parent_insert():
    _registered_lane(lambda _pool: None)
    store = MagicMock()
    store.db_pool = object()
    child = {"job_type": JobType.FRONTEND_SESSION.value, "spec": {}}
    with pytest.raises(HTTPException) as caught:
        asyncio.run(create_job(_request(fan_out_jobs=[child]), store=store))
    assert caught.value.status_code == 503
    store.create_fan_out_graph.assert_not_called()


def test_registered_lane_is_shared_and_failures_retry():
    backend, checker, pool = MagicMock(), object(), object()
    builds = []

    def build(actual):
        builds.append(actual)
        if len(builds) == 1:
            raise RuntimeError("temporary constructor failure")
        return backend, checker

    context = _registered_lane(build)
    with pytest.raises(UnavailableJobTypeError):
        build_job_type_lane(JobType.FRONTEND_SESSION.value, pool, context)
    for _ in range(2):
        assert build_job_type_lane(JobType.FRONTEND_SESSION.value, pool, context) == (
            backend,
            checker,
        )
    assert builds == [pool, pool]


def test_rest_dispatch_and_reconciliation_share_one_constructed_pair():
    from umrs.api.jobs import _enforce_dispatchable_job_type
    from umrs.jobs.adapters import create_backend_factory

    backend, checker, pool = MagicMock(), object(), object()
    builds = []

    def build(actual):
        builds.append(actual)
        return backend, checker

    context = _registered_lane(build)
    _enforce_dispatchable_job_type(JobType.FRONTEND_SESSION, pool, context)
    factory = create_backend_factory(
        orchestrator=MagicMock(),
        registry=MagicMock(),
        port_manager=MagicMock(),
        extension_context=context,
        db_pool=pool,
    )
    assert factory(JobType.FRONTEND_SESSION) is backend

    job = _new_job()
    job.job_type = JobType.FRONTEND_SESSION
    store = _reconcile_store(job)
    store.db_pool = pool
    reconciler = Reconciler(store)
    reconciler._find_stale_attempts = lambda: []
    reconciler.reconcile_on_boot()
    assert store.live_venue_session_ids.called
    assert builds == [pool]


def test_cache_entry_holds_rich_context_and_pool_references():
    from umrs.jobs.extension_job_types import _POOL_LANES

    context = _registered_lane(lambda _pool: (object(), object()))
    pool = object()
    build_job_type_lane(JobType.FRONTEND_SESSION.value, pool, context)
    entry = _POOL_LANES[(id(context), id(pool))]
    assert entry.context is context and entry.db_pool is pool


def test_healthy_busy_backend_never_uses_the_pending_timeout():
    backend = MagicMock()
    backend.backend_name = "busy-but-valid"
    store = MagicMock()
    store.create_attempt.side_effect = RuntimeError("busy; try next tick")
    scheduler = Scheduler(store, lambda _kind: backend)
    job = _new_job(aged=True)
    asyncio.run(scheduler._schedule_job(job.job_id, job))
    store.fail_pending_job.assert_not_called()


def test_aged_unavailable_row_is_terminal_once_and_fresh_row_waits(caplog):
    store = MagicMock()
    store.fail_pending_job.return_value = True
    factory_error = UnavailableJobTypeError(JobType.COMPANION_WORKER, "disabled venue")
    scheduler = Scheduler(store, MagicMock(side_effect=factory_error))
    aged = _new_job(aged=True)
    asyncio.run(scheduler._schedule_job(aged.job_id, aged))
    asyncio.run(scheduler._schedule_job(aged.job_id, aged))
    store.create_attempt.assert_not_called()
    assert store.fail_pending_job.call_count == 1
    assert "extension_not_enabled" in store.fail_pending_job.call_args.kwargs["reason"]
    assert caplog.text.count("companion_worker: extension_not_enabled") == 1

    fresh = _new_job(job_id="job-fresh")
    asyncio.run(scheduler._schedule_job(fresh.job_id, fresh))
    assert store.fail_pending_job.call_count == 1
    store.create_attempt.assert_not_called()


def test_unavailable_backend_factory_error_is_not_immediately_terminal():
    store = MagicMock()
    scheduler = Scheduler(store, MagicMock(side_effect=RuntimeError("temporarily busy")))
    job = _new_job(aged=True)
    asyncio.run(scheduler._schedule_job(job.job_id, job))
    store.fail_pending_job.assert_not_called()
    store.create_attempt.assert_not_called()


def _reconcile_store(job=None, session_ids=()):
    store = MagicMock()
    store.umrs_instance_id = "new-instance"
    store.db_pool = object()
    store.live_extension_jobs.return_value = [job] if job is not None else []
    store.live_venue_session_ids.return_value = list(session_ids)
    if job is not None:
        store.get_job.return_value = job
    return store


def test_disabled_frontend_boot_refuses_before_reconcile_and_drained_boot_is_safe():
    extensions.reset_extension_context()
    job = _new_job(aged=True)
    job.job_type = JobType.FRONTEND_SESSION
    store = _reconcile_store(job)
    reconciler = Reconciler(store)
    reconciler._find_stale_attempts = lambda: pytest.fail("mutating query ran")

    with pytest.raises(ExtensionDrainRequired, match="extension_drain_required"):
        reconciler.reconcile_on_boot()
    store.mark_attempt_lost.assert_not_called()
    with pytest.raises(ExtensionDrainRequired):
        reconciler._process_stale_attempt(
            "att-live", job.job_id, 1, "old-instance", ReconcileResult()
        )
    store.mark_attempt_lost.assert_not_called()

    store.live_extension_jobs.return_value = []
    reconciler._find_stale_attempts = lambda: []
    result = reconciler.reconcile_on_boot()
    assert (result.lost_attempts, result.requeued_jobs) == ([], [])


def test_disabled_boot_reads_unlinked_live_venue_session_rows():
    extensions.reset_extension_context()
    store = _reconcile_store(session_ids=["session-with-null-job"])
    reconciler = Reconciler(store)
    reconciler._find_stale_attempts = lambda: pytest.fail("mutating query ran")
    with pytest.raises(ExtensionDrainRequired) as caught:
        reconciler.reconcile_on_boot()
    assert caught.value.job_ids == ()
    assert caught.value.session_ids == ("session-with-null-job",)
    store.mark_attempt_lost.assert_not_called()


@pytest.mark.parametrize("terminal_status", [JobStatus.COMPLETED, JobStatus.CANCELLED])
def test_disabled_boot_reads_live_session_with_terminal_job(terminal_status):
    extensions.reset_extension_context()
    terminal = _new_job()
    terminal.job_type = JobType.FRONTEND_SESSION
    terminal.status = terminal_status
    store = _reconcile_store(terminal, ["session-terminal-job"])
    reconciler = Reconciler(store)
    reconciler._find_stale_attempts = lambda: pytest.fail("mutating query ran")
    with pytest.raises(ExtensionDrainRequired) as caught:
        reconciler.reconcile_on_boot()
    assert caught.value.job_ids == (terminal.job_id,)
    assert caught.value.session_ids == ("session-terminal-job",)
    store.mark_attempt_lost.assert_not_called()


@pytest.mark.parametrize("terminal_status", [JobStatus.FAILED, JobStatus.CANCELLED])
def test_drained_terminal_rows_allow_disabled_boot(terminal_status):
    extensions.reset_extension_context()
    store = _reconcile_store()
    reconciler = Reconciler(store)
    reconciler._find_stale_attempts = lambda: []
    result = reconciler.reconcile_on_boot()
    assert (result.lost_attempts, result.requeued_jobs) == ([], [])


@pytest.mark.parametrize(
    ("site_name", "selected"),
    [
        ("site-a", [("site-a-live",), ("legacy-unlinked",)]),
        ("site-b", []),
        ("", [("local-live",)]),
    ],
    ids=["own-site-and-legacy", "other-site-has-no-work", "local-shared-lane"],
)
def test_venue_session_query_scopes_to_site_and_keeps_unlinked_rows(site_name, selected):
    """The scripted rows are what the scoped SELECT returns on each boot."""
    pool = FakePool(script=[selected])
    store = object.__new__(JobStore)
    store.db_pool = pool
    store.site_name = site_name

    actual = store.live_venue_session_ids()
    sql, params = pool.record[-1]
    checks = (
        actual == [row[0] for row in selected],
        "FROM companion_venue_sessions s" in sql,
        "LEFT JOIN jobs j ON j.job_id = s.job_id" in sql,
        "WHERE s.state = ANY(%s)" in sql,
        "s.job_id = '' OR j.job_id IS NULL OR j.venue = '' OR j.venue = %s" in sql,
        params == (["provisioning", "running", "paused"], site_name),
        "j.status" not in sql,  # a live session survives its terminal job too
        all(state not in sql for state in ("stopped", "failed", "cancelled")),
    )
    assert checks == (True,) * len(checks)
