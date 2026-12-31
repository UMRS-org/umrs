"""P2 scheduled executor tests — tick behavior + failure isolation."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from unittest.mock import call, patch

import pytest
from umrs.connectors import ConnectorType
from umrs.connectors.sync_runner import ConnectorSyncRunner
from umrs.connectors.sync_state import InMemorySyncStateStore

# Interface-parity signatures: fakes intentionally ignore args.
from umrs.scheduler import ScheduleSpec, ScheduleStore
from umrs.scheduler.connector_executor import (
    ConnectorSyncExecutor,
    _build_config,
)


def _store_with(*specs) -> ScheduleStore:
    store = ScheduleStore()
    for s in specs:
        store.add(s)
    return store


def _spec(
    name="fs-daily",
    cron="0 6 * * *",
    job_type="connector_sync",
    job_config=None,
    owner="alice",
    status=None,
    last_run=None,
    run_count=0,
):
    return ScheduleSpec(
        name=name,
        cron_expr=cron,
        job_type=job_type,
        job_config=job_config or {"type": "filesystem"},
        owner_id=owner,
        status=status
        or __import__("umrs.scheduler", fromlist=["ScheduleStatus"]).ScheduleStatus.ACTIVE,
        last_run=last_run,
        run_count=run_count,
    )


class _FSConnector:
    """Registered stub so registry.get('filesystem') resolves in tests."""

    name = "filesystem-stub"

    @property
    def connector_type(self):
        return ConnectorType.FILESYSTEM

    def validate_config(self, config):
        return []

    def fetch(self, config, checkpoint=None, *args, **kwargs):
        return iter([])


@pytest.fixture(autouse=True)
def _fs_registered():
    from umrs.connectors import get_connector_registry

    registry = get_connector_registry()
    if registry.get("filesystem") is None:
        registry.register(_FSConnector())
    yield


class _RecordingRunner:
    def __init__(self):
        self.calls = []

    def run(self, connector, config, ingest=None):
        from umrs.connectors.sync_runner import SyncRunReport

        self.calls.append((config.name, config.connector_type.value))
        return SyncRunReport(connector_name=config.name, status="ok")


class _FailRunner(_RecordingRunner):
    def run(self, connector, config, ingest=None):
        from umrs.connectors.sync_runner import SyncRunReport

        return SyncRunReport(connector_name=config.name, status="error", error="boom offline")


_NOW = datetime(2026, 8, 1, 6, 0, tzinfo=timezone.utc)  # "0 6 * * *" matches (min=0,hour=6)


def test_tick_runs_due_connector_sync_only():
    sched = _spec(cron="0 6 * * *")
    store = _store_with(sched, _spec(name="vfs-off", cron="0 5 * * *"))
    runner = _RecordingRunner()
    executor = ConnectorSyncExecutor(store, runner)
    summary = executor.tick(now=_NOW)
    assert summary.due == 1
    assert summary.syncs_ok == 1
    assert runner.calls == [("fs-daily", "filesystem")]


def test_tick_marks_runs():
    sched = _spec()
    store = _store_with(sched)
    executor = ConnectorSyncExecutor(store, _RecordingRunner())
    executor.tick(now=_NOW)
    assert store.get(sched.schedule_id).run_count == 1
    assert store.get(sched.schedule_id).last_run is not None


def _assert_attempt_state(store, schedules, last_run, run_count):
    for sched in schedules:
        persisted = store.get(sched.schedule_id)
        assert persisted.last_run == last_run
        assert persisted.run_count == run_count


def test_tick_marks_failed_connector_attempts():
    runner_failure = _spec(name="runner-failure", cron="* * * * *")
    config_failure = _spec(
        name="config-failure",
        cron="* * * * *",
        job_config={"type": "not-a-connector"},
    )
    store = _store_with(runner_failure, config_failure)

    class RaisingRunner(_RecordingRunner):
        def run(self, connector, config, ingest=None):
            super().run(connector, config, ingest=ingest)
            raise RuntimeError("runner defect")

    runner = RaisingRunner()
    executor = ConnectorSyncExecutor(store, runner)
    first_tick = _NOW.replace(second=10)
    second_tick = _NOW.replace(second=40)
    next_minute = second_tick + timedelta(minutes=1)

    with patch("umrs.scheduler.datetime") as scheduler_datetime:
        scheduler_datetime.now.return_value = first_tick
        first_summary = executor.tick(now=first_tick)

        assert (first_summary.due, first_summary.syncs_error) == (2, 2)
        assert runner.calls == [("runner-failure", "filesystem")]
        _assert_attempt_state(store, (runner_failure, config_failure), first_tick, 1)

        scheduler_datetime.now.return_value = second_tick
        second_summary = executor.tick(now=second_tick)

        assert (second_summary.due, second_summary.syncs_error) == (0, 0)
        assert len(runner.calls) == 1

        scheduler_datetime.now.return_value = next_minute
        retry_summary = executor.tick(now=next_minute)

    assert (retry_summary.due, retry_summary.syncs_error) == (2, 2)
    assert runner.calls == [
        ("runner-failure", "filesystem"),
        ("runner-failure", "filesystem"),
    ]
    _assert_attempt_state(store, (runner_failure, config_failure), next_minute, 2)


def test_tick_defers_due_schedules_beyond_the_configured_bound():
    schedules = [_spec(name=f"due-{index}") for index in range(3)]
    store = _store_with(*schedules)
    runner = _RecordingRunner()
    executor = ConnectorSyncExecutor(store, runner, max_schedules=2)
    deferred = schedules[2]

    with patch("umrs.scheduler.datetime") as scheduler_datetime:
        scheduler_datetime.now.return_value = _NOW
        with patch.object(store, "mark_run", wraps=store.mark_run) as mark_run:
            summary = executor.tick(now=_NOW)

        assert (summary.due, summary.syncs_ok, summary.skipped, runner.calls) == (
            3,
            2,
            1,
            [("due-0", "filesystem"), ("due-1", "filesystem")],
        )
        deferred_result = summary.results[2]
        assert (deferred_result.schedule_id, deferred_result.status) == (
            deferred.schedule_id,
            "skipped",
        )
        assert "deferred" in deferred_result.reason
        assert mark_run.call_args_list == [
            call(schedules[0].schedule_id),
            call(schedules[1].schedule_id),
        ]
        assert store.get(deferred.schedule_id).run_count == 0

        next_summary = executor.tick(now=_NOW)

    assert (next_summary.due, next_summary.syncs_ok) == (1, 1)
    assert (runner.calls[-1], store.get(deferred.schedule_id).run_count) == (
        ("due-2", "filesystem"),
        1,
    )


def test_non_connector_jobs_do_not_consume_connector_tick_allowance():
    recipes = (
        _spec(name="recipe-0", job_type="recipe_run", job_config={}),
        _spec(name="recipe-1", job_type="recipe_run", job_config={}),
    )
    connector = _spec(name="connector")
    store = _store_with(*recipes, connector)
    runner = _RecordingRunner()
    executor = ConnectorSyncExecutor(store, runner, max_schedules=1)

    with patch.object(store, "mark_run", wraps=store.mark_run) as mark_run:
        summary = executor.tick(now=_NOW)

    assert (summary.due, summary.syncs_ok, summary.syncs_error, summary.skipped) == (
        3,
        1,
        0,
        2,
    )
    assert [result.schedule_id for result in summary.results] == [
        recipes[0].schedule_id,
        recipes[1].schedule_id,
        connector.schedule_id,
    ]
    assert [result.status for result in summary.results] == ["skipped", "skipped", "ok"]
    assert (
        summary.results[0].reason
        == summary.results[1].reason
        == "job_type=recipe_run not connector_sync"
    )
    assert runner.calls == [("connector", "filesystem")]
    assert mark_run.call_args_list == [call(connector.schedule_id)]


@pytest.mark.parametrize("max_schedules", [0, -1])
def test_rejects_non_positive_schedule_bound(max_schedules):
    with pytest.raises(ValueError, match="max_schedules"):
        ConnectorSyncExecutor(
            _store_with(),
            _RecordingRunner(),
            max_schedules=max_schedules,
        )


def test_tick_does_not_repeat_connector_within_same_cron_minute():
    sched = _spec(cron="* * * * *")
    store = _store_with(sched)
    runner = _RecordingRunner()
    executor = ConnectorSyncExecutor(store, runner)
    first_tick = _NOW.replace(second=10)
    second_tick = _NOW.replace(second=40)
    next_minute = second_tick + timedelta(minutes=1)

    with patch("umrs.scheduler.datetime") as scheduler_datetime:
        scheduler_datetime.now.return_value = first_tick
        first_summary = executor.tick(now=first_tick)
        scheduler_datetime.now.return_value = second_tick
        second_summary = executor.tick(now=second_tick)

        assert (first_summary.due, first_summary.syncs_ok) == (1, 1)
        assert (
            second_summary.due,
            second_summary.syncs_ok,
            len(runner.calls),
            sched.run_count,
        ) == (0, 0, 1, 1)

        scheduler_datetime.now.return_value = next_minute
        next_summary = executor.tick(now=next_minute)

    assert (
        next_summary.due,
        next_summary.syncs_ok,
        len(runner.calls),
        sched.run_count,
    ) == (1, 1, 2, 2)


def test_tick_skips_non_connector_jobs():
    sched = _spec(job_type="recipe_run", job_config={})
    store = _store_with(sched)
    summary = ConnectorSyncExecutor(store, _RecordingRunner()).tick(now=_NOW)
    assert summary.skipped == 1
    assert summary.syncs_ok == 0


def test_tick_failure_isolated_per_schedule():
    store = _store_with(_spec(name="ok-one"), _spec(name="broken-one"))
    executor = ConnectorSyncExecutor(store, _FailRunner())
    summary = executor.tick(now=_NOW)
    assert summary.due == 2
    assert summary.syncs_ok == 0
    assert summary.syncs_error == 2  # _FailRunner marks both error
    assert summary.any_error


def test_tick_isolates_raising_runner(caplog):
    first = _spec(name="first")
    second = _spec(name="second")
    store = _store_with(first, second)

    class RaisingRunner(_RecordingRunner):
        def run(self, connector, config, ingest=None):
            if config.name == "first":
                raise RuntimeError("runner defect")
            return super().run(connector, config, ingest)

    runner = RaisingRunner()
    executor = ConnectorSyncExecutor(store, runner)
    with caplog.at_level(logging.ERROR, logger="umrs.scheduler.connector_executor"):
        summary = executor.tick(now=_NOW)

    assert runner.calls == [("second", "filesystem")]
    assert summary.due == 2
    assert summary.syncs_ok == 1
    assert summary.syncs_error == 1
    assert summary.results[0].schedule_id == first.schedule_id
    assert summary.results[0].status == "error"
    assert first.schedule_id in caplog.text


def test_max_runs_guards_tick():
    sched = _spec(run_count=2)
    sched.max_runs = 2
    store = _store_with(sched)
    summary = ConnectorSyncExecutor(store, _RecordingRunner()).tick(now=_NOW)
    # Store side already expires the schedule (due == 0, status -> COMPLETED).
    assert summary.due == 0
    from umrs.scheduler import ScheduleStatus

    assert store.get(sched.schedule_id).status == ScheduleStatus.COMPLETED


def test_build_config_str_fallback_and_rejects_unknown_type():
    sched_wrong = _spec(job_config={"type": "unknowntype"})
    from umrs.connectors import get_connector_registry

    result = _build_config(sched_wrong, get_connector_registry())
    assert isinstance(result, str)
    assert result.startswith("unknown connector type")


def test_build_config_defaults_name_and_owner():
    from umrs.connectors import get_connector_registry

    spec = _spec(name="fallback-name")
    spec.job_config = {"type": "filesystem", "credentials": {"token": "x"}}
    config = _build_config(spec, get_connector_registry())
    assert config.name == "fallback-name"
    assert config.owner_id == "alice"
    assert config.credentials == {"token": "x"}


def test_run_tick_end_to_end_with_runner_durable_record():
    """runner.mark_seen + state survive (post-gate P2 checks out end-to-end)."""
    store = _store_with(_spec())
    sync_state = InMemorySyncStateStore()
    runner = ConnectorSyncRunner(store=sync_state)
    executor = ConnectorSyncExecutor(store, runner)

    class DummyConnector:
        name = "dummy"

        @property
        def connector_type(self):
            return ConnectorType.FILESYSTEM

        def validate_config(self, config):
            return []

        def fetch(self, config, checkpoint=None, *args, **kwargs):
            return iter([])

    from umrs.connectors import get_connector_registry

    registry = get_connector_registry()
    registry.register(DummyConnector())
    summary = executor.tick(now=_NOW)
    assert summary.syncs_ok == 1
    state = sync_state.get("fs-daily")
    assert state is not None
    assert state.last_status == "ok"
