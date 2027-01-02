"""Server boot selects supervised lanes only for a multi-venue map."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from umrs.config.venues import Venue
from umrs.jobs.service import get_job_service
from umrs.server import durable_job_runtime as runtime_module


class _ExitBoot(Exception):
    pass


class _Backend:
    def __init__(self, events: list[object]) -> None:
        self.events = events
        self.job_store = SimpleNamespace(db_pool=None, umrs_instance_id="server-boot-test")
        self.store_pool = None

    def close(self) -> None:
        self.events.append("backend-closed")


class _Runtime:
    def __init__(self, backend: _Backend, events: list[object]) -> None:
        self.command_backend = backend
        self.events = events

    def shutdown(self) -> None:
        self.events.append("runtime-shutdown")


def _venues(*names: str) -> dict[str, Venue]:
    return {name: Venue(name, f"{name}.yaml", name) for name in names}


def _boot_main(monkeypatch: pytest.MonkeyPatch, tmp_path, venues):
    import server_umrs
    from umrs import workflow_plans
    from umrs.orchestrator import registry_backend
    from umrs.server import step_staging

    events: list[object] = []
    backend = _Backend(events)
    runtime = _Runtime(backend, events)
    task_manager = MagicMock()
    thread_pool = MagicMock()
    thread_pool.metrics.return_value.max_workers = 1
    control_mq = SimpleNamespace()
    server_cfg = SimpleNamespace(buckets_cfg={}, user_config_map={})

    class Supervisor:
        def __init__(self, configured_venues, entrypoint) -> None:
            self.venues = configured_venues
            events.append(("supervisor-init", configured_venues, entrypoint))

        def start(self):
            events.append(("lanes-started", tuple(self.venues)))
            return {}

        def shutdown(self) -> None:
            events.append("lanes-shutdown")

    def start_parent_runtime():
        events.append("parent-runtime-started")
        return runtime

    def build_backend():
        events.append("command-backend-built")
        return backend

    def record_reaper(_booted_at, selected_runtime):
        events.append(("reaper", selected_runtime))

    def record_sidecar():
        events.append(("sidecar-started", runtime_module.get_runtime()))
        return None

    def stop_event_loop(*_args, **kwargs):
        events.append(("event-loop", kwargs))
        raise _ExitBoot

    monkeypatch.setattr(server_umrs, "venue_map", lambda _own: venues)
    monkeypatch.setattr(server_umrs, "this_site_name", lambda: "site-a")
    monkeypatch.setattr(server_umrs, "VenueLaneSupervisor", Supervisor)
    monkeypatch.setattr(server_umrs, "start_durable_job_runtime_from_env", start_parent_runtime)
    monkeypatch.setattr(server_umrs, "build_durable_job_backend_from_env", build_backend)
    monkeypatch.setattr(server_umrs, "build_durable_model_backend_from_env", lambda: None)
    monkeypatch.setattr(server_umrs, "_start_step_lane_reaper", record_reaper)
    monkeypatch.setattr(server_umrs, "server_event_loop", stop_event_loop)
    monkeypatch.setattr(server_umrs, "configure_server_logging", lambda: None)
    monkeypatch.setattr(server_umrs, "_refuse_unknown_step_executor", lambda: None)
    monkeypatch.setattr(server_umrs, "check_umrs_config_directory", lambda: str(tmp_path))
    monkeypatch.setattr(server_umrs, "_log_site_config_path", lambda: None)
    monkeypatch.setattr(server_umrs, "_apply_inference_batch_size", lambda _size: None)
    monkeypatch.setattr(server_umrs, "create_umrs_server_db_user", lambda: None)
    monkeypatch.setattr(server_umrs, "create_server_db_pool", lambda **_kwargs: None)
    monkeypatch.setattr(server_umrs, "EphemeralStore", lambda **_kwargs: object())
    monkeypatch.setattr(server_umrs, "ThreadPoolManager", lambda **_kwargs: thread_pool)
    monkeypatch.setattr(server_umrs, "TaskManager", lambda *_args, **_kwargs: task_manager)
    monkeypatch.setattr(
        server_umrs,
        "perform_initial_config",
        lambda *_args, **_kwargs: (control_mq, server_cfg, None, None),
    )
    for name in (
        "reconcile_status_on_startup",
        "_install_import_rule",
        "_resume_site_checkup",
        "_publish_pipeline_to_http",
        "handle_maintenance_flags",
        "install_reload_signal_handler",
        "write_pid_file",
        "remove_pid_file",
    ):
        monkeypatch.setattr(server_umrs, name, lambda *_args, **_kwargs: None)
    monkeypatch.setattr(server_umrs, "pretty_print_cfg", lambda *_args, **_kwargs: "")
    monkeypatch.setattr(registry_backend, "drop_read_only_flag_in_owner", lambda: None)
    monkeypatch.setattr(workflow_plans, "enforce_plan_key_at_startup", lambda: None)
    monkeypatch.setattr(step_staging, "register_bucket_registry", lambda _buckets: None)
    monkeypatch.setattr("umrs.server.http_sidecar.start_http_sidecar", record_sidecar)
    monkeypatch.setattr(runtime_module, "_global_runtime", None)
    monkeypatch.setattr("umrs.jobs.service._job_service_instance", None)
    monkeypatch.setattr(sys, "argv", ["server_umrs"])

    with pytest.raises(_ExitBoot):
        server_umrs.main()
    return events, backend, runtime


def test_two_venues_start_supervised_lanes_without_a_parent_scheduler(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    import server_umrs

    venues = _venues("site-a", "site-b")
    events, backend, parent_runtime = _boot_main(monkeypatch, tmp_path, venues)

    selected_runtime = events[3][1]
    assert events == [
        "command-backend-built",
        ("supervisor-init", venues, server_umrs.run_venue_lane_from_env),
        ("lanes-started", ("site-a", "site-b")),
        ("reaper", selected_runtime),
        ("sidecar-started", selected_runtime),
        (
            "event-loop",
            {
                "job_command_backend": backend,
                "model_command_backend": None,
                "workflow_scheduler_active": True,
            },
        ),
        "lanes-shutdown",
        "backend-closed",
    ]
    assert (selected_runtime.command_backend, selected_runtime is parent_runtime) == (
        backend,
        False,
    )
    assert (runtime_module.get_runtime(), get_job_service()) == (None, None)


def test_one_venue_keeps_the_existing_durable_runtime_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    events, backend, runtime = _boot_main(monkeypatch, tmp_path, _venues("site-a"))

    assert events == [
        "parent-runtime-started",
        ("reaper", runtime),
        ("sidecar-started", None),
        (
            "event-loop",
            {
                "job_command_backend": backend,
                "model_command_backend": None,
                "workflow_scheduler_active": True,
            },
        ),
        "runtime-shutdown",
    ]
    assert runtime.command_backend is backend


def test_multi_venue_without_backend_fails_before_starting_lanes(monkeypatch) -> None:
    import server_umrs

    monkeypatch.setattr(server_umrs, "venue_map", lambda _own: _venues("a", "b"))
    monkeypatch.setattr(server_umrs, "this_site_name", lambda: "a")
    monkeypatch.setattr(server_umrs, "build_durable_job_backend_from_env", lambda: None)
    monkeypatch.setattr(
        server_umrs,
        "start_durable_job_runtime_from_env",
        lambda: pytest.fail("parent scheduler must not be constructed"),
    )
    monkeypatch.setattr(
        server_umrs,
        "VenueLaneSupervisor",
        lambda *_args: pytest.fail("lanes must not be constructed"),
    )

    with pytest.raises(RuntimeError, match="no-scheduler command backend"):
        server_umrs._start_durable_runtime_or_supervised_lanes()


def test_supervised_start_failure_closes_backend_without_registration(monkeypatch) -> None:
    import server_umrs

    events: list[object] = []
    backend = _Backend(events)

    class FailingSupervisor:
        def __init__(self, _venues, _entrypoint) -> None:
            pass

        def start(self):
            events.append("lanes-start-failed")
            raise RuntimeError("lane boot failed")

        def shutdown(self) -> None:
            events.append("lanes-shutdown")

    monkeypatch.setattr(server_umrs, "venue_map", lambda _own: _venues("a", "b"))
    monkeypatch.setattr(server_umrs, "this_site_name", lambda: "a")
    monkeypatch.setattr(server_umrs, "build_durable_job_backend_from_env", lambda: backend)
    monkeypatch.setattr(server_umrs, "VenueLaneSupervisor", FailingSupervisor)
    monkeypatch.setattr(runtime_module, "_global_runtime", None)
    monkeypatch.setattr("umrs.jobs.service._job_service_instance", None)

    with pytest.raises(RuntimeError, match="lane boot failed"):
        server_umrs._start_durable_runtime_or_supervised_lanes()

    assert events == ["lanes-start-failed", "lanes-shutdown", "backend-closed"]
    assert runtime_module.get_runtime() is None
    assert get_job_service() is None
