"""An unknown step executor name stops the server and the run.

It used to be read as ``inproc``: a misspelt container or cluster lane ran the
workflow's steps inside the server process.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from umrs.orchestrator.site_config import reset_site_config
from umrs.server import workflow_runner as wr
from umrs.server.step_executor import StepExecutorNameError, step_executor_setting
from umrs.server.workflow_execution_registry import ExecutionRecord, WorkflowExecutionRegistry

ENV = "UMRS_STEP_EXECUTOR"
BAD = "podmn"
TEMPLATE_STEP = {"name": "t", "entrypoint": "umrs.pipeline_sdk.templates:LLMStep"}


@pytest.fixture(autouse=True)
def site(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Write site-a's step executor kind; the file names none until then."""
    path = tmp_path / "site.yaml"
    monkeypatch.setenv("UMRS_SITE_CONFIG", str(path))
    for name in (ENV, "UMRS_STEP_UPLOADED_CODE_LANE", "UMRS_SLURM_STEP_SUBMIT"):
        # setenv first: the site loader may export these during the test.
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)

    def write(text: str) -> None:
        path.write_text(f"name: site-a\n{text}", encoding="utf-8")
        reset_site_config()

    write("")
    yield write
    reset_site_config()


def _record() -> ExecutionRecord:
    return ExecutionRecord(execution_id="wf-exec-name", workflow_name="wf", user_id="alice")


def _installed_step(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[dict, Path]:
    """A workflow of one operator-installed step that leaves a file when it runs."""
    ran = tmp_path / "ran"
    installed = tmp_path / "installed"
    installed.mkdir()
    (installed / "exec_name_mod.py").write_text(
        "from umrs.pipeline_sdk import Step, StepResult\n"
        "class Mark(Step):\n"
        "    name = 'mark'\n"
        "    def setup(self, config): pass\n"
        "    def teardown(self): pass\n"
        "    def run(self, ctx):\n"
        f"        open({str(ran)!r}, 'w').close()\n"
        "        return StepResult(output_keys=[], metadata=[])\n"
    )
    monkeypatch.syspath_prepend(str(installed))
    steps = [{"name": "mark", "entrypoint": "exec_name_mod:Mark", "config": {}}]
    return {"steps": steps}, ran


# -- the run ----------------------------------------------------------------------------


def test_a_run_on_an_unknown_executor_fails_and_runs_nothing(tmp_path, monkeypatch):
    workflow, ran = _installed_step(tmp_path, monkeypatch)
    monkeypatch.setenv(ENV, BAD)
    record = _record()
    wr.run_workflow_record(record, source_path=None, workflow_json=workflow)
    assert not ran.exists()
    assert record.status == "failed"
    assert record.finished_at is not None
    assert repr(BAD) in record.error and "podman-staged" in record.error


def test_the_launched_run_ends_with_the_message_not_a_traceback(tmp_path, monkeypatch):
    workflow, ran = _installed_step(tmp_path, monkeypatch)
    monkeypatch.setenv(ENV, BAD)
    registry = WorkflowExecutionRegistry()
    record = registry.create(workflow_name="wf", user_id="alice", params={})
    registry.launch(
        record,
        lambda rec: wr.run_workflow_record(rec, source_path=None, workflow_json=workflow),
    )
    registry.join(record.execution_id, timeout=30)
    assert (record.status, ran.exists()) == ("failed", False)
    assert repr(BAD) in record.error and "Traceback" not in record.error


def test_an_unknown_template_lane_fails_the_run_and_closes_the_other_lane(tmp_path, monkeypatch):
    """Uploaded steps go to the staged lane; the template steps' lane is the
    site's setting, so the second build is the one that refuses."""
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "m.py").write_text("")
    monkeypatch.setenv(ENV, BAD)
    monkeypatch.setenv("UMRS_STEP_UPLOADED_CODE_LANE", "podman")
    closed: list[str] = []
    monkeypatch.setattr(
        wr, "_try_shutdown_executor", lambda executor: closed.append(type(executor).__name__)
    )
    record = _record()
    wr.run_workflow_record(
        record,
        source_path=str(tmp_path / "src"),
        workflow_json={"steps": [{"name": "s1", "entrypoint": "m:S1"}, TEMPLATE_STEP]},
    )
    assert record.status == "failed" and repr(BAD) in record.error
    assert closed == ["PodmanStagedStepExecutor"]


def test_the_workflows_own_mode_does_not_read_the_setting(tmp_path, monkeypatch):
    workflow, ran = _installed_step(tmp_path, monkeypatch)
    monkeypatch.setenv(ENV, BAD)
    record = _record()
    wr.run_workflow_record(
        record, source_path=None, workflow_json={**workflow, "execution_mode": "in_process"}
    )
    assert (record.status, ran.exists()) == ("succeeded", True)


# -- the server start -------------------------------------------------------------------


NOT_NAMES = [BAD, "5", "[podman]", "off"]  # as YAML: text, a number, a list, false


class RuntimeStarted(Exception):
    """main() got as far as the job scheduler, which dispatches queued runs."""


@pytest.fixture
def server_main(tmp_path, monkeypatch):
    """server_umrs.main() with everything it does before the scheduler stubbed."""
    pytest.importorskip("fastapi")
    import server_umrs
    from umrs.server import step_staging

    for name in ("WEB_CONCURRENCY", "UMRS_REQUIRE_PLAN_KEY", "UMRS_REGISTRY_READ_ONLY"):
        monkeypatch.delenv(name, raising=False)
    for name in (
        "configure_server_logging",
        "EphemeralStore",
        "ThreadPoolManager",
        "create_umrs_server_db_user",
        "create_server_db_pool",
        "TaskManager",
        "reconcile_status_on_startup",
    ):
        monkeypatch.setattr(server_umrs, name, MagicMock())
    monkeypatch.setattr(step_staging, "register_bucket_registry", MagicMock())
    monkeypatch.setattr(server_umrs, "check_umrs_config_directory", lambda: str(tmp_path))
    config = tuple(MagicMock() for _ in range(4))
    monkeypatch.setattr(server_umrs, "perform_initial_config", lambda *_a, **_k: config)
    monkeypatch.setattr(
        server_umrs, "start_durable_job_runtime_from_env", MagicMock(side_effect=RuntimeStarted)
    )
    monkeypatch.setattr(server_umrs.sys, "argv", ["umrs-server"])
    return server_umrs.main


@pytest.mark.parametrize("kind", [None, *NOT_NAMES])
def test_the_server_refuses_before_it_dispatches_queued_runs(
    monkeypatch, site, server_main, caplog, kind
):
    """Dispatched first, every queued run would end as failed for good.
    ``None``: the bad name is the environment's."""
    if kind is None:
        monkeypatch.setenv(ENV, BAD)
    else:
        site(f"step_executor:\n  kind: {kind}\n")
    monkeypatch.setenv("UMRS_HTTP_SIDECAR_ENABLED", "false")
    with pytest.raises(SystemExit) as refused:
        server_main()
    assert refused.value.code == 78
    assert "refuses to start: unknown step executor" in caplog.text


@pytest.mark.parametrize("kind", ["podman", "''", "null"])
def test_the_server_starts_on_a_known_or_blank_executor(site, server_main, kind):
    site(f"step_executor:\n  kind: {kind}\n")
    with pytest.raises(RuntimeStarted):
        server_main()


@pytest.mark.parametrize("kind", [None, *NOT_NAMES])
def test_an_unknown_executor_stops_an_app_started_without_main(monkeypatch, site, kind):
    pytest.importorskip("fastapi")
    from umrs.server import http_sidecar

    class Exited(BaseException):
        pass

    def leave(code: int) -> None:
        raise Exited(code)

    if kind is None:
        monkeypatch.setenv(ENV, BAD)
    else:
        site(f"step_executor:\n  kind: {kind}\n")
    monkeypatch.setattr(http_sidecar, "_build_db_pool", lambda _app: None)
    monkeypatch.setattr(http_sidecar.logging, "shutdown", lambda: None)
    monkeypatch.setattr(http_sidecar.os, "_exit", leave)
    with pytest.raises(Exited, match=str(http_sidecar.REFUSE_TO_START_EXIT_CODE)):
        http_sidecar._create_app_or_refuse()


def test_the_setting_is_the_environments_then_the_site_files(monkeypatch, site):
    assert step_executor_setting() == "inproc"
    site("step_executor:\n  kind: podman\n")
    assert step_executor_setting() == "podman"
    monkeypatch.setenv(ENV, " Slurm ")
    assert step_executor_setting() == "slurm"
    monkeypatch.setenv(ENV, BAD)
    with pytest.raises(StepExecutorNameError, match=BAD):
        step_executor_setting()
