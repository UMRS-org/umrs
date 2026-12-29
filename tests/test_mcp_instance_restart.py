"""D-22: only a project-scoped terminal MCP instance can be requeued."""

from __future__ import annotations

import copy
import uuid

import pytest
from _mcp_instance_fakes import FakeJobStore
from umrs.jobs.models import AttemptStatus, JobStatus, JobType
from umrs.jobs.store import InvalidTransitionError
from umrs.mcp import instances


def _running(store: FakeJobStore, project: str = "proj-a") -> tuple[str, str]:
    job = store.add(project, user="alice")
    return job.job_id, job.active_attempt_id


def _finish(store: FakeJobStore, job_id: str, status: JobStatus) -> None:
    job = store.get_job(job_id)
    job.status = status
    old_attempt = store.get_attempt(job.active_attempt_id)
    old_attempt.status = AttemptStatus.FAILED


def _assert_requeued_instance(
    store: FakeJobStore, restarted: instances.Instance, job_id: str
) -> None:
    assert isinstance(restarted, instances.Instance)
    assert (restarted.instance_id, restarted.state, restarted.attempt) == (
        job_id,
        "starting",
        None,
    )
    assert store.get_job(job_id).status == JobStatus.QUEUED
    assert restarted.public()["instance_id"] == job_id
    assert store.retried == [job_id]


def _assert_terminal_restart(terminal: JobStatus) -> None:
    store = FakeJobStore()
    job_id, old_attempt_id = _running(store)
    _finish(store, job_id, terminal)
    before = store.get_job(job_id)
    durable_spec = copy.deepcopy(before.spec)

    restarted = instances.restart_instance(store, "proj-a", job_id)

    _assert_requeued_instance(store, restarted, job_id)
    assert before.project_id == "proj-a" and before.user_id == "alice"
    assert before.spec == durable_spec
    assert store.get_attempt(old_attempt_id).metrics["not_counted"] == "retried"

    # The existing scheduler path, not restart_instance, creates attempt 2.
    new_attempt_id = store.create_attempt(job_id, "podman")
    assert new_attempt_id != old_attempt_id
    assert store.get_attempt(new_attempt_id).attempt_no == 2
    assert before.active_attempt_id == new_attempt_id


def _assert_active_refused() -> None:
    store = FakeJobStore()
    job_id, attempt_id = _running(store)
    with pytest.raises(instances.InstanceRestartPending):
        instances.restart_instance(store, "proj-a", job_id)
    assert store.retried == [] and store.cancelled == []
    assert store.get_job(job_id).status == JobStatus.RUNNING
    assert store.get_job(job_id).active_attempt_id == attempt_id


def _assert_retry_race_refused() -> None:
    store = FakeJobStore()
    job_id, _ = _running(store)
    _finish(store, job_id, JobStatus.FAILED)

    def concurrent_retry(job_id: str) -> None:
        store.get_job(job_id).status = JobStatus.QUEUED
        raise InvalidTransitionError(job_id)

    store.retry_job = concurrent_retry
    with pytest.raises(instances.InstanceRestartPending, match="^restart_pending$"):
        instances.restart_instance(store, "proj-a", job_id)
    assert store.cancelled == []


def _assert_cross_project_refused() -> None:
    store = FakeJobStore()
    job_id, _ = _running(store)
    _finish(store, job_id, JobStatus.FAILED)
    with pytest.raises(instances.InstanceNotFound):
        instances.restart_instance(store, "proj-b", job_id)
    assert store.retried == []
    assert store.get_job(job_id).status == JobStatus.FAILED


def _assert_not_found_refused() -> None:
    store = FakeJobStore()
    wrong_site = store.add("proj-a", venue="another-site", port=None).job_id
    non_mcp = store.add(
        "proj-a", job_type=JobType.SOURCE_IMPORT, port=None
    ).job_id
    for refused_id in (str(uuid.uuid4()), wrong_site, non_mcp):
        with pytest.raises(instances.InstanceNotFound):
            instances.restart_instance(store, "proj-a", refused_id)
    assert store.retried == []


def test_restart_requeues_only_terminal_project_instance() -> None:
    for terminal in (JobStatus.FAILED, JobStatus.CANCELLED):
        _assert_terminal_restart(terminal)
    _assert_active_refused()
    _assert_retry_race_refused()
    _assert_cross_project_refused()
    _assert_not_found_refused()
