"""No stored host name reaches a client through attempt metrics (ADR-139 D-6).

Manifests written before 2026-12-30 hold the UMRS server's host name under
``metrics["manifest"]["environment"]["hostname"]``. The rows stay as they
are, so each response that carries attempt metrics must leave it out.
"""

from __future__ import annotations

from umrs.api import jobs as jobs_api
from umrs.api import web_dashboard
from umrs.jobs.models import AttemptStatus, JobAttempt

HOST = "gpu-front-01"
SERVED = {
    "manifest": {"pipeline_name": "wf", "environment": {"python_version": "3.11"}},
    "slurm_job_id": "7",
}


def _old_attempt() -> JobAttempt:
    stored = {
        "manifest": {
            "pipeline_name": "wf",
            "environment": {"python_version": "3.11", "hostname": HOST},
        },
        "slurm_job_id": "7",
    }
    return JobAttempt(
        attempt_id="att-1",
        job_id="job-1",
        attempt_no=1,
        backend="workflow_run",
        status=AttemptStatus.SUCCEEDED,
        metrics=stored,
    )


class _Store:
    def __init__(self, attempt: JobAttempt) -> None:
        self.attempt = attempt

    def get_attempts_for_job(self, _job_id: str) -> list[JobAttempt]:
        return [self.attempt]


def test_the_attempt_response_leaves_the_host_name_out() -> None:
    attempt = _old_attempt()
    response = jobs_api._attempt_to_response(attempt)
    assert (response.metrics, HOST in response.model_dump_json()) == (SERVED, False)
    # The stored record itself is not rewritten by a read.
    assert attempt.metrics["manifest"]["environment"]["hostname"] == HOST


def test_the_dashboard_attempts_leave_the_host_name_out() -> None:
    job = type("Job", (), {"job_id": "job-1", "active_attempt_id": "att-1"})()
    [shown] = web_dashboard._attempt_dicts(_Store(_old_attempt()), job)
    assert (shown["metrics"], HOST in repr(shown)) == (SERVED, False)


def test_the_job_command_surface_leaves_the_host_name_out():
    """The ZMQ job commands serialize attempts on their own path."""
    from types import SimpleNamespace

    from umrs.server.job_tracking_handler import _serialize_attempt

    stored = {"manifest": {"environment": {"hostname": "front-1", "python": "3.11"}}}
    attempt = SimpleNamespace(to_dict=lambda: {"attempt_id": "a", "metrics": stored})

    assert _serialize_attempt(attempt)["metrics"] == {
        "manifest": {"environment": {"python": "3.11"}}
    }

