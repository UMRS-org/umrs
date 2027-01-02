"""Relay planning accounts for an endpoint's own serving-window expiry."""

from datetime import datetime, timedelta

import pytest
from umrs.orchestrator.endpoint_registry import EndpointStatus, RegisteredEndpoint
from umrs.orchestrator.endpoint_relay import KeepAlivePolicy, plan_relay

NOW = datetime(2027, 1, 2, 12, 0, 0)
WALLTIME_SEC = 23 * 3600
POLICY = KeepAlivePolicy(
    model="fixture/service",
    project_id="default",
    service=True,
    replicas=1,
)


def _endpoint(expires_at):
    return RegisteredEndpoint(
        project_id="default",
        model="fixture/service",
        job_id="job-1",
        host="127.0.0.1",
        port=8000,
        status=EndpointStatus.READY,
        created_at=NOW - timedelta(hours=1),
        ready_at=NOW - timedelta(hours=1),
        expires_at=expires_at,
    )


def test_window_ending_before_walltime_gets_a_successor() -> None:
    endpoint = _endpoint(NOW + timedelta(hours=1))

    actions = plan_relay(POLICY, [endpoint], walltime_sec=WALLTIME_SEC, now=NOW)

    assert [(action.action, action.job_id) for action in actions] == [("provision", None)]


@pytest.mark.parametrize("expires_at", [None, 0])
def test_no_window_keeps_walltime_only_planning(expires_at) -> None:
    endpoint = _endpoint(expires_at)

    assert plan_relay(POLICY, [endpoint], walltime_sec=WALLTIME_SEC, now=NOW) == []
