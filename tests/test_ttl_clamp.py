"""WP-16 round 2: TTL<=0 is rejected at core request-model boundaries.

The gateway generation-layer integration cases live in ``gateway/tests``.
"""

from __future__ import annotations

import pytest

# -- umrs request-model boundaries (422) -------------------------------------


def test_workload_identity_issue_request_ttl_422():
    from pydantic import ValidationError
    from umrs.jobs.workload_identity import IssueRequest

    base = {"job_id": "j", "step_name": "s", "scope": "x"}
    with pytest.raises(ValidationError):
        IssueRequest(**base, ttl_seconds=0)
    with pytest.raises(ValidationError):
        IssueRequest(**base, ttl_seconds=-5)
    ok = IssueRequest(**base)  # default 900
    assert ok.ttl_seconds == 900


def test_trace_request_ttl_422():
    from pydantic import ValidationError
    from umrs.api.traces import TraceCreateRequest

    fields = {
        "job_id": "j",
        "step_name": "n",
        "step_type": "generic",
        "inputs": None,
        "model_ref": None,
    }
    with pytest.raises(ValidationError):
        TraceCreateRequest(**fields, ttl_seconds=0)
    with pytest.raises(ValidationError):
        TraceCreateRequest(**fields, ttl_seconds=-900)
    assert TraceCreateRequest(**fields).ttl_seconds is None
