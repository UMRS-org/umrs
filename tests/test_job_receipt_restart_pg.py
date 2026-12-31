"""An approval covers a job's first start (ADR-139 D-6). Every explicit
requeue through ``JobStore.retry_job`` marks the approved rows it requeues,
in the requeue's own transaction, and the receipt then shows no approver.
On a real PostgreSQL (skipped without one).

Before this slice nothing was written: a retried or reproduced job kept
showing the approval of its first start.
"""

from __future__ import annotations

import psycopg2
import pytest
import test_fan_out
from test_job_plans import SPEC, _site
from test_job_receipt import _client
from umrs.api import job_receipt as receipt_api
from umrs.api.jobs import CallerIdentity
from umrs.jobs import fan_out
from umrs.jobs.models import JobStatus, JobType
from umrs.shared import hpc_user_work_access as access

pytestmark = test_fan_out.pytestmark
database_url = test_fan_out.database_url
pool = test_fan_out.pool
store = test_fan_out.store

PLAN_ID = "plan-" + "0f" * 12
#: ``spec.origin`` key of the restart mark (``fan_out.RESTARTED_AT_KEY``).
RESTARTED_AT_KEY = "restarted_at"
ALICE = CallerIdentity(user_id="alice", project_id="proj-a")
ROOT = CallerIdentity(user_id="root", project_id="ops", is_admin=True)


@pytest.fixture(autouse=True)
def _signing_key(monkeypatch):
    monkeypatch.setenv("UMRS_SECRET_KEY", "restart-test-signing-secret")


def _failed(store, spec: dict, key: str | None = None) -> str:
    """A script job of alice's that ran once and failed."""
    job_id = store.create_job(
        project_id="proj-a",
        user_id="alice",
        job_type=JobType.HPC_SCRIPT,
        spec=spec,
        idempotency_key=key,
        max_attempts=1,
    )
    store.enqueue_job(job_id)
    assert test_fan_out._fail(store, job_id) is False  # no try left: FAILED
    return job_id


def _approved(store) -> str:
    """The row an approved agent plan's commit stores, then failed."""
    from umrs.api.job_plans import commit_seal

    spec = {**SPEC, "origin_actor": "agent", "approved_by": "alice"}
    spec["origin"] = {"session_id": "sess-approval"}
    spec["plan_commit_seal"] = commit_seal("proj-a", "alice", PLAN_ID, spec)
    return _failed(store, spec, PLAN_ID)


def _approval(store, job_id: str) -> tuple[str | None, str | None, list[str]]:
    """What the receipt shows of the approval: approver, plan, the notes."""
    receipt = receipt_api.build_receipt(store, store.get_job(job_id))
    notes = [w.reason for w in receipt.warnings if w.section == "attribution"]
    return receipt.attribution.approved_by, receipt.attribution.plan_id, notes


def _origin(store, job_id: str) -> dict:
    return store.get_job(job_id).spec.get("origin") or {}


def test_the_seal_verifies_on_a_row_read_back_from_the_database(store):
    assert _approval(store, _approved(store)) == ("alice", PLAN_ID, [])


def test_a_retry_marks_the_approved_job_and_keeps_its_session(store):
    job_id = _approved(store)
    store.retry_job(job_id)
    origin = _origin(store, job_id)
    approver, plan_id, notes = _approval(store, job_id)
    assert (sorted(origin), origin["session_id"]) == (
        [RESTARTED_AT_KEY, "session_id"],
        "sess-approval",
    )
    assert (approver, plan_id, len(notes)) == (None, PLAN_ID, 1)
    assert "by a retry or a reproduce after its approval" in notes[0]


def test_a_retry_writes_nothing_on_a_job_without_an_approval(store):
    spec = {**SPEC, "origin": {"session_id": "sess-own"}}
    job_id = _failed(store, spec)
    store.retry_job(job_id)
    assert store.get_job(job_id).spec == spec


@pytest.mark.parametrize("origin", [None, ["not", "an", "object"]])
def test_the_mark_makes_an_origin_where_there_is_no_object(store, origin):
    spec = {**SPEC, "approved_by": "alice"}
    if origin is not None:
        spec["origin"] = origin
    job_id = _failed(store, spec)
    store.retry_job(job_id)
    assert list(_origin(store, job_id)) == [RESTARTED_AT_KEY]


@pytest.mark.parametrize("whom", ["parent", "dependency"])
def test_a_family_retry_marks_every_approved_row_it_requeues(store, whom):
    """``c`` waits for ``a``: a retry of the parent or of ``a`` requeues
    both. ``b`` completed and is not requeued."""
    parent, ids = test_fan_out._graph(
        store, {"a": [], "b": [], "c": ["a"]}, spec={"approved_by": "alice"}
    )
    test_fan_out._succeed(store, ids["b"])
    test_fan_out._fail(store, ids["a"])
    store.retry_job(parent if whom == "parent" else ids["a"])
    marked = {name: RESTARTED_AT_KEY in _origin(store, ids[name]) for name in ids}
    assert marked == {"a": True, "b": False, "c": True}
    assert "origin" not in store.get_job(parent).spec  # it carries no approval


def test_a_mark_that_cannot_be_written_fails_the_requeue_with_it(store, monkeypatch):
    job_id = _approved(store)
    broken = "UPDATE no_such_table SET x = %s, y = %s, z = %s"
    monkeypatch.setattr(fan_out, "_MARK_RESTARTED_SQL", broken)
    with pytest.raises(psycopg2.Error):
        store.retry_job(job_id)
    job = store.get_job(job_id)
    assert (job.status, RESTARTED_AT_KEY in _origin(store, job_id)) == (JobStatus.FAILED, False)
    assert _approval(store, job_id) == ("alice", PLAN_ID, [])


@pytest.mark.parametrize(
    ("route", "caller"), [("retry", ROOT), ("reproduce", ALICE)], ids=["admin-retry", "reproduce"]
)
def test_both_routes_hide_the_approver_of_the_job_they_start_again(
    store, monkeypatch, route, caller
):
    monkeypatch.setattr(access, "current_site", _site)
    monkeypatch.setattr(access, "user_is_admin", lambda _user: False)
    job_id = _approved(store)
    answer = _client(store, caller).post(f"/umrs/jobs/{job_id}/{route}")
    shown = _client(store, ALICE).get(f"/umrs/jobs/{job_id}/receipt").json()
    assert (answer.status_code, store.get_job(job_id).status) == (200, JobStatus.QUEUED), answer.text
    assert (shown["attribution"]["approved_by"], shown["attribution"]["plan_id"]) == (None, PLAN_ID)
