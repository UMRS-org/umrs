"""ADR-139 D-6 (2026-12-31): the job receipt says who started a job and how
far its cancel got.

Before this slice the receipt had neither section, a directly created job
kept an ``approved_by`` its body named, a direct create could hold a plan's
id as its key, and a retry or reproduce left the approval of the first start
on the job. The receipt shows an approver and a plan id only for a job a plan
commit provably started; these tests build such jobs through the real commit
routes and forge the others through the real create routes and straight into
the store. The mark of a restart is the store's (the ``_pg`` file).
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest
from test_job_plans import SPEC
from test_job_plans import _h as job_headers
from test_job_plans import _plan as job_plan
from test_job_plans import server as job_server  # noqa: F401
from test_job_receipt import _client
from test_origin_actor_stamp import _JobStore, submit  # noqa: F401
from test_plan_human_approval import AGENT_HEADERS, _approval, _case, _commit
from test_workflow_plans import _h as workflow_headers
from test_workflow_plans import _plan as workflow_plan
from test_workflow_plans import wf  # noqa: F401
from umrs.api import job_receipt as receipt_api
from umrs.api.jobs import CallerIdentity
from umrs.jobs import cancel_record
from umrs.jobs.models import AttemptStatus, Job, JobAttempt, JobStatus, JobType
from umrs.jobs.store import JobNotFoundError
from umrs.server.job_tracking_handler import DurableJobCommandBackend

SESSION = AGENT_HEADERS["x-r4-session-id"]
PLAN_SHAPED = "plan-" + "0f" * 12
#: What a body may claim and only a plan commit may write.
CLAIMS = {
    "approved_by": "mallory",
    "origin_actor": "user",
    "plan_commit_seal": "ab" * 32,
}
CANCELLED_AT = datetime(2026, 12, 31, 9, 0, tzinfo=timezone.utc)
#: ``spec.origin`` key of the store's restart mark (``fan_out.RESTARTED_AT_KEY``).
RESTARTED_AT_KEY = "restarted_at"
NOTHING = {"actor": None, "session_id": None, "approved_by": None, "plan_id": None}


class _Rows:
    """A store of the given jobs and attempts, without a database."""

    db_pool = None

    def __init__(self, *jobs: Job, attempts: tuple[JobAttempt, ...] = ()) -> None:
        self.jobs = {job.job_id: job for job in jobs}
        self.attempts = list(attempts)

    def get_job(self, job_id: str) -> Job:
        if job_id not in self.jobs:
            raise JobNotFoundError(job_id)
        return self.jobs[job_id]

    def get_attempts_for_job(self, _job_id: str) -> list[JobAttempt]:
        return self.attempts


def _shown(job: Job, *attempts: JobAttempt, store: Any = None) -> dict[str, Any]:
    """The receipt of *job* as the route serves it to its owner."""
    owner = CallerIdentity(user_id=job.user_id, project_id=job.project_id)
    store = store or _Rows(job, attempts=attempts)
    answer = _client(store, owner).get(f"/umrs/jobs/{job.job_id}/receipt")
    assert answer.status_code == 200, answer.text
    return answer.json()


def _notes(body: dict[str, Any], section: str) -> list[str]:
    return [w["reason"] for w in body["warnings"] if w["section"] == section]


def _attribution(job: Job) -> tuple[dict[str, Any], list[str]]:
    body = _shown(job)
    return body["attribution"], _notes(body, "attribution")


def _only_job(store: Any) -> Job:
    (job,) = store.jobs.values()
    return job


def _committed(request, route_kind: str, *, agent: bool) -> tuple[Job, dict]:
    """The job of a plan committed through the real route: an agent's plan a
    person approved, or a person's own."""
    if agent:
        client, store, plan, route, _ = _case(request, route_kind)
        person = job_headers() if route_kind == "job" else workflow_headers()
        answer = _commit(client, route, plan, headers=person, approval=_approval(plan))
    elif route_kind == "job":
        served = request.getfixturevalue("job_server")
        store, plan = served.store, job_plan(served)
        answer = _commit(served.client, "/umrs/jobs/commit", plan, headers=job_headers())
    else:
        client, store, _ = request.getfixturevalue("wf")
        plan = workflow_plan(client)
        route = "/umrs/workflows/relax/commit"
        answer = _commit(client, route, plan, headers=workflow_headers())
    assert answer.status_code == 200, answer.text
    return _only_job(store), plan


def _one_note(notes: list[str], words: str) -> bool:
    return len(notes) == 1 and words in notes[0]


# ── a plan commit ──────────────────────────────────────────────────────────


@pytest.mark.parametrize("route_kind", ["workflow", "job"])
def test_an_approved_agent_plan_names_agent_session_approver_and_plan(request, route_kind):
    job, plan = _committed(request, route_kind, agent=True)
    expected = {
        "actor": "agent",
        "session_id": SESSION,
        "approved_by": "alice",
        "plan_id": plan["plan_id"],
    }
    assert _attribution(job) == (expected, [])


@pytest.mark.parametrize("route_kind", ["workflow", "job"])
def test_a_persons_own_plan_names_a_user_and_no_approver(request, route_kind):
    job, plan = _committed(request, route_kind, agent=False)
    expected = {**NOTHING, "actor": "user", "plan_id": plan["plan_id"]}
    assert _attribution(job) == (expected, [])


def test_the_script_commits_seal_is_read_through_the_receipt_route(job_server):  # noqa: F811
    """End to end on one app: commit, then the owner's receipt."""
    plan = job_plan(job_server, headers={**job_headers(), **AGENT_HEADERS})
    body = {"signed": plan["signed"], "digest": plan["digest"], "approval": _approval(plan)}
    job_id = job_server.client.post(
        "/umrs/jobs/commit", json=body, headers=job_headers()
    ).json()["job_id"]
    answer = job_server.client.get(f"/umrs/jobs/{job_id}/receipt", headers=job_headers())
    shown = answer.json()["attribution"]
    assert (shown["approved_by"], shown["plan_id"]) == ("alice", plan["plan_id"])


@pytest.mark.parametrize("who", [("bob", "proj-a"), ("alice", "proj-b")])
def test_another_users_receipt_stays_a_404(job_server, who):  # noqa: F811
    plan = job_plan(job_server)
    job_id = _commit(
        job_server.client, "/umrs/jobs/commit", plan, headers=job_headers()
    ).json()["job_id"]
    foreign = job_server.client.get(f"/umrs/jobs/{job_id}/receipt", headers=job_headers(*who))
    assert (foreign.status_code, "attribution" in foreign.text) == (404, False)


# ── a direct create cannot name an approver ────────────────────────────────


def _direct(job_server, spec: dict[str, Any], **more: Any):  # noqa: F811
    body = {"project_id": "proj-a", "user_id": "alice", "job_type": "hpc_script"}
    return job_server.client.post(
        "/umrs/jobs", json={**body, "spec": spec, **more}, headers=job_headers()
    )


def test_a_directly_created_job_shows_no_approver_and_no_plan(job_server):  # noqa: F811
    """The body claims an approver, a person as actor, a seal and a session,
    through the real create route."""
    spec = {**SPEC, **CLAIMS, "origin": {"session_id": "sess-forged"}}
    created = _direct(job_server, spec, idempotency_key="my-own-key")
    assert created.status_code == 201, created.text
    job_id = created.json()["job_id"]
    stored = job_server.store.jobs[job_id].spec
    answer = job_server.client.get(f"/umrs/jobs/{job_id}/receipt", headers=job_headers())
    body = answer.json()
    assert [name for name in CLAIMS if name in stored] == []
    assert body["attribution"] == {**NOTHING, "session_id": "sess-forged"}
    assert _notes(body, "attribution") == []


@pytest.mark.parametrize("held", [False, True])
def test_a_direct_create_may_not_key_its_job_like_a_plan(job_server, held):  # noqa: F811
    """With the claims and a key shaped like a plan id: nothing is stored."""
    refused = _direct(
        job_server, {**SPEC, **CLAIMS}, idempotency_key=PLAN_SHAPED, enqueue_immediately=not held
    )
    code = refused.headers.get("x-platform-error-code")
    assert (refused.status_code, code, job_server.store.jobs) == (400, "jobs.bad_request", {})
    assert "plan id" in refused.text


def test_a_plan_keyed_row_that_holds_more_than_the_plan_is_not_adopted(job_server):  # noqa: F811
    """A row made before plan ids were refused as a client's key: the plan's
    spec and one more key, waiting unqueued for the approved commit."""
    plan = job_plan(job_server, headers={**job_headers(), **AGENT_HEADERS})
    squat = _row(JobType.HPC_SCRIPT, {**plan["signed"]["spec"], "more": "x"}, plan["plan_id"])
    squat.project_id, squat.status = "proj-a", JobStatus.PLANNED
    job_server.store.jobs[squat.job_id] = squat
    answer = _commit(
        job_server.client, "/umrs/jobs/commit", plan, headers=job_headers(), approval=_approval(plan)
    )
    code = answer.headers.get("x-platform-error-code")
    assert (answer.status_code, code, squat.status) == (409, "jobs.conflict", JobStatus.PLANNED)


def test_the_create_route_strips_the_claims_of_parent_and_children(submit):  # noqa: F811
    child = {"job_type": "knowledge_verify", "spec": dict(CLAIMS)}
    answer, row = submit(
        {}, job_type="knowledge_verify", spec=dict(CLAIMS), fan_out_jobs=[child]
    )
    assert answer.status_code == 201, answer.text
    specs = [row["parent_spec"], row["children"][0]["spec"]]
    assert [name for spec in specs for name in CLAIMS if name in spec] == []


def _zmq_submit(job_type: str, spec: dict[str, Any], **more: Any) -> tuple[dict, list]:
    store = _JobStore()
    payload = {"project_id": "proj-a", "job_type": job_type, "spec": spec, **more}
    answer = DurableJobCommandBackend(store).submit("alice", json.dumps(payload), is_admin=True)
    return json.loads(answer), store.created


def test_the_zmq_submit_strips_the_claims():
    spec = {"bucket": "b", "s3_key": "k", "project_id": "proj-a", **CLAIMS}
    answer, created = _zmq_submit("data_ingestion", spec)
    assert answer["status"] == "ok", answer
    assert [name for name in CLAIMS if name in created[0]["spec"]] == []


INGEST = {"bucket": "b", "s3_key": "k", "project_id": "proj-a"}


@pytest.mark.parametrize(
    ("job_type", "spec", "why"),
    [("hpc_script", SPEC, "Invalid job_type: hpc_script"), ("data_ingestion", INGEST, "plan id")],
)
def test_the_zmq_submit_takes_no_job_keyed_like_a_plan(job_type, spec, why):
    """A script job is no ZMQ job type at all; any other type's key may not
    look like a plan id."""
    answer, created = _zmq_submit(job_type, dict(spec), idempotency_key=PLAN_SHAPED)
    assert (answer["status"], why in answer["message"], created) == ("error", True, [])


@pytest.mark.parametrize("claimed", ["agent", "user"])
def test_a_claimed_actor_is_removed_from_a_job_type_the_server_does_not_stamp(
    submit,  # noqa: F811
    claimed,
):
    _, row = submit({}, job_type="knowledge_verify", spec={"origin_actor": claimed})
    assert "origin_actor" not in row["spec"]


def test_an_unverified_run_workflow_payload_names_no_approver(wf):  # noqa: F811
    """A ZMQ client's ``_approved_by`` and ``_identity_verified`` are its own
    words: the run it starts shows no approver and no plan."""
    from umrs.server.workflow_registry_handler import _handle_run_workflow

    _client_, store, _ = wf
    payload = {"workflow_name": "relax", "params": {"project_id": "proj-a"}}
    payload = {**payload, "_identity_verified": True, "_approved_by": "mallory"}
    answer = _handle_run_workflow("alice", json.dumps(payload), DurableJobCommandBackend(store))
    assert json.loads(answer)["status"] == "ok", answer
    shown, notes = _attribution(_only_job(store))
    assert (shown["approved_by"], shown["plan_id"], notes) == (None, None, [])


# ── rows the create routes did not clean ───────────────────────────────────


def _row(job_type: JobType, spec: Any, key: str = PLAN_SHAPED) -> Job:
    return Job(
        job_id="job-row000000001",
        project_id="pa",
        user_id="alice",
        job_type=job_type,
        spec=spec,
        idempotency_key=key,
        status=JobStatus.COMPLETED,
    )


def test_a_row_forged_before_the_fix_shows_no_approver():
    """Stored when nothing removed the claims: approver, seal-shaped value,
    session and plan-shaped key are all on the row."""
    spec = {**SPEC, **CLAIMS, "origin": {"session_id": "sess-forged"}}
    shown, notes = _attribution(_row(JobType.HPC_SCRIPT, spec))
    assert shown == {**NOTHING, "session_id": "sess-forged"}
    assert _one_note(notes, "the seal does not verify")


def test_an_approver_on_a_job_no_commit_started_is_not_shown():
    spec = {**SPEC, "approved_by": "mallory"}
    shown, notes = _attribution(_row(JobType.HPC_SCRIPT, spec, key="idem-1"))
    assert (shown, _one_note(notes, "no plan commit started it")) == (NOTHING, True)


@pytest.mark.parametrize("approver", [{}, {"approved_by": "alice"}])
def test_a_plan_keyed_script_row_without_a_seal_always_says_why(approver):
    """Also with no approver stored: a person's plan committed before the
    seal has an unknown actor and plan, and the receipt says so."""
    shown, notes = _attribution(_row(JobType.HPC_SCRIPT, {**SPEC, **approver}))
    assert (shown, _one_note(notes, "before the server sealed commits (2026-12-31)")) == (
        NOTHING,
        True,
    )


def test_a_script_job_committed_before_the_seal_keeps_only_its_agent_marker(request):
    job, _plan = _committed(request, "job", agent=True)
    del job.spec["plan_commit_seal"]
    shown, notes = _attribution(job)
    assert shown == {**NOTHING, "actor": "agent", "session_id": SESSION}
    assert _one_note(notes, "or not by a commit")


def _tampered(job: Job, field: str) -> None:
    """Change one thing the seal covers on the stored row; the seal stays
    the one the commit wrote."""
    changes = {
        "project": lambda: setattr(job, "project_id", "proj-b"),
        "user": lambda: setattr(job, "user_id", "mallory"),
        "plan": lambda: setattr(job, "idempotency_key", PLAN_SHAPED),
        "actor": lambda: job.spec.pop("origin_actor"),
        "session": lambda: job.spec.update(origin={"session_id": "sess-other"}),
        "approver": lambda: job.spec.update(approved_by="mallory"),
        "script": lambda: job.spec.update(script_path="/work/other.sh"),
        "arguments": lambda: job.spec["sbatch_args"].append("--gpus=8"),
        "added": lambda: job.spec.update(more="x"),
    }
    changes[field]()


@pytest.mark.parametrize(
    "field",
    ["project", "user", "plan", "actor", "session", "approver", "script", "arguments", "added"],
)
def test_a_change_of_anything_the_seal_covers_hides_plan_and_approver(request, field):
    job, _plan = _committed(request, "job", agent=True)
    _tampered(job, field)
    shown, notes = _attribution(job)
    assert (shown["approved_by"], shown["plan_id"]) == (None, None)
    assert _one_note(notes, "the seal does not verify")


@pytest.mark.parametrize("agent", [True, False])
def test_a_changed_signing_key_hides_the_plan_and_says_so(request, monkeypatch, agent):
    """Also for a person's own plan, which has no approver to hide."""
    job, _plan = _committed(request, "job", agent=agent)
    monkeypatch.setenv("UMRS_SECRET_KEY", "another-signing-secret-after-rotation")
    shown, notes = _attribution(job)
    assert (shown["approved_by"], shown["plan_id"]) == (None, None)
    assert _one_note(notes, "the server's signing key changed")


def test_only_a_plan_keyed_workflow_run_shows_its_approver():
    """A copy of an approved run's spec under another key (a fork, a chunk)
    was not itself started by the commit."""
    spec = {"workflow_name": "relax", "approved_by": "alice", "origin_actor": "agent"}
    copy, notes = _attribution(_row(JobType.WORKFLOW_RUN, dict(spec), key="idem-1"))
    run, none = _attribution(_row(JobType.WORKFLOW_RUN, dict(spec)))
    assert (copy["approved_by"], copy["plan_id"]) == (None, None)
    assert _one_note(notes, "the approval is on the run it came from")
    assert (run["approved_by"], run["plan_id"], run["actor"], none) == (
        "alice",
        PLAN_SHAPED,
        "agent",
        [],
    )


@pytest.mark.parametrize(
    ("job_type", "stamp", "actor"),
    [
        (JobType.KNOWLEDGE_INGEST, {"origin_actor": "agent"}, "agent"),
        (JobType.KNOWLEDGE_INGEST, {}, "user"),
        (JobType.HPC_SCRIPT, {"origin_actor": "companion"}, "agent"),
        (JobType.HPC_SCRIPT, {}, None),
    ],
)
def test_the_actor_is_the_servers_stamp_or_unknown(job_type, stamp, actor):
    shown, _notes_ = _attribution(_row(job_type, dict(stamp), key="idem-1"))
    assert shown["actor"] == actor


# ── a retry or a reproduce ─────────────────────────────────────────────────
# The mark is written by the store with the requeue (the Postgres file); here
# is what the receipt does with a marked row.


def _restart(job: Job) -> None:
    origin = dict(job.spec.get("origin") or {})
    job.spec["origin"] = {**origin, RESTARTED_AT_KEY: "2026-12-31T10:00:00+00:00"}


@pytest.mark.parametrize("route_kind", ["workflow", "job"])
def test_a_restarted_job_shows_no_approver_and_says_why(request, route_kind):
    job, plan = _committed(request, route_kind, agent=True)
    _restart(job)
    shown, notes = _attribution(job)
    expected = {**NOTHING, "actor": "agent", "session_id": SESSION, "plan_id": plan["plan_id"]}
    assert (shown, _one_note(notes, "by a retry or a reproduce after its approval")) == (
        expected,
        True,
    )


def test_a_restarted_job_without_an_approval_has_nothing_withheld(request):
    job, plan = _committed(request, "job", agent=False)
    _restart(job)
    assert _attribution(job) == ({**NOTHING, "actor": "user", "plan_id": plan["plan_id"]}, [])


# ── a section that cannot be read ──────────────────────────────────────────


def test_a_spec_that_is_no_object_still_gives_a_receipt():
    body = _shown(_row(JobType.HPC_SCRIPT, [["approved_by", "mallory"]]))
    assert (body["attribution"], body["execution_id"]) == (NOTHING, None)


def test_an_attribution_that_cannot_be_read_is_empty_and_named(monkeypatch):
    def broken(_job: Job) -> None:
        raise KeyError("origin")

    monkeypatch.setattr(receipt_api, "_commit_proof", broken)
    body = _shown(_row(JobType.WORKFLOW_RUN, {"approved_by": "alice"}))
    assert (body["attribution"], _notes(body, "attribution")) == (NOTHING, ["KeyError"])


class _NoAttempts(_Rows):
    def get_attempts_for_job(self, _job_id: str) -> list[JobAttempt]:
        raise RuntimeError("attempts unreadable")


def _naive_job() -> Job:
    job = _cancelled_job()
    job.last_state_change_at = CANCELLED_AT.replace(tzinfo=None)
    return job


def _unnumbered() -> tuple[JobAttempt, JobAttempt]:
    first = _ended({"cancel": _record("cancelled")})
    first.attempt_no = None
    return first, _ended({})


def test_unreadable_attempts_cost_only_the_cancellation():
    job = _cancelled_job()
    body = _shown(job, store=_NoAttempts(job))
    assert (body["cancellation"], _notes(body, "cancellation")) == (None, ["RuntimeError"])


@pytest.mark.parametrize(
    ("job", "attempts"),
    [
        (_naive_job, lambda: (_ended({"cancel": _record("cancelled")}),)),
        (lambda: _cancelled_job(), _unnumbered),
    ],
    ids=["naive-and-aware-times", "an-attempt-without-a-number"],
)
def test_attempts_that_cannot_be_compared_cost_only_the_cancellation(job, attempts):
    body = _shown(job(), *attempts())
    assert (body["cancellation"], _notes(body, "cancellation")) == (None, ["TypeError"])


# ── cancellation ───────────────────────────────────────────────────────────


def _cancelled_job() -> Job:
    job = _row(JobType.HPC_SCRIPT, dict(SPEC), key="idem-1")
    job.status, job.last_state_change_at = JobStatus.CANCELLED, CANCELLED_AT
    return job


def _ended(metrics: dict[str, Any], *, before: bool = False) -> JobAttempt:
    """The attempt the cancel ended; *before*: one that ended earlier."""
    ended_at = CANCELLED_AT - timedelta(hours=1) if before else CANCELLED_AT
    return JobAttempt(
        attempt_id="att-1",
        job_id="job-row000000001",
        attempt_no=1,
        backend="hpc_script",
        status=AttemptStatus.FAILED,
        ended_at=ended_at,
        exit_reason="cancelled: user_cancelled",
        metrics=metrics,
    )


def _record(state: str) -> dict[str, Any]:
    """A stored record in *state*, made by the module that writes them."""
    who = cancel_record.Requester("root", "agent", "wrong input")
    record = cancel_record.opened(who, requested_at=CANCELLED_AT, scheduler_job_id="4711")
    if state != cancel_record.REQUESTED:
        record = cancel_record.advance(record, acknowledged=True, at=CANCELLED_AT)
    if state == cancel_record.CANCELLED:
        record = cancel_record.advance(record, witness="CANCELLED", at=CANCELLED_AT)
    return record


@pytest.mark.parametrize("state", cancel_record.STATES)
def test_a_cancelled_job_shows_its_stored_record(state):
    record = _record(state)
    body = _shown(_cancelled_job(), _ended({cancel_record.CANCEL_KEY: record}))
    assert (record["state"], body["cancellation"]) == (state, record)
    assert _notes(body, "cancellation") == []


def test_the_state_is_the_stored_one_not_read_from_a_time():
    """A scheduler that reports another end leaves a confirmation time and a
    witness on a record that is still only acknowledged."""
    record = cancel_record.advance(
        _record(cancel_record.ACKNOWLEDGED), witness="COMPLETED", at=CANCELLED_AT
    )
    shown = _shown(_cancelled_job(), _ended({cancel_record.CANCEL_KEY: record}))["cancellation"]
    stored = (cancel_record.ACKNOWLEDGED, "COMPLETED", record["confirmed_at"])
    assert (shown["state"], shown["witness"], shown["confirmed_at"]) == stored


def _listed_metrics() -> JobAttempt:
    attempt = _ended({})
    attempt.metrics = ["cancel"]
    return attempt


@pytest.mark.parametrize(
    "attempts",
    [
        (),
        (_ended({}),),
        (_ended({"cancel": _record("cancelled")}, before=True),),
        (_ended({"cancel": {}}),),
        (_ended({"cancel": ["cancelled"]}),),
        (_listed_metrics(),),
    ],
    ids=["no-attempt", "no-record", "an-earlier-cancel", "empty", "a-list", "listed-metrics"],
)
def test_a_cancelled_job_without_a_record_shows_null_and_says_so(attempts):
    body = _shown(_cancelled_job(), *attempts)
    said = ["no cancel record is stored on the attempt this cancel ended"]
    assert (body["cancellation"], _notes(body, "cancellation")) == (None, said)


@pytest.mark.parametrize("state", [7, None, "done-and-dusted", {"state": "cancelled"}])
def test_a_record_without_a_known_state_is_not_shown(state):
    record = {**_record("cancelled"), "state": state}
    body = _shown(_cancelled_job(), _ended({"cancel": record}))
    assert body["cancellation"] is None
    assert _one_note(_notes(body, "cancellation"), "names no known state")


def test_a_job_that_was_not_cancelled_has_no_cancellation():
    job = _row(JobType.HPC_SCRIPT, dict(SPEC), key="idem-1")
    body = _shown(job, _ended({cancel_record.CANCEL_KEY: _record("cancelled")}))
    assert (body["cancellation"], _notes(body, "cancellation")) == (None, [])


# ── nothing of the cluster leaks ───────────────────────────────────────────

FORBIDDEN = ("login07.cluster.example", "gpu-node-0042", "alice_hpc", "tok-9f8e7d6c5b4a")
FORBIDDEN_KEYS = {"host", "hostname", "login", "node", "nodelist", "path", "token"}


def _keys(value: Any) -> set[str]:
    if isinstance(value, dict):
        return set(value).union(*map(_keys, value.values()))
    if isinstance(value, list):
        return set().union(*map(_keys, value))
    return set()


def _leaks(body: dict[str, Any]) -> tuple[list[str], set[str]]:
    text = json.dumps(body)
    return [word for word in FORBIDDEN if word in text], _keys(body) & FORBIDDEN_KEYS


def test_only_text_of_a_cancel_record_is_served_and_the_rest_is_named():
    """A witness and a scheduler id that are not text hold what no reader
    was meant to see; the rest of the record is still shown."""
    host, node, _login, _token = FORBIDDEN
    record = {**_record("cancelled"), "witness": {"host": host}, "scheduler_job_id": [node]}
    body = _shown(_cancelled_job(), _ended({"cancel": record}))
    shown = body["cancellation"]
    assert (shown["state"], shown["witness"], shown["scheduler_job_id"]) == ("cancelled", None, None)
    assert _notes(body, "cancellation") == ["not text, shown as null: scheduler_job_id, witness"]
    assert _leaks(body) == ([], set())


def test_a_cancel_reason_is_cut_at_500_characters():
    record = {**_record("cancelled"), "reason": "r" * 500 + " on " + FORBIDDEN[0]}
    body = _shown(_cancelled_job(), _ended({"cancel": record}))
    assert (body["cancellation"]["reason"], _leaks(body)) == ("r" * 500, ([], set()))


def test_a_forged_approver_does_not_reach_the_receipt():
    """On a row no commit started, and on one whose seal does not verify."""
    login = FORBIDDEN[2]
    unkeyed = _row(JobType.HPC_SCRIPT, {**SPEC, "approved_by": login}, key="idem-1")
    keyed = _row(JobType.HPC_SCRIPT, {**SPEC, **CLAIMS, "approved_by": login})
    assert [_leaks(_shown(job)) for job in (unkeyed, keyed)] == [([], set())] * 2


def test_the_receipt_serves_no_host_login_or_token():
    """The job and its attempt hold all of them, where the receipt's new
    sections do not read: the receipt still shows the approver and the
    record."""
    host, node, login, token = FORBIDDEN
    spec = {"approved_by": "alice", "login": login, "host": host, "token": token, "nodelist": node}
    job = _row(JobType.WORKFLOW_RUN, spec)
    job.status, job.last_state_change_at = JobStatus.CANCELLED, CANCELLED_AT
    metrics = {"cancel": _record("cancelled"), "host": host, "nodelist": node, "login": login}
    attempt = _ended(metrics)
    attempt.backend_ref, attempt.status_detail = f"{login}@{host}:4711", f"on {node}"
    body = _shown(job, attempt)
    assert _leaks(body) == ([], set())
    assert (body["attribution"]["approved_by"], body["cancellation"]["state"]) == (
        "alice",
        "cancelled",
    )
