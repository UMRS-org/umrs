"""ADR-105 D-4 / D-66 (UMRS half): plan -> commit for script jobs.

- ``POST /umrs/jobs/plan`` resolves and signs an ``hpc_script`` job and
  writes nothing; ``POST /umrs/jobs/commit`` verifies, resolves and checks
  again, and starts one job however often it is repeated.
- A workflow plan never commits as a job plan, nor the other way round.
- An ``auto`` commit needs a threshold and arguments that bound the job.
- ``require_plan`` refuses a script job through ``POST /umrs/jobs`` (also as
  a fan-out child) and through reproduce; other projects see no change.

The Postgres cases run against ``UMRS_TEST_DB_URL``.
"""

from __future__ import annotations

import threading
import uuid
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from umrs import workflow_plans
from umrs.api import job_plans
from umrs.api import jobs as jobs_api
from umrs.hpc_accounts import usage_ledger
from umrs.jobs.hpc_ledger import script_estimate_complete
from umrs.jobs.models import Job, JobStatus, JobType
from umrs.jobs.script_quote import estimate_bounds_job, quote_script
from umrs.jobs.store import DuplicateJobError, InvalidTransitionError, JobStore
from umrs.orchestrator.site_config import HpcAccessConfig, ServiceAccountAccess
from umrs.shared import hpc_user_work_access as access

from umrs_protocol.handshake_hmac import sign_claims

SECRET = "job-plan-test-handshake"
CODE = "x-platform-error-code"
ARGS = ["--time=02:00:00", "--gpus=2", "--partition=gpu", "--account=lab"]
SPEC = {"script_path": "/work/run.sh", "sbatch_args": ARGS}


# ── fakes ─────────────────────────────────────────────────────────────────


class _Pool:
    """``project_budgets`` policy rows by project; every other read is a 0."""

    def __init__(self) -> None:
        self.policies: dict[str, tuple] = {}
        self.broken = False
        self._row: Any = None

    def getconn(self) -> _Pool:
        if self.broken:
            raise RuntimeError("database is down")
        return self

    def putconn(self, _conn: Any) -> None:
        return None

    def cursor(self) -> _Pool:
        return self

    def __enter__(self) -> _Pool:
        return self

    def __exit__(self, *_exc: Any) -> None:
        return None

    def execute(self, sql: str, params: tuple) -> None:
        self._row = self.policies.get(params[0]) if "project_budgets" in sql else (0,)

    def fetchone(self) -> Any:
        return self._row


class _Store:
    """The real store's key uniqueness and PLANNED -> QUEUED rule."""

    site_name = "site-a"

    def __init__(self) -> None:
        self.jobs: dict[str, Job] = {}
        self.db_pool = _Pool()
        self.retried: list[str] = []

    def get_job_by_idempotency_key(self, project_id: str, key: str) -> Job | None:
        found = (j for j in self.jobs.values() if j.project_id == project_id)
        return next((j for j in found if j.idempotency_key == key), None)

    def create_job(self, **row: Any) -> str:
        job_id = f"job-{len(self.jobs) + 1:03d}"
        key = row.pop("idempotency_key", None) or f"idem-{job_id}"
        twin = self.get_job_by_idempotency_key(row["project_id"], key)
        if twin is not None:
            raise DuplicateJobError(twin.job_id)
        attempts = row.pop("max_attempts")
        self.jobs[job_id] = Job(
            job_id=job_id, idempotency_key=key, desired_max_attempts=attempts, **row
        )
        return job_id

    def create_fan_out_graph(self, **_row: Any) -> str:
        return "job-parent"

    def enqueue_job(self, job_id: str) -> None:
        if self.jobs[job_id].status != JobStatus.PLANNED:
            raise InvalidTransitionError(job_id)
        self.jobs[job_id].status = JobStatus.QUEUED

    def get_job(self, job_id: str) -> Job:
        return self.jobs[job_id]

    def get_jobs_batch(self, job_ids: list[str]) -> dict[str, Job]:
        return {i: self.jobs[i] for i in job_ids if i in self.jobs}

    def get_latest_attempt_manifest(self, _job_id: str) -> None:
        return None

    def retry_job(self, job_id: str) -> None:
        self.retried.append(job_id)


def _site(name: str = "site-a") -> SimpleNamespace:
    """A site that admits projects ``proj-a`` and ``proj-b``."""
    service = ServiceAccountAccess(
        login="operator", personal=False, allowed_projects=["proj-a", "proj-b"]
    )
    hpc = HpcAccessConfig(
        modes_allowed=["service_account"],
        default_mode="service_account",
        service_account=service,
    )
    return SimpleNamespace(
        name=name,
        extra={"ssh_user": "operator"},
        scheduler=SimpleNamespace(hpc_access=hpc, partition="gpu"),
        partition_profiles={"gpu": SimpleNamespace(exclusive=False, gpus=4, gres="")},
    )


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setenv("UMRS_AUTH_MODE", "strict")
    monkeypatch.setenv("UMRS_HANDSHAKE_HMAC_SECRET", SECRET)
    monkeypatch.setenv("UMRS_SECRET_KEY", "job-plan-signing-secret")
    monkeypatch.setattr(access, "current_site", _site)
    monkeypatch.setattr(access, "user_is_admin", lambda _user: False)
    ledger = usage_ledger.InMemoryUsageLedger()
    monkeypatch.setattr(usage_ledger, "get_usage_ledger", lambda: ledger)
    app = FastAPI()
    app.include_router(jobs_api.router)
    served = SimpleNamespace(client=TestClient(app), app=app, store=_Store(), ledger=ledger)
    app.dependency_overrides[jobs_api.get_job_store] = lambda: served.store
    return served


def _h(user: str = "alice", project: str = "proj-a") -> dict[str, str]:
    return {
        "X-User-ID": user,
        "X-Verified-Project-ID": project,
        "X-Verified-Is-Admin": "false",
        "X-Verified-HMAC": sign_claims(SECRET, user, project, False),
    }


def _plan_answer(server, spec: dict | None = None, **options: Any):
    headers = options.pop("headers", _h())
    body = {"spec": spec or SPEC, **options}
    return server.client.post("/umrs/jobs/plan", json=body, headers=headers)


def _plan(server, spec: dict | None = None, **options: Any) -> dict[str, Any]:
    answer = _plan_answer(server, spec, **options)
    assert answer.status_code == 200, answer.text
    return answer.json()


def _commit(server, plan: dict, *, auto: bool = False, headers: dict | None = None):
    body = {"signed": plan["signed"], "digest": plan["digest"], "auto": auto}
    return server.client.post("/umrs/jobs/commit", json=body, headers=headers or _h())


def _refused(answer, status: int, code: str) -> str:
    assert (answer.status_code, answer.headers.get(CODE)) == (status, code), answer.text
    return answer.text


# ── plan ──────────────────────────────────────────────────────────────────


def test_a_plan_signs_the_job_and_writes_nothing(server):
    plan = _plan(server)
    signed = plan["signed"]
    assert plan["plan_id"] == "plan-" + plan["digest"][:24]
    assert signed["expires_at"] == plan["expires_at"]
    assert signed["spec"] == SPEC == plan["spec"]
    assert (signed["user_id"], signed["project_id"]) == ("alice", "proj-a")
    assert server.store.jobs == {}


def test_a_plan_quotes_every_attempt(server):
    plan = _plan(server, max_attempts=3)
    quoted = {
        "site": "site-a",
        "lane": "hpc_script",
        "partition": "gpu",
        "account": "lab",
        "gpus": 2,
        "attempt_seconds": 7200,
        "max_wall_seconds": 21600,
        "max_gpu_hours": 12.0,
        "estimate_complete": True,
    }
    assert quoted.items() <= plan.items()
    assert quoted.items() <= plan["signed"].items()
    assert set(plan["quota"]) == {"active_units", "max_units"}


def test_a_plan_needs_a_signed_caller(server):
    headers = {**_h(), "X-Verified-HMAC": "0" * 64}
    _refused(_plan_answer(server, headers=headers), 401, "auth.gateway_signature_rejected")


def test_a_project_the_site_does_not_admit_gets_no_plan(server):
    answer = _plan_answer(server, headers=_h(project="proj-x"))
    _refused(answer, 403, "hpcaccess.project_not_allowed")


@pytest.mark.parametrize(
    "body",
    [
        {"spec": {**SPEC, "venue": "cluster:site-b"}},
        {"spec": SPEC, "job_type": "cleanup"},
        {"spec": SPEC, "max_attempts": 0},
    ],
)
def test_a_plan_takes_no_other_field_or_kind(server, body):
    answer = server.client.post("/umrs/jobs/plan", json=body, headers=_h())
    assert answer.status_code == 422


@pytest.mark.parametrize(
    "spec",
    [
        {"script_path": "  "},
        {"script_path": "/x", "sbatch_args": [" "]},
        {"script_path": "/x", "sbatch_args": ["--time=1", "--gpus=" + "9" * 400]},
    ],
)
def test_a_spec_that_cannot_run_is_a_bad_request(server, spec):
    _refused(_plan_answer(server, spec), 400, "jobs.bad_request")


# ── commit ────────────────────────────────────────────────────────────────


def test_a_commit_queues_the_planned_job(server):
    plan = _plan(server, max_attempts=2, priority=5, restart_policy="never")
    answer = _commit(server, plan)
    assert answer.status_code == 200, answer.text
    body = answer.json()
    assert (body["status"], body["existing_job"]) == ("queued", False)
    job = server.store.jobs[body["job_id"]]
    # The commit adds its seal (ADR-139 D-6); the rest is the planned spec.
    sealed = {**SPEC, "plan_commit_seal": job.spec.get("plan_commit_seal")}
    assert (job.job_type, job.spec) == (JobType.HPC_SCRIPT, sealed)
    assert job.idempotency_key == plan["plan_id"] == body["plan_id"]
    assert (job.project_id, job.user_id) == ("proj-a", "alice")
    assert (job.priority, job.desired_max_attempts) == (5, 2)
    assert job.restart_policy.value == "never"


def test_a_repeated_commit_starts_one_job(server):
    plan = _plan(server)
    first, second = _commit(server, plan).json(), _commit(server, plan).json()
    assert first["job_id"] == second["job_id"] and second["existing_job"] is True
    assert len(server.store.jobs) == 1


def test_a_repeat_is_answered_when_the_first_used_the_budget(server, monkeypatch):
    plan = _plan(server)
    first = _commit(server, plan).json()
    monkeypatch.setattr(server.ledger, "max_gpu_hours", lambda _project: 1.0)
    assert _commit(server, plan).json()["job_id"] == first["job_id"]


def _quote_otherwise(monkeypatch) -> None:
    """The server now computes another amount, as after an upgrade."""
    quote = job_plans._quote
    monkeypatch.setattr(
        job_plans, "_quote", lambda *args: {**quote(*args), "gpus": 99}
    )


def test_a_repeat_after_the_quote_changed_answers_the_started_job(server, monkeypatch):
    """Told to plan again, the caller would run the script twice."""
    plan = _plan(server)
    first = _commit(server, plan).json()
    _quote_otherwise(monkeypatch)
    again = _commit(server, plan)
    assert again.status_code == 200, again.text
    assert (again.json()["job_id"], again.json()["existing_job"]) == (first["job_id"], True)


@pytest.mark.parametrize("unqueued", [False, True])
def test_a_script_that_did_not_start_is_still_checked(server, monkeypatch, unqueued):
    plan = _plan(server)
    if unqueued:
        job_id = _commit(server, plan).json()["job_id"]
        server.store.jobs[job_id].status = JobStatus.PLANNED
    _quote_otherwise(monkeypatch)
    assert "gpus changed" in _refused(_commit(server, plan), 409, "jobs.plan_stale")
    assert all(j.status == JobStatus.PLANNED for j in server.store.jobs.values())


def test_a_commit_queues_a_job_an_earlier_one_left_unqueued(server):
    plan = _plan(server)
    job_id = _commit(server, plan).json()["job_id"]
    server.store.jobs[job_id].status = JobStatus.PLANNED
    assert _commit(server, plan).json()["status"] == "queued"


def test_a_key_held_by_another_job_is_a_conflict(server):
    plan = _plan(server)
    job_id = _commit(server, plan).json()["job_id"]
    server.store.jobs[job_id].user_id = "bob"
    _refused(_commit(server, plan), 409, "jobs.conflict")


def test_a_changed_plan_is_refused(server):
    plan = _plan(server)
    plan["signed"]["spec"]["script_path"] = "/work/other.sh"
    _refused(_commit(server, plan), 403, "jobs.plan_invalid")


def test_an_expired_plan_is_refused(server, monkeypatch):
    plan = _plan(server)
    monkeypatch.setattr(workflow_plans, "plan_expired", lambda _signed: True)
    _refused(_commit(server, plan), 409, "jobs.plan_expired")


@pytest.mark.parametrize("caller", [("bob", "proj-a"), ("alice", "proj-b")])
def test_only_its_user_and_project_commit_a_plan(server, caller):
    plan = _plan(server)
    _refused(_commit(server, plan, headers=_h(*caller)), 403, "jobs.plan_mismatch")


def test_a_plan_for_another_site_is_stale(server, monkeypatch):
    plan = _plan(server)
    monkeypatch.setattr(access, "current_site", lambda: _site("site-b"))
    assert "site changed" in _refused(_commit(server, plan), 409, "jobs.plan_stale")


def test_a_commit_checks_the_site_access_again(server, monkeypatch):
    plan = _plan(server)
    monkeypatch.setattr(access, "current_site", lambda: None)
    _refused(_commit(server, plan), 403, "hpcaccess.mode_undeclared")
    assert server.store.jobs == {}


@pytest.mark.parametrize("secret", ["job-plan-signing-secret", ""])
def test_neither_kind_of_plan_verifies_as_the_other(server, monkeypatch, secret):
    monkeypatch.setenv("UMRS_SECRET_KEY", secret)
    plan = _plan(server)
    assert _commit(server, plan).status_code == 200
    assert not workflow_plans.verify_plan(plan["signed"], plan["digest"])
    plan["digest"] = workflow_plans.plan_digest(plan["signed"])
    _refused(_commit(server, plan), 403, "jobs.plan_invalid")


# ── budget ────────────────────────────────────────────────────────────────


def test_the_project_budget_is_checked_at_plan_and_at_commit(server, monkeypatch):
    monkeypatch.setattr(server.ledger, "max_gpu_hours", lambda _project: 4.0)
    plan = _plan(server)  # 2 GPUs x 2 h
    _refused(_plan_answer(server, max_attempts=2), 403, "hpcaccess.budget_exceeded")
    monkeypatch.setattr(server.ledger, "max_gpu_hours", lambda _project: 3.0)
    _refused(_commit(server, plan), 403, "hpcaccess.budget_exceeded")
    assert server.store.jobs == {}


def test_a_capped_project_needs_a_bounded_gpu_request(server, monkeypatch):
    monkeypatch.setattr(server.ledger, "max_gpu_hours", lambda _project: 100.0)
    spec = {"script_path": "/x", "sbatch_args": ["--gpus=1"]}
    _refused(_plan_answer(server, spec), 403, "hpcaccess.budget_exceeded")


def test_an_unreadable_ledger_fails_closed(server, monkeypatch):
    def broken(_project: str) -> float:
        raise RuntimeError("database text")

    monkeypatch.setattr(server.ledger, "max_gpu_hours", broken)
    text = _refused(_plan_answer(server), 503, "hpcaccess.ledger_unavailable")
    assert "database text" not in text


# ── auto commits ──────────────────────────────────────────────────────────


@pytest.mark.parametrize("policy", [None, (None, False), (3.9, False)])
def test_auto_is_refused_without_a_threshold_or_above_it(server, policy):
    server.store.db_pool.policies["proj-a"] = policy
    plan = _plan(server)
    assert plan["auto_commit_allowed"] is False
    _refused(_commit(server, plan, auto=True), 403, "jobs.auto_commit_refused")
    assert server.store.jobs == {}
    assert _commit(server, plan).status_code == 200


def test_auto_within_the_threshold_starts_the_job(server):
    server.store.db_pool.policies["proj-a"] = (4.0, True)
    plan = _plan(server)
    assert plan["auto_commit_allowed"] is True
    assert _commit(server, plan, auto=True).status_code == 200


def test_auto_is_refused_when_the_arguments_do_not_bound_the_job(server):
    server.store.db_pool.policies["proj-a"] = (1000.0, False)
    plan = _plan(server, {"script_path": "/work/run.sh"})
    assert (plan["max_gpu_hours"], plan["estimate_complete"]) == (0.0, False)
    assert plan["auto_commit_allowed"] is False
    text = _refused(_commit(server, plan, auto=True), 403, "jobs.auto_commit_refused")
    assert "--gpus=0" in text


@pytest.mark.parametrize(
    ("args", "bounded"),
    [
        (["--time=60", "--gpus=1"], True),
        (["-t", "60", "-G", "1", "-J", "name"], True),
        (["--time=60", "--gpus=0"], True),
        (["--time=60", "--gpus-per-node=4", "--nodes=2"], True),
        (["--time=60", "--gres=gpu:4", "-N1"], True),
        (["--time=60"], False),  # the script may ask for GPUs
        (["--gpus=1"], False),  # no time
        (["--time=0", "--gpus=0"], False),  # Slurm reads 0 as no limit
        (["--time=60", "--gpus-per-node=4"], False),
        (["--time=60", "--gres=gpu:4", "--nodes=2"], True),
        (["--time=60", "--gres=gpu:4"], False),
        (["--time=60", "--gpus=0", "--gres=gpu:8"], False),
        (["--time=60", "--gpus=0", "--gre=gpu:8"], False),  # an abbreviation
        (["--time=60", "--gpus=1", "--array=0-99"], False),
        (["--time=60", "--gpus=8", "--job-name", "-G0"], False),
        (["--time=60", "--time=600", "--gpus=1"], False),
        (["--time=60", "--gpus=1", "other.sh"], False),
    ],
)
def test_which_arguments_bound_a_job(monkeypatch, args, bounded):
    monkeypatch.setattr(access, "current_site", _whole_node_site)
    assert estimate_bounds_job(["-p", "sh", *args]) is bounded


@pytest.mark.parametrize("named", [[], ["-p", "other"], ["-p", "sh,other"]])
def test_a_partition_that_is_not_named_or_known_bounds_nothing(monkeypatch, named):
    """The script's own line may choose one that allocates whole nodes."""
    monkeypatch.setattr(access, "current_site", _whole_node_site)
    assert estimate_bounds_job([*named, "--time=60", "--gpus=1", "-N1"]) is False


def _whole_node_site() -> SimpleNamespace:
    """``ex`` allocates whole nodes of 4 GPUs, ``sh`` does not."""
    site = _site()
    site.partition_profiles = {
        "ex": SimpleNamespace(exclusive=True, gpus=4, gres=""),
        "sh": SimpleNamespace(exclusive=False, gpus=4, gres=""),
    }
    return site


@pytest.mark.parametrize(
    ("args", "gpus", "bounded"),
    [
        (["-p", "ex", "-N8", "--gpus-per-node=4"], 32, True),
        (["-p", "ex", "-N8", "--gpus-per-node=1"], 32, True),
        (["-p", "ex", "-N8", "--gpus=8"], 32, True),
        (["-p", "ex", "-N2-8", "--gpus=8"], 32, True),
        (["-p", "ex", "-N1", "--gpus=1"], 4, True),
        (["-p", "ex", "-N8", "--gpus=0"], 0, True),
        (["-p", "ex", "--gpus=0"], 0, True),
        (["-p", "ex", "--gpus=6"], 8, False),  # Slurm decides the nodes
        (["-p", "ex", "-N1,3", "--gpus=1"], 4, False),
        (["-p", "sh", "-N8", "--gpus=8"], 8, True),
        (["-p", "ex,sh", "-N1", "--gpus=1"], 4, True),
        (["-p", "sh,ex", "-N1", "--gpus=1"], 4, True),
        (["-p", "sh,ex", "--gpus=1"], 4, False),
    ],
)
def test_whole_nodes_are_counted_in_full(monkeypatch, args, gpus, bounded):
    monkeypatch.setattr(access, "current_site", _whole_node_site)
    quote = quote_script(["--time=60", *args], 1)
    assert (quote["gpus"], quote["max_gpu_hours"]) == (gpus, float(gpus))
    assert quote["estimate_complete"] is bounded


def test_a_budget_accepts_a_partition_list(monkeypatch):
    monkeypatch.setattr(access, "current_site", _whole_node_site)
    assert script_estimate_complete(["-p", "ex,sh", "--time=60", "--gpus=1"])
    assert not script_estimate_complete(["-p", "ex", "-Nx", "--time=60", "--gpus=1"])


def test_auto_counts_every_node_of_an_exclusive_partition(server, monkeypatch):
    monkeypatch.setattr(access, "current_site", _whole_node_site)
    server.store.db_pool.policies["proj-a"] = (4.0, True)
    args = ["-p", "ex", "--time=60", "-N8", "--gpus-per-node=4"]
    plan = _plan(server, {"script_path": "/work/run.sh", "sbatch_args": args})
    assert (plan["max_gpu_hours"], plan["auto_commit_allowed"]) == (32.0, False)
    _refused(_commit(server, plan, auto=True), 403, "jobs.auto_commit_refused")


@pytest.mark.parametrize(
    ("args", "cpus"),
    [
        (["-p", "sh", "-N16", "-n1024", "-c4"], 4096),
        (["-p", "sh", "-N2-4", "-c8"], 32),  # a task on every node
        (["-c8"], 8),
        (["-n1024"], None),
        (["-c4", "--ntasks-per-node=64"], None),
        (["-c4", "-n", "many"], None),
        (["-p", "ex", "-c4"], None),  # the node's own count is not known
    ],
)
def test_the_quoted_cpus_are_the_whole_jobs(monkeypatch, args, cpus):
    monkeypatch.setattr(access, "current_site", _whole_node_site)
    assert quote_script(["--time=60", "--gpus=0", *args], 1)["cpus"] == cpus


def test_an_unnamed_target_is_not_invented(monkeypatch):
    monkeypatch.setattr(access, "current_site", _site)
    quote = quote_script(["--time=60"], 1)
    assert (quote["partition"], quote["account"], quote["gpus"]) == (None, None, 0)


# ── a project that requires plans ─────────────────────────────────────────


def _direct(server, **changes: Any):
    body = {"project_id": "proj-a", "user_id": "alice", "job_type": "hpc_script"}
    body = {**body, "spec": SPEC, **changes}
    return server.client.post("/umrs/jobs", json=body, headers=_h())


def test_require_plan_refuses_a_direct_script_job(server):
    server.store.db_pool.policies["proj-a"] = (None, True)
    text = _refused(_direct(server), 403, "jobs.plan_required")
    assert "/umrs/jobs/plan" in text
    held = _direct(server, enqueue_immediately=False, idempotency_key="plan-x")
    _refused(held, 403, "jobs.plan_required")
    assert server.store.jobs == {}
    assert _commit(server, _plan(server)).status_code == 200


def test_require_plan_refuses_a_script_job_as_a_fan_out_child(server):
    server.store.db_pool.policies["proj-a"] = (None, True)
    child = {"job_type": "hpc_script", "spec": SPEC}
    parent = {"job_type": "knowledge_verify", "spec": {}}
    answer = _direct(server, **parent, fan_out_jobs=[child])
    _refused(answer, 403, "jobs.plan_required")


def test_require_plan_refuses_the_reproduce_of_a_script_job(server):
    job_id = _commit(server, _plan(server)).json()["job_id"]
    server.store.db_pool.policies["proj-a"] = (None, True)
    answer = server.client.post(f"/umrs/jobs/{job_id}/reproduce", headers=_h())
    _refused(answer, 403, "jobs.plan_required")
    assert server.store.retried == []


def _family(server) -> dict[str, Job]:
    """A fan-out made before the policy: ``script`` waits for ``mid`` and it
    for ``data``; ``alone`` waits for nothing. The jobs by id."""
    waits = {"data": [], "mid": ["data"], "script": ["mid"], "alone": []}
    jobs = server.store.jobs
    for name, dependencies in waits.items():
        block = {"parent_job_id": "parent", "depends_on": dependencies}
        kind = JobType.HPC_SCRIPT if name == "script" else JobType.KNOWLEDGE_VERIFY
        jobs[name] = _member(name, kind, {"_fan_out": block})
    jobs["parent"] = _member("parent", JobType.KNOWLEDGE_VERIFY, {})
    jobs["parent"].fan_out_child_job_ids = list(waits)
    server.store.db_pool.policies["proj-a"] = (None, True)
    return jobs


def _member(job_id: str, kind: JobType, spec: dict) -> Job:
    return Job(
        job_id=job_id,
        project_id="proj-a",
        user_id="alice",
        job_type=kind,
        spec=spec,
        idempotency_key=job_id,
        status=JobStatus.CANCELLED,
    )


def _reproduce(server, job_id: str, headers: dict | None = None):
    return server.client.post(f"/umrs/jobs/{job_id}/reproduce", headers=headers or _h())


@pytest.mark.parametrize("name", ["parent", "data", "mid", "script"])
def test_require_plan_refuses_a_reproduce_that_reruns_a_script_child(server, name):
    _family(server)
    _refused(_reproduce(server, name), 403, "jobs.plan_required")
    assert server.store.retried == []


def test_a_reproduce_that_reruns_no_script_child_is_unchanged(server):
    jobs = _family(server)
    assert _reproduce(server, "alone").status_code == 200
    jobs["script"].status = JobStatus.COMPLETED
    assert _reproduce(server, "parent").status_code == 200
    jobs["other"] = _member("other", JobType.KNOWLEDGE_VERIFY, jobs["data"].spec)
    assert _reproduce(server, "other").status_code == 200  # no child of that parent


def test_a_reproduce_is_admitted_to_the_cluster_as_a_first_start_is(server, monkeypatch):
    """An administrator's hosted session is admitted as an ordinary user's."""
    job = server.store.jobs["old"] = _member("old", JobType.HPC_SCRIPT, SPEC)
    job.project_id = "proj-x"  # not a project of the site
    headers = _h(project="proj-x")
    monkeypatch.setattr(access, "user_is_admin", lambda _user: True)
    with access.without_admin():
        _refused(_reproduce(server, "old", headers), 403, "hpcaccess.project_not_allowed")
    assert server.store.retried == []
    assert _reproduce(server, "old", headers).status_code == 200


def test_an_unreadable_policy_refuses_a_direct_script_job(server):
    server.store.db_pool.broken = True
    _refused(_direct(server), 503, "jobs.policy_unavailable")


def test_direct_callers_of_other_projects_and_kinds_are_unchanged(server):
    assert _direct(server).status_code == 201
    server.store.db_pool.policies["proj-a"] = (None, True)
    other = _direct(server, job_type="knowledge_verify", spec={})
    assert other.status_code == 201, other.text


# ── the contract, and Postgres ────────────────────────────────────────────


def test_the_routes_are_typed_and_named(server):
    paths = server.app.openapi()["paths"]
    for name in ("plan", "commit"):
        operation = paths[f"/umrs/jobs/{name}"]["post"]
        assert operation["operationId"] == f"job_{name}"
        answer = operation["responses"]["200"]["content"]["application/json"]
        assert answer["schema"]["$ref"].endswith(f"Job{name.capitalize()}Response")


@pytest.fixture
def pg(server, db_url, monkeypatch):
    """*server* over the real job store, in a project of its own."""
    from psycopg2.pool import ThreadedConnectionPool

    pool = ThreadedConnectionPool(1, 12, db_url)
    server.store = JobStore(pool)
    project = f"job-plan-{uuid.uuid4().hex[:8]}"
    site = _site()
    site.scheduler.hpc_access.service_account.allowed_projects.append(project)
    monkeypatch.setattr(access, "current_site", lambda: site)
    server.headers = _h(project=project)

    def sql(text: str) -> list:
        conn = pool.getconn()
        try:
            with conn, conn.cursor() as cur:
                cur.execute(text, (project,))
                return cur.fetchall() if cur.description else []
        finally:
            pool.putconn(conn)

    server.sql = sql
    yield server
    sql("DELETE FROM jobs WHERE project_id = %s")
    sql("DELETE FROM project_budgets WHERE project_id = %s")
    pool.closeall()


@pytest.mark.integration
def test_commits_at_the_same_time_start_one_job(pg):
    plan = _plan(pg, headers=pg.headers)
    answers: list[Any] = []

    def commit() -> None:
        answers.append(_commit(pg, plan, headers=pg.headers))

    threads = [threading.Thread(target=commit) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    rows = pg.sql("SELECT job_id, status FROM jobs WHERE project_id = %s")
    assert [status for _, status in rows] == ["queued"]
    # A commit that met the other's lock may be told to repeat; none fails.
    assert {a.status_code for a in answers} <= {200, 503}
    again = _commit(pg, plan, headers=pg.headers).json()
    assert (again["job_id"], again["existing_job"]) == (rows[0][0], True)


@pytest.mark.integration
def test_the_stored_policy_binds_the_direct_route(pg):
    pg.sql("INSERT INTO project_budgets (project_id, require_plan) VALUES (%s, TRUE)")
    body = {"project_id": "x", "user_id": "x", "job_type": "hpc_script", "spec": SPEC}
    answer = pg.client.post("/umrs/jobs", json=body, headers=pg.headers)
    _refused(answer, 403, "jobs.plan_required")
    assert _plan(pg, headers=pg.headers)["require_plan"] is True


@pytest.mark.integration
def test_require_plan_refuses_the_reproduce_of_a_stored_parent(pg):
    body = {
        "project_id": "x",
        "user_id": "x",
        "job_type": "knowledge_verify",
        "spec": {},
        "fan_out_jobs": [{"job_type": "hpc_script", "spec": SPEC}],
    }
    made = pg.client.post("/umrs/jobs", json=body, headers=pg.headers)
    assert made.status_code == 201, made.text
    parent = made.json()["job_id"]
    (child,) = pg.store.get_job(parent).fan_out_child_job_ids
    pg.store.cancel_job(child)
    pg.sql("INSERT INTO project_budgets (project_id, require_plan) VALUES (%s, TRUE)")
    _refused(_reproduce(pg, parent, pg.headers), 403, "jobs.plan_required")
    assert pg.store.get_job(child).status == JobStatus.CANCELLED
