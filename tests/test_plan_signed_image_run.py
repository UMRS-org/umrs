"""ADR-139 D-3: a run a plan commit started is checked against the step
images that plan signed.

The commit writes the plan's ``step_images`` on the durable ``workflow_run``
job; each dispatch puts them on the run's record; the runner hands a step's
entry to its executor; the staged lane's job compares the image it loaded
with the signed id (the job scripts' own tests run that comparison). Only
the commit can name them: a trigger body, a ZMQ payload, a job spec a client
sends, a workflow document and the run's parameters cannot. A direct trigger
carries none and runs as before.

Nothing here reaches a cluster.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest
from test_hpc_user_work_workflows import (  # noqa: F401 — fixtures
    LISTED,
    _trigger,
    hpc,
)
from test_workflow_plan_images import IMAGE, RECORDED, _record
from test_workflow_plans import _commit, _h, _plan, wf  # noqa: F401 — fixture
from test_workflow_runner import _figure_workflow_json
from umrs import workflow_plans
from umrs.jobs.models import Job, JobAttempt, JobType
from umrs.server import workflow_registry_handler as handler
from umrs.server import workflow_runner as runner
from umrs.server.slurm_step_executor import SIGNED_IMAGE_MISMATCH, SIGNED_IMAGE_NO_ARCH
from umrs.server.step_executor import (
    EXECUTOR_SIGNED_IMAGE_METADATA_KEY,
    InProcessExecutor,
    StepExecutionError,
)
from umrs.server.workflow_execution_registry import (
    get_execution_registry,
    reset_execution_registry_for_tests,
)
from umrs.shared import workflow_execution_access as access

KEY = access.SIGNED_STEP_IMAGES_SPEC_KEY
SIGNED = {"ref": IMAGE, "digest": RECORDED}
BY_NAME = {"ref": IMAGE, "digest": None}


@pytest.fixture(autouse=True)
def _registry(monkeypatch):
    reset_execution_registry_for_tests()
    monkeypatch.setenv("UMRS_VISION_MOCK", "1")
    monkeypatch.setenv("UMRS_LLM_MOCK", "1")
    yield
    reset_execution_registry_for_tests()


def _specs(store: Any) -> list[Any]:
    return [job.spec.get(KEY) for job in store.jobs.values()]


# ── the commit writes them on the run's job ────────────────────────────────


def test_a_commit_writes_the_signed_step_images_on_its_run(hpc, monkeypatch):  # noqa: F811
    client, store, tmp_path = hpc
    _record(monkeypatch, tmp_path, {IMAGE: RECORDED})
    plan = _plan(client, project=LISTED)
    r = _commit(client, plan, project=LISTED)
    assert (r.status_code, _specs(store)) == (200, [{"s1": SIGNED, "s2": SIGNED}]), r.text


def test_a_plan_that_signed_no_digest_says_so_on_its_run(hpc):  # noqa: F811
    client, store, _ = hpc
    r = _commit(client, _plan(client, project=LISTED), project=LISTED)
    assert (r.status_code, _specs(store)) == (200, [{"s1": BY_NAME, "s2": BY_NAME}]), r.text


def test_a_plan_signed_before_the_field_starts_a_run_without_them(hpc, monkeypatch):  # noqa: F811
    client, store, tmp_path = hpc
    plan = _plan(client, project=LISTED)
    signed = {k: v for k, v in plan["signed"].items() if k != "step_images"}
    earlier = {"signed": signed, "digest": workflow_plans.plan_digest(signed)}
    _record(monkeypatch, tmp_path, {IMAGE: RECORDED})
    r = _commit(client, earlier, project=LISTED)
    assert (r.status_code, _specs(store)) == (200, [None]), r.text


# ── nobody else can name them ──────────────────────────────────────────────


def test_a_direct_trigger_carries_no_signed_image(hpc, monkeypatch):  # noqa: F811
    client, store, tmp_path = hpc
    _record(monkeypatch, tmp_path, {IMAGE: RECORDED})
    r = _trigger(client, _h(project=LISTED))
    assert (r.status_code, _specs(store)) == (200, [None]), r.text


def test_a_trigger_body_cannot_name_the_signed_image(hpc):  # noqa: F811
    client, store, _ = hpc
    forged = {"s1": {"ref": IMAGE, "digest": {"x86_64": {"image_id": "e" * 64}}}}
    body = {
        "parameters": {KEY: forged, "_plan_step_images": forged},
        KEY: forged,
        "_plan_step_images": forged,
        "step_images": forged,
        "_plan_digest": "d" * 64,
    }
    r = client.post("/umrs/workflows/relax/trigger", json=body, headers=_h(project=LISTED))
    # Accepted or refused, no job is checked against what the body said.
    assert (r.status_code in (200, 400, 422), set(_specs(store)) <= {None}) == (True, True)


def test_a_zmq_payload_cannot_name_the_signed_image(hpc):  # noqa: F811
    from umrs.server.job_tracking_handler import DurableJobCommandBackend

    _client, store, _ = hpc
    digest = "d" * 64
    payload = {
        "workflow_name": "relax",
        "params": {"project_id": LISTED},
        "_identity_verified": True,
        "_plan_digest": digest,
        "_plan_step_images": {"s1": SIGNED},
        "idempotency_key": workflow_plans.plan_id_for(digest),
    }
    reply = handler._handle_run_workflow(
        "alice", json.dumps(payload), DurableJobCommandBackend(store), trusted_identity=True
    )
    assert (json.loads(reply).get("status"), _specs(store)) == ("ok", [None]), reply


def test_the_images_count_only_beside_the_digest_of_the_commits_plan_id():
    digest = "d" * 64
    plan_id = workflow_plans.plan_id_for(digest)
    payload = {"_plan_digest": digest, "_plan_step_images": {"s1": SIGNED}}
    found = (
        handler._committed_step_images(payload, plan_id),
        handler._committed_step_images(payload, None),
        handler._committed_step_images(payload, workflow_plans.plan_id_for("e" * 64)),
        handler._committed_step_images({**payload, "_plan_step_images": "x"}, plan_id),
        handler._committed_step_images({"_plan_digest": digest}, plan_id),
    )
    assert found == ({"s1": SIGNED}, None, None, None, None)


def test_a_job_spec_a_client_sends_never_keeps_the_key():
    from umrs.server.job_tracking_handler import strip_commit_stamps

    spec = {KEY: {"s1": SIGNED}, "script": "true"}
    strip_commit_stamps(spec)
    assert spec == {"script": "true"}


# ── the dispatch puts them on the run's record ─────────────────────────────


def _dispatch(monkeypatch, spec: dict[str, Any]) -> dict[str, Any]:
    """What the durable backend hands the launcher for a job with *spec*."""
    import asyncio

    from umrs.jobs.workflow_run import WorkflowRunBackend

    seen: dict[str, Any] = {}
    monkeypatch.setattr(access, "_handler", lambda **kwargs: seen.update(kwargs))
    job = Job(
        job_id="job-001",
        project_id="proj-a",
        user_id="alice",
        job_type=JobType.WORKFLOW_RUN,
        spec={"execution_id": "wf-1", "workflow_name": "relax", "params": {}, **spec},
        idempotency_key="idem",
    )
    attempt = JobAttempt(attempt_id="att-1", job_id="job-001", attempt_no=1, backend="workflow-run")
    asyncio.run(WorkflowRunBackend().submit_job(job, attempt))
    return seen


def test_the_dispatch_hands_the_launcher_what_the_job_carries(monkeypatch):
    signed = _dispatch(monkeypatch, {KEY: {"s1": SIGNED}})
    plain = _dispatch(monkeypatch, {})
    odd = _dispatch(monkeypatch, {KEY: "not a mapping"})
    assert (
        signed.get("signed_step_images"),
        "signed_step_images" in plain,
        "signed_step_images" in odd,
    ) == ({"s1": SIGNED}, False, False)


def test_the_launcher_puts_them_on_the_record_and_not_in_its_status(monkeypatch):
    from umrs.server import workflow_execution_registry as registry_mod

    monkeypatch.setattr(handler, "_workflow_run_context", lambda *_a, **_k: ("/src", {}, 1))
    monkeypatch.setattr(
        registry_mod.WorkflowExecutionRegistry, "launch", lambda _self, _record, _run: None
    )
    signed, _, _ = handler._launch_workflow_from_catalog(
        workflow_name="w", client_id="alice", params={}, signed_step_images={"s1": SIGNED}
    )
    plain, _, _ = handler._launch_workflow_from_catalog(
        workflow_name="w", client_id="alice", params={}
    )
    assert (
        signed.signed_step_images,
        plain.signed_step_images,
        "signed_step_images" in signed.to_dict(),
    ) == ({"s1": SIGNED}, None, False)


# ── the runner hands a step's entry to its executor ────────────────────────


class _Lane(InProcessExecutor):
    """An executor that records what each step got; *checks* says whether
    its job compares the loaded image with the signed id."""

    def __init__(self, checks: bool = True, fail: str = ""):
        super().__init__()
        self.checks_signed_image = checks
        self.fail = fail
        self.seen: dict[str, list[dict[str, Any]]] = {}

    def execute(self, *, entrypoint, config, ctx):
        self.seen.setdefault(entrypoint.rpartition(":")[2], []).append(dict(ctx.metadata))
        if self.fail:
            raise StepExecutionError("worker", self.fail)
        return super().execute(entrypoint=entrypoint, config=config, ctx=ctx)


def _run(executor, tmp_path, images=None, workflow=None, params=None, **record_fields):
    workflow = workflow or _figure_workflow_json()
    record = get_execution_registry().create(
        workflow_name=workflow["name"], user_id="alice", params=params or {}
    )
    record.signed_step_images = images
    for name, value in record_fields.items():
        setattr(record, name, value)
    runner.run_workflow_record(
        record, source_path=str(tmp_path), workflow_json=workflow, executor=executor
    )
    return record


def _given(executor: _Lane, step: str) -> Any:
    return executor.seen[step][0].get(EXECUTOR_SIGNED_IMAGE_METADATA_KEY)


def test_a_step_gets_the_image_its_plan_signed_and_no_other_steps(tmp_path):
    executor = _Lane()
    images = {"vision_dense": SIGNED, "vision_ocr": BY_NAME}
    record = _run(executor, tmp_path, images)
    given = [_given(executor, step) for step in ("VisionStep", "OCRStep", "LLMStep")]
    assert (record.status, given) == ("succeeded", [SIGNED, BY_NAME, None]), record.error


def test_a_workflow_document_and_the_runs_params_cannot_name_it(tmp_path):
    forged = {"ref": "evil:1", "digest": {"x86_64": {"image_id": "e" * 64}}}
    workflow = _figure_workflow_json()
    for step in workflow["steps"]:
        step[EXECUTOR_SIGNED_IMAGE_METADATA_KEY] = forged
        step["signed_image"] = forged
        step["metadata"] = {EXECUTOR_SIGNED_IMAGE_METADATA_KEY: forged}
        step.setdefault("config", {})[EXECUTOR_SIGNED_IMAGE_METADATA_KEY] = forged
    workflow[KEY] = {"vision_dense": forged}
    params = {KEY: {"vision_dense": forged}, EXECUTOR_SIGNED_IMAGE_METADATA_KEY: forged}
    executor = _Lane()
    direct = _run(executor, tmp_path, None, workflow, params)
    given = [_given(executor, step) for step in ("VisionStep", "OCRStep", "LLMStep")]
    committed = _Lane()
    _run(committed, tmp_path, {"vision_dense": SIGNED}, workflow, params)
    assert (direct.status, given, _given(committed, "VisionStep")) == (
        "succeeded",
        [None, None, None],
        SIGNED,
    ), direct.error


def test_a_run_under_the_persons_own_account_gets_none():
    granted = SimpleNamespace(signed_step_images={"s1": SIGNED}, grant_id="g-1")
    plain = SimpleNamespace(signed_step_images={"s1": SIGNED}, grant_id=None)
    found = (
        runner._is_gated(granted),
        runner._signed_image_metadata(granted, "s1"),
        runner._signed_image_metadata(plain, "s1"),
        runner._signed_image_metadata(plain, "s2"),
        runner._signed_image_metadata(SimpleNamespace(), "s1"),
    )
    assert found == (True, {}, {EXECUTOR_SIGNED_IMAGE_METADATA_KEY: SIGNED}, {}, {})


# ── evidence: the loaded image matched the signed id ───────────────────────


def _matched(record: Any) -> list[Any]:
    routing = record.results.get("_routing", {})
    steps = ("vision_dense", "vision_ocr", "reason")
    return [routing[step].get("image_matched_plan") for step in steps]


def test_a_finished_step_on_a_checking_lane_records_the_match(tmp_path):
    images = {"vision_dense": SIGNED, "vision_ocr": BY_NAME}
    checked = _run(_Lane(checks=True), tmp_path, images)
    unchecked = _run(_Lane(checks=False), tmp_path, images)
    direct = _run(_Lane(checks=True), tmp_path, None)
    assert (_matched(checked), _matched(unchecked), _matched(direct)) == (
        [True, None, None],
        [None, None, None],
        [None, None, None],
    )


# ── the refusal is final ───────────────────────────────────────────────────


@pytest.mark.parametrize("said", [SIGNED_IMAGE_MISMATCH, SIGNED_IMAGE_NO_ARCH])
def test_a_job_that_refused_the_image_is_not_retried(tmp_path, said):
    log = f"Slurm job 7 failed with status FAILED. Error log: [umrs-step] FATAL: {said}: x"
    workflow = _figure_workflow_json()
    for step in workflow["steps"]:
        step.update(max_retries=2, retry_delay=0)
    refused = _Lane(fail=log)
    other = _Lane(fail="Slurm job 7 failed with status FAILED. Error log: boom")
    record = _run(refused, tmp_path, {"vision_dense": SIGNED}, workflow)
    _run(other, tmp_path, {"vision_dense": SIGNED}, json.loads(json.dumps(workflow)))
    assert (
        record.status,
        len(refused.seen["VisionStep"]),
        len(other.seen["VisionStep"]),
        said in (record.steps["vision_dense"].error or ""),
        _matched(record)[0],
    ) == ("failed", 1, 3, True, None)
