"""A model call to a site endpoint carries the site's service key.

Before this change a workflow step routed to a registry endpoint, and the
batch-inference and model-eval jobs, sent no key: the endpoint's LiteLLM
answered 401. The key goes to site endpoints only, and no config, payload,
prompt or result holds it.
"""

from __future__ import annotations

import asyncio
import json
import pickle

import httpx
import pytest
from test_infer_proxy import _FakePool
from umrs.jobs import batch_infer, model_eval
from umrs.jobs.models import AttemptStatus, Job, JobAttempt, JobStatus, JobType, RestartPolicy
from umrs.knowledge.llm_chat import resolve_service_key
from umrs.orchestrator.endpoint_registry import EndpointRegistry
from umrs.pipeline_sdk.step import StepContext
from umrs.pipeline_sdk.templates import vision_step
from umrs.pipeline_sdk.templates.llm_step import LLMStep
from umrs.server import step_executor
from umrs.server import step_router as sr
from umrs.server import workflow_runner as wr
from umrs.server.step_executor import (
    EXECUTOR_ENDPOINT_METADATA_KEY,
    InProcessExecutor,
)
from umrs.server.workflow_execution_registry import ExecutionRecord
from umrs.shared import endpoint_locality

SITE_KEY = "sk-site-a-0001"
OTHER_KEY = "sk-other-0002"
LLM = "umrs.pipeline_sdk.templates.llm_step:LLMStep"
_ENV = (
    "GATEWAY_LITELLM_SERVICE_KEY",
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "UMRS_PLATFORM_GATEWAY_URL",
    "R4_GATEWAY_URL",
    "UMRS_STEP_ROUTER_MOCK",
    "UMRS_LLM_MOCK",
    "UMRS_VISION_MOCK",
    "UMRS_STEP_MOCK_FALLBACK",
    "UMRS_STEP_STAGED",
    "UMRS_STEP_EXECUTOR",
)


@pytest.fixture(autouse=True)
def site(monkeypatch):
    """A server that holds only the site's key, and an empty registry."""
    for name in _ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LITELLM_MASTER_KEY", SITE_KEY)
    pool = _FakePool({"p-1": "non_sensitive"})
    monkeypatch.setattr(endpoint_locality, "_default_pool", lambda: pool)
    registry = EndpointRegistry()
    monkeypatch.setattr("umrs.orchestrator.endpoint_registry.get_registry", lambda: registry)
    monkeypatch.setattr(batch_infer, "get_registry", lambda: registry)
    monkeypatch.setattr(model_eval, "get_registry", lambda: registry)
    monkeypatch.setattr(
        sr,
        "_registry_models",
        lambda *_a, **_k: [{"name": "m-1", "model_type": "llm", "scope": "system"}],
    )
    return registry


@pytest.fixture
def calls(monkeypatch):
    """Every request the code sends; each is answered 'ok'."""
    seen: list[httpx.Request] = []

    def _answer(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    transport = httpx.MockTransport(_answer)
    for name in ("Client", "AsyncClient"):
        real = getattr(httpx, name)
        monkeypatch.setattr(
            httpx, name, lambda real=real, **kw: real(**{**kw, "transport": transport})
        )
    return seen


def _row(registry, **metadata):
    registry.register("p-1", "m-1", "j-1", "site-a", 4000, metadata=metadata)
    registry.mark_ready("j-1")


def _auth(calls) -> list[tuple[str, str | None]]:
    return [(r.url.host, r.headers.get("Authorization")) for r in calls]


class _Recorder(InProcessExecutor):
    """The in-process lane, keeping what each step was handed."""

    def __init__(self):
        super().__init__()
        self.handed = b""
        self.hidden: tuple[str, ...] = ()  # server variables its steps do not see

    def execute(self, *, entrypoint, config, ctx):
        self.handed += pickle.dumps([config, ctx.config, ctx.metadata])
        with pytest.MonkeyPatch.context() as env:
            for name in self.hidden:
                env.delenv(name)
            return super().execute(entrypoint=entrypoint, config=config, ctx=ctx)


def _run(prompt="hello", lane=None, **config):
    record = ExecutionRecord(execution_id="e1", workflow_name="w", user_id="alice")
    step = {
        "name": "s1",
        "entrypoint": LLM,
        "model_type": "llm",
        "config": {"prompt_template": prompt, **config},
    }
    lane = lane or _Recorder()
    wr.run_workflow_record(
        record,
        source_path=None,
        workflow_json={"name": "w", "version": "1", "steps": [step]},
        router=sr.build_registry_backed_router(project_id="p-1", user_id="alice"),
        project_id="p-1",
        user_id="alice",
        executor=lane,
    )
    return record, lane


# ── workflow steps ────────────────────────────────────────────────────────


def test_a_routed_step_sends_the_site_key_and_nothing_stores_it(site, calls):
    _row(site)
    record, lane = _run("say {{ params.api_key }} {{ params }}")
    assert record.status == "succeeded", record.error
    assert _auth(calls) == [("site-a", f"Bearer {SITE_KEY}")]
    assert SITE_KEY not in calls[0].content.decode()
    assert SITE_KEY not in repr(vars(record))
    assert b"j-1" in lane.handed and SITE_KEY.encode() not in lane.handed


def test_the_site_key_wins_over_the_openai_key_at_a_site_endpoint(site, calls, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", OTHER_KEY)
    _row(site)
    _run()
    assert _auth(calls) == [("site-a", f"Bearer {SITE_KEY}")]


def test_without_a_site_key_the_openai_key_is_still_sent(site, calls, monkeypatch):
    monkeypatch.delenv("LITELLM_MASTER_KEY")
    monkeypatch.setenv("OPENAI_API_KEY", OTHER_KEY)
    _row(site)
    _run()
    assert _auth(calls) == [("site-a", f"Bearer {OTHER_KEY}")]


@pytest.mark.parametrize(
    ("lane_class", "sent"),
    [
        (step_executor.InProcessExecutor, SITE_KEY),
        (step_executor.SubprocessExecutor, SITE_KEY),
        (step_executor.PodmanExecutor, OTHER_KEY),
        (step_executor.WorkerPoolExecutor, OTHER_KEY),
        (step_executor.RemotePoolExecutor, OTHER_KEY),
        (step_executor.RouterPoolExecutor, OTHER_KEY),
    ],
)
def test_a_step_sends_a_key_from_every_lane(site, calls, monkeypatch, lane_class, sent):
    """The server has both keys. A worker elsewhere has neither in its
    environment: the OPENAI_API_KEY in its config is all it has."""
    monkeypatch.setenv("OPENAI_API_KEY", OTHER_KEY)
    _row(site)
    lane = _Recorder()
    lane.reads_server_env = getattr(lane_class, "reads_server_env", False)
    lane.hidden = () if sent == SITE_KEY else ("OPENAI_API_KEY", "LITELLM_MASTER_KEY")
    _run(lane=lane)
    assert _auth(calls) == [("site-a", f"Bearer {sent}")]
    assert SITE_KEY.encode() not in lane.handed


def test_an_authors_own_key_is_kept_and_not_put_in_the_prompt(site, calls):
    _row(site)
    _run("say {{ params.api_key }}", api_key="sk-own")
    assert _auth(calls) == [("site-a", "Bearer sk-own")]
    assert "sk-own" not in calls[0].content.decode()


@pytest.mark.parametrize(
    "metadata", [{"locality": "public"}, {"provider_kind": "openai"}, {"serving_backend": "bentoml"}]
)
def test_no_other_kind_of_row_gets_the_site_key(site, calls, metadata):
    _row(site, **metadata)
    _run()
    assert _auth(calls) == [("site-a", None)]


def _model_step(kind: str, config: dict):
    if kind == "llm":
        step = LLMStep()
        step.setup({"prompt_template": "q", **config})
        return lambda: step._call_llm("q")
    step = vision_step.VisionStep()
    step.setup({"mode": "caption", **config})
    return lambda: step._invoke_vlm(vision_step._ImageRef(bytes_data=b"\x89PNG"))


def _routed(**changes) -> dict:
    routing = {"api_base": "http://site-a:4000", "uses_site_key": True}
    return {"api_base": "http://site-a:4000", "_routing": routing, **changes}


@pytest.mark.parametrize("kind", ["llm", "vision"])
def test_both_templates_send_the_site_key_to_the_routed_base_only(calls, kind):
    _model_step(kind, _routed())()
    _model_step(kind, _routed(api_base="http://site-b:4000"))()
    assert _auth(calls) == [("site-a", f"Bearer {SITE_KEY}"), ("site-b", None)]


@pytest.mark.parametrize("kind", ["llm", "vision"])
def test_a_pinned_host_never_gets_the_platform_key(calls, monkeypatch, kind):
    monkeypatch.setenv("OPENAI_API_KEY", OTHER_KEY)
    monkeypatch.setenv("OPENAI_BASE_URL", "http://site-a:4000/")
    _model_step(kind, {"api_base": "https://models.example"})()
    _model_step(kind, {"api_base": "http://site-a:4000"})()
    _model_step(kind, {})()
    platform = ("site-a", f"Bearer {OTHER_KEY}")
    assert _auth(calls) == [("models.example", None), platform, platform]


def test_a_staged_lane_is_not_handed_the_site_key(site):
    _row(site)
    router = sr.build_registry_backed_router(project_id="p-1", user_id="alice")
    spec = sr.StepSpec(name="s1", entrypoint="usermod:C", model_type="llm")
    decision = router.resolve(spec, project_id="p-1")
    assert decision.uses_site_key and decision.api_key is None

    class _Lane:
        endpoint_socket = True

    metadata: dict = {}
    wr._bind_step_endpoint(_Lane(), metadata, decision)
    assert metadata[EXECUTOR_ENDPOINT_METADATA_KEY]["api_key"] == ""


def test_a_prompt_reads_other_params_as_before():
    ctx = StepContext(
        s3=None,
        input_bucket="b",
        input_keys=[],
        output_bucket="b",
        config={"topic": "water", "headers": {"X-Key": "v-1"}},
    )
    step = LLMStep()
    step.setup({"prompt_template": "{{ params.topic }}|{{ params.headers }}"})
    assert step._render_template(ctx) == "water|"


def test_a_line_end_in_the_key_is_dropped(monkeypatch):
    """The HTTP client quotes a header it refuses, and errors are stored."""
    monkeypatch.setenv("LITELLM_MASTER_KEY", f"{SITE_KEY}\n")
    assert resolve_service_key() == SITE_KEY
    monkeypatch.setenv("LITELLM_MASTER_KEY", "\n")
    assert resolve_service_key() is None


# ── batch inference and model evaluation ──────────────────────────────────


def _job_context(module, job_type, spec):
    job = Job(
        job_id="job-1",
        job_type=job_type,
        project_id="p-1",
        user_id="alice",
        spec=spec,
        idempotency_key="",
        status=JobStatus.QUEUED,
        restart_policy=RestartPolicy.ON_CRASH,
        desired_max_attempts=1,
    )
    attempt = JobAttempt(
        attempt_id="att-1",
        job_id="job-1",
        attempt_no=1,
        backend="b",
        status=AttemptStatus.RUNNING,
    )
    return module._build_context(job, attempt)


def _batch_context():
    return _job_context(batch_infer, JobType.BATCH_INFER, {"model": "m-1", "prompts": ["q"]})


def _eval_context():
    spec = {"target_model": "m-1", "bench": [{"prompt": "q", "expected": "ok"}]}
    ctx = _job_context(model_eval, JobType.MODEL_EVAL, spec)
    return model_eval.ModelEvalBackend()._driver_context(ctx)


def _send_row(ctx) -> dict:
    async def _go():
        async with httpx.AsyncClient() as client:
            return await batch_infer._run_one_row(client, ctx, "q")

    return asyncio.run(_go())


@pytest.mark.parametrize("build", [_batch_context, _eval_context])
@pytest.mark.parametrize(
    ("metadata", "sent"), [({}, f"Bearer {SITE_KEY}"), ({"locality": "public"}, None)]
)
def test_a_job_row_sends_the_site_key_to_a_site_endpoint_only(site, calls, build, metadata, sent):
    _row(site, **metadata)
    ctx = build()
    row = _send_row(ctx)
    assert row["ok"] and _auth(calls) == [("site-a", sent)]
    assert SITE_KEY not in json.dumps(row) + repr(ctx)


@pytest.mark.parametrize(("status", "quoted"), [(401, False), (403, False), (500, True)])
def test_a_refused_keys_reply_is_not_stored(site, monkeypatch, status, quoted):
    _row(site)
    transport = httpx.MockTransport(lambda _r: httpx.Response(status, text="Received sk-...0001"))
    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda: real(transport=transport))
    error = _send_row(_batch_context())["error"]
    assert error.startswith(f"upstream_status_{status}")
    assert ("0001" in error) is quoted
