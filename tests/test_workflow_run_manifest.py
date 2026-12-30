"""ADR-128 D-3 (step B4): ``GET /umrs/workflows/executions/{id}/manifest``.

One versioned description of what a run produced, derived on read from the
execution record, the durable job and the run's provenance rows. Hermetic:
the pool double answers the one provenance SELECT.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from umrs.api import workflow_run_manifest as wrm
from umrs.api import workflows as wf_api
from umrs.data_catalog import provenance
from umrs.jobs.models import AttemptStatus, Job, JobAttempt, JobStatus, JobType
from umrs.server import workflow_runner as runner
from umrs.server.step_router import StepRouter
from umrs.server.workflow_execution_registry import (
    get_execution_registry,
    reset_execution_registry_for_tests,
)

from umrs_protocol.errors import ERROR_CODE_HEADER
from umrs_protocol.result_manifest import Checksum, ResultManifest

RUN = "wf-manifest01"
BUCKET = "alice.p.v"
OUT = f"{BUCKET}-output"
SHA = "a" * 64
NOW = datetime(2026, 12, 18, 1, 0, tzinfo=timezone.utc)
ACCESS_KEY = "AKIA" + "ABCDEFGHIJKLMNOP"
SIGNED = f"https://store.example/b/k.bin?X-Amz-Credential={ACCESS_KEY}&X-Amz-Signature=feed"


# ── doubles ─────────────────────────────────────────────────────────────────


class _Cursor:
    def __init__(self, pool: _Pool) -> None:
        self._pool = pool

    def __enter__(self) -> _Cursor:
        return self

    def __exit__(self, *_exc: object) -> None:
        return None

    def execute(self, sql: str, params: tuple[Any, ...]) -> None:
        if self._pool.broken:
            raise RuntimeError("relation object_provenance does not exist")
        self._pool.selects.append((sql, params))

    def fetchall(self) -> list[tuple[Any, ...]]:
        return list(self._pool.rows)


class _Pool:
    def __init__(self, *rows: provenance.ObjectProvenance, broken: bool = False) -> None:
        self.rows = [tuple(r.as_dict()[c] for c in provenance._COLUMNS) for r in rows]
        self.selects: list[tuple[str, tuple[Any, ...]]] = []
        self.broken = broken

    def getconn(self) -> _Pool:
        return self

    def putconn(self, _conn: Any) -> None:
        return None

    def rollback(self) -> None:
        return None

    def cursor(self) -> _Cursor:
        return _Cursor(self)


class _Store:
    """The durable job of the run and its attempts."""

    def __init__(self, job: Job, *attempts: JobAttempt) -> None:
        self.job, self.attempts = job, list(attempts)

    def list_jobs(self, **_kw: Any) -> list[Job]:
        return [self.job]

    def get_job(self, _job_id: str) -> Job:
        return self.job

    def get_attempts_for_job(self, _job_id: str) -> list[JobAttempt]:
        return self.attempts


def _row(step: str, name: str, **over: Any) -> provenance.ObjectProvenance:
    base = {
        "bucket": OUT,
        "key": f"runs/{RUN}/{step}/{name}",
        "etag": "e1",
        "size": 4,
        "sha256": SHA,
        "sha256_state": "verified",
        "content_type": "image/png",
        "source_kind": "step_output",
        "execution_id": RUN,
        "step": step,
    }
    return provenance.ObjectProvenance(**{**base, **over})


def _job(status: JobStatus, **spec: Any) -> Job:
    return Job(
        job_id="job-1",
        project_id="project-a",
        user_id="alice",
        job_type=JobType.WORKFLOW_RUN,
        spec={
            "workflow_name": "wf",
            "execution_id": RUN,
            "params": {"project_id": "project-a", "bucket": BUCKET},
            **spec,
        },
        idempotency_key="idem",
        status=status,
        created_at=NOW,
        last_state_change_at=NOW,
    )


def _attempt(no: int, status: AttemptStatus, **over: Any) -> JobAttempt:
    return JobAttempt(
        attempt_id=f"att-{no}",
        job_id="job-1",
        attempt_no=no,
        backend="workflow_run",
        status=status,
        **over,
    )


# ── a run and its reader ────────────────────────────────────────────────────


@pytest.fixture
def registry():
    reset_execution_registry_for_tests()
    yield get_execution_registry()
    reset_execution_registry_for_tests()


def _run(registry: Any, status: str, **params: Any) -> Any:
    record = registry.create(
        workflow_name="wf",
        user_id="alice",
        execution_id=RUN,
        params={"project_id": "project-a", "bucket": BUCKET, **params},
        identity_provenance="gateway_verified",
        workflow_version="1.2.0",
        source_sha256="b" * 64,
    )
    record.update(status=status, started_at=NOW.timestamp())
    return record


def _outputs(*keys: str) -> dict[str, Any]:
    return {"output_keys": list(keys), "extra": {}}


def _get(
    pool: Any = None, user: str = "alice", project: str = "project-a", path="manifest", **query
) -> Any:
    app = FastAPI()
    app.include_router(wf_api.router)
    app.state.umrs_db_pool = pool
    return TestClient(app).get(
        f"/umrs/workflows/executions/{RUN}/{path}",
        params=query,
        headers={"X-User-ID": user, "X-Verified-Project-ID": project},
    )


def _manifest(pool: Any = None, **query: Any) -> ResultManifest:
    response = _get(pool, **query)
    assert response.status_code == 200, response.text
    manifest = ResultManifest.from_dict(response.json())
    assert manifest.to_dict() == response.json()  # the route answers the wire type
    return manifest


# ── a finished run ──────────────────────────────────────────────────────────


def _finished(registry: Any) -> Any:
    record = _run(registry, "succeeded")
    record.set_step("prepare", status="succeeded")
    record.set_step(
        "segment",
        status="succeeded",
        extra={"extra": {"podman_job": {"container": "c1"}}},
    )
    final = _outputs(f"runs/{RUN}/segment/mask.png")
    record.results.update(
        steps={"prepare": _outputs(f"s3://{OUT}/runs/{RUN}/prepare/t.json"), "segment": final},
        final=final,
        _routing={
            "prepare": {"image": "step:1", "model": None},
            "segment": {"image": "step:1", "model": "routed", "given_model": "sam3"},
        },
    )
    record.update(status="succeeded", finished_at=NOW.timestamp() + 60)
    return record


def test_a_finished_run(registry) -> None:
    _finished(registry)
    got = _manifest(_Pool())
    assert (got.schema_version, got.kind, got.status) == (1, "workflow_run", "succeeded")
    assert got.execution_manifest is None
    assert (got.project_id, got.execution_id) == ("project-a", RUN)
    assert (got.partial, got.error) == (False, None)
    assert (got.source.name, got.source.version, got.source.sha256) == ("wf", "1.2.0", "b" * 64)
    assert got.finished_at == "2026-12-18T01:01:00+00:00"
    assert (got.job_id, got.attempt_id) == (None, None)  # no durable job: unknown


def test_steps_name_the_image_and_model_they_used(registry) -> None:
    _finished(registry)
    got = _manifest(_Pool())
    assert [(m.id, m.version) for m in got.models] == [("sam3", None)]
    # prepare ran in this process: the platform image in its routing log is not its image
    assert [(s.name, s.image, s.model) for s in got.steps] == [
        ("prepare", None, None),
        ("segment", "step:1", "sam3"),
    ]


def test_outputs_join_the_runs_own_provenance_rows(registry) -> None:
    _finished(registry)
    pool = _Pool(_row("segment", "mask.png"))
    declared, stored = [o.__dict__ for o in _manifest(pool).outputs]
    nothing = {"etag": None, "size_bytes": None, "media_type": None, "checksum": None}
    assert declared == {
        "bucket": OUT,
        "key": f"runs/{RUN}/prepare/t.json",
        "step": "prepare",
        "role": "step_output",
        "partial": False,
        "storage": None,
        "version": None,
        **nothing,
    }
    assert stored == {
        "bucket": OUT,
        "key": f"runs/{RUN}/segment/mask.png",
        "step": "segment",
        "role": "final",
        "partial": False,
        "storage": "object_store",
        "version": None,
        "etag": "e1",
        "size_bytes": 4,
        "media_type": "image/png",
        "checksum": Checksum(SHA, "verified"),
    }
    [(_sql, params)] = pool.selects
    assert params[0] == RUN and sorted(params[1]) == [BUCKET, OUT]


def test_job_and_attempt_ids_come_from_the_durable_job(registry, monkeypatch) -> None:
    _finished(registry)
    job = _job(JobStatus.COMPLETED)
    job.commit_attempt_id = "att-2"
    attempts = [_attempt(n, AttemptStatus.SUCCEEDED) for n in (1, 2, 3)]
    monkeypatch.setattr(wf_api, "get_optional_job_store", lambda: _Store(job, *attempts))
    got = _manifest(_Pool())
    assert (got.job_id, got.attempt_id, got.attempt_no) == ("job-1", "att-2", 2)


def test_result_manifest_carries_durable_execution_manifest(registry, monkeypatch) -> None:
    _finished(registry)
    job = _job(JobStatus.COMPLETED)
    job.commit_attempt_id = "att-2"
    recorded = {
        "pipeline_name": "wf",
        "pipeline_version": "1.2.0",
        "trigger": "api",
        "tags": {"source": "test"},
        "created_at": "2026-12-18T01:05:00+00:00",
        "trace_ids": ["trace-committed"],
        "provenance": {"job_id": "job-1", "execution_id": RUN},
        "model_pins": [{"name": "sam3", "version": "1"}],
        "environment": {"python_version": "3.11"},
        "code_versions": [{"commit_sha": "abc123", "dirty": False}],
    }
    attempts = [
        _attempt(1, AttemptStatus.FAILED),
        _attempt(
            2,
            AttemptStatus.SUCCEEDED,
            metrics={"manifest": recorded, "internal": "not part of the receipt"},
        ),
        _attempt(
            3,
            AttemptStatus.SUCCEEDED,
            metrics={"manifest": {"pipeline_name": "newest, not committed"}},
        ),
    ]
    monkeypatch.setattr(wf_api, "get_optional_job_store", lambda: _Store(job, *attempts))

    response = _get(_Pool())
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["attempt_id"] == "att-2"
    assert body["execution_manifest"] == recorded
    assert "internal" not in body["execution_manifest"]
    assert "not part of the receipt" not in response.text


def test_a_stored_host_name_is_not_served(registry, monkeypatch) -> None:
    """A manifest stored before 2026-12-30 holds the server's host name."""
    _finished(registry)
    recorded = {
        "pipeline_name": "wf",
        "environment": {"python_version": "3.11", "hostname": "gpu-front-01"},
    }
    attempt = _attempt(1, AttemptStatus.SUCCEEDED, metrics={"manifest": recorded})
    store = _Store(_job(JobStatus.COMPLETED), attempt)
    monkeypatch.setattr(wf_api, "get_optional_job_store", lambda: store)

    response = _get(_Pool())
    assert (
        response.status_code,
        response.json()["execution_manifest"]["environment"],
        "gpu-front-01" in response.text,
    ) == (200, {"python_version": "3.11"}, False)


# ── failed and running runs ─────────────────────────────────────────────────


def test_a_failed_step_with_partial_output(registry) -> None:
    record = _run(registry, "failed")
    record.set_step("prepare", status="succeeded")
    record.set_step("segment", status="failed", error="run() raised: out of memory")
    record.set_step("report", status="skipped", error="skipped due to earlier failure")
    record.results["steps"] = {"prepare": _outputs(f"runs/{RUN}/prepare/t.json")}
    record.update(error="segment: run() raised: out of memory")
    got = _manifest(_Pool(_row("prepare", "t.json"), _row("segment", "half.png")))
    assert (got.status, got.partial) == ("failed", True)
    assert got.error == "segment: run() raised: out of memory"
    assert [(s.name, s.status) for s in got.steps] == [
        ("prepare", "succeeded"),
        ("segment", "failed"),
        ("report", "skipped"),
    ]
    assert got.steps[1].error == "run() raised: out of memory"
    assert [(o.step, o.partial) for o in got.outputs] == [("prepare", False), ("segment", True)]


def test_a_running_run_lists_what_its_finished_steps_stored(registry) -> None:
    record = _run(registry, "running")
    record.set_step("prepare", status="succeeded")
    record.set_step("segment", status="running")
    got = _manifest(_Pool(_row("prepare", "t.json", sha256_state="pending", etag="e-2")))
    assert (got.status, got.partial, got.finished_at) == ("running", True, None)
    [out] = got.outputs
    assert (out.step, out.partial, out.checksum.state) == ("prepare", False, "pending")


def test_the_durable_jobs_verdict_wins_as_in_the_results_route(registry, monkeypatch) -> None:
    _run(registry, "succeeded")
    store = _Store(_job(JobStatus.CANCELLED))
    monkeypatch.setattr(wf_api, "get_optional_job_store", lambda: store)
    results = _get(_Pool(), path="results").json()
    got = _manifest(_Pool())
    assert got.status == results["execution_status"] == "cancelled"
    assert got.partial is True


def test_a_run_known_only_as_a_job(registry, monkeypatch) -> None:
    failed = _attempt(1, AttemptStatus.FAILED, exit_reason="workflow run failed: boom")
    store = _Store(_job(JobStatus.FAILED), failed)
    monkeypatch.setattr(wf_api, "get_optional_job_store", lambda: store)
    got = _manifest(_Pool(_row("segment", "half.png")))
    assert (got.status, got.error) == ("failed", "workflow run failed: boom")
    assert got.steps == []
    assert [w.section for w in got.warnings] == ["outputs", "steps", "inputs"]
    assert [(o.step, o.partial) for o in got.outputs] == [("segment", None)]
    assert _get(_Pool(_row("segment", "half.png"))).json()["execution_manifest"] is None


# ── a run without a bucket ──────────────────────────────────────────────────


def _bucketless(registry: Any) -> None:
    record = _run(registry, "succeeded", bucket="")
    record.set_step("prepare", status="succeeded")
    record.results["blobs"] = {f"wf-runner-output/runs/{RUN}/prepare/t.json": b"{}\n"}


def test_outputs_held_in_the_run_record_say_so(registry) -> None:
    _bucketless(registry)
    got = _manifest()
    [out] = got.outputs
    assert (out.step, out.storage, out.size_bytes) == ("prepare", "run_record", 3)
    assert out.checksum is None
    assert [w.section for w in got.warnings] == ["inputs"]


def test_a_finished_jobs_bucket_copy_replaces_the_held_output(registry, monkeypatch) -> None:
    _bucketless(registry)
    key = f"jobs/job-1/attempt_1/runs/{RUN}/prepare/t.json"
    stored = {
        "name": f"runs/{RUN}/prepare/t.json",
        "source_ref": f"s3://results/{key}",
        "content_hash": SHA,
        "size_bytes": 3,
    }
    attempt = _attempt(1, AttemptStatus.SUCCEEDED, metrics={"artifacts": [stored]})
    store = _Store(_job(JobStatus.COMPLETED), attempt)
    monkeypatch.setattr(wf_api, "get_optional_job_store", lambda: store)
    [out] = _manifest().outputs
    assert (out.bucket, out.key, out.step) == ("results", key, "prepare")
    assert (out.storage, out.checksum.value, out.checksum.state) == ("object_store", SHA, "pending")


# ── inputs ──────────────────────────────────────────────────────────────────


def test_inputs_come_from_the_pinned_definition_and_the_parameters(
    registry, monkeypatch, tmp_path: Path
) -> None:
    stage = {"params": ["image", "absent"], "prefixes": ["calib/"]}
    definition = {"steps": [{"name": "prepare", "stage_inputs": stage}, {"name": "segment"}]}
    (tmp_path / "workflow.json").write_text(json.dumps(definition), encoding="utf-8")
    _run(
        registry, "running", image="raw/a.tif", refs=["s3://other/x.csv"], note="raw/b", link=SIGNED
    )
    store = _Store(_job(JobStatus.RUNNING, source_path=str(tmp_path)))
    monkeypatch.setattr(wf_api, "get_optional_job_store", lambda: store)
    got = _manifest(_Pool())
    assert [(i.bucket, i.key, i.prefix, i.parameter, i.step) for i in got.inputs] == [
        (BUCKET, None, None, "bucket", None),
        (BUCKET, "raw/a.tif", None, "image", "prepare"),
        (BUCKET, None, "calib/", None, "prepare"),
        ("other", "x.csv", None, "refs", None),
    ]
    assert got.warnings == []


# ── access, secrets, bounds ─────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("user", "project"), [("bob", "project-a"), ("bob", "project-b"), ("alice", "project-b")]
)
def test_another_callers_run_is_refused_as_by_the_results_route(registry, user, project) -> None:
    _finished(registry)
    results = _get(user=user, project=project, path="results")
    manifest = _get(user=user, project=project)
    assert manifest.status_code == results.status_code == 403
    assert manifest.json() == results.json()
    assert manifest.headers[ERROR_CODE_HEADER] == results.headers[ERROR_CODE_HEADER]


def test_an_unknown_run_is_404(registry) -> None:
    assert _get().status_code == 404


TOKEN = "sk-" + "proj-abcdef123456"


def _leaky(registry: Any) -> None:
    """A run whose parameters, errors, outputs and routing carry secrets."""
    record = _run(registry, "failed", api_key=TOKEN, source=SIGNED)
    record.set_step("fetch", status="failed", error=f"GET {SIGNED} failed", extra={})
    record.results.update(
        steps={"fetch": _outputs(SIGNED, f"s3://{OUT}/a.bin?X-Amz-Signature=feed", "ok.bin")},
        _routing={"fetch": {"given_model": SIGNED, "api_base": "https://u:pw@llm.example"}},
    )
    record.update(error=f"fetch: GET {SIGNED} failed with Authorization: Bearer {TOKEN}")


@pytest.mark.parametrize("secret", ["X-Amz", "AKIA", "feed", TOKEN, "u:pw"])
def test_no_credential_or_presigned_url(registry, secret: str) -> None:
    _leaky(registry)
    response = _get(_Pool())
    assert response.status_code == 200, response.text
    assert secret not in response.text


def test_execution_manifest_redacts_nested_credentials(registry, monkeypatch) -> None:
    _leaky(registry)
    recorded = {
        "pipeline_name": "wf",
        "trigger": "api",
        "provenance": {
            "job_id": "job-1",
            "spec": {
                "params": {
                    "api_key": TOKEN,
                    "password": "nested-test-secret",
                    "authToken": "nested-auth-token",
                    "OPENAI_KEY": "nested-openai-key",
                    "accessKeyId": "nested-access-key-id",
                    "secretAccessKey": "nested-secret-access-key",
                    "credentials": {"sessionToken": "nested-session-token"},
                    "source": SIGNED,
                }
            },
        },
        "model_pins": [{"name": "sam3", "version": "1"}],
        "environment": {"python_version": "3.11"},
        "code_versions": [{"commit_sha": "abc123"}],
    }
    attempt = _attempt(1, AttemptStatus.FAILED, metrics={"manifest": recorded})
    monkeypatch.setattr(
        wf_api, "get_optional_job_store", lambda: _Store(_job(JobStatus.FAILED), attempt)
    )

    response = _get(_Pool())
    assert response.status_code == 200, response.text
    body = response.json()
    params = body["execution_manifest"]["provenance"]["spec"]["params"]
    assert params == {
        "api_key": "<redacted>",
        "password": "<redacted>",
        "authToken": "<redacted>",
        "OPENAI_KEY": "<redacted>",
        "accessKeyId": "<redacted>",
        "secretAccessKey": "<redacted>",
        "credentials": "<redacted>",
        "source": "<redacted>",
    }
    assert (
        body["execution_manifest"]["provenance"]["job_id"],
        body["execution_manifest"]["model_pins"],
        body["execution_manifest"]["environment"],
        body["execution_manifest"]["code_versions"],
    ) == (
        "job-1",
        recorded["model_pins"],
        recorded["environment"],
        recorded["code_versions"],
    )
    assert recorded["provenance"]["spec"]["params"]["api_key"] == TOKEN
    for secret in (
        TOKEN,
        "nested-test-secret",
        "nested-auth-token",
        "nested-openai-key",
        "nested-access-key-id",
        "nested-secret-access-key",
        "nested-session-token",
        "X-Amz",
        ACCESS_KEY,
        "feed",
    ):
        assert secret not in response.text


def test_an_output_that_is_a_url_is_left_out_with_a_warning(registry) -> None:
    _leaky(registry)
    got = _manifest(_Pool())
    assert got.steps[0].error == "GET https://store.example/b/k.bin failed"
    assert [o.key for o in got.outputs] == ["ok.bin"]
    assert any("2 output(s)" in w.reason for w in got.warnings)


def test_unreadable_provenance_is_a_warning_not_a_failure(registry) -> None:
    _finished(registry)
    for pool in (None, _Pool(broken=True)):
        got = _manifest(pool)
        assert len(got.outputs) == 2 and all(o.checksum is None for o in got.outputs)
        assert "outputs" in [w.section for w in got.warnings]


def test_outputs_are_paged(registry) -> None:
    _run(registry, "running")
    long = "n" * 900  # a key longer than a cursor may be
    pool = _Pool(*[_row("s", f"{long}{i}") for i in range(5)])
    seen, cursor = [], None
    for expected in (2, 2, 1):
        query = {"limit": 2, **({"cursor": cursor} if cursor else {})}
        page = _manifest(pool, **query)
        assert (len(page.outputs), page.outputs_total) == (expected, 5)
        seen += [o.key[-1] for o in page.outputs]
        cursor = page.next_cursor
    assert seen == list("01234") and cursor is None


def test_a_cursor_that_cannot_be_used_is_a_typed_400(registry) -> None:
    _run(registry, "running")
    token = _manifest(_Pool(*[_row("s", n) for n in "ab"]), limit=1).next_cursor
    for pool, cursor in ((_Pool(), "nonsense"), (_Pool(_row("s", "z")), token)):
        refused = _get(pool, cursor=cursor)
        assert refused.status_code == 400
        assert refused.headers[ERROR_CODE_HEADER] == "workflows.bad_request"
    assert _get(_Pool(), limit=wrm.MAX_OUTPUTS + 1).status_code == 422


def test_a_section_over_its_cap_is_named(registry, monkeypatch) -> None:
    record = _run(registry, "running")
    monkeypatch.setattr(wrm, "SECTION_LIMIT", 1)
    for name in ("a", "b"):
        record.set_step(name, status="running")
    got = _manifest(_Pool())
    assert [s.name for s in got.steps] == ["a"] and got.truncated == ["steps"]


# ── review of pull request 230 ──────────────────────────────────────────────


class _Uploads:
    """Accepts what an in-process step uploads through ``ctx.s3``."""

    def __init__(self) -> None:
        self.written: list[str] = []

    def put_object(self, *, Bucket: str, Key: str, **_kw: Any) -> dict[str, Any]:
        self.written.append(f"{Bucket}/{Key}")
        return {}


def _llm(name: str, *after: str, **spec: Any) -> dict[str, Any]:
    config = {"prompt_template": "hi", **spec.pop("config", {})}
    entry = "umrs.pipeline_sdk.templates.llm_step:LLMStep"
    return {"name": name, "entrypoint": entry, "depends_on": list(after), "config": config, **spec}


def _execute(record: Any, *steps: dict[str, Any], **kwargs: Any) -> None:
    runner.run_workflow_record(
        record, source_path=None, workflow_json={"name": "wf", "steps": list(steps)}, **kwargs
    )


@pytest.fixture
def real_runner(monkeypatch):
    """The real runner with mocked model answers and a store double."""
    store = _Uploads()
    monkeypatch.setenv("UMRS_LLM_MOCK", "1")
    monkeypatch.delenv("UMRS_STEP_ROUTER_MOCK", raising=False)
    monkeypatch.delenv("UMRS_STEP_EXECUTOR", raising=False)
    monkeypatch.setattr(
        runner, "_resolve_s3_client", lambda record, *_a, **_k: (store, record.params["bucket"])
    )
    return store


def _router() -> StepRouter:
    endpoint = {"litellm_url": "http://gw", "served_model_name": "other", "job_id": "ep-1"}
    return StepRouter(
        find_models=lambda *_a, **_k: [{"name": "other", "scope": "system"}],
        find_endpoint=lambda *_a, **_k: endpoint,
    )


def test_a_cancelled_run_lists_what_its_finished_steps_declared(
    registry, real_runner, monkeypatch
) -> None:
    record = _run(registry, "submitted")
    success, seen = runner._record_step_success, []

    def _cancel_after(**kwargs: Any) -> None:
        success(**kwargs)
        seen.append(_manifest(_Pool()))  # still running
        record.cancel_requested = True

    monkeypatch.setattr(runner, "_record_step_success", _cancel_after)
    _execute(record, _llm("a"), _llm("b", "a"))
    [running], cancelled = seen, _manifest(_Pool())
    assert (running.status, cancelled.status) == ("running", "cancelled")
    for got in (running, cancelled):
        assert [f"{o.bucket}/{o.key}" for o in got.outputs] == real_runner.written
        assert [(o.step, o.partial) for o in got.outputs] == [("a", False)]
    listed = _get(_Pool(), path="outputs").json()["outputs"]
    assert [f"{o['bucket']}/{o['key']}" for o in listed] == real_runner.written


@pytest.mark.parametrize(
    ("params", "config", "used"),
    [({}, {"model": "pinned"}, "pinned"), ({"model": "asked"}, {}, "asked"), ({}, {}, "other")],
)
def test_the_model_is_what_the_step_was_given(registry, real_runner, params, config, used) -> None:
    record = _run(registry, "submitted", **params)
    _execute(record, _llm("a", requires=["chat"], config=config), router=_router())
    assert record.steps["a"].extra["extra"]["model"] == used
    assert record.results["_routing"]["a"]["model"] == "other"
    got = _manifest(_Pool())
    assert [s.model for s in got.steps] == [used] and [m.id for m in got.models] == [used]
    assert "models" not in [w.section for w in got.warnings]


def test_a_staged_step_never_gets_the_routers_model() -> None:
    class _Staged:
        def bind_run(self) -> None: ...

    config = {"model": "other"}
    assert runner._given_model(config, ["model"], _Staged()) is None
    assert runner._given_model(config, [], _Staged()) == "other"
    assert runner._given_model(config, ["model"], object()) == "other"


@pytest.mark.parametrize(
    ("route", "result"), [({"model": "other"}, {}), ({"given_model": None}, {"model": "default"})]
)
def test_an_unrecorded_model_is_null_with_a_warning(registry, route, result) -> None:
    record = _run(registry, "running")
    record.set_step("a", status="succeeded", extra={"extra": result})
    record.results["_routing"] = {"a": route}
    got = _manifest(_Pool())
    assert got.steps[0].model is None and got.models == []
    [warning] = [w for w in got.warnings if w.section == "models"]
    assert warning.reason.endswith(": a")


def test_two_held_outputs_with_one_key(registry, monkeypatch) -> None:
    """The job names its copies without their bucket, so both have one name
    and one object, which holds the last one written."""
    record = _run(registry, "succeeded", bucket="")
    record.results["blobs"] = {"wf-runner-output/x.json": b"1", "scratch/x.json": b"22"}
    stored = [
        {
            "name": "x.json",
            "source_ref": "s3://results/j/x.json",
            "content_hash": h,
            "size_bytes": n,
        }
        for h, n in (("c" * 64, 1), ("d" * 64, 2))
    ]
    attempt = _attempt(1, AttemptStatus.SUCCEEDED, metrics={"artifacts": stored})
    store = _Store(_job(JobStatus.COMPLETED), attempt)
    monkeypatch.setattr(wf_api, "get_optional_job_store", lambda: store)
    assert [(o.bucket, o.storage, o.size_bytes) for o in _manifest().outputs] == [
        ("results", "object_store", 2),
        ("wf-runner-output", "run_record", 1),
    ]


def test_a_whole_bucket_is_an_input(registry, monkeypatch, tmp_path: Path) -> None:
    stage = {"prefixes": ["s3://alice.p.ref/", "s3://alice.p.ok/a/"]}
    definition = {"steps": [{"name": "s", "stage_inputs": stage}]}
    (tmp_path / "workflow.json").write_text(json.dumps(definition), encoding="utf-8")
    _run(registry, "running")
    store = _Store(_job(JobStatus.RUNNING, source_path=str(tmp_path)))
    monkeypatch.setattr(wf_api, "get_optional_job_store", lambda: store)
    assert [(i.bucket, i.prefix, i.step) for i in _manifest(_Pool()).inputs] == [
        (BUCKET, None, None),
        ("alice.p.ref", None, "s"),
        ("alice.p.ok", "a/", "s"),
    ]


def test_a_finished_job_without_its_record_says_outputs_may_be_missing(
    registry, monkeypatch
) -> None:
    store = _Store(_job(JobStatus.COMPLETED))
    monkeypatch.setattr(wf_api, "get_optional_job_store", lambda: store)
    got = _manifest(_Pool())
    assert (got.status, got.outputs) == ("succeeded", [])
    assert [w.reason for w in got.warnings if w.section == "outputs"] == [wrm._NO_DECLARED]


def test_a_run_that_fell_back_to_memory_lists_each_output_once(registry, monkeypatch) -> None:
    """The run names a bucket but the server had no usable store settings."""
    monkeypatch.setenv("UMRS_LLM_MOCK", "1")
    monkeypatch.setattr(runner, "_find_s3cfg", lambda: None)
    monkeypatch.setattr(runner, "_project_bound_s3", lambda *_a: None)
    record = _run(registry, "submitted")
    _execute(record, _llm("a"), _llm("b", "a"))
    got = _manifest(_Pool())
    assert [(o.bucket, o.step, o.role, o.storage) for o in got.outputs] == [
        ("wf-runner-output", "a", "step_output", "run_record"),
        ("wf-runner-output", "b", "final", "run_record"),
    ]
    assert got.outputs_total == 2


def test_a_declared_output_that_is_not_held_is_left_out(registry) -> None:
    record = _run(registry, "succeeded", bucket="")
    record.results.update(
        blobs={"wf-runner-output/a": b"1"}, steps={"s": _outputs("a", "never-written")}
    )
    got = _manifest()
    assert [(o.key, o.step) for o in got.outputs] == [("a", "s")]
    assert any("1 declared output(s) are not known" in w.reason for w in got.warnings)
