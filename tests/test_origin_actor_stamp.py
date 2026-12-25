"""ADR-118 D-7: the server records who submits a knowledge-writing job.

``POST /umrs/jobs`` took a ``knowledge_ingest`` without reading the actor
headers, so an agent's rows landed established, and the ingest of a run's
outputs forgot who had asked for the run.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from umrs.api import jobs as jobs_api
from umrs.jobs import knowledge_adapters as ka
from umrs.jobs.models import JobType
from umrs.knowledge.session_turns import tier_stamp
from umrs.server.job_tracking_handler import DurableJobCommandBackend

AGENT = {"x-r4-actor": "agent"}
_MARKED = [
    AGENT,
    {"x-umrs-actor": "agent"},
    {"x-umrs-actor": "user", "x-r4-actor": "companion"},
    {"x-r4-scope": "a-work-level"},
]


class _JobStore:
    def __init__(self) -> None:
        self.created: list[dict[str, Any]] = []

    def create_job(self, **row: Any) -> str:
        self.created.append(row)
        return "job-1"

    create_fan_out_graph = create_job

    def enqueue_job(self, _job_id: str) -> None:
        return None

    def get_job(self, _job_id: str) -> Any:
        kind = SimpleNamespace(value="data_ingestion")
        return SimpleNamespace(job_id="job-1", job_type=kind, to_dict=dict)

    def get_attempts_for_job(self, _job_id: str) -> list[Any]:
        return []

    def _get_conn(self) -> Any:
        raise RuntimeError("no catalog store in this test")


@pytest.fixture
def submit(monkeypatch):
    """``submit(headers, **body)``: the answer and the row the store got."""
    monkeypatch.setenv("UMRS_AUTH_MODE", "mvp")
    monkeypatch.delenv("UMRS_HANDSHAKE_HMAC_SECRET", raising=False)
    store = _JobStore()
    app = FastAPI()
    app.include_router(jobs_api.router)
    app.dependency_overrides[jobs_api.get_job_store] = lambda: store
    client = TestClient(app)

    def send(headers: dict[str, str], **body: Any) -> tuple[Any, dict[str, Any] | None]:
        body = {"project_id": "proj-a", "user_id": "alice", "spec": {}, **body}
        who = {"X-Verified-Project-Id": "proj-a", "X-User-Id": "alice"}
        answer = client.post("/umrs/jobs", json=body, headers={**who, **headers})
        return answer, store.created[-1] if store.created else None

    return send


@pytest.mark.parametrize("job_type", ["knowledge_ingest", "knowledge_understand"])
@pytest.mark.parametrize("headers", _MARKED)
def test_an_agents_submit_lands_proposed(submit, headers, job_type):
    answer, row = submit(headers, job_type=job_type, spec={"origin_actor": "user"})
    assert answer.status_code == 201, answer.text
    assert row["spec"]["origin_actor"] == "agent"
    assert tier_stamp(row["spec"], "job-1", "alice")[0] is True


@pytest.mark.parametrize(("claimed", "recorded"), [("user", None), ("agent", "agent")])
def test_a_persons_claim_only_ever_lowers_the_tier(submit, claimed, recorded):
    _, row = submit({}, job_type="knowledge_ingest", spec={"origin_actor": claimed})
    assert row["spec"].get("origin_actor") == recorded


def test_every_fan_out_child_is_stamped(submit):
    children = [
        {"job_type": "knowledge_ingest", "spec": {"origin_actor": "user"}},
        {"job_type": "knowledge_understand"},
    ]
    answer, row = submit(AGENT, job_type="knowledge_ingest", fan_out_jobs=children)
    assert answer.status_code == 201, answer.text
    specs = [row["parent_spec"], *(child["spec"] for child in row["children"])]
    assert [spec.get("origin_actor") for spec in specs] == ["agent"] * 3


def test_a_child_spec_of_pairs_is_refused(submit):
    """The store made a dict of it, after every check had passed it over."""
    child = {"job_type": "knowledge_ingest", "spec": [["kept_origin", "vouched"]]}
    answer, row = submit(AGENT, job_type="knowledge_verify", fan_out_jobs=[child])
    assert (answer.status_code, row) == (400, None), answer.text


@pytest.mark.parametrize("headers", [{}, AGENT])
@pytest.mark.parametrize("as_child", [False, True])
def test_no_client_submits_an_embed_job(submit, headers, as_child):
    """Its sources pair a document with any object key: the text of a
    person's established chunks could be replaced."""
    spec = {"sources": [{"artifact_id": "art-1", "source_ref": "another/key"}]}
    body: dict[str, Any] = {"job_type": "knowledge_embed", "spec": spec}
    if as_child:
        body = {"job_type": "knowledge_verify", "fan_out_jobs": [body]}
    answer, row = submit(headers, **body)
    assert (answer.status_code, row) == (400, None), answer.text
    assert "queued by the server only" in answer.text


def test_a_job_that_writes_no_knowledge_keeps_its_spec(submit):
    """Its spec is its idempotency key: the actor must not split it."""
    _, row = submit(AGENT, job_type="knowledge_verify", spec={"n": 1})
    assert "origin_actor" not in row["spec"]


@pytest.mark.parametrize(("claimed", "recorded"), [("user", None), ("agent", "agent")])
def test_the_zmq_submit_drops_a_claim_to_be_the_person(claimed, recorded):
    store = _JobStore()
    spec = {"bucket": "b", "s3_key": "k", "project_id": "proj-a", "origin_actor": claimed}
    payload = {"project_id": "proj-a", "job_type": "data_ingestion", "spec": spec}
    answer = DurableJobCommandBackend(store).submit("alice", json.dumps(payload), is_admin=True)
    assert json.loads(answer)["status"] == "ok", answer
    assert store.created[0]["spec"].get("origin_actor") == recorded


@pytest.mark.parametrize("run_spec", [{"origin_actor": "agent"}, {}])
def test_the_ingest_of_a_runs_outputs_inherits_the_actor(monkeypatch, run_spec):
    sent: list[Any] = []
    service = SimpleNamespace(submit_job=lambda job: sent.append(job) or "job-2")
    monkeypatch.setattr("umrs.jobs.service.get_job_service", lambda: service)
    monkeypatch.setattr(ka, "_store_artifact_provenance", lambda *_a: None)
    monkeypatch.setattr(ka, "_create_produced_by_edges", lambda *_a: None)
    run = SimpleNamespace(job_id="job-1", user_id="alice", priority=0, spec=run_spec)
    output = {"artifact_id": "a1", "content_hash": "c1", "source_ref": "s3://b/k"}
    ka._enqueue_ingest_chain([output], "b", "proj-a", "alice", run, None, "relax", "*")
    assert [job.job_type for job in sent] == [
        JobType.KNOWLEDGE_INGEST,
        JobType.KNOWLEDGE_UNDERSTAND,
    ]
    origins = [ka._ingest_contributor(job, "proj-a").origin_actor for job in sent]
    assert origins == [run_spec.get("origin_actor", "user")] * 2


def test_the_embed_job_inherits_the_understand_jobs_actor(monkeypatch):
    sent: list[Any] = []
    service = SimpleNamespace(submit_job=lambda job: sent.append(job) or "job-2")
    monkeypatch.setattr("umrs.jobs.service.get_job_service", lambda: service)
    for spec in ({"origin_actor": "agent", "scope_path": "s-1"}, {"origin_actor": ""}):
        job = SimpleNamespace(job_id="job-1", priority=0, spec=spec)
        ka._enqueue_embed_job("proj-a", "alice", job, [{"artifact_id": "a1"}])
    assert [job.job_type for job in sent] == [JobType.KNOWLEDGE_EMBED] * 2
    carried = [{k: j.spec.get(k) for k in ("origin_actor", "scope_path")} for j in sent]
    assert carried == [
        {"origin_actor": "agent", "scope_path": "s-1"},
        {"origin_actor": None, "scope_path": None},
    ]
