"""ADR-115 D-7 (slice S8): chunked selections and input batches, through the
selection module and the plan, commit, trigger and status routes. The job
store's half (cap, retry, cancel, restart) is ``test_workflow_batch_store.py``.
"""

from __future__ import annotations

import inspect
import json
import threading
from types import SimpleNamespace
from typing import Any

import pytest
from test_workflow_plans import _h
from test_workflow_selection import (
    _ROUTE_WF,
    BUCKET,
    SHA_A,
    SHA_B,
    _code,
    _commit,
    _decl,
    _freeze,
    _Named,
    _plan,
    _post,
    _ref,
    _World,
    routes,  # noqa: F401 - fixture
    world,  # noqa: F401 - fixture
)
from umrs.jobs.models import Job, JobStatus, RestartPolicy
from umrs.jobs.store import DuplicateJobError
from umrs.orchestrator import site_config
from umrs.server import workflow_batch
from umrs.server import workflow_selection as sel


def _fill(world: _World, count: int, size: int = 10) -> list[str]:  # noqa: F811
    keys = [f"set/f{i:03d}.mp4" for i in range(count)]
    for i, key in enumerate(keys):
        world.put(key, f"e{i}", size, f"{i:064x}")
    return [_ref(key) for key in keys]


def _site(monkeypatch, **limits: int) -> None:
    config = site_config.SiteConfig(batch_runs=site_config.BatchRunsConfig(**limits))
    monkeypatch.setattr(site_config, "get_site_config", lambda: config)


# ── the split ──────────────────────────────────────────────────────────────


def test_a_chunked_selection_is_split_and_its_digest_covers_the_split(world):  # noqa: F811
    refs = _fill(world, 5)
    manifest = _freeze(world, refs, mode="chunked", chunk_items=2)
    assert manifest["chunks"] == [2, 2, 1] and len(manifest["items"]) == 5
    other = _freeze(world, refs, mode="chunked", chunk_items=3)
    assert other["items"] == manifest["items"] and other["digest"] != manifest["digest"]


def test_the_sites_chunk_items_is_a_ceiling_a_workflow_may_only_lower(world, monkeypatch):  # noqa: F811
    refs = _fill(world, 6)
    _site(monkeypatch, chunk_items=3)
    assert _freeze(world, refs, mode="chunked", chunk_items=100)["chunks"] == [3, 3]
    assert _freeze(world, refs, mode="chunked", chunk_items=2)["chunks"] == [2, 2, 2]
    assert _freeze(world, refs, mode="chunked", max_items=1)["chunks"] == [1] * 6


def test_a_chunk_keeps_to_the_byte_limit(world):  # noqa: F811
    refs = _fill(world, 4, size=10)
    assert _freeze(world, refs, mode="chunked", max_total_bytes=25)["chunks"] == [2, 2]
    with _Named("too_large"):  # one object larger than any chunk
        _freeze(world, refs, mode="chunked", max_total_bytes=9)


def test_a_selection_of_too_many_chunks_is_refused(world, monkeypatch):  # noqa: F811
    monkeypatch.setattr(sel, "MAX_CHUNKS", 2)
    with _Named("too_many_items"):
        _freeze(world, _fill(world, 3), mode="chunked", chunk_items=1)


def test_stems_are_compared_over_all_chunks(world):  # noqa: F811
    world.put("cam_b/v1.mp4", "e9", 5, SHA_A)
    refs = [_ref("cam_a/v1.mp4"), _ref("cam_b/v1.mp4")]
    with _Named("stem_collision"):
        _freeze(world, refs, form="stems", mode="chunked", chunk_items=1)


def _chunked_params(world: _World, refs: list[str], form: str = "refs", **extra: Any):  # noqa: F811
    block = {"param": "videos", "form": form, "mode": "chunked", "chunk_items": 2, **extra}
    return sel.admit({"selection": block}, {"videos": refs, "x": 1}, world.reader)


def test_the_chunks_partition_the_selection_each_with_its_own_digest(world):  # noqa: F811
    refs = _fill(world, 5)
    whole = _chunked_params(world, refs)
    chunks = sel.chunk_params(whole)
    assert [c["videos"] for c in chunks] == [refs[:2], refs[2:4], refs[4:]]
    assert all(c["x"] == 1 for c in chunks)
    manifests = [c[sel.RESERVED_PARAM] for c in chunks]
    assert sum((m["items"] for m in manifests), []) == whole[sel.RESERVED_PARAM]["items"]


def test_a_chunks_manifest_is_its_own_and_names_the_selection(world):  # noqa: F811
    whole = _chunked_params(world, _fill(world, 5))
    chunks = sel.chunk_params(whole)
    manifests = [c[sel.RESERVED_PARAM] for c in chunks]
    assert [m["digest"] for m in manifests] == [sel.manifest_digest(m["items"]) for m in manifests]
    assert {m["chunk"]["selection_digest"] for m in manifests} == {sel.digest_of(whole)}
    assert [sel.chunk_count(c) for c in chunks] == [0, 0, 0]  # a chunk is one run


def test_a_stems_chunk_gets_its_own_stems(world):  # noqa: F811
    whole = _chunked_params(world, _fill(world, 3), form="stems")
    assert [c["videos"] for c in sel.chunk_params(whole)] == [["f000", "f001"], ["f002"]]


# ── input batches ──────────────────────────────────────────────────────────


_SHA = {"cam_a/v1.mp4": SHA_A, "cam_a/v2.mp4": SHA_B}


class _Uploads:
    def __init__(self, *rows: tuple[str, str, str, str]) -> None:
        self.rows = rows

    def list(self, *, owner, batch_id, status, limit):
        found = [
            SimpleNamespace(target_bucket=BUCKET, target_key=key, sha256_declared=_SHA.get(key))
            for who, batch, state, key in self.rows
            if (who, batch, state) == (owner, batch_id, status)
        ]
        return found[:limit]


@pytest.fixture
def uploads(monkeypatch):
    from umrs.api import intake_uploads

    store = _Uploads(
        ("alice", "b-1", "verified", "cam_a/v2.mp4"),
        ("alice", "b-1", "verified", "cam_a/v1.mp4"),
        ("alice", "b-1", "uploading", "cam_a/late.mp4"),
        ("bob", "b-2", "verified", "cam_a/v1.mp4"),
    )
    monkeypatch.setattr(intake_uploads, "_store", store)
    return store


def _batch_freeze(world: _World, batch_id: str, owner: str = "alice"):  # noqa: F811
    from dataclasses import replace

    reader = replace(world.reader(), batch=lambda name: sel._batch_objects(owner, name))
    return sel.freeze(_decl(), sel.parse_request({"input_batch": batch_id}), reader)


def test_an_input_batch_is_the_owners_verified_objects(world, uploads):  # noqa: F811
    manifest = _batch_freeze(world, "b-1")
    assert [i["key"] for i in manifest["items"]] == ["cam_a/v1.mp4", "cam_a/v2.mp4"]
    refs = [_ref("cam_a/v1.mp4"), _ref("cam_a/v2.mp4")]
    assert manifest["digest"] == _freeze(world, refs)["digest"]


def test_another_persons_batch_reads_as_empty(world, uploads):  # noqa: F811
    with _Named("object_missing"):
        _batch_freeze(world, "b-2")


def test_an_input_batch_rejects_duplicate_object_records(world, uploads, routes, monkeypatch):  # noqa: F811
    from dataclasses import replace

    client, store, world, _ = routes
    monkeypatch.setattr(
        sel,
        "store_reader",
        lambda owner, _project, _params: replace(
            world.reader(), batch=lambda batch_id: sel._batch_objects(owner, batch_id)
        ),
    )
    uploads.rows = (*uploads.rows, ("alice", "b-1", "verified", "cam_a/v1.mp4"))

    response = _post(
        client,
        "trigger",
        {"parameters": {"videos": {"input_batch": "b-1"}}},
    )

    assert _code(response) == (400, "selection.duplicate_ref")
    assert store.jobs == {}
    assert world.heads == []


def test_an_input_batch_that_cannot_be_read_is_a_named_refusal(world, uploads, monkeypatch):  # noqa: F811
    def down(**_kw):
        raise RuntimeError("database down")

    monkeypatch.setattr(uploads, "list", down)
    with _Named("input_batch_unavailable"):
        _batch_freeze(world, "b-1")
    with _Named("input_batch_unavailable"):  # a reader without batches
        sel.freeze(_decl(), sel.parse_request({"input_batch": "b-1"}), world.reader())


def test_a_large_input_batch_is_refused(world, uploads, monkeypatch):  # noqa: F811
    monkeypatch.setattr(sel, "MAX_BATCH_ITEMS", 1)
    with _Named("too_many_items"):
        _batch_freeze(world, "b-1")


def test_an_input_batch_is_read_once_for_the_run_and_its_manifest(world):  # noqa: F811
    """An upload verified in the middle joins both or neither."""
    from dataclasses import replace

    rows = [(BUCKET, "cam_a/v1.mp4", SHA_A), (BUCKET, "cam_a/v2.mp4", SHA_B)]
    reads: list[str] = []

    def batch(name: str) -> list[tuple[str, str, str]]:
        reads.append(name)
        return rows[: len(reads)]

    params = sel.admit(
        {"selection": {"param": "videos", "form": "refs"}},
        {"videos": {"input_batch": "b-1"}},
        lambda: replace(world.reader(), batch=batch),
    )
    items = params[sel.RESERVED_PARAM]["items"]
    assert reads == ["b-1"]
    assert params["videos"] == [_ref(item["key"]) for item in items] == [_ref("cam_a/v1.mp4")]


def test_an_input_batch_is_the_uploaded_bytes_not_the_key(world, uploads):  # noqa: F811
    """Another verified upload replaced the object; the batch's record still
    reads verified."""
    world.put("cam_a/v1.mp4", "e1-new", 10, "c" * 64)
    with _Named("input_changed"):
        _batch_freeze(world, "b-1")
    assert _freeze(world, [_ref("cam_a/v1.mp4")])  # named as an object, it is selectable


def test_a_batch_with_more_records_than_are_read_is_never_selected_in_part(
    world,  # noqa: F811
    uploads,
    monkeypatch,
):
    """One key uploaded twice hides the third record, which was not read."""
    monkeypatch.setattr(sel, "MAX_BATCH_ITEMS", 1)
    uploads.rows = (uploads.rows[0], uploads.rows[0], uploads.rows[1])
    with _Named("too_many_items"):
        _batch_freeze(world, "b-1")


# ── reading many objects ───────────────────────────────────────────────────


@pytest.mark.parametrize("mode", ["one_run", "chunked"])
def test_a_listed_selection_has_the_same_ceiling_as_a_batch(world, monkeypatch, mode):  # noqa: F811
    monkeypatch.setattr(sel, "MAX_BATCH_ITEMS", 2)
    refs = _fill(world, 3)
    with _Named("too_many_items"):
        _freeze(world, refs, mode=mode)
    assert world.heads == []  # refused before any object is read
    assert len(_freeze(world, refs[:2], mode=mode)["items"]) == 2


def test_objects_are_read_side_by_side_but_only_a_few_at_a_time(world):  # noqa: F811
    from dataclasses import replace

    refs, met, active = _fill(world, 40), threading.Barrier(2), []
    reader, lock = world.reader(), threading.Lock()
    most = [0]

    def live(bucket: str, key: str):
        with lock:
            active.append(key)
            most[0] = max(most[0], len(active))
        if key.endswith(("f000.mp4", "f001.mp4")):
            met.wait(timeout=10)  # neither returns unless both are being read
        with lock:
            active.remove(key)
        return reader.live(bucket, key)

    manifest = sel.freeze(_decl(), sel.parse_request(refs), replace(reader, live=live))
    assert [_ref(item["key"]) for item in manifest["items"]] == refs
    assert 2 <= most[0] <= sel._READERS


def test_a_missing_object_stops_the_reading(world):  # noqa: F811
    refs = _fill(world, 500)
    with _Named("object_missing"):
        _freeze(world, [_ref("set/gone.mp4"), *refs])
    assert len(world.heads) < 500


@pytest.mark.parametrize(
    "route", ["trigger_workflow", "trigger_run_definition", "plan_workflow", "commit_workflow"]
)
def test_the_routes_that_read_objects_run_off_the_event_loop(route):
    """FastAPI runs a plain ``def`` route in its threadpool."""
    from umrs.api import workflows

    assert not inspect.iscoroutinefunction(getattr(workflows, route))


# ── the routes ─────────────────────────────────────────────────────────────


def _graph_store(store: Any) -> Any:
    """The fan-out half of the plan tests' in-memory store."""

    def add(job_id: str, spec: dict, key: str, **fields: Any) -> None:
        store.jobs[job_id] = Job(
            job_id=job_id,
            spec=spec,
            idempotency_key=key,
            priority=0,
            restart_policy=RestartPolicy.ON_CRASH,
            **fields,
        )

    def create_fan_out_graph(*, children, parent_spec, parent_job_type, **options):
        key = options.get("idempotency_key")
        for job in store.jobs.values():
            if key and job.idempotency_key == key:
                raise DuplicateJobError(job.job_id)
        common = {
            "project_id": options["project_id"],
            "user_id": options["user_id"],
            "job_type": parent_job_type,
            "desired_max_attempts": options["max_attempts"],
        }
        ids = [f"chunk-job-{i}" for i in range(len(children))]
        for job_id, child in zip(ids, children, strict=True):
            add(job_id, child["spec"], job_id, status=JobStatus.QUEUED, **common)
        add(
            "parent",
            parent_spec,
            key or "parent",
            status=JobStatus.RUNNING,
            fan_out_child_job_ids=ids,
            **common,
        )
        return "parent"

    store.create_fan_out_graph = create_fan_out_graph
    store.get_jobs_batch = lambda ids: {i: store.jobs[i] for i in ids if i in store.jobs}
    store.list_jobs = lambda **_kw: []  # the parent is not among the newest rows
    store.find_job_id_by_spec_value = lambda _type, field, value: next(
        (j.job_id for j in store.jobs.values() if j.spec.get(field) == value), None
    )
    return store


@pytest.fixture
def chunked(routes, monkeypatch):  # noqa: F811
    """The ``sel`` workflow of the selection tests, declared chunked."""
    client, store, world, _ = routes  # noqa: F811
    block = {**_ROUTE_WF["selection"], "mode": "chunked", "max_items": 2}
    _declare(monkeypatch, {**block, "max_concurrent_children": 1})
    return client, _graph_store(store), _fill(world, 5)


def _declare(monkeypatch, block: dict) -> None:
    monkeypatch.setattr(sel, "declaration_of", lambda _wf: sel.parse_declaration(block))


def _children(store: Any) -> list[Job]:
    return [job for name, job in store.jobs.items() if name.startswith("chunk-job")]


def test_a_plan_shows_the_chunks_and_bounds_all_of_them(chunked):
    client, store, refs = chunked
    one = _plan(client, refs[:1]).json()
    plan = _plan(client, refs).json()
    assert plan["input_manifest"]["chunks"] == [2, 2, 1]
    assert one["input_manifest"]["chunks"] == [1]
    assert plan["max_wall_seconds"] == 3 * one["max_wall_seconds"] > 0
    assert store.jobs == {}


def test_the_quote_counts_the_gpu_hours_of_every_chunk():
    from umrs.api.workflow_selection import batch_quote
    from umrs.workflow_plans import WorkflowQuote

    step = SimpleNamespace(max_wall_seconds=1800, gpu_seconds=1800)
    quoted = SimpleNamespace(
        quote=WorkflowQuote("inproc", None, None, (step,)), requires_intent=False
    )
    quote = batch_quote(quoted, {"chunks": [2, 2, 1]})
    assert (quote.max_gpu_hours, quote.max_wall_seconds) == (1.5, 5400)
    assert batch_quote(quoted, None).max_gpu_hours == 0.5


def test_a_commit_makes_one_parent_and_one_run_per_chunk(chunked):
    client, store, refs = chunked
    plan = _plan(client, refs).json()
    r = _commit(client, plan)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["durable_job_id"] == "parent"
    assert body["input_manifest_digest"] == plan["input_manifest_digest"]
    assert [c["items"] for c in body["chunks"]] == [2, 2, 1]
    ids = {c["execution_id"] for c in body["chunks"]} | {body["execution_id"]}
    assert len(ids) == 4


def test_each_chunks_run_has_its_own_objects(chunked):
    client, store, refs = chunked
    r = _post(client, "trigger", {"parameters": {"videos": refs}})
    assert r.status_code == 200, r.text
    children = _children(store)
    assert [c.spec["params"]["videos"] for c in children] == [refs[:2], refs[2:4], refs[4:]]
    assert [c.spec["batch"] for c in children] == [
        {"index": i, "count": 3, "max_concurrent": 1} for i in range(3)
    ]
    assert {c.user_id for c in children} == {"alice"}


def test_a_replayed_commit_answers_the_same_parent(chunked):
    client, store, refs = chunked
    plan = _plan(client, refs).json()
    first, again = _commit(client, plan), _commit(client, plan)
    assert (first.status_code, again.status_code) == (200, 200), again.text
    assert again.json()["execution_id"] == first.json()["execution_id"]
    assert len(store.jobs) == 4


@pytest.fixture
def spent(chunked, monkeypatch):
    """The batch runs under the service account, and its own hours are all
    the project's budget holds: the second estimate is refused."""
    from umrs.hpc_accounts.usage_ledger import BudgetExceeded
    from umrs.server import grant_admission, hpc_user_work

    client, store, refs = chunked
    service = SimpleNamespace(mode="service_account")
    monkeypatch.setattr(hpc_user_work, "workflow_user_work_identity", lambda *_a, **_kw: service)

    def check(*_args: Any) -> None:
        if store.jobs:
            raise BudgetExceeded("proj-a", 6 * 3600, 0, 6 * 3600, 10 * 3600)

    monkeypatch.setattr(grant_admission, "check_service_run_budget", check)
    store.get_job_by_idempotency_key = lambda project, key: next(
        (j for j in store.jobs.values() if (j.project_id, j.idempotency_key) == (project, key)),
        None,
    )
    return client, store, refs


@pytest.mark.parametrize("state", ["running", "all_complete"])
def test_a_replayed_commit_is_answered_when_its_own_run_used_the_budget(spent, state):
    client, store, refs = spent
    plan = _plan(client, refs).json()
    first = _commit(client, plan)
    assert first.status_code == 200, first.text
    store.jobs["parent"].status = JobStatus(state)
    again = _commit(client, plan)
    assert again.status_code == 200, again.text
    same = ("execution_id", "durable_job_id", "plan_id", "input_manifest_digest")
    assert [again.json()[k] for k in same] == [first.json()[k] for k in same]
    assert again.json()["existing_run"] is True and len(again.json()["chunks"]) == 3
    assert len(store.jobs) == 4


def test_the_budget_still_refuses_what_is_not_the_callers_replay(spent):
    client, store, refs = spent
    plan, other = _plan(client, refs).json(), _plan(client, refs[:3]).json()
    assert _commit(client, plan).status_code == 200
    refused = (403, "hpcaccess.budget_exceeded")
    assert _code(_commit(client, other)) == refused  # another plan
    store.jobs["parent"].user_id = "bob"  # another person's row behind the key
    answer = _commit(client, plan)
    assert _code(answer) == refused and "durable_job_id" not in answer.text
    assert len(store.jobs) == 4


def test_a_split_that_changed_since_the_plan_is_stale(chunked, monkeypatch):
    client, store, refs = chunked
    plan = _plan(client, refs).json()
    _site(monkeypatch, chunk_items=1)
    assert _code(_commit(client, plan)) == (409, "workflows.plan_stale")
    assert store.jobs == {}


def _status(client: Any, execution_id: str) -> dict:
    r = client.get(f"/umrs/workflows/executions/{execution_id}", headers=_h())
    assert r.status_code == 200, r.text
    body = r.json()
    return body.get("execution", body)


def test_the_parents_status_shows_its_chunks(chunked):
    client, store, refs = chunked
    r = _post(client, "trigger", {"parameters": {"videos": refs}})
    assert r.status_code == 200, r.text
    first, second, third = _children(store)
    first.status, second.status = JobStatus.COMPLETED, JobStatus.FAILED
    shown = _status(client, r.json()["execution_id"])
    assert shown["status"] == "running" and shown["progress"] == pytest.approx(1 / 3)
    assert [c["status"] for c in shown["chunks"]][:2] == ["succeeded", "failed"]
    assert second.spec["execution_id"] in shown["error"]
    for job in (second, third):
        job.status = JobStatus.COMPLETED
    store.jobs["parent"].status = JobStatus.ALL_COMPLETE
    done = _status(client, r.json()["execution_id"])
    assert (done["status"], done["progress"]) == ("succeeded", 1.0)


def test_one_run_is_no_batch(routes):  # noqa: F811
    client, store, world, _ = routes  # noqa: F811
    r = _post(client, "trigger", {"parameters": {"videos": _fill(world, 2)}})
    assert r.status_code == 200 and not r.json().get("chunks")
    assert len(store.jobs) == 1


# ── refusals ───────────────────────────────────────────────────────────────


def _chunked_manifest() -> dict:
    return {sel.RESERVED_PARAM: {"chunks": [1, 1], "items": []}}


def test_a_run_under_a_persons_own_account_refuses_chunks(monkeypatch):
    from umrs.server import hpc_user_work, run_intent_admission
    from umrs.server import workflow_registry_handler as handler

    monkeypatch.setattr(hpc_user_work, "is_user_account", lambda _identity: True)
    monkeypatch.setattr(hpc_user_work, "workflow_user_work_identity", lambda *_a, **_kw: object())
    monkeypatch.setattr(run_intent_admission, "admit_run", lambda *_a: ("admitted", None))
    target = SimpleNamespace(workflow_json={}, source_path="", entry={"name": "w"}, version="1")

    def admission(params: dict) -> Any:
        return handler._hpc_admission(target, "alice", ("proj-a", None), {"params": params})

    refused = admission(_chunked_manifest())[1]
    assert json.loads(refused)["code"] == "selection.chunked_unavailable"
    assert admission({}) == ("admitted", None)


@pytest.mark.parametrize(
    "refuse", [workflow_batch.refuse_own_account, workflow_batch.refuse_without_store]
)
def test_the_refusals_name_only_a_chunked_run(refuse):
    assert refuse({"videos": []}) is None
    assert json.loads(refuse(_chunked_manifest()))["code"] == "selection.chunked_unavailable"


def test_a_plan_under_the_callers_own_account_refuses_chunks():
    from fastapi import HTTPException
    from umrs.api.workflow_selection import batch_quote

    quoted = SimpleNamespace(quote=None, requires_intent=True)
    with pytest.raises(HTTPException) as refused:
        batch_quote(quoted, {"chunks": [1, 1]})
    assert refused.value.status_code == 409
    assert "selection.chunked_unavailable" in str(vars(refused.value))


def test_a_run_without_a_durable_store_refuses_chunks(chunked, monkeypatch):
    client, store, refs = chunked
    # Undone here: after the ``routes`` patch it would put its mock back for good.
    with monkeypatch.context() as without:
        without.setattr("umrs.api.workflows.get_optional_job_store", lambda: None)
        r = _post(client, "trigger", {"parameters": {"videos": refs}})
    assert _code(r) == (409, "selection.chunked_unavailable")
    assert store.jobs == {}


def _budget(admission: Any, monkeypatch, params: dict) -> None:
    from umrs.hpc_accounts import usage_ledger

    ledger = SimpleNamespace(max_gpu_hours=lambda _project: 10)
    monkeypatch.setattr(usage_ledger, "get_usage_ledger", lambda: ledger)
    request = SimpleNamespace(profile={})
    monkeypatch.setattr(admission, "_proposal_request", lambda *_a, **_kw: request)
    admission.check_service_run_budget(None, None, {"project": "proj-a"}, params)


def test_the_budget_counts_the_steps_of_every_chunk(monkeypatch):
    from umrs.server import grant_admission, intent_proposal

    monkeypatch.setattr(intent_proposal, "resource_estimates", lambda _req: [{"gpus": 1}])
    seen: list[int] = []
    monkeypatch.setattr(
        grant_admission, "check_run_budget", lambda body, _p: seen.append(len(body["steps"]))
    )
    _budget(grant_admission, monkeypatch, _chunked_manifest())
    _budget(grant_admission, monkeypatch, {})
    assert seen == [2, 1]


# ── site.yaml ──────────────────────────────────────────────────────────────


def test_batch_runs_defaults_and_overrides():
    assert site_config._parse_batch_runs(None) == site_config.BatchRunsConfig(200, 4)
    parsed = site_config._parse_batch_runs({"chunk_items": 50})
    assert parsed == site_config.BatchRunsConfig(50, 4)


@pytest.mark.parametrize("block", [{"chunk_items": 0}, {"chunk_items": True}, {"chunks": 3}, [1]])
def test_a_bad_batch_runs_block_is_refused(block):
    with pytest.raises(ValueError, match="batch_runs"):
        site_config._parse_batch_runs(block)
