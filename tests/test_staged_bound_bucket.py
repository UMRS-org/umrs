"""Staged lanes and the bucket the run's verified project bound (ADR-077).

The stager admits the bound locator's own bucket and its ``-output`` pair,
for a live member, in the bound store only; everything else refuses by name.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest
from umrs.pipeline_sdk.step import StepContext
from umrs.server import intent_proposal, step_staging, workflow_runner
from umrs.server.step_executor import StepExecutionError
from umrs.server.step_staging import (
    STAGE_REQUEST_METADATA_KEY,
    build_stage_plan,
    register_bucket_registry,
    stage_request,
)
from umrs.shared.storage import project_storage as ps
from umrs.shared.storage import user_buckets as ub

KEY = "in/a.csv"
SPEC = {"name": "seg", "stage_inputs": {"params": ["table"]}}


def _locator(bucket: str = "r4-data", host: str = "192.0.2.10") -> ps.S3Locator:
    path = f"/{bucket}" if bucket else ""
    return ps.parse_s3_url(f"http://AK:SK@{host}:9000{path}")


class _Resolver(ps.ProjectStorageResolver):
    """Answers from a dict; ``fail`` is an unreadable registry."""

    def __init__(self, locators, fail=False):
        super().__init__(pool_getter=lambda: None)
        self.locators, self.fail = locators, fail

    def binding(self, project_id, *, pool=None):  # noqa: ARG002 - resolver signature
        if self.fail:
            raise ps.ProjectStorageUnavailable("registry unreadable")
        locator = self.locators.get(project_id)
        return ps.StorageBinding(project_id, s3=locator) if locator else None


@pytest.fixture(autouse=True)
def world(monkeypatch):
    """Project ``proj-a`` bound r4-data, ``proj-b`` bound b-data; alice is a
    member of proj-a."""
    resolver = _Resolver({"proj-a": _locator(), "proj-b": _locator("b-data", "192.0.2.20")})
    members = {"alice": {"proj-a"}}
    monkeypatch.setattr(ub, "is_live_member", lambda u, p: p in members.get(u, ()), raising=False)
    monkeypatch.setattr(step_staging, "_personal_owner", lambda _bucket: None)
    monkeypatch.setattr(step_staging, "_personal_shared", lambda _bucket, _owner: False)
    register_bucket_registry(None)
    ps.set_project_storage_resolver(resolver)
    yield SimpleNamespace(resolver=resolver, members=members)
    ps.set_project_storage_resolver(None)


def _readable(client):
    client.head_object = lambda **_kw: {"ContentLength": 3, "ETag": '"e"'}
    return client


def _store(project: str, params: dict):
    """The client the runner picks for a run that declares *project*."""
    record = SimpleNamespace(params=params, results={}, execution_id="wf-1")
    return _readable(workflow_runner._resolve_s3_client(record, threading.Lock(), project)[0])


def _run_metadata(params: dict, owner: str, verified: str | None) -> dict:
    record = SimpleNamespace(
        params=params, user_id=owner, execution_id="wf-1", cancel_requested=False, intent=None
    )
    executor = SimpleNamespace(name="podman_staged", bind_run=lambda *_a, **_kw: None)
    metadata: dict = {}
    workflow_runner._bind_step_lane(executor, SPEC, metadata, record, verified)
    return metadata


def _plan(
    bucket="r4-data", *, owner="alice", verified="proj-a", declared="proj-a", table=KEY, s3=None
):
    params = {"bucket": bucket, "project_id": declared, "table": table}
    ctx = StepContext(
        s3=s3 if s3 is not None else _store(declared, params),
        input_bucket=bucket,
        input_keys=[],
        output_bucket=bucket + "-output",
        metadata=_run_metadata(params, owner, verified),
        run_id="wf-0123456789ab",
    )
    return build_stage_plan(ctx)


def _refused(**kwargs) -> str:
    with pytest.raises(StepExecutionError) as exc:
        _plan(**kwargs)
    return exc.value.message


# ── admitted ────────────────────────────────────────────────────────────────


def test_a_run_stages_from_its_projects_bound_bucket_pair():
    plan = _plan()
    assert plan.output_bucket == "r4-data-output"
    assert [(o.bucket, o.key) for o in plan.objects] == [("r4-data", KEY)]


def test_a_step_may_read_the_bound_output_bucket():
    plan = _plan(table=f"s3://r4-data-output/{KEY}")
    assert plan.objects[0].bucket == "r4-data-output"


def test_an_intent_proposal_stages_the_same_objects():
    params = {"bucket": "r4-data", "project_id": "proj-a", "table": KEY}
    req = SimpleNamespace(params=params, principal="alice", project="proj-a")
    client = _readable(intent_proposal.proposal_s3(params, "proj-a"))
    objects = intent_proposal._plan_objects(req, SPEC, "seg", client)
    assert [(o.bucket, o.key) for o in objects] == [("r4-data", KEY)]


# ── refused ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("bucket", ["b-data", "bob.p.data", "r4-data2", "r4-data-output"])
def test_any_other_bucket_of_the_bound_store_is_refused(bucket):
    """Every bucket resolves to the bound store; that proves nothing. (A run
    on ``r4-data-output`` would write ``r4-data-output-output``.)"""
    assert "does not belong to the run owner" in _refused(bucket=bucket)


def test_an_input_named_in_another_projects_bucket_is_refused():
    message = _refused(table=f"s3://b-data/{KEY}")
    assert "'b-data' does not belong to the run owner" in message


def test_a_binding_without_a_bucket_admits_nothing(world):
    world.resolver.locators["proj-a"] = _locator("")
    assert "does not belong to the run owner" in _refused()


def test_an_unbound_project_admits_nothing_new(world):
    del world.resolver.locators["proj-a"]
    assert "does not belong to the run owner" in _refused(s3=object())


def test_a_non_member_is_refused_by_name():
    assert "not a member of project 'proj-a'" in _refused(owner="mallory")


def test_an_unreadable_membership_is_refused_by_name(monkeypatch):
    def unreadable(_user, _project):
        raise RuntimeError("users row unreadable")

    monkeypatch.setattr(ub, "is_live_member", unreadable, raising=False)
    assert "membership of project 'proj-a' is unreadable" in _refused()


def test_an_unreadable_binding_is_refused_by_name(world):
    client = _store("proj-a", {"bucket": "r4-data"})
    world.resolver.fail = True
    assert "storage binding of project 'proj-a' is unreadable" in _refused(s3=client)


def test_an_unreadable_binding_refuses_a_proposal_by_name(world):
    world.resolver.fail = True
    with pytest.raises(StepExecutionError, match="storage binding unreadable"):
        intent_proposal.proposal_s3({"bucket": "r4-data"}, "proj-a")


@pytest.mark.parametrize("verified", [None, ""])
def test_the_params_project_alone_admits_nothing(verified):
    assert "does not belong to the run owner" in _refused(verified=verified)


def test_a_bound_name_admits_nothing_in_the_servers_own_store(world):
    """A project chooses its bucket name. Bound as another person's bucket
    name, it must not open that bucket in the server's store."""
    world.resolver.locators["proj-a"] = _locator("bob.p.data")
    server_store = _readable(SimpleNamespace())
    message = _refused(bucket="bob.p.data", s3=server_store)
    assert "does not use the store project 'proj-a' is bound to" in message


def test_a_bound_name_admits_nothing_in_another_projects_store(world):
    world.resolver.locators["proj-a"] = _locator("b-data")
    assert "does not use the store" in _refused(bucket="b-data", declared="proj-b")


def test_a_binding_changed_during_the_run_is_refused(world):
    client = _store("proj-a", {"bucket": "r4-data"})
    world.resolver.locators["proj-a"] = _locator(host="192.0.2.30")
    assert "start a new run if the binding changed" in _refused(s3=client)


# ── unchanged ───────────────────────────────────────────────────────────────


def test_an_owned_bucket_needs_no_binding_read(world):
    world.resolver.fail = True
    plan = _plan("alice.p.data", s3=_readable(SimpleNamespace()))
    assert plan.output_bucket == "alice.p.data-output"


def test_the_shared_owner_rule_does_not_know_bound_buckets():
    assert not step_staging.bucket_owned_by("r4-data", "alice")


def test_the_request_names_a_project_only_when_one_is_verified():
    assert "project" not in stage_request(SPEC, {"project_id": "proj-b"}, "alice")
    metadata = _run_metadata({"project_id": "proj-b"}, "alice", "proj-a")
    assert metadata[STAGE_REQUEST_METADATA_KEY]["project"] == "proj-a"
