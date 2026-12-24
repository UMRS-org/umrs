"""A gated step checks its buckets when it runs, not only when it is signed.

A signature covers bucket names. The project's storage binding (ADR-077) and
the owner's membership can change after it, so the lane asks again before each
workdir and before it stores outputs. Driven over ``gated_gate_double.py``.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from step_lane_harness import FakeS3
from test_gated_grant_lane import _bind_grant
from test_gated_step_lane import (
    DATA,
    RUN,
    SRC_SHA,
    _bind,
    _ctx,
    _gate_state,
    _intent,
    _plan,
    _verbs,
)
from test_gated_step_lane import gate as _lane_gate  # noqa: F401 — fixture
from test_staged_bound_bucket import _locator
from test_staged_bound_bucket import world as _bound_world  # noqa: F401 — fixture
from umrs.server import gated_step_lane as lane
from umrs.server import intent_proposal
from umrs.server.step_executor import StepExecutionError
from umrs.server.step_staging import STAGE_REQUEST_METADATA_KEY

BOB = "bob.p.data"
REPLY = {"status": "ok", "result": {"output_keys": ["res.txt"]}}
OUT = f"{BOB}-output"
STORED = (OUT, f"runs/{RUN}/s1/res.txt")
BINDERS = [_bind, lambda executor, _sha, records, **over: _bind_grant(executor, records, **over)]
ADOPTED = {"wd": "w-1", "job_id": "777", "state": "RUNNING"}


@pytest.fixture
def run(request):
    """Alice's project is bound to her own store under the name of Bob's
    bucket, and her run is signed for it. ``run.go()`` runs the step."""
    world = request.getfixturevalue("_bound_world")
    state, src, executor = request.getfixturevalue("_lane_gate")
    world.resolver.locators["proj-a"] = _locator(BOB)
    _plan(state, reply=REPLY, out={f"{OUT}/res.txt": "x"})

    def go(s3, *, bind=_bind, parents=None, **inputs):
        signed = {"objects": [], "prefixes": [], "chained": [], **inputs}
        step = {**_intent(SRC_SHA)["steps"][0], "inputs": signed}
        bind(executor, SRC_SHA, [], output_bucket=OUT, steps=[step])
        ctx = _ctx(src, s3, parents)
        ctx.input_bucket, ctx.output_bucket = BOB, OUT
        ctx.metadata[STAGE_REQUEST_METADATA_KEY]["project"] = "proj-a"
        return executor.execute(entrypoint="steps.m:Upper", config={}, ctx=ctx)

    return SimpleNamespace(go=go, world=world, state=state)


def _bound_store(objects=None) -> FakeS3:
    s3 = FakeS3(objects)
    s3.umrs_locator = _locator(BOB)
    return s3


def _refused(run, s3, **kwargs) -> str:
    before = dict(s3.objects)
    with pytest.raises(StepExecutionError) as exc:
        run.go(s3, **kwargs)
    assert s3.objects == before
    return exc.value.message


@pytest.mark.parametrize("bind", BINDERS, ids=["intent", "grant"])
def test_a_live_member_still_writes_to_the_bound_store(run, bind):
    s3 = _bound_store()
    run.go(s3, bind=bind)
    assert s3.objects == {STORED: b"x"}


@pytest.mark.parametrize("bind", BINDERS, ids=["intent", "grant"])
def test_a_binding_cleared_after_signing_opens_no_bucket_of_the_server(run, bind):
    del run.world.resolver.locators["proj-a"]
    message = _refused(run, FakeS3(), bind=bind, prefixes=[f"{BOB}/empty/"])
    assert f"{OUT!r} does not belong to the run owner" in message
    assert _verbs(run.state) == ["lookup"]


def test_a_membership_withdrawn_after_signing_is_refused(run):
    run.world.members["alice"].clear()
    assert "not a member of project 'proj-a'" in _refused(run, _bound_store())
    assert _verbs(run.state) == ["lookup"]


def _signed_object(bucket: str) -> dict:
    return {**_intent(SRC_SHA)["steps"][0]["inputs"]["objects"][0], "bucket": bucket}


@pytest.mark.parametrize(
    "inputs",
    [
        {"objects": [_signed_object("carol.p.data")]},
        {"prefixes": ["carol.p.data/in/"]},
        {
            "chained": ["p"],
            "parents": {"p": SimpleNamespace(output_keys=["s3://carol.p.data/in.txt"])},
        },
    ],
    ids=["objects", "prefixes", "chained"],
)
def test_every_signed_input_bucket_is_checked(run, inputs):
    s3 = _bound_store({("carol.p.data", "in.txt"): DATA})
    message = _refused(run, s3, **inputs)
    assert "'carol.p.data' does not belong to the run owner" in message
    assert _verbs(run.state) == ["lookup"]


def test_a_job_adopted_after_the_binding_was_cleared_stores_nothing(run):
    """A restarted server picks the client again, and an adopted job stages
    nothing: only the check before the outputs is left."""
    _plan(run.state, reply=REPLY, out={f"{OUT}/res.txt": "x"}, nonce=ADOPTED)
    del run.world.resolver.locators["proj-a"]
    assert "does not belong to the run owner" in _refused(run, FakeS3())
    verbs = _verbs(run.state)
    assert "collect-out" not in verbs and "rmwd" not in verbs


def test_a_membership_withdrawn_while_the_job_ran_stores_nothing(run, monkeypatch):
    poll = lane.GatedStepLane._poll

    def withdraw(self, job, ctx):
        run.world.members["alice"].clear()
        return poll(self, job, ctx)

    monkeypatch.setattr(lane.GatedStepLane, "_poll", withdraw)
    assert "not a member of project 'proj-a'" in _refused(run, _bound_store())
    assert "collect-out" not in _verbs(run.state)
    assert _gate_state(run.state)["wds"], "the outputs stay in the person's workdir"


def test_a_proposal_checks_the_output_bucket_of_a_step_without_inputs(run):
    req = SimpleNamespace(params={"bucket": BOB}, principal="alice", project="proj-a")
    step = {"name": "s1"}
    assert intent_proposal._plan_objects(req, step, "s1", _bound_store()) == []
    del run.world.resolver.locators["proj-a"]
    with pytest.raises(StepExecutionError, match="does not belong to the run owner"):
        intent_proposal._plan_objects(req, step, "s1", FakeS3())
