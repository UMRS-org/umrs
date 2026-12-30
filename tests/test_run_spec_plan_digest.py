"""The plan a run was committed from, in its run spec (gate v6, ADR-141).

Every intent body the server proposes or composes carries ``plan_digest``:
the commit's digest for a grant run a plan commit starts, ``""`` where there
is no plan (the intent proposal, a grant run a plain trigger or a loop
starts). The gate cannot verify the digest and records it, so only the
server's own commit path may set one, and a person's signed trigger must
carry none.
"""

from __future__ import annotations

import base64
import json
from typing import Any

from test_gated_trigger import (  # noqa: F401 — fixtures
    SIGNATURE,
    _b64,
    _body,
    _propose,
    _zmq,
)
from test_gated_trigger import _trigger as _signed_trigger
from test_gated_trigger import gated as _trigger_app  # noqa: F401 — fixture
from test_grant_admission import _grant, _spec, _store_grant
from test_grant_admission import _trigger as _grant_trigger
from test_grant_plan_recommit import gated  # noqa: F401 — fixture
from test_workflow_plans import CODE, _commit, _plan, wf  # noqa: F401
from umrs.server import gated_step_lane as lane
from umrs.workflow_plans import plan_id_for

from umrs_protocol import hpc_gate


def _committed(client: Any, store: Any) -> tuple[dict[str, Any], Any]:
    """A plan and the one durable job its commit created under a grant."""
    _store_grant(_grant())
    plan = _plan(client)
    response = _commit(client, plan)
    assert response.status_code == 200, response.text
    [job] = store.jobs.values()
    return plan, job


def test_a_committed_grant_runs_spec_carries_the_commits_digest(gated):  # noqa: F811
    client, store, _tmp, _gate = gated
    plan, job = _committed(client, store)
    spec = hpc_gate.validate_intent(_spec(job))
    assert spec["plan_digest"] == plan["digest"]
    assert job.idempotency_key != ""  # the run is the plan's one run


def test_a_grant_run_a_plain_trigger_starts_names_no_plan(gated):  # noqa: F811
    client, store, _tmp, _gate = gated
    _store_grant(_grant())
    response = _grant_trigger(client)
    assert response.status_code == 200, response.text
    [job] = store.jobs.values()
    assert hpc_gate.validate_intent(_spec(job))["plan_digest"] == ""


def test_a_run_command_cannot_name_a_plan_for_itself(gated):  # noqa: F811
    """The ZMQ ``RUN_WORKFLOW`` (and any trigger) carries no plan id, so a
    ``_plan_digest`` it sends is dropped: the gate would record a plan the
    server never committed."""
    _client, store, _tmp, _gate = gated
    _store_grant(_grant())
    answer = _zmq(store, {"_plan_digest": "a" * 64})
    assert answer["status"] == "ok", answer
    [job] = store.jobs.values()
    assert _spec(job)["plan_digest"] == ""


def test_only_the_digest_of_the_commits_plan_id_counts():
    from umrs.server.workflow_registry_handler import _committed_plan_digest

    digest, other = "a" * 64, "b" * 64
    payload = {"_plan_digest": digest}
    answers = (
        _committed_plan_digest(payload, plan_id_for(digest)),
        _committed_plan_digest(payload, plan_id_for(other)),
        _committed_plan_digest(payload, None),
        _committed_plan_digest({"_plan_digest": 7}, plan_id_for(digest)),
        _committed_plan_digest({}, plan_id_for(digest)),
    )
    assert answers == (digest, "", "", "", "")


def test_a_respec_keeps_the_plan_digest(gated):  # noqa: F811
    """K19 composes a grant run's spec again before its first submit: the
    body is copied, so the run still names its plan."""
    client, store, _tmp, _gate = gated
    plan, job = _committed(client, store)
    written: list[tuple[str, str]] = []
    run = lane.GatedRun(
        "site-x",
        "alice",
        job.spec["intent"]["run_spec_b64"],
        "",
        "",
        kind="grant",
        on_respec=lambda b64, spec_id: written.append((b64, spec_id)),
    )
    before = run.body()
    fresh = lane._recomposed(run, int(before["expires"]) + 10)
    after = hpc_gate.validate_intent(fresh.body())
    assert after["plan_digest"] == plan["digest"]
    assert (after["run_id"], after["nonce"] != before["nonce"]) == (before["run_id"], True)
    assert written == [(fresh.intent_b64, fresh.run_spec_id)]


def test_the_intent_proposal_names_no_plan(gated):  # noqa: F811
    client, _store, _tmp, _gate = gated
    assert _body(_propose(client))["plan_digest"] == ""


def test_the_trigger_refuses_a_signed_intent_that_names_a_plan(gated):  # noqa: F811
    client, store, _tmp, _gate = gated
    body = {**_body(_propose(client)), "plan_digest": "a" * 64}
    assert hpc_gate.validate_intent(json.loads(base64.b64decode(_b64(body))))
    response = _signed_trigger(client, _b64(body))
    assert (response.status_code, response.headers[CODE]) == (422, "hpcaccess.intent_invalid")
    assert "plan_not_expected" in response.text
    assert store.jobs == {}


def test_check_no_plan_is_the_one_rule():
    import pytest
    from umrs.hpc_accounts.intents import IntentInvalid, check_no_plan

    check_no_plan({"plan_digest": ""})
    for body in ({"plan_digest": "a" * 64}, {}):
        with pytest.raises(IntentInvalid) as info:
            check_no_plan(body)
        assert info.value.reason == "plan_not_expected"
