"""ADR-139 D-3, D-4: a workflow plan signs the delegation its run would use.

``signed["delegation"]`` names the site, the access mode, the login, the
Slurm account the run is charged to and the one standing grant that covers
the run when it is planned (None for a run that does not use the site's HPC
lane). A commit resolves it again: a plan made under one grant, without a
grant, or for the platform login does not start a run under another.

The app is the B2 trigger app of ``test_grant_plan_recommit`` (alice enrolled
and linked for ``proj-a`` on a site that allows user accounts); the gate
double stays idle.
"""

from __future__ import annotations

from typing import Any

import pytest
from test_gated_trigger import gated as _trigger_app  # noqa: F401 — fixture
from test_grant_admission import _grant, _store_grant
from test_grant_plan_recommit import _assert_existing
from test_grant_plan_recommit import gated as _recommit_app  # noqa: F401 — fixture
from test_workflow_plans import CODE, _commit, _plan, wf  # noqa: F401 — fixture
from umrs import workflow_plans
from umrs.hpc_accounts import grants as grant_records
from umrs.hpc_accounts.store import InMemorySiteAccountStore
from umrs.shared import hpc_user_work_access as access


@pytest.fixture
def gated(request):
    """The recommit tests' app: its job store finds a job by plan id."""
    return request.getfixturevalue("_recommit_app")


OWN_ACCOUNT = {
    "site": "site-x",
    "mode": "user_account",
    "login": "alice_hpc",
    "account": "grp-a",
}


def _cancel(grant_id: str) -> None:
    """The person ends the grant (the row stays, no longer active)."""
    store = grant_records.grant_store_for(access.site_account_store("site-x"))
    assert store.set_status("alice", grant_id, "cancelled", "test") is not None


def _platform_login(patcher: Any) -> None:
    """The site runs alice's work under the platform login: nobody is
    enrolled, and the service account admits her."""
    patcher.setattr(access, "user_is_admin", lambda _u: True)
    patcher.setattr(access, "_store_factory", lambda v: InMemorySiteAccountStore(v))


def _assert_stale_delegation(response: Any, store: Any) -> None:
    detail = response.json().get("detail")
    assert (response.status_code, response.headers.get(CODE), detail, store.jobs) == (
        409,
        "workflows.plan_stale",
        "the plan no longer matches (delegation changed); plan again",
        {},
    )


def _without_delegation(plan: dict[str, Any]) -> dict[str, Any]:
    """The plan as the server signed it before the field existed."""
    signed = {k: v for k, v in plan["signed"].items() if k != "delegation"}
    return {"signed": signed, "digest": workflow_plans.plan_digest(signed)}


# ── what is signed ─────────────────────────────────────────────────────────


def test_a_plan_under_a_grant_signs_the_delegation_and_the_charged_account(gated):
    """The top-level ``account`` stays the site's default; the account the
    run is charged to is the project link's, in ``delegation``."""
    client, _store, _tmp, _gate = gated
    row = _store_grant(_grant())

    plan = _plan(client)

    assert (plan["signed"]["delegation"], plan["grant_id"], plan["account"]) == (
        {**OWN_ACCOUNT, "grant_id": row["grant_id"]},
        row["grant_id"],
        plan["signed"]["account"],
    )


def test_a_plan_without_a_covering_grant_signs_that_none_covers(gated):
    client, _store, _tmp, _gate = gated

    plan = _plan(client)

    assert plan["signed"]["delegation"] == {**OWN_ACCOUNT, "grant_id": None}


def test_a_plan_for_the_platform_login_signs_its_mode_and_no_grant(
    gated, monkeypatch
):
    """The plan goes back to whoever asked, an agent included: the site's
    service login is not in it."""
    client, _store, _tmp, _gate = gated
    _platform_login(monkeypatch)

    delegation = _plan(client)["signed"]["delegation"]

    assert (
        delegation["site"],
        delegation["mode"],
        delegation["grant_id"],
        delegation["login"],
    ) == ("site-x", "service_account", None, None)


def test_a_run_off_the_hpc_lane_signs_no_delegation(wf):  # noqa: F811
    client, store, _ = wf

    plan = _plan(client)

    assert plan["signed"]["delegation"] is None
    assert _commit(client, plan).status_code == 200 and len(store.jobs) == 1


def test_an_edited_delegation_does_not_verify(gated):
    client, store, _tmp, _gate = gated
    first, second = _store_grant(_grant()), _grant()
    plan = _plan(client)
    _cancel(first["grant_id"])
    _store_grant(second)
    plan["signed"]["delegation"]["grant_id"] = second["grant_id"]

    r = _commit(client, plan)

    assert (r.status_code, r.headers[CODE]) == (403, "workflows.plan_invalid")
    assert store.jobs == {}


# ── the commit resolves the delegation again ───────────────────────────────


def test_a_plan_under_one_grant_does_not_commit_under_another(gated):
    client, store, _tmp, _gate = gated
    first = _store_grant(_grant())
    plan = _plan(client)
    _cancel(first["grant_id"])
    _store_grant(_grant())

    _assert_stale_delegation(_commit(client, plan), store)


def test_a_plan_without_a_grant_does_not_commit_under_a_later_one(gated):
    client, store, _tmp, _gate = gated
    plan = _plan(client)
    _store_grant(_grant())

    _assert_stale_delegation(_commit(client, plan), store)


def test_a_plan_under_a_grant_is_stale_once_the_grant_is_gone(gated):
    client, store, _tmp, _gate = gated
    row = _store_grant(_grant())
    plan = _plan(client)
    _cancel(row["grant_id"])

    _assert_stale_delegation(_commit(client, plan), store)


def test_a_plan_for_the_platform_login_does_not_commit_under_own_accounts(
    gated, monkeypatch
):
    client, store, _tmp, _gate = gated
    _store_grant(_grant())
    with monkeypatch.context() as platform:
        _platform_login(platform)
        plan = _plan(client)

    _assert_stale_delegation(_commit(client, plan), store)


def test_a_plan_under_a_grant_does_not_commit_for_the_platform_login(
    gated, monkeypatch
):
    client, store, _tmp, _gate = gated
    _store_grant(_grant())
    plan = _plan(client)
    _platform_login(monkeypatch)

    _assert_stale_delegation(_commit(client, plan), store)


def test_an_unchanged_delegation_commits_under_the_signed_grant(gated):
    client, store, _tmp, _gate = gated
    row = _store_grant(_grant())

    r = _commit(client, _plan(client))

    assert (r.status_code, r.json().get("grant_id"), len(store.jobs)) == (
        200,
        row["grant_id"],
        1,
    )


def _swap_grant_after_the_stale_check(patcher: Any, old_grant_id: str) -> None:
    """The grant is replaced between the commit's stale check and the run
    handler's grant admission, which read the grant store separately."""
    from umrs.api import workflows

    check = workflows._refuse_stale_plan

    def then_swap(*args: Any) -> None:
        check(*args)
        _cancel(old_grant_id)
        _store_grant(_grant())

    patcher.setattr(workflows, "_refuse_stale_plan", then_swap)


def test_a_grant_swapped_after_the_stale_check_does_not_start_the_run(
    gated, monkeypatch
):
    """The commit names the signed grant to the run handler, so the handler
    admits that grant or refuses; it does not take the grant that covers
    the run at its own, later read."""
    client, store, _tmp, _gate = gated
    first = _store_grant(_grant())
    plan = _plan(client)
    _swap_grant_after_the_stale_check(monkeypatch, first["grant_id"])

    r = _commit(client, plan)

    assert (r.status_code, r.headers.get(CODE), store.jobs) == (
        422,
        "hpcaccess.grant_invalid",
        {},
    )


# ── plans signed before the field ──────────────────────────────────────────


def test_a_plan_signed_before_the_field_commits_as_before(gated):
    """It carries no ``delegation`` key, so there is nothing to compare: the
    commit uses the grant that covers the run then, as it did. Such a plan
    is at most 15 minutes old, and a plan that has the key cannot lose it
    without breaking its digest."""
    client, store, _tmp, _gate = gated
    first = _store_grant(_grant())
    earlier = _without_delegation(_plan(client))
    _cancel(first["grant_id"])
    second = _store_grant(_grant())

    r = _commit(client, earlier)

    assert (r.status_code, r.json().get("grant_id"), len(store.jobs)) == (
        200,
        second["grant_id"],
        1,
    )


def test_dropping_the_key_from_a_signed_plan_breaks_its_digest(gated):
    client, store, _tmp, _gate = gated
    _store_grant(_grant())
    plan = _plan(client)
    del plan["signed"]["delegation"]

    r = _commit(client, plan)

    assert (r.status_code, r.headers[CODE]) == (403, "workflows.plan_invalid")
    assert store.jobs == {}


@pytest.mark.parametrize(
    ("signed", "fresh", "stale"),
    [
        ({}, {"delegation": {"grant_id": "a"}}, []),
        ({"delegation": None}, {"delegation": {"grant_id": "a"}}, ["delegation"]),
        ({"delegation": {"grant_id": "a"}}, {"delegation": None}, ["delegation"]),
        ({"delegation": {"grant_id": "a"}}, {"delegation": {"grant_id": "a"}}, []),
        ({"delegation": None}, {"delegation": None}, []),
    ],
)
def test_only_a_signed_delegation_is_compared(signed, fresh, stale):
    assert workflow_plans.stale_fields(signed, fresh) == stale


def test_every_other_stale_field_is_still_compared_when_absent():
    """The exemption is for the keys signed later (the delegation, the step
    images): a plan that lacks another field is compared as before (None
    against the fresh value)."""
    fresh = dict.fromkeys(workflow_plans.STALE_FIELDS, "x")
    later = ("delegation", "step_images")

    changed = workflow_plans.stale_fields({}, fresh)

    assert changed == [n for n in workflow_plans.STALE_FIELDS if n not in later]


# ── a second commit of a plan that already started its run ─────────────────


def test_a_second_commit_under_the_same_grant_answers_the_run(gated):
    client, store, _tmp, _gate = gated
    _store_grant(_grant())
    plan = _plan(client)
    first = _commit(client, plan).json()

    _assert_existing(_commit(client, plan), first)
    assert len(store.jobs) == 1


def _assert_signature_required(response: Any, first: dict[str, Any]) -> None:
    code = response.headers.get(CODE)
    assert (response.status_code, code) == (428, "hpcaccess.signature_required")
    assert first["execution_id"] not in response.text


def test_a_second_commit_after_the_grant_ended_answers_as_it_did(gated):
    """Before the delegation was signed, a repeated commit of a plan whose
    grant has ended since was refused by the run handler's grant admission
    (428 ``signature_required``), not answered with the run. That answer is
    kept: the delegation is not compared for a plan that already has its
    run, so the handler still decides the replay."""
    client, store, _tmp, _gate = gated
    row = _store_grant(_grant())
    plan = _plan(client)
    first = _commit(client, plan).json()
    _cancel(row["grant_id"])

    _assert_signature_required(_commit(client, plan), first)
    assert len(store.jobs) == 1


def test_a_second_commit_under_another_grant_answers_as_it_did(gated):
    """The handler's replay compares the run's own grant: another grant is
    not that run (409 ``intent_used`` before and after this change)."""
    client, store, _tmp, _gate = gated
    row = _store_grant(_grant())
    plan = _plan(client)
    first = _commit(client, plan).json()
    _cancel(row["grant_id"])
    _store_grant(_grant())

    r = _commit(client, plan)

    assert (r.status_code, r.headers.get(CODE)) == (409, "hpcaccess.intent_used")
    assert first["execution_id"] not in r.text and len(store.jobs) == 1
