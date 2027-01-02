"""A workflow plan must not admit a run whose uploaded-code lane is closed."""

from __future__ import annotations

import json

import pytest
from test_workflow_plans import CODE, _h, wf  # noqa: F401 — fixture
from umrs.hpc_accounts.store import InMemorySiteAccountStore
from umrs.orchestrator.site_config import (
    HpcAccessConfig,
    ServiceAccountAccess,
    SiteConfig,
    UserAccountAccess,
)
from umrs.shared import hpc_user_work_access as access


@pytest.fixture
def gated_only_service_site(monkeypatch):
    """A gated member lane, but no helper lane for the service account."""
    site = SiteConfig(name="site-x", extra={"ssh_user": "op"})
    site.scheduler.hpc_access = HpcAccessConfig(
        modes_allowed=["service_account", "user_account"],
        default_mode="service_account",
        service_account=ServiceAccountAccess(
            login="op", personal=True, allowed_projects=["proj-a"]
        ),
        user_account=UserAccountAccess(methods=["gated_key"], signing_domain="ex.org"),
    )
    monkeypatch.setattr(access, "current_site", lambda: site)
    monkeypatch.setattr(access, "user_is_admin", lambda _user: False)
    monkeypatch.setattr(access, "user_in_project", lambda _user, _project: True)
    monkeypatch.setattr(
        access,
        "_store_factory",
        lambda venue: InMemorySiteAccountStore(venue, {"accounts": {}, "links": {}}),
    )
    monkeypatch.setenv("UMRS_SLURM_STEP_SUBMIT", "remote")
    monkeypatch.setenv("UMRS_STEP_REMOTE_ENABLED", "1")
    monkeypatch.setenv("UMRS_STEP_IMAGE", "localhost/umrs-step:x")
    return site


def test_plan_and_run_refuse_a_service_account_without_an_uploaded_code_lane(
    wf,  # noqa: F811 — imported plan fixture
    gated_only_service_site,
):
    from umrs.server import workflow_runner as runner

    client, store, tmp_path = wf
    source_path = tmp_path / "relax"
    (source_path / "m.py").write_text("# uploaded step module\n")
    workflow = json.loads((source_path / "workflow.json").read_text())
    lane, run_refusal = runner._workflow_executor_name(
        workflow,
        workflow["steps"],
        str(source_path),
        injected=False,
        run_identity=("alice", "proj-a", False),
    )
    assert (lane, run_refusal) == (None, runner._NO_HPC_LANE)

    response = client.post(
        "/umrs/workflows/relax/plan",
        json={"parameters": {"steps": 3}},
        headers=_h(),
    )

    assert response.status_code == 409, response.text
    assert response.headers[CODE] == "workflows.lane_unavailable"
    assert store.jobs == {}


def test_member_own_account_still_plans_on_a_gated_only_site(
    wf,  # noqa: F811 — imported plan fixture
    gated_only_service_site,
    monkeypatch,
):
    """The member's signed run keeps the lane the service account lacks."""
    accounts = InMemorySiteAccountStore("site-x")
    accounts.issue_key("alice", "tk-000000000001", "SHA256:x")
    accounts.record_verified(
        "alice",
        "tk-000000000001",
        {
            "site_login": "alice_hpc",
            "verified_login": "alice_hpc",
            "verified_assocs": [{"account": "grp-a"}],
            "gate_version": "2",
            "gate_sha256": "0" * 64,
            "signer_fingerprints": [],
            "uv_required": False,
        },
    )
    accounts.upsert_link("alice", "proj-a", "grp-a")
    monkeypatch.setattr(access, "_store_factory", lambda _venue: accounts)

    client, _store, tmp_path = wf
    (tmp_path / "relax" / "m.py").write_text("# uploaded step module\n")
    response = client.post(
        "/umrs/workflows/relax/plan",
        json={"parameters": {"steps": 3}},
        headers=_h(),
    )

    assert response.status_code == 200, response.text
    assert response.json()["requires_intent"] is True
