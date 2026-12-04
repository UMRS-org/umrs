"""Every live front offers ``user_account`` (maintainer decision 2026-12-03).

``r4 hpc add <site>`` was refused with ``hpcaccess.mode_undeclared`` on
rccs, ai4s and octopus: only bdrt listed ``user_account`` in
``hpc_access.modes_allowed``. A front that lists it must also publish a gate
site profile the gate's own validator accepts, or ``r4 hpc add`` stops at the
profile step. Project admission stays per person: any project they linked.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from umrs.hpc_accounts.site_profile import build_site_profile
from umrs.orchestrator.hpc_identity import (
    Enrolment,
    HpcAccessRefused,
    Lane,
    resolve_hpc_identity,
)
from umrs.orchestrator.site_config import load_site_config

DEPLOY = Path(__file__).resolve().parents[1] / "deploy"
FRONTS = ["rccs-front", "ai4s-front", "bdrt-front", "octopus-front"]
STAGING_FRONTS = ["rccs-front", "ai4s-front"]


def _site(front: str):
    return load_site_config(str(DEPLOY / front / "site.yaml"))


@pytest.mark.parametrize("front", FRONTS)
def test_front_allows_user_account_and_uses_its_declared_default(front) -> None:
    access = _site(front).scheduler.hpc_access
    expected_default = "user_account" if front == "ai4s-front" else "service_account"
    assert "user_account" in access.modes_allowed
    assert access.default_mode == expected_default
    assert access.user_account.methods == ["gated_key"]
    assert access.user_account.signing_domain == "data0.ai.r-ccs.riken.jp"


@pytest.mark.parametrize("front", FRONTS)
def test_front_publishes_a_valid_gate_profile(front) -> None:
    site = _site(front)
    profile = build_site_profile(site)  # raises SiteProfileUnavailable if invalid
    assert profile["site"] == site.name
    assert profile["domain"] == site.scheduler.hpc_access.user_account.signing_domain
    assert profile["image_archive_dir"].startswith("/")


@pytest.mark.parametrize("front", STAGING_FRONTS)
def test_gate_reads_images_where_the_step_lane_stages_them(front) -> None:
    site = _site(front)
    assert build_site_profile(site)["image_archive_dir"] == site.step_executor.image_archive_dir


@pytest.mark.parametrize("front", FRONTS)
def test_any_linked_project_runs_under_the_persons_own_account(front) -> None:
    enrolment = Enrolment(
        account={"status": "active", "verified_login": "alice1", "username": "alice"},
        link={"status": "active", "slurm_account": "alloc-7"},
    )
    ident = resolve_hpc_identity(
        _site(front),
        lane=Lane.USER_WORK,
        user_id="alice",
        project_id="project-created-after-the-last-deployment",
        is_admin=False,
        enrolment=enrolment,
    )
    assert (ident.mode, ident.login, ident.slurm_account) == (
        "user_account",
        "alice1",
        "alloc-7",
    )


@pytest.mark.parametrize("front", ["rccs-front", "bdrt-front", "octopus-front"])
def test_an_unlinked_project_stays_on_the_service_account(front) -> None:
    site = _site(front)
    ident = resolve_hpc_identity(
        site,
        lane=Lane.USER_WORK,
        user_id="alice",
        project_id="some-project",
        is_admin=False,
        enrolment=Enrolment(account={"status": "active"}, link=None),
    )
    assert (ident.mode, ident.login) == ("service_account", site.extra["ssh_user"])


def test_an_unlinked_ai4s_project_is_refused_without_service_fallback() -> None:
    with pytest.raises(HpcAccessRefused) as info:
        resolve_hpc_identity(
            _site("ai4s-front"),
            lane=Lane.USER_WORK,
            user_id="alice",
            project_id="some-project",
            is_admin=False,
            enrolment=Enrolment(account={"status": "active"}, link=None),
        )
    assert info.value.reason == "allocation_not_linked"
