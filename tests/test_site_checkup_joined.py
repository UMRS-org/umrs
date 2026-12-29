"""The check-up end to end (ADR-141 D-2 to D-4), the three parts joined.

The real helper runs its ``survey`` verb against a fake login node; its answer
goes through the real validator, record builder, store twin and routes. Only
the SSH hop is replaced: the executor here starts the helper as a local
process, as the forced command starts it on the cluster.
"""

from __future__ import annotations

from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from test_site_checkup import _lane, _site
from test_step_helper_survey import SECRET, Site
from umrs.api import site_capabilities as api
from umrs.server import site_capability_store as stores
from umrs.server.site_checkup import FLAG_KEYS, build_record, checked_survey
from umrs.server.step_executor import StepExecutionError

_ADMIN = {
    "X-User-ID": "root",
    "X-Verified-Project-ID": "proj-a",
    "X-Verified-Is-Admin": "true",
}
_USER = {"X-User-ID": "alice", "X-Verified-Project-ID": "proj-a"}
_GET = "/umrs/sites/me/capabilities"
_POST = "/umrs/sites/me/checkup"


class _LocalExecutor:
    """Runs the helper's verb as a local process in place of the SSH call."""

    def __init__(self, site: Site) -> None:
        self.site = site
        self.workdir_root = str(site.root)
        self.calls: list[tuple[str, ...]] = []

    def _checked(self, verb: str, *args: str, timeout: float) -> str:
        self.calls.append((verb, *args))
        assert timeout > 0
        proc = self.site.run(*args)
        if proc.returncode != 0:
            raise StepExecutionError("setup", proc.stderr.decode())
        return proc.stdout.decode()


@pytest.fixture
def site(tmp_path) -> Site:
    made = Site(tmp_path)
    made.tool("gcc", "gcc (GCC) 12.2.0\n")
    return made


@pytest.fixture
def joined(monkeypatch, site) -> Any:
    """The routes over the real modules; the lane is the local executor."""
    records: dict[str, dict] = {}
    executor = _LocalExecutor(site)
    monkeypatch.setenv("UMRS_AUTH_MODE", "mvp")
    monkeypatch.delenv(api.MAX_AGE_ENV, raising=False)
    monkeypatch.delenv("UMRS_VENUE_ADMIN", raising=False)
    monkeypatch.setattr(stores, "_venue", lambda: "s")
    stores.set_site_capability_store_factory(
        lambda venue: stores.InMemorySiteCapabilityStore(venue, records)
    )
    monkeypatch.setattr(api, "_load_site", lambda: _site(_lane()))
    monkeypatch.setattr(api, "_lane_available", lambda: True)
    monkeypatch.setattr(api, "_executor", lambda: executor)
    app = FastAPI()
    app.include_router(api.router)
    yield TestClient(app), executor, site
    stores.set_site_capability_store_factory(None)


def test_a_check_up_measures_stores_and_serves_the_record(joined) -> None:
    client, executor, site = joined
    assert client.get(_GET, headers=_USER).json()["status"] == "never"

    posted = client.post(_POST, headers=_ADMIN)
    assert posted.status_code == 200, posted.text
    assert executor.calls == [("survey", str(site.root))]
    body = client.get(_GET, headers=_USER).json()
    assert body == posted.json()
    assert (body["site"], body["status"]) == ("s", "measured")
    record = body["record"]
    assert record["collector"] == "slurm-login/1"
    assert record["flags"] == body["flags"]
    assert set(body["flags"]) == set(FLAG_KEYS)
    login = record["login"]
    assert [p["name"] for p in login["partitions"]] == ["cpu", "gpu"]
    assert login["modules"]["names"] == ["gcc/12.2.0", "openmpi/4.1.5"]
    assert {"name": "gcc", "kind": "compiler", "version": "gcc (GCC) 12.2.0"} in login["tools"]
    assert login["errors"] == []


def test_the_helpers_answer_passes_the_server_check_unchanged(site) -> None:
    answer, text = site.survey()
    assert checked_survey(text) == answer
    record = build_record("front-a", answer, {}, measured_at="2026-12-29T00:00:00Z")
    again = build_record("front-a", checked_survey(text), {}, measured_at="2027-01-01T00:00:00Z")
    assert record["digest"] == again["digest"]


def test_the_served_record_holds_nothing_of_the_login_node(joined) -> None:
    client, _executor, site = joined
    text = client.post(_POST, headers=_ADMIN).text
    for private in (SECRET, str(site.home), str(site.root), str(site.bin)):
        assert private not in text


def test_a_survey_without_partitions_keeps_the_earlier_record(joined) -> None:
    client, _executor, site = joined
    first = client.post(_POST, headers=_ADMIN).json()
    (site.bin / "sinfo").unlink()

    refused = client.post(_POST, headers=_ADMIN)
    assert refused.status_code == 502
    assert refused.headers["x-platform-error-code"] == "workflows.bad_gateway"
    assert client.get(_GET, headers=_USER).json()["record"] == first["record"]


def test_a_helper_that_refuses_its_root_stores_nothing(joined) -> None:
    client, executor, _site_ = joined
    executor.workdir_root = "relative/root"
    refused = client.post(_POST, headers=_ADMIN)
    assert refused.status_code == 502
    assert "relative/root" not in refused.text
    assert client.get(_GET, headers=_USER).json()["status"] == "never"
