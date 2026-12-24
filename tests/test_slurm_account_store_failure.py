"""The Slurm account check refuses a submit when the user store fails.

``_check_slurm_account`` let every store failure through, so with a Slurm
backend a database outage admitted a user with no account.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from test_job_tracking_handler_durable import FakeJobStore
from umrs.admin import user_store
from umrs.admin.user_store import UserRecord
from umrs.server.job_tracking_handler import DurableJobCommandBackend

_SECRET = "connection to db.internal:5432 failed"


class _Store:
    records: dict[str, UserRecord] = {}
    fail_in = ""

    def __init__(self) -> None:
        self._may_fail("init")

    def _may_fail(self, where: str) -> None:
        if self.fail_in == where:
            raise RuntimeError(_SECRET)

    def exists(self, username: str) -> bool:
        self._may_fail("exists")
        return username in self.records

    def get(self, username: str) -> UserRecord:
        self._may_fail("get")
        return self.records[username]


@pytest.fixture(autouse=True)
def store(monkeypatch):
    def _record(name, **accounts):
        return UserRecord.from_json({"username": name, **accounts})

    records = {
        "alice": _record("alice", slurm_account="flat"),
        "carol": _record("carol", slurm_accounts={"site-a": "acct-a"}),
        "bob": _record("bob"),
    }
    monkeypatch.setattr(_Store, "records", records)
    monkeypatch.setattr(_Store, "fail_in", "")
    monkeypatch.setattr(user_store, "UserStore", _Store)
    monkeypatch.setenv("SLURM_PARTITION", "gpu")
    monkeypatch.delenv("SLURM_ACCOUNT", raising=False)
    return _Store


def _check(user: str) -> str | None:
    return DurableJobCommandBackend(FakeJobStore())._check_slurm_account(user)


@pytest.mark.parametrize("where", ["init", "exists", "get"])
def test_a_store_failure_refuses_without_internals(store, monkeypatch, where):
    monkeypatch.setattr(store, "fail_in", where)
    message = _check("alice")
    assert message is not None and "could not be checked" in message
    assert _SECRET not in message


def test_a_store_failure_stops_the_submit(store, monkeypatch):
    monkeypatch.setattr(store, "fail_in", "exists")
    monkeypatch.setattr(
        "umrs.api.endpoints._resolve_registered_model_entry",
        lambda name, *_a: {"name": name, "scope": "system", "storage_ref": "/models/m"},
    )
    backend = DurableJobCommandBackend(FakeJobStore())
    body = {"job_type": "endpoint_provision", "project_id": "p", "spec": {"model": "m"}}
    result = json.loads(backend.submit("alice", json.dumps(body)))
    assert result["status"] == "error" and "could not be checked" in result["message"]
    assert backend._job_store.jobs == {}


def test_without_a_slurm_backend_the_store_is_not_asked(store, monkeypatch):
    monkeypatch.delenv("SLURM_PARTITION")
    monkeypatch.setattr(store, "fail_in", "init")
    assert _check("alice") is None


@pytest.mark.parametrize("user", ["alice", "carol", "nobody", "Not A Username"])
def test_accounts_and_unknown_users_are_admitted(monkeypatch, user):
    monkeypatch.setattr(
        "umrs.orchestrator.site_config.load_site_config",
        lambda *_a, **_k: SimpleNamespace(name="site-a"),
    )
    assert _check(user) is None


def test_a_user_without_an_account_is_still_refused():
    assert "has no slurm_account configured" in _check("bob")


def test_an_unreadable_site_name_falls_back_to_the_flat_account(monkeypatch):
    def _fail(*_a, **_k):
        raise RuntimeError("no site config")

    monkeypatch.setattr("umrs.orchestrator.site_config.load_site_config", _fail)
    assert _check("alice") is None
    assert "has no slurm_account configured" in _check("carol")
