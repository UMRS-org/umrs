"""``umrs.server.build_sweep_store`` (ADR-141 slice 5; migration 0190).

The in-memory store the route tests use, the record check both stores share
(a sweep's row holds ids only), and the Postgres store's statements and
parameters against a recording pool. The statements run against a real
table in ``test_migration_0190.py`` (skipped without a database).
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from umrs.server import build_sweep_store as stores
from umrs.server.build_sweep_store import (
    BuildSweepStore,
    InMemoryBuildSweepStore,
    checked_record,
    get_build_sweep_store,
    set_build_sweep_store_factory,
)

BOUND = {"builds": 2, "cpus": 4, "seconds_each": 60, "cpu_seconds_total": 480}


def _member(label: str, job_id: str | None = None) -> dict[str, Any]:
    return {"label": label, "job_id": job_id, "plan_id": f"plan-{label}", "build_id": f"b-{label}"}


def _record(sweep_id: str = "bsw-1", **over: Any) -> dict[str, Any]:
    record = {
        "sweep_id": sweep_id,
        "project_id": "proj-a",
        "user_id": "alice",
        "workflow_name": "relax",
        "version": "1.0",
        "bound": dict(BOUND),
        "members": [_member("one"), _member("two")],
    }
    return {**record, **over}


# ── the record check ─────────────────────────────────────────────────────────


def test_a_checked_record_is_the_given_columns_and_the_member_ids() -> None:
    checked = checked_record(_record())
    assert (tuple(checked), checked) == (stores.GIVEN, _record())
    assert [tuple(member) for member in checked["members"]] == [stores.MEMBER_KEYS] * 2


@pytest.mark.parametrize(
    "record",
    [
        _record(status="running"),
        _record(members=[{**_member("one"), "status": "running"}]),
        _record(members=[{**_member("one"), "receipt": {}}]),
        _record(members=[]),
        _record(members=[{"label": "one", "job_id": None, "plan_id": "p"}]),
        _record(members=[{**_member("one"), "job_id": 7}]),
        _record(members=[{**_member("one"), "label": ""}]),
        _record(bound={**BOUND, "cpus": "4"}),
        _record(bound={"builds": 2}),
        _record(bound={**BOUND, "job_state": 1}),
        _record(sweep_id=""),
        _record(user_id=""),
        _record(version=None),
        {key: value for key, value in _record().items() if key != "bound"},
        None,
    ],
    ids=[
        "record-state", "member-state", "member-receipt", "no-members", "member-key-missing",
        "job-id-int", "empty-label", "bound-text", "bound-short", "bound-extra", "no-sweep-id",
        "no-user", "version-none", "no-bound", "not-a-dict",
    ],
)  # fmt: skip
def test_a_record_with_anything_but_ids_names_and_the_bound_is_refused(record: Any) -> None:
    with pytest.raises(ValueError, match="sweep"):
        checked_record(record)
    with pytest.raises(ValueError, match="sweep"):
        InMemoryBuildSweepStore().put(record)


# ── the in-memory store ──────────────────────────────────────────────────────


def test_a_stored_sweep_is_read_back_with_its_creation_time() -> None:
    store = InMemoryBuildSweepStore()
    store.put(_record())
    held = store.get("bsw-1")
    assert {key: held[key] for key in stores.GIVEN} == _record()
    assert (tuple(held), held["created_at"][:2], store.get("bsw-9")) == (
        (*stores.GIVEN, "created_at"),
        "20",
        None,
    )
    held["members"][0]["job_id"] = "changed-outside"
    assert store.get("bsw-1")["members"][0]["job_id"] is None


def test_a_second_put_rewrites_the_members_only_and_only_for_the_owner() -> None:
    store = InMemoryBuildSweepStore()
    store.put(_record())
    first = store.get("bsw-1")
    queued = [_member("one", "job-1"), _member("two", "job-2")]
    store.put(_record(members=queued, user_id="bob"))
    store.put(_record(members=queued, project_id="proj-z"))
    assert store.get("bsw-1") == first
    store.put(_record(members=queued, workflow_name="another", version="9"))
    assert store.get("bsw-1") == {**first, "members": queued}


def test_the_list_is_one_persons_sweeps_in_one_project_newest_first() -> None:
    store = InMemoryBuildSweepStore()
    for sweep_id, over in (
        ("bsw-1", {}),
        ("bsw-2", {"user_id": "bob"}),
        ("bsw-3", {"project_id": "proj-z"}),
        ("bsw-4", {}),
        ("bsw-5", {"workflow_name": "other"}),
    ):
        store.put(_record(sweep_id, **over))
    store.records["bsw-1"]["created_at"] = "2026-12-30T00:00:00+00:00"
    store.records["bsw-4"]["created_at"] = "2026-12-31T00:00:00+00:00"
    store.records["bsw-2"]["created_at"] = "2026-12-29T00:00:00+00:00"
    store.records["bsw-5"]["created_at"] = "2027-01-01T00:00:00+00:00"
    ids = {
        "alice": [r["sweep_id"] for r in store.list_for("proj-a", "alice")],
        "project": [r["sweep_id"] for r in store.list_for("proj-a")],
        "one": [r["sweep_id"] for r in store.list_for("proj-a", "alice", limit=1)],
        "none": store.list_for("proj-q", "alice"),
        "workflow": [r["sweep_id"] for r in store.list_for("proj-a", workflow_name="other")],
    }
    assert ids == {
        "alice": ["bsw-5", "bsw-4", "bsw-1"],
        "project": ["bsw-5", "bsw-4", "bsw-1", "bsw-2"],
        "one": ["bsw-5"],
        "none": [],
        "workflow": ["bsw-5"],
    }


def test_stores_over_one_dict_share_their_records() -> None:
    records: dict[str, Any] = {}
    InMemoryBuildSweepStore(records).put(_record())
    assert InMemoryBuildSweepStore(records).get("bsw-1")["user_id"] == "alice"


# ── the Postgres store against a recording pool ──────────────────────────────


class _Cursor:
    def __init__(self, pool: _Pool) -> None:
        self._pool = pool
        self.description: Any = None

    def __enter__(self) -> _Cursor:
        return self

    def __exit__(self, *_exc: Any) -> None:
        return None

    def execute(self, sql: str, params: tuple[Any, ...]) -> None:
        if self._pool.fail:
            raise RuntimeError("driver down")
        self._pool.calls.append((sql, params))
        self.description = None if sql.startswith("INSERT") else ("columns",)

    def fetchall(self) -> list[tuple[Any, ...]]:
        return list(self._pool.rows)


class _Pool:
    def __init__(self, rows: list[tuple[Any, ...]] | None = None) -> None:
        self.rows = rows or []
        self.calls: list[tuple[str, tuple[Any, ...]]] = []
        self.events: list[str] = []
        self.fail = False

    def getconn(self) -> _Pool:
        self.events.append("get")
        return self

    def putconn(self, _conn: Any) -> None:
        self.events.append("put")

    def cursor(self) -> _Cursor:
        return _Cursor(self)

    def commit(self) -> None:
        self.events.append("commit")

    def rollback(self) -> None:
        self.events.append("rollback")


def _row() -> tuple[Any, ...]:
    from datetime import datetime, timezone

    made = datetime(2026, 12, 31, 1, 2, 3, tzinfo=timezone.utc)
    members = json.dumps([_member("one", "job-1")])
    return ("bsw-1", "proj-a", "alice", "relax", "1.0", made, dict(BOUND), members)


def test_put_writes_the_checked_record_and_commits() -> None:
    pool = _Pool()
    BuildSweepStore(pool).put(_record())
    ((sql, params),) = pool.calls
    assert sql == stores._PUT_SQL
    assert params[:5] == ("bsw-1", "proj-a", "alice", "relax", "1.0")
    assert [json.loads(text) for text in params[5:]] == [BOUND, _record()["members"]]
    assert pool.events == ["get", "commit", "put"]


def test_the_put_statement_rewrites_members_only_for_the_rows_owner() -> None:
    sql = stores._PUT_SQL
    assert "ON CONFLICT (sweep_id) DO UPDATE SET members = EXCLUDED.members WHERE" in sql
    assert "build_sweeps.project_id = EXCLUDED.project_id" in sql
    assert "build_sweeps.user_id = EXCLUDED.user_id" in sql
    assert sql.count("%s") == len(stores.GIVEN)


def test_get_and_list_read_rows_into_records() -> None:
    pool = _Pool([_row()])
    store = BuildSweepStore(pool)
    held = store.get("bsw-1")
    assert tuple(held) == stores.COLUMNS
    assert (held["created_at"], held["bound"], held["members"]) == (
        "2026-12-31T01:02:03+00:00",
        BOUND,
        [_member("one", "job-1")],
    )
    assert store.list_for("proj-a", "alice", limit=999) == [held]
    assert store.list_for("proj-a") == [held]
    assert pool.calls == [
        (stores._GET_SQL, ("bsw-1",)),
        (stores.list_sql("user_id"), ("proj-a", "alice", 200)),
        (stores.list_sql(), ("proj-a", 50)),
    ]
    store.list_for("proj-a", "alice", workflow_name="relax")
    store.list_for("proj-a", workflow_name="relax")
    assert pool.calls[3:] == [
        (stores.list_sql("user_id", "workflow_name"), ("proj-a", "alice", "relax", 50)),
        (stores.list_sql("workflow_name"), ("proj-a", "relax", 50)),
    ]
    assert BuildSweepStore(_Pool()).get("bsw-1") is None


def test_a_failing_statement_rolls_back_and_returns_the_connection() -> None:
    pool = _Pool()
    pool.fail = True
    with pytest.raises(RuntimeError, match="driver down"):
        BuildSweepStore(pool).get("bsw-1")
    assert pool.events == ["get", "rollback", "put"]
    refusing = _Pool()
    with pytest.raises(ValueError, match="sweep"):
        BuildSweepStore(refusing).put(_record(status="running"))
    assert refusing.events == []


def test_the_list_statement_names_only_fixed_columns_and_orders_newest_first() -> None:
    both = stores.list_sql("user_id", "workflow_name")
    assert both.endswith(
        " WHERE project_id = %s AND user_id = %s AND workflow_name = %s"
        " ORDER BY created_at DESC, sweep_id LIMIT %s"
    )
    assert stores.list_sql().count("%s") == 2


# ── factory ──────────────────────────────────────────────────────────────────


def test_the_factory_serves_the_installed_store_else_the_shared_pool(monkeypatch) -> None:
    memory = InMemoryBuildSweepStore()
    set_build_sweep_store_factory(lambda: memory)
    try:
        assert get_build_sweep_store() is memory
    finally:
        set_build_sweep_store_factory(None)
    pool = _Pool()
    monkeypatch.setattr(stores, "_shared_pool", lambda: pool)
    store = get_build_sweep_store()
    assert (type(store), store._pool) == (BuildSweepStore, pool)
