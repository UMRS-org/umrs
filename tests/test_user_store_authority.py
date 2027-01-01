"""``UMRS_USER_STORE_AUTHORITY=json|pg`` (hub step U-2, gap row D-47).

Every test runs against an in-memory ``users`` table and, when
``UMRS_TEST_DB_URL`` is set, against a scratch schema of the real database.
"""

from __future__ import annotations

import json
import os
import stat
import traceback

import pytest
from tests.user_authority_lanes import (
    FakePool,
    close_real_pool,
    open_real_pool,
    put_row,
)
from umrs.admin import user_drift
from umrs.admin.user_authority import (
    AUTHORITY_ENV,
    UserStoreUnavailable,
    run_pg,
    user_store_authority,
)
from umrs.admin.user_drift import (
    enforce_user_store_authority_at_startup,
    export_to_json,
    read_drift,
)
from umrs.admin.user_store import (
    UserStore,
    UserStoreError,
    configure_user_store_pg,
    pg_read_record,
    reset_user_store_pg,
)

_KEY = "Yne@$w-vo<fVvi]a<NY6T1ed:M$fCG*[IaLV{hID"
_SECRET_MAIL = "private-address@example.org"


@pytest.fixture(params=["fake", "real"])
def pool(request):
    if request.param == "fake":
        yield FakePool()
        return
    url = os.environ.get("UMRS_TEST_DB_URL")
    if url is None:
        pytest.skip("UMRS_TEST_DB_URL is not set")
    yield open_real_pool(url)
    reset_user_store_pg()
    close_real_pool(url)


@pytest.fixture()
def pg(monkeypatch, pool):
    """``pg`` authority, the lane wired for venue ``site-a``."""
    monkeypatch.setenv(AUTHORITY_ENV, "pg")
    configure_user_store_pg(pool, venue="site-a")
    return pool


@pytest.fixture()
def store(tmp_path):
    return UserStore(tmp_path / "user_files")


def _json_mode(monkeypatch) -> None:
    monkeypatch.delenv(AUTHORITY_ENV, raising=False)
    reset_user_store_pg()


def _write_file(store: UserStore, name: str, **fields) -> None:
    """A user file alone, as an offline write under ``json`` leaves it."""
    data = {"username": name, "role": "user", "disabled": False, **fields}
    store.dir.mkdir(parents=True, exist_ok=True)
    (store.dir / f"{name}.json").write_text(json.dumps(data))


# ── the setting ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("raw", "expected"), [(None, "json"), ("", "json"), (" JSON ", "json"), ("Pg", "pg")]
)
def test_setting_reads_json_by_default(monkeypatch, raw, expected):
    if raw is None:
        monkeypatch.delenv(AUTHORITY_ENV, raising=False)
    else:
        monkeypatch.setenv(AUTHORITY_ENV, raw)
    assert user_store_authority() == expected


def test_unknown_setting_is_refused_not_read_as_json(monkeypatch, store):
    monkeypatch.setenv(AUTHORITY_ENV, "postgres")
    _write_file(store, "alice")
    with pytest.raises(UserStoreUnavailable, match="postgres"):
        store.exists("alice")


# ── json (the default): unchanged ────────────────────────────────────────────


def test_json_authority_exists_and_list_read_the_files(monkeypatch, pool, store):
    monkeypatch.delenv(AUTHORITY_ENV, raising=False)
    store.create("alice")
    configure_user_store_pg(pool, store, venue="site-a")  # the boot sync
    put_row(pool, "site-a", "rowonly")
    assert store.exists("alice") is True
    assert store.exists("rowonly") is False
    assert [r.username for r in store.list()] == ["alice"]
    assert pg_read_record(pool, "site-a", "alice") is not None  # still mirrored


def test_json_authority_never_asks_the_database_at_start(monkeypatch):
    monkeypatch.delenv(AUTHORITY_ENV, raising=False)

    def _asked(*_args, **_kwargs):
        raise AssertionError("the json authority read the database at start")

    monkeypatch.setattr("umrs.admin.user_drift.read_drift", _asked)
    enforce_user_store_authority_at_startup()


def test_failed_bootstrap_rolls_back_before_returning_connection(store, caplog):
    events = []

    class FailingCursor:
        def execute(self, _sql, _params):
            events.append("execute")
            raise RuntimeError("bootstrap failed")

    class RecordingConnection:
        def cursor(self):
            return FailingCursor()

        def commit(self):
            events.append("commit")

        def rollback(self):
            events.append("rollback")

    class RecordingPool:
        def getconn(self):
            events.append("getconn")
            return RecordingConnection()

        def putconn(self, _conn):
            events.append("putconn")

    store.create("alice")
    with caplog.at_level("WARNING"):
        assert configure_user_store_pg(RecordingPool(), store, venue="site-a") == 0

    assert events == ["getconn", "execute", "rollback", "putconn"]
    assert "commit" not in events
    assert "bootstrap failed" in caplog.text
    assert "JSON stays authoritative" in caplog.text


# ── pg: reads ────────────────────────────────────────────────────────────────


def test_pg_authority_reads_the_rows_not_the_files(pg, store):
    put_row(pg, "site-a", "rowonly", role="admin", oidc_subject="4242")
    _write_file(store, "fileonly", role="admin")
    assert store.exists("rowonly") is True
    assert store.get("rowonly").role == "admin"
    assert store.resolve_user("4242").username == "rowonly"
    assert [r.username for r in store.list()] == ["rowonly"]
    assert store.exists("fileonly") is False
    with pytest.raises(UserStoreError, match="not found in the database"):
        store.get("fileonly")
    with pytest.raises(UserStoreError):
        store.resolve_user("fileonly")


def test_pg_authority_disable_in_the_row_beats_an_enabled_file(pg, store):
    _write_file(store, "alice", disabled=False)
    put_row(pg, "site-a", "alice", disabled=True)
    assert store.get("alice").disabled is True
    assert [r.disabled for r in store.list()] == [True]


def test_pg_authority_never_reads_another_venues_row(pg, tmp_path):
    put_row(pg, "site-b", "bob", role="admin")
    put_row(pg, "site-b", "carol", disabled=False)
    put_row(pg, "site-a", "carol", disabled=True)
    here = UserStore(tmp_path / "a")
    assert here.exists("bob") is False
    assert here.get("carol").disabled is True
    assert [r.username for r in here.list()] == ["carol"]
    there = UserStore(tmp_path / "a", venue="site-b")
    assert sorted(r.username for r in there.list()) == ["bob", "carol"]
    assert there.get("carol").disabled is False


# ── pg: writes ───────────────────────────────────────────────────────────────


def test_pg_authority_write_lands_in_the_row_and_the_export_file(pg, store):
    store.create("alice", role="admin", email=_SECRET_MAIL)
    store.set_disabled("alice", True)
    row = pg_read_record(pg, "site-a", "alice")
    assert (row.role, row.disabled, row.email) == ("admin", True, _SECRET_MAIL)
    on_file = json.loads((store.dir / "alice.json").read_text())
    assert on_file == row.to_json()
    assert read_drift(store).drifted is False


def test_pg_authority_does_not_copy_the_files_over_the_rows(monkeypatch, pool, store):
    monkeypatch.setenv(AUTHORITY_ENV, "pg")
    _write_file(store, "alice", disabled=False)  # stale: re-enables on a sync
    put_row(pool, "site-a", "alice", disabled=True)
    assert configure_user_store_pg(pool, store, venue="site-a") == 0
    assert pg_read_record(pool, "site-a", "alice").disabled is True


def test_pg_authority_create_refuses_an_existing_row(pg, store):
    put_row(pg, "site-a", "alice")
    with pytest.raises(UserStoreError, match="already exists in the database"):
        store.create("alice")


def test_pg_authority_delete_removes_the_row_then_the_file(pg, store):
    store.create("alice")
    store.delete("alice")
    closed = pg_read_record(pg, "site-a", "alice")
    assert (closed.disabled, closed.email, closed.oidc_subject) == (True, "", "")
    assert store.list() == []
    assert not (store.dir / "alice.json").exists()
    assert store.exists("alice") is False
    with pytest.raises(UserStoreError, match="not found"):
        store.delete("alice")
    store.create("alice")  # the name is free again
    assert store.get("alice").disabled is False


# ── pg: the database is down ─────────────────────────────────────────────────


def test_pg_down_is_a_typed_failure_never_the_files(pg, store):
    store.create("alice")
    pg.down = True
    for read in (lambda: store.exists("alice"), lambda: store.get("alice"), store.list):
        with pytest.raises(UserStoreUnavailable):
            read()
    with pytest.raises(UserStoreUnavailable):
        store.resolve_user("alice")
    assert not issubclass(UserStoreUnavailable, UserStoreError)


def test_pg_down_writes_nothing(pg, store):
    store.create("alice")
    before = (store.dir / "alice.json").read_text()
    pg.down = True
    with pytest.raises(UserStoreUnavailable):
        store.set_disabled("alice", True)
    with pytest.raises(UserStoreUnavailable):
        store.create("bob")
    with pytest.raises(UserStoreUnavailable):
        store.delete("alice")
    assert (store.dir / "alice.json").read_text() == before
    assert not (store.dir / "bob.json").exists()


def test_pg_authority_without_a_database_is_a_typed_failure(monkeypatch, store):
    monkeypatch.setenv(AUTHORITY_ENV, "pg")
    monkeypatch.setattr("umrs.api._asyncpg_pool._resolve_knowledge_dsn", lambda: ("", False))
    _write_file(store, "alice")
    with pytest.raises(UserStoreUnavailable, match="no database is configured"):
        store.exists("alice")
    with pytest.raises(SystemExit, match="never falls back"):
        enforce_user_store_authority_at_startup()


# ── drift ────────────────────────────────────────────────────────────────────


def _drifted(pg, store):
    """One user per kind of drift, values that must never be printed."""
    for name in ("same", "role", "flag", "closed"):
        store.create(name, email=_SECRET_MAIL)
    store.update("same", curve_public_key=_KEY)
    _write_file(store, "fileonly", email=_SECRET_MAIL)
    put_row(pg, "site-a", "rowonly", email=_SECRET_MAIL, curve_public_key=_KEY)
    put_row(pg, "site-a", "role", role="admin", email=_SECRET_MAIL)
    flag = store.get("flag")
    flag.disabled = True
    put_row(pg, "site-a", "flag", **{k: getattr(flag, k) for k in ("email", "disabled")})
    (store.dir / "closed.json").unlink()
    put_row(pg, "site-a", "closed", disabled=True)
    put_row(pg, "site-b", "elsewhere")


def test_drift_is_found_in_each_direction(pg, store):
    _drifted(pg, store)
    drift = read_drift(store)
    assert drift.venue == "site-a"
    assert drift.missing_in_pg == ("fileonly",)
    assert drift.missing_in_json == ("rowonly",)
    fields = dict(drift.differing)
    assert "role" in fields["role"]
    assert "disabled" in fields["flag"]
    assert "same" not in fields
    assert drift.closed_in_pg == ("closed",)  # a deleted account's row: no drift
    assert drift.drifted is True


def test_drift_report_names_ids_and_fields_never_values(pg, store):
    _drifted(pg, store)
    text = "\n".join(read_drift(store).lines())
    assert "fileonly: missing in PostgreSQL" in text
    assert "rowonly: missing in JSON" in text
    assert "elsewhere" not in text
    assert _SECRET_MAIL not in text
    assert _KEY not in text
    assert "admin" not in text


def test_a_closed_record_alone_is_no_drift(pg, store):
    put_row(pg, "site-a", "gone", disabled=True)
    drift = read_drift(store)
    assert drift.drifted is False
    assert drift.closed_in_pg == ("gone",)


# ── server start ─────────────────────────────────────────────────────────────


def _start(monkeypatch, store) -> None:
    monkeypatch.setattr("umrs.admin.user_drift.UserStore", lambda: store)
    enforce_user_store_authority_at_startup()


def test_start_refuses_a_drifted_pg_authority_and_names_the_remedy(pg, store, monkeypatch):
    _drifted(pg, store)
    with pytest.raises(SystemExit) as refused:
        _start(monkeypatch, store)
    text = str(refused.value)
    assert "fileonly: missing in PostgreSQL" in text
    assert "user export --to-json" in text
    assert "user diff" in text
    assert _SECRET_MAIL not in text
    assert _KEY not in text


def test_pg_authority_refuses_an_unreadable_user_file(pg, store, monkeypatch):
    secret = "not valid JSON: private-address@example.org"
    store.dir.mkdir(parents=True)
    (store.dir / "broken.json").write_text(secret)

    drift = read_drift(store)
    assert drift.drifted is True
    assert drift.unreadable == ("broken",)
    assert drift.lines() == ["broken: unreadable user file"]
    assert secret not in "\n".join(drift.lines())

    with pytest.raises(SystemExit) as caught:
        _start(monkeypatch, store)
    message = str(caught.value)
    assert "broken: unreadable user file" in message
    assert "never falls back" not in message
    assert secret not in message


def test_start_refuses_when_the_database_is_down(pg, store, monkeypatch):
    pg.down = True
    with pytest.raises(SystemExit, match="never falls back"):
        _start(monkeypatch, store)


def test_start_refuses_an_unknown_setting(monkeypatch, store):
    monkeypatch.setenv(AUTHORITY_ENV, "both")
    with pytest.raises(SystemExit, match="both"):
        _start(monkeypatch, store)


def test_start_passes_when_files_and_rows_agree(pg, store, monkeypatch):
    store.create("alice")
    put_row(pg, "site-a", "gone", disabled=True)
    _start(monkeypatch, store)


# ── export, and the way back to json ─────────────────────────────────────────


def test_export_makes_the_files_what_the_rows_say(pg, store):
    _drifted(pg, store)
    result = export_to_json(store)
    assert set(result.set_aside) == {"fileonly"}
    assert {"rowonly", "role", "flag", "closed"} <= set(result.written)
    assert "same" in result.unchanged
    drift = read_drift(store)
    assert (drift.drifted, drift.closed_in_pg) == (False, ())


def test_export_writes_the_stores_own_format_and_sets_files_aside(pg, store):
    _drifted(pg, store)
    export_to_json(store)
    assert not list(store.dir.glob("*.tmp"))
    aside = [p.name for p in store.dir.iterdir() if "set-aside" in p.name]
    assert len(aside) == 1
    assert aside[0].startswith(".fileonly.json.set-aside-")
    row = pg_read_record(pg, "site-a", "rowonly")
    text = (store.dir / "rowonly.json").read_text()
    assert text == json.dumps(row.to_json(), indent=2) + "\n"


_NAMES = ("same", "role", "flag", "closed", "rowonly", "late", "fileonly")


def _reads(store: UserStore) -> dict:
    """Everything a reader can ask the store about ``_NAMES``."""
    present = [n for n in _NAMES if store.exists(n)]
    return {
        "list": [r.to_json() for r in store.list()],
        "exists": present,
        "get": {n: store.get(n).to_json() for n in present},
    }


def test_after_export_the_json_authority_reads_what_pg_read(pg, store, monkeypatch):
    _drifted(pg, store)
    store.create("late", role="service", projects=["p1"], quota={"jobs": 3})
    store.set_disabled("late", True)
    export_to_json(store)
    as_pg = _reads(store)
    _json_mode(monkeypatch)
    as_json = _reads(store)
    assert as_json == as_pg
    assert "fileonly" not in as_json["exists"]  # no deleted account comes back
    assert as_json["get"]["flag"]["disabled"] is True
    assert as_json["get"]["closed"]["disabled"] is True


def test_export_fails_typed_when_the_database_is_down(pg, store):
    store.create("alice")
    before = (store.dir / "alice.json").read_text()
    pg.down = True
    with pytest.raises(UserStoreUnavailable):
        export_to_json(store)
    assert (store.dir / "alice.json").read_text() == before


def test_export_never_sets_every_file_aside_for_a_venue_without_rows(pg, tmp_path):
    """A wrong site name reads as "no rows"."""
    store = UserStore(tmp_path / "user_files")
    store.create("alice")
    wrong = UserStore(store.dir, venue="")
    with pytest.raises(UserStoreError, match="has no users rows"):
        export_to_json(wrong)
    assert (store.dir / "alice.json").is_file()


def test_export_rolls_back_all_files_when_a_later_write_fails(
    pg, store, monkeypatch
):
    _drifted(pg, store)
    _write_file(store, "fileonly-too", email=_SECRET_MAIL)
    before = {path.name: path.read_bytes() for path in store.dir.iterdir()}
    set_aside = user_drift._set_aside
    set_asides = 0

    def fail_second_set_aside(path, stamp):
        nonlocal set_asides
        set_asides += 1
        if set_asides == 2:
            raise OSError("injected export failure")
        return set_aside(path, stamp)

    monkeypatch.setattr(user_drift, "_set_aside", fail_second_set_aside)
    with pytest.raises(OSError, match="injected export failure"):
        export_to_json(store)

    assert set_asides == 2
    assert {path.name: path.read_bytes() for path in store.dir.iterdir()} == before


# ── the user file: its mode ──────────────────────────────────────────────────


@pytest.fixture()
def wide_umask():
    old = os.umask(0o022)
    yield
    os.umask(old)


def _mode(path) -> int:
    return stat.S_IMODE(os.stat(path).st_mode)


def test_export_file_is_private_before_it_has_its_name(pg, store, monkeypatch, wide_umask):
    put_row(pg, "site-a", "alice", curve_public_key=_KEY)
    modes = []
    replace = os.replace

    def spy(src, dst):
        modes.append(_mode(src))
        replace(src, dst)

    monkeypatch.setattr("umrs.admin.user_store.os.replace", spy)
    export_to_json(store)
    assert modes == [0o600]
    assert _mode(store.dir / "alice.json") == 0o600


def _refuse_mode(*_args, **_kwargs):
    raise PermissionError("mode change refused")


def test_a_refused_mode_change_fails_and_keeps_the_old_file(monkeypatch, store):
    _json_mode(monkeypatch)
    store.create("alice")
    before = (store.dir / "alice.json").read_text()
    monkeypatch.setattr("umrs.admin.user_store.os.chmod", _refuse_mode)
    monkeypatch.setattr("umrs.admin.user_store.os.fchmod", _refuse_mode)
    with pytest.raises(PermissionError):
        store.set_role("alice", "admin")
    assert (store.dir / "alice.json").read_text() == before
    assert [p.name for p in store.dir.iterdir()] == ["alice.json"]


# ── a database error never carries the driver's text ─────────────────────────


class _QuotingError(Exception):
    """What a driver raises for a unique violation: its text quotes the row."""

    pgcode = "23505"


def _printed(exc: BaseException) -> str:
    return "".join(traceback.format_exception(exc))


def test_a_refused_request_names_class_and_sqlstate_only():
    def work(_cur):
        raise _QuotingError("Key (venue, oidc_subject)=(site-a, subject-4242)")

    with pytest.raises(UserStoreUnavailable) as caught:
        run_pg(FakePool(), work)
    assert "(_QuotingError, SQLSTATE 23505)" in str(caught.value)
    assert "subject-4242" not in _printed(caught.value)


def test_a_failed_connection_names_the_class_only():
    pool = FakePool()
    pool.down = True
    with pytest.raises(UserStoreUnavailable) as caught:
        run_pg(pool, lambda _cur: None)
    assert "(DatabaseDown)" in str(caught.value)
    assert "connection refused" not in _printed(caught.value)


@pytest.mark.parametrize("pool", ["real"], indirect=True)
def test_a_real_unique_violation_does_not_print_the_subject(pg, store):
    subject = "subject-" + "4242"  # a traceback quotes this file's lines too
    put_row(pg, "site-a", "alice", oidc_subject=subject)
    put_row(pg, "site-a", "bob")
    with pytest.raises(UserStoreUnavailable) as caught:
        store.update("bob", oidc_subject=subject)
    assert "(UniqueViolation, SQLSTATE 23505)" in str(caught.value)
    assert subject not in _printed(caught.value)
    assert not (store.dir / "bob.json").exists()
