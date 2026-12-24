"""Where the account authority is asked (U-2): the admin commands
``user diff`` and ``user export``, the ZeroMQ account-key map, the account
record the sweep and the venue-admin check read. Each "can a closed account
still get in" case of the switch is one test here.
"""

from __future__ import annotations

import json
import os

import pytest
from tests.user_authority_lanes import (
    FakePool,
    close_real_pool,
    open_real_pool,
    put_row,
)
from umrs.admin.account_cascade import ACCOUNT_DISABLED, read_record, standing_now
from umrs.admin.user_authority import AUTHORITY_ENV, UserStoreUnavailable
from umrs.admin.user_drift import (
    enforce_user_store_authority_at_startup,
    export_to_json,
    read_drift,
)
from umrs.admin.user_store import (
    UserStore,
    configure_user_store_pg,
    held_usernames,
    pg_read_record,
    reset_user_store_pg,
)
from umrs.admin.venue_admin import ABSENT, DISABLED, UNKNOWN, venue_standing
from umrs.cli.admin import main as admin_main
from umrs.core.session_curve_provider import SessionCredentialsProvider

_KEY_A = "Yne@$w-vo<fVvi]a<NY6T1ed:M$fCG*[IaLV{hID"
_KEY_B = "D:)Q[IlAW!ahhC2ac:9*A}h:p?([4%wOTJ%JR%cs"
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
def files(tmp_path, monkeypatch):
    """The directory every ``UserStore()`` of the server code resolves."""
    path = tmp_path / "user_files"
    path.mkdir()
    monkeypatch.setattr("umrs.admin.user_store.resolve_server_user_files_dir", lambda: str(path))
    return path


@pytest.fixture()
def pg(monkeypatch, pool, files):
    monkeypatch.setenv(AUTHORITY_ENV, "pg")
    configure_user_store_pg(pool, venue="site-a")
    return pool


def _write_file(files, name: str, **fields) -> None:
    data = {"username": name, "role": "user", "disabled": False, **fields}
    (files / f"{name}.json").write_text(json.dumps(data))


def _cli(files, *argv: str) -> int:
    return admin_main(["--user-files-dir", str(files), "--no-reload", *argv])


# ── a closed account under pg ────────────────────────────────────────────────


def test_admin_only_on_file_is_no_account_under_pg(pg, files):
    _write_file(files, "ghost", role="admin")
    assert read_record("ghost") is None
    assert venue_standing("ghost") == (ABSENT, "")


def test_subject_mapped_file_is_no_account_under_pg(pg, files):
    _write_file(files, "ghost", role="admin", oidc_subject="4242")
    assert read_record("4242") is None


def test_a_deleted_account_counts_as_disabled_not_as_unknown(pg, files):
    """What it left running passed the standing check once it was deleted."""
    store = UserStore()
    store.create("alice")
    assert standing_now("alice", "p1", pool=pg) is None
    store.delete("alice")
    assert standing_now("alice", "p1", pool=pg) == ACCOUNT_DISABLED
    assert standing_now("nobody", "p1", pool=pg) is None
    store.create("alice")
    assert standing_now("alice", "p1", pool=pg) is None


def test_row_disable_beats_a_stale_enabled_file(pg, files):
    _write_file(files, "alice", role="admin")
    put_row(pg, "site-a", "alice", role="admin", disabled=True)
    assert read_record("alice").disabled is True
    assert venue_standing("alice")[0] == DISABLED


def test_file_disable_still_holds_under_pg(pg, files):
    """The conservative half of "a disable in either lane wins" stays."""
    _write_file(files, "alice", role="admin", disabled=True)
    put_row(pg, "site-a", "alice", role="admin", disabled=False)
    assert read_record("alice").disabled is True


def test_another_venues_admin_is_no_admin_here(pg, files):
    put_row(pg, "site-b", "bob", role="admin")
    assert read_record("bob") is None
    assert venue_standing("bob") == (ABSENT, "")


def test_standing_is_unknown_not_absent_when_pg_is_down(pg, files):
    put_row(pg, "site-a", "alice", role="admin")
    pg.down = True
    with pytest.raises(UserStoreUnavailable):
        read_record("alice")
    assert venue_standing("alice") == (UNKNOWN, "")


def test_file_disabled_row_enabled_is_drift_and_stops_the_start(pg, files):
    """json to pg with a row that missed a disable: no start."""
    _write_file(files, "alice", disabled=True)
    put_row(pg, "site-a", "alice", disabled=False)
    assert dict(read_drift(UserStore()).differing)["alice"] == ("disabled",)
    with pytest.raises(SystemExit, match="alice: differs in disabled"):
        enforce_user_store_authority_at_startup()


def test_delete_under_pg_leaves_nothing_to_come_back(pg, files, monkeypatch):
    store = UserStore()
    store.create("alice", role="admin")
    store.delete("alice")
    export_to_json(store)
    monkeypatch.delenv(AUTHORITY_ENV)
    reset_user_store_pg()
    assert UserStore().exists("alice") is False
    assert read_record("alice") is None


def test_provision_is_refused_when_the_authority_does_not_answer(pg, files):
    """Before U-2 an unreadable store let the request through unchecked."""
    from fastapi import HTTPException
    from umrs.api.endpoints import _check_requesting_user_gate

    put_row(pg, "site-a", "alice", disabled=True)
    with pytest.raises(HTTPException) as disabled:
        _check_requesting_user_gate("alice")
    assert disabled.value.status_code == 403
    pg.down = True
    with pytest.raises(HTTPException) as down:
        _check_requesting_user_gate("alice")
    assert down.value.status_code == 503


# ── the ZeroMQ account-key map ───────────────────────────────────────────────


def _provider(store: UserStore) -> SessionCredentialsProvider:
    provider = SessionCredentialsProvider()
    provider.attach_account_records_source(store.list)
    provider.sync_account_keys(store.list())
    return provider


def test_key_map_is_built_from_the_rows_under_pg(pg, files):
    put_row(pg, "site-a", "alice", curve_public_key=_KEY_A)
    put_row(pg, "site-b", "bob", curve_public_key=_KEY_B)
    _write_file(files, "ghost", curve_public_key=_KEY_B)
    provider = _provider(UserStore())
    assert provider.callback("*", _KEY_A.encode()) is True
    assert provider.callback("*", _KEY_B.encode()) is False  # file only, or site-b


def test_key_map_drops_a_key_one_tick_after_the_row_is_disabled(pg, files):
    put_row(pg, "site-a", "alice", curve_public_key=_KEY_A)
    _write_file(files, "alice", curve_public_key=_KEY_A)  # the file still says yes
    provider = _provider(UserStore())
    assert provider.callback("*", _KEY_A.encode()) is True
    put_row(pg, "site-a", "alice", curve_public_key=_KEY_A, disabled=True)
    provider._sync_account_keys_tick()
    assert provider.callback("*", _KEY_A.encode()) is False


def test_key_map_drops_a_key_one_tick_after_the_row_is_deleted(pg, files):
    store = UserStore()
    store.create("alice")
    store.update("alice", curve_public_key=_KEY_A)
    provider = _provider(store)
    store.delete("alice")
    provider._sync_account_keys_tick()
    assert provider.callback("*", _KEY_A.encode()) is False


def test_key_map_registers_nothing_from_the_files_when_pg_is_down(pg, files):
    _write_file(files, "alice", curve_public_key=_KEY_A)
    put_row(pg, "site-a", "alice", curve_public_key=_KEY_A)
    pg.down = True
    provider = SessionCredentialsProvider()
    provider.attach_account_records_source(UserStore().list)
    provider._sync_account_keys_tick()  # the tick survives; nothing registered
    assert provider.callback("*", _KEY_A.encode()) is False
    pg.down = False
    provider._sync_account_keys_tick()
    assert provider.callback("*", _KEY_A.encode()) is True


def test_boot_attaches_the_key_source_before_its_first_read(pg, files, monkeypatch):
    """An authority that does not answer at boot is asked again each tick
    (before U-2 a failed first read left the map without its source)."""
    import server_umrs
    from umrs.core import session_curve_provider as scp

    put_row(pg, "site-a", "alice", curve_public_key=_KEY_A)
    pg.down = True
    monkeypatch.setenv("UMRS_ZMQ_AUTH_TYPE", "session")
    monkeypatch.setattr(scp.SessionCredentialsProvider, "start", lambda _self: None)
    scp.set_shared_session_provider(None)
    try:
        server_umrs._init_session_curve_provider()
        provider = scp.get_shared_session_provider()
        assert provider.account_records_source is not None
        pg.down = False
        provider._sync_account_keys_tick()
        assert provider.callback("*", _KEY_A.encode()) is True
    finally:
        scp.set_shared_session_provider(None)


# ── admin commands ───────────────────────────────────────────────────────────


def test_cli_diff_ends_with_1_on_drift_and_prints_no_value(pg, files, capsys):
    _write_file(files, "fileonly", email=_SECRET_MAIL, curve_public_key=_KEY_A)
    put_row(pg, "site-a", "rowonly", email=_SECRET_MAIL, curve_public_key=_KEY_A)
    _write_file(files, "both", role="user")
    put_row(pg, "site-a", "both", role="admin", email=_SECRET_MAIL)
    put_row(pg, "site-b", "elsewhere")
    assert _cli(files, "user", "diff") == 1
    out = capsys.readouterr().out
    assert "fileonly: missing in PostgreSQL" in out
    assert "rowonly: missing in JSON" in out
    assert "both: differs in email, role" in out
    assert "venue 'site-a': DRIFT" in out
    for hidden in (_SECRET_MAIL, _KEY_A, "admin", "elsewhere"):
        assert hidden not in out


def test_cli_diff_json_and_venue(pg, files, capsys):
    put_row(pg, "site-b", "elsewhere")
    assert _cli(files, "user", "diff", "--venue", "site-b", "--json") == 1
    report = json.loads(capsys.readouterr().out)
    assert report["venue"] == "site-b"
    assert report["missing_in_json"] == ["elsewhere"]
    assert report["drift"] is True


def test_cli_diff_ends_with_0_without_drift(pg, files, capsys):
    UserStore().create("alice")
    put_row(pg, "site-a", "gone", disabled=True)
    assert _cli(files, "user", "diff") == 0
    out = capsys.readouterr().out
    assert "gone: closed record in PostgreSQL" in out
    assert "no drift" in out


def test_cli_ends_with_3_when_the_authority_does_not_answer(pg, files, capsys):
    _write_file(files, "alice")
    pg.down = True
    assert _cli(files, "user", "diff") == 3
    assert _cli(files, "user", "list") == 3
    assert _cli(files, "user", "show", "alice") == 3
    assert _cli(files, "user", "export", "--to-json") == 3
    assert "alice" not in capsys.readouterr().out  # never the file's answer


def test_cli_export_refuses_under_json_without_force(pool, files, monkeypatch, capsys):
    monkeypatch.delenv(AUTHORITY_ENV, raising=False)
    UserStore().create("alice")
    configure_user_store_pg(pool, venue="site-a")  # syncs alice
    put_row(pool, "site-a", "alice", disabled=True)
    assert _cli(files, "user", "export", "--to-json") == 2
    assert "--force" in capsys.readouterr().err
    assert UserStore().json_records()[0].disabled is False
    assert _cli(files, "user", "export", "--to-json", "--force") == 0
    assert UserStore().json_records()[0].disabled is True


def test_cli_export_then_diff_is_clean(pg, files, capsys):
    put_row(pg, "site-a", "rowonly", role="admin")
    _write_file(files, "fileonly")
    assert _cli(files, "user", "export", "--to-json") == 0
    out = capsys.readouterr().out
    assert "fileonly: no database record; its file is set aside" in out
    assert "1 file(s) written, 0 unchanged, 1 set aside" in out
    assert _cli(files, "user", "diff") == 0


def test_cli_export_names_each_file_it_overwrites(pg, files, capsys):
    UserStore().create("same")
    _write_file(files, "edited", email=_SECRET_MAIL)
    put_row(pg, "site-a", "edited", role="admin")
    put_row(pg, "site-a", "rowonly")
    assert _cli(files, "user", "export", "--to-json") == 0
    out = capsys.readouterr().out
    assert "edited: its file differed and is overwritten" in out
    assert out.count("is overwritten") == 1  # not the new file, not the equal one
    assert _SECRET_MAIL not in out


def test_cli_export_that_cannot_set_the_mode_ends_with_2(pg, files, monkeypatch, capsys):
    def refuse(*_args, **_kwargs):
        raise PermissionError("mode change refused")

    put_row(pg, "site-a", "alice")
    monkeypatch.setattr("umrs.admin.user_store.os.chmod", refuse)
    monkeypatch.setattr("umrs.admin.user_store.os.fchmod", refuse)
    assert _cli(files, "user", "export", "--to-json") == 2
    assert "The export stopped" in capsys.readouterr().err
    assert list(files.iterdir()) == []


def test_cli_disable_reaches_the_row_under_pg(pg, files):
    assert _cli(files, "user", "add", "alice", "--role", "admin") == 0
    assert _cli(files, "user", "add", "bob", "--role", "admin") == 0
    assert _cli(files, "user", "disable", "alice") == 0
    assert pg_read_record(pg, "site-a", "alice").disabled is True
    assert json.loads((files / "alice.json").read_text())["disabled"] is True


def test_cli_purge_removes_the_row_and_the_file_under_pg(pg, files):
    for name in ("alice", "bob"):
        _cli(files, "user", "add", name, "--role", "admin")
    assert _cli(files, "user", "delete", "alice", "--purge", "--yes") == 0
    assert pg_read_record(pg, "site-a", "alice").disabled is True  # closed
    assert UserStore().exists("alice") is False
    assert not (files / "alice.json").exists()
    assert _cli(files, "user", "diff") == 0


def test_server_start_stops_before_reading_its_config_on_drift(pg, files, tmp_path):
    import server_umrs

    _write_file(files, "fileonly")
    conf = tmp_path / "conf_umrs.json"
    conf.write_text("not read: the start stops first")
    with pytest.raises(SystemExit, match="fileonly: missing in PostgreSQL"):
        server_umrs.perform_initial_config(str(conf), None)


# ── back to json without an export: a file never opens what the rows closed ──


def _json_start(monkeypatch, pool) -> int:
    """A server start under the ``json`` authority (the boot sync)."""
    monkeypatch.delenv(AUTHORITY_ENV, raising=False)
    reset_user_store_pg()
    return configure_user_store_pg(pool, venue="site-a")


def _stale_enabled_file(files, name: str) -> None:
    """The file as it was before the row was disabled or closed."""
    fields = {"role": "admin", "oidc_subject": "4242"}
    fields["curve_public_key"] = _KEY_A
    _write_file(files, name, **fields)


def _refused_everywhere(name: str) -> None:
    from fastapi import HTTPException
    from umrs.api.endpoints import _check_requesting_user_gate

    store = UserStore()
    assert store.get(name).disabled is True
    assert [r.disabled for r in store.list() if r.username == name] == [True]
    assert store.resolve_user("4242").disabled is True
    assert read_record(name).disabled is True
    assert _provider(store).callback("*", _KEY_A.encode()) is False
    with pytest.raises(HTTPException) as refused:
        _check_requesting_user_gate(name)
    assert refused.value.status_code == 403


def test_json_start_does_not_reenable_an_account_disabled_under_pg(pg, files, monkeypatch, caplog):
    store = UserStore()
    store.create("alice", role="admin")
    store.set_disabled("alice", True)
    _stale_enabled_file(files, "alice")
    _json_start(monkeypatch, pg)
    assert pg_read_record(pg, "site-a", "alice").disabled is True
    assert held_usernames() == {"alice"}
    _refused_everywhere("alice")
    report = _errors(caplog)
    for said in ("DRIFT", "alice", "user export --to-json", "user enable"):
        assert said in report
    assert _KEY_A not in report


def _errors(caplog) -> str:
    return "\n".join(r.getMessage() for r in caplog.records if r.levelname == "ERROR")


def test_json_start_does_not_recreate_an_account_deleted_under_pg(pg, files, monkeypatch):
    store = UserStore()
    store.create("alice", role="admin")
    store.delete("alice")
    _stale_enabled_file(files, "alice")
    _json_start(monkeypatch, pg)
    row = pg_read_record(pg, "site-a", "alice")
    assert (row.disabled, row.curve_public_key) == (True, "")
    _refused_everywhere("alice")


def test_json_start_leaves_an_account_enabled_in_both_alone(pg, files, monkeypatch, caplog):
    UserStore().create("bob", role="admin")
    UserStore().update("bob", curve_public_key=_KEY_B)
    before = pg_read_record(pg, "site-a", "bob").to_json()
    assert _json_start(monkeypatch, pg) == 1
    assert held_usernames() == frozenset()
    assert pg_read_record(pg, "site-a", "bob").to_json() == before
    assert UserStore().get("bob").disabled is False
    assert _provider(UserStore()).callback("*", _KEY_B.encode()) is True
    assert _errors(caplog) == ""


def test_json_start_still_copies_every_other_difference_from_the_file(pool, files, monkeypatch):
    """The default path: the file decides, a file's disable included."""
    put_row(pool, "site-a", "carol", role="user", disabled=False)
    put_row(pool, "site-a", "dave", role="user", disabled=True)
    _write_file(files, "carol", role="admin", disabled=True)
    _write_file(files, "dave", role="admin", disabled=True)
    _write_file(files, "erin", role="service")
    assert _json_start(monkeypatch, pool) == 3
    rows = {n: pg_read_record(pool, "site-a", n) for n in ("carol", "dave", "erin")}
    assert [(r.role, r.disabled) for r in rows.values()] == [
        ("admin", True),
        ("admin", True),
        ("service", False),
    ]
    assert held_usernames() == frozenset()


def test_an_explicit_enable_opens_a_held_account(pg, files, monkeypatch):
    store = UserStore()
    store.create("alice")
    store.set_disabled("alice", True)
    _write_file(files, "alice")
    _json_start(monkeypatch, pg)
    UserStore().set_disabled("alice", False)  # the admin's own decision
    assert pg_read_record(pg, "site-a", "alice").disabled is False
    _json_start(monkeypatch, pg)
    assert held_usernames() == frozenset()
    assert UserStore().get("alice").disabled is False


def test_a_file_only_enable_is_refused_by_a_pg_server(pg, files, monkeypatch):
    """The admin command run on ``json`` without database settings while
    the server is on ``pg``: the file changes, the row does not."""
    UserStore().create("alice")
    UserStore().create("bob", role="admin")
    UserStore().set_disabled("alice", True)
    monkeypatch.delenv(AUTHORITY_ENV)
    reset_user_store_pg()
    assert _cli(files, "user", "enable", "alice") == 0  # file only
    monkeypatch.setenv(AUTHORITY_ENV, "pg")
    configure_user_store_pg(pg, venue="site-a")
    assert UserStore().get("alice").disabled is True
    with pytest.raises(SystemExit, match="alice: differs in disabled"):
        enforce_user_store_authority_at_startup()
