"""Migrations 0162, 0163 and 0166, the issuer's role, and the commands against a database."""

from __future__ import annotations

import json
import stat
import sys
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from contextlib import closing
from types import SimpleNamespace
from urllib.parse import urlsplit

import jwt
import psycopg2
import pytest
from issuer_fakes import CONFIG_ENV, account, read_config, settings
from soft_key import PLAIN, SoftKey
from umrs import migrations
from umrs.admin.account_cascade import account_disabled
from umrs.api import audit_events
from umrs.api.audit_store import AuditStore
from umrs.cli.admin.main import main as admin_main
from umrs.issuer import cli
from umrs.issuer.config import ConfigError
from umrs.issuer.refusal import Refusal
from umrs.issuer.service import Issuer
from umrs.issuer.store import _LOCK_KEYS_OF, IssuerStore, SecurityKey

MIGRATIONS = {
    version: migrations.MIGRATIONS_DIR / name
    for version, name in (
        ("0162", "0162_login_grants.sql"),
        ("0163", "0163_login_keys.sql"),
        ("0166", "0166_login_console_codes.sql"),
    )
}


@pytest.mark.parametrize("version", MIGRATIONS)
def test_the_migration_follows_and_is_the_only_one_with_its_number(version):
    versions = [version for version, _ in migrations.get_migration_files()]
    assert versions.count(version) == 1
    assert dict(migrations.get_migration_files())[version] == MIGRATIONS[version]
    assert versions.index(version) == versions.index(f"{int(version) - 1:04}") + 1


@pytest.mark.parametrize("version", MIGRATIONS)
def test_the_migration_can_run_twice(database, version):
    database.run(MIGRATIONS[version].read_text(encoding="utf-8"))


@pytest.mark.parametrize("value", ["umrs-grant-abc", "", "A" * 64, "a" * 63])
@pytest.mark.parametrize(
    "insert",
    [
        "INSERT INTO login_starts VALUES (%s, now())",
        "INSERT INTO login_used_tokens VALUES (%s, now())",
        "INSERT INTO login_grants (grant_hash, username, method, second_factor, proven_at,"
        " created_at, expires_at) VALUES (%s, 'a', 'provider', false, now(), now(), now())",
    ],
)
def test_the_tables_take_hashes_only(database, insert, value):
    with pytest.raises(psycopg2.errors.CheckViolation):
        database.run(insert, value)
    database.run(insert, "a" * 64)


def test_the_documented_role_can_do_no_more(database):
    connection = psycopg2.connect(database.issuer_url)
    connection.autocommit = True
    refused = (
        "UPDATE users SET role = 'admin'",
        "INSERT INTO users (username) VALUES ('mallory')",
        "SELECT curve_public_key FROM users",
        "SELECT details FROM audit_events",
        "DELETE FROM audit_events",
        "DELETE FROM login_used_tokens",
        "SELECT * FROM projects",
        "CREATE TABLE more (id int)",
    )
    try:
        for statement in refused:
            with (
                connection.cursor() as cursor,
                pytest.raises(psycopg2.errors.InsufficientPrivilege),
            ):
                cursor.execute(statement)
    finally:
        connection.close()


def test_a_database_without_the_tables_stops_the_start(database, pool):
    store = IssuerStore(pool, ["site-a"])
    for table, keys in (("login_grants", False), ("login_keys", True), ("users", False)):
        database.run(f"ALTER TABLE {table} RENAME TO {table}_away")
        try:
            with pytest.raises(ConfigError, match=f"no table {table}; run .*admin migrate"):
                store.check(security_keys=keys)
        finally:
            database.run(f"ALTER TABLE {table}_away RENAME TO {table}")
        store.check(security_keys=keys)


RIGHTS = [
    ("SELECT, INSERT, DELETE", "login_starts"),
    ("SELECT, INSERT, UPDATE, DELETE", "login_grants"),
    ("SELECT, INSERT", "login_used_tokens"),
    ("INSERT", "audit_events"),
    ("SELECT (event_id)", "audit_events"),
    ("SELECT (disabled)", "users"),
    ("SELECT (oidc_subject)", "users"),
]


@pytest.mark.parametrize(
    ("right", "table"),
    [(right, table) for rights, table in RIGHTS for right in rights.split(", ")],
)
def test_a_missing_right_stops_the_start(command, database, pool, capsys, right, table):
    """An audit right too: without it the rows would only be lost."""
    role = urlsplit(database.issuer_url).username
    database.run(f"REVOKE {right} ON {table} FROM {role}")
    try:
        assert command("revoke", "--user", "alice") == cli.EXIT_CONFIG
        assert f"{right} on {table}" in capsys.readouterr().err
    finally:
        database.run(f"GRANT {right} ON {table} TO {role}")
    IssuerStore(pool, ["site-a"]).check()


def test_an_audit_row_that_is_not_stored_is_a_warning(database, pool, caplog):
    role = urlsplit(database.issuer_url).username
    database.run(f"REVOKE INSERT ON audit_events FROM {role}")
    try:
        with caplog.at_level("WARNING"):
            AuditStore(pool=pool).write({"event_id": "e1", "actor": "secret-value"})
    finally:
        database.run(f"GRANT INSERT ON audit_events TO {role}")
    assert "Audit row not stored: InsufficientPrivilege" in caplog.text
    assert "secret-value" not in caplog.text


def test_old_rows_are_deleted_and_used_tokens_stay(database, pool):
    now = 2_000_000_000.0
    for name, age_days in (("old", 31), ("recent", 29)):
        database.run(
            "INSERT INTO login_grants (grant_hash, username, method, second_factor, proven_at,"
            " created_at, expires_at) VALUES (%s, %s, 'provider', false, now(), now(),"
            " to_timestamp(%s))",
            ("a" if name == "old" else "b") * 64,
            name,
            now - age_days * 86400,
        )
    database.run("INSERT INTO login_used_tokens VALUES (%s, to_timestamp(0))", "c" * 64)
    IssuerStore(pool, ["site-a"]).sweep(now)
    assert database.run("SELECT username FROM login_grants") == [("recent",)]
    assert database.run("SELECT count(*) FROM login_used_tokens") == [(1,)]


# ── the commands ────────────────────────────────────────────────────────────


@pytest.fixture
def command(database, tmp_path, monkeypatch):
    """``umrs-issuer`` as the issuer's role, with Alice at site-a."""
    read_config(tmp_path, settings(tmp_path))
    monkeypatch.setenv(CONFIG_ENV, str(tmp_path / "issuer.json"))
    monkeypatch.setenv("DATABASE_URL", database.issuer_url)
    monkeypatch.setattr(audit_events, "_audit_store", None)
    alice = account("site-a", "alice")
    database.run(
        "INSERT INTO users (venue, username, projects) VALUES (%s, %s, %s)",
        *(alice.site, alice.username, json.dumps(alice.projects)),
    )
    return lambda *argv: cli.main(list(argv))


def test_a_service_token_goes_to_a_private_file_and_an_audit_row(
    command, database, tmp_path, capsys
):
    out = tmp_path / "token"
    argv = ("service-token", "--site", "site-a", "--user", "alice", "--days", "30")
    assert command(*argv, "--out", str(out)) == 0
    token = out.read_text().strip()
    assert stat.S_IMODE(out.stat().st_mode) == 0o600
    claims = jwt.decode(token, options={"verify_signature": False})
    assert (claims["aud"], claims["sub"]) == ("site-a", "alice")
    said = capsys.readouterr()
    assert token not in said.out + said.err
    rows = database.run("SELECT event, actor, details FROM audit_events")
    assert [(event, actor, details["jti"]) for event, actor, details in rows] == [
        ("login.service_token", "operator", claims["jti"])
    ]
    assert command(*argv, "--out", "-") == 0
    assert capsys.readouterr().out.count(".") == 2


def test_a_refused_service_token_writes_nothing(command, tmp_path, capsys):
    out = tmp_path / "token"
    argv = ("service-token", "--user", "alice", "--out", str(out))
    assert command(*argv, "--site", "site-a", "--days", "31") == 1
    assert "1 to 30 days" in capsys.readouterr().err
    assert command(*argv, "--site", "site-b", "--days", "1") == 1
    assert not out.exists()


def test_revoke_ends_the_logins_of_one_user(command, database, capsys):
    for mark, name in (("a", "alice"), ("b", "alice"), ("c", "bob")):
        database.run(
            "INSERT INTO login_grants (grant_hash, username, method, second_factor, proven_at,"
            " created_at, expires_at) VALUES (%s, %s, 'provider', false, now(), now(),"
            " now() + interval '1 day')",
            mark * 64,
            name,
        )
    assert command("revoke", "--user", "alice") == 0
    assert "ended 2 login(s)" in capsys.readouterr().out
    live = database.run("SELECT username FROM login_grants WHERE revoked_at IS NULL")
    assert live == [("bob",)]


def test_an_unreachable_database_is_named(command, monkeypatch, capsys):
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:hidden@127.0.0.1:1/none")
    assert command("revoke", "--user", "alice") == 1
    said = capsys.readouterr().err
    assert "database" in said and "hidden" not in said


@pytest.fixture
def key_command(command, tmp_path):
    """The commands with security keys accepted; ``add(key)`` runs ``add-key``."""
    read_config(tmp_path, settings(tmp_path, security_keys="accept"))
    file = tmp_path / "key.pub"

    def add(key: SoftKey) -> int:
        file.write_text(key.line, encoding="ascii")
        return command("add-key", "--user", "alice", "--public-key", str(file))

    return SimpleNamespace(run=command, add=add)


def test_the_operator_adds_and_lists_a_key(key_command, tmp_path, capsys):
    key = SoftKey()
    assert [key_command.add(key), key_command.add(key)] == [0, 1]
    assert "enrolled already" in capsys.readouterr().err
    assert key_command.add(SoftKey(PLAIN)) == 1
    assert "FIDO2" in capsys.readouterr().err
    assert key_command.run("keys", "--user", "alice") == 0
    said = capsys.readouterr().out
    assert key.fingerprint in said and "by operator, last used never" in said
    read_config(tmp_path, settings(tmp_path))
    assert key_command.add(SoftKey()) == 1  # off


def test_the_operator_is_told_where_the_key_opens_the_account(key_command, database, capsys):
    # site-c is no site of this issuer.
    database.run("INSERT INTO users (venue, username) VALUES ('site-b', 'alice')")
    database.run("INSERT INTO users (venue, username) VALUES ('site-c', 'alice')")
    assert key_command.add(SoftKey()) == 0
    assert "it opens the account alice at: site-a, site-b\n" in capsys.readouterr().out
    database.run("UPDATE users SET disabled = true WHERE venue = 'site-b'")
    assert key_command.add(SoftKey()) == 0
    assert "it opens the account alice at: site-a\n" in capsys.readouterr().out


def test_the_operator_removes_the_named_key_or_all(key_command, database, capsys):
    keys = [SoftKey() for _ in range(3)]
    assert [key_command.add(key) for key in keys] == [0, 0, 0]
    remove = ("remove-key", "--user", "alice")

    def live() -> int:
        return database.run("SELECT count(*) FROM login_keys WHERE revoked_at IS NULL")[0][0]

    assert (key_command.run(*remove, "--fingerprint", ""), live()) == (1, 3)
    assert (key_command.run(*remove, "--fingerprint", keys[0].fingerprint), live()) == (0, 2)
    assert (key_command.run(*remove, "--all"), live()) == (0, 0)
    assert "removed 2 security key(s)" in capsys.readouterr().out


def test_a_key_waits_for_the_others_of_its_account(database, pool):
    """Without this, keys added at once could pass the most."""
    store, new = IssuerStore(pool, ["site-a"]), SoftKey().fingerprint
    other = psycopg2.connect(database.url)
    with ThreadPoolExecutor(1) as thread, closing(other), other.cursor() as cursor:
        cursor.execute(_LOCK_KEYS_OF, ("alice",))
        cursor.execute(
            "INSERT INTO login_keys (fingerprint, username, added_by, added_at)"
            " VALUES (%s, 'alice', 'person', now())",
            (SoftKey().fingerprint,),
        )
        key = SecurityKey(new, "alice", "", 0, "person")
        adding = thread.submit(store.add_key, key, 1, 0.0)
        with pytest.raises(FutureTimeout):
            adding.result(timeout=0.5)
        other.commit()
        assert adding.result(timeout=30) == "full"


@pytest.mark.parametrize("right", ["INSERT", "SELECT, INSERT, UPDATE"])
def test_the_right_on_keys_is_needed_only_when_they_are_accepted(database, pool, right):
    role = database.run(
        "SELECT grantee FROM information_schema.role_table_grants"
        " WHERE table_name = 'login_keys' AND grantee LIKE 'issuer_%%'"
    )[0][0]
    store = IssuerStore(pool, ["site-a"])
    named = ", ".join(f"{one} on login_keys" for one in right.split(", "))
    database.run(f"REVOKE {right} ON login_keys FROM {role}")
    try:
        store.check()
        assert store.can_remove_keys() == (right == "INSERT")
        with pytest.raises(ConfigError, match=f"lacks {named}"):
            store.check(security_keys=True)
    finally:
        database.run(f"GRANT {right} ON login_keys TO {role}")
    store.check(security_keys=True)


def test_an_issuer_without_the_table_of_keys_still_sweeps(database, tmp_path, pool):
    database.run("ALTER TABLE login_keys RENAME TO login_keys_away")
    try:
        config = read_config(tmp_path, settings(tmp_path))
        Issuer(config, IssuerStore(pool, ["site-a"])).sweep()
    finally:
        database.run("ALTER TABLE login_keys_away RENAME TO login_keys")


# ── the site's admin command and the issuer ─────────────────────────────────


@pytest.fixture
def admin(database, tmp_path, monkeypatch):
    """``umrs-server admin user`` as the guide wants it run at site-a."""
    site = tmp_path / "site.yaml"
    site.write_text("name: site-a\n", encoding="utf-8")
    monkeypatch.setenv("UMRS_SITE_CONFIG", str(site))
    monkeypatch.setenv("UMRS_ADMIN_CLI_DB", "on")
    for name in ("UMRS_DATA_CATALOG_DB", "DATABASE_URL"):
        monkeypatch.setenv(name, database.url)
    files = str(tmp_path / "user_files")
    monkeypatch.setenv("UMRS_USER_FILES_DIR", files)  # for account_disabled
    before = ("--user-files-dir", files, "--no-reload", "user")
    return lambda *argv: admin_main([*before, *argv])


def _refused(call, *args, **kwargs) -> str:
    with pytest.raises(Refusal) as refused:
        call(*args, **kwargs)
    return refused.value.name


@pytest.mark.parametrize("store", ["postgres"], indirect=True)
def test_the_link_command_reaches_the_issuer(institution, admin):
    place = institution()
    assert admin("add", "carol", "--project", "p1") == 0
    assert _refused(place.log_in, sub="subject-carol") == "identity_unknown"
    assert admin("set-oidc-subject", "carol", "subject-carol") == 0
    grant = place.log_in(sub="subject-carol").grant
    assert place.issuer.exchange(grant, "site-a").username == "carol"
    assert admin("set-oidc-subject", "carol") == 0
    assert _refused(place.issuer.exchange, grant, "site-a") == "identity_ambiguous"
    assert _refused(place.log_in, sub="subject-carol") == "identity_unknown"


@pytest.mark.parametrize("store", ["postgres"], indirect=True)
def test_the_subject_of_a_deleted_account_can_be_given_to_another(institution, admin, capsys):
    place = institution()
    assert admin("add", "carol", "--oidc-subject", "subject-carol") == 0
    assert admin("delete", "carol", "--purge", "-y") == 0
    assert admin("add", "dave", "--oidc-subject", "subject-carol") == 0
    assert "users row not updated" not in capsys.readouterr().err
    assert place.log_in(sub="subject-carol").username == "dave"


@pytest.mark.parametrize("store", ["postgres"], indirect=True)
def test_a_deprovision_ends_when_another_row_holds_the_subject(
    institution, admin, database, tmp_path, monkeypatch
):
    """Carol was deleted where no database was configured: her row kept it."""
    left = [[], ["bucket 'b': busy"]]
    fake = SimpleNamespace(deprovision_user=lambda *_: left.pop())
    monkeypatch.setitem(sys.modules, "umrs.server.provisioning", fake)
    institution()
    assert admin("add", "carol", "--oidc-subject", "subject-carol") == 0
    (tmp_path / "user_files" / "carol.json").unlink()
    assert admin("add", "dave", "--oidc-subject", "subject-carol") == 0  # with a warning
    file = tmp_path / "user_files" / "dave.json"
    row = "SELECT disabled, oidc_subject FROM users WHERE username = 'dave'"
    for done in (False, True):
        assert admin("delete", "dave", "--purge", "--deprovision", "-y") == int(not done)
        assert database.run(row) == [(True, "")]
        assert file.exists() is not done
        assert account_disabled("subject-carol") is not done
    assert left == []


@pytest.mark.parametrize("store", ["postgres"], indirect=True)
def test_a_disable_reaches_the_row_when_another_one_holds_the_subject(
    institution, admin, database, tmp_path, capsys
):
    institution()
    assert admin("add", "carol", "--oidc-subject", "subject-carol") == 0
    (tmp_path / "user_files" / "carol.json").unlink()
    assert admin("add", "dave") == 0
    assert admin("set-oidc-subject", "dave", "subject-carol") == 1  # a link does not give way
    capsys.readouterr()
    assert admin("disable", "dave") == 0
    said = capsys.readouterr().err
    assert "written without it" in said
    assert "users row not updated" not in said
    row = "SELECT disabled, oidc_subject FROM users WHERE username = 'dave'"
    assert database.run(row) == [(True, "")]
    assert account_disabled("subject-carol") is True


@pytest.mark.parametrize("store", ["postgres"], indirect=True)
def test_an_enable_that_did_not_reach_the_row_says_so_and_how_to_go_on(
    institution, admin, database, tmp_path, capsys
):
    institution()
    assert admin("add", "carol", "--oidc-subject", "subject-carol") == 0
    (tmp_path / "user_files" / "carol.json").unlink()
    assert admin("add", "dave", "--oidc-subject", "subject-carol") == 0  # with a warning
    assert admin("disable", "dave") == 0
    row = "SELECT disabled FROM users WHERE username = 'dave'"
    capsys.readouterr()
    assert admin("enable", "dave") == 1
    assert database.run(row) == [(True,)]
    assert "set-oidc-subject dave`" in capsys.readouterr().err
    assert admin("set-oidc-subject", "dave") == 0
    assert database.run(row) == [(False,)]


@pytest.fixture
def database_away(database, monkeypatch):
    """``database_away(True)``: the admin command cannot reach the database."""

    def switch(away: bool) -> None:
        url = "postgresql://u:x@127.0.0.1:1/none" if away else database.url
        for name in ("UMRS_DATA_CATALOG_DB", "DATABASE_URL"):
            monkeypatch.setenv(name, url)

    return switch


@pytest.mark.parametrize("disabled_before", [False, True])
@pytest.mark.parametrize("stop", ["storage", "database", "database later", "plain purge"])
@pytest.mark.parametrize("store", ["postgres"], indirect=True)
def test_a_stopped_delete_keeps_the_login_subject_closed(
    institution, admin, database_away, tmp_path, monkeypatch, stop, disabled_before
):
    """A gateway-verified token can carry the subject instead of the name."""

    def deprovision(*_):
        database_away(stop == "database later")
        return ["bucket 'b': busy"] if stop == "storage" else []

    fake = SimpleNamespace(deprovision_user=deprovision)
    monkeypatch.setitem(sys.modules, "umrs.server.provisioning", fake)
    institution()
    file = _carol(admin, tmp_path)
    assert account_disabled("subject-carol") is False
    if disabled_before:
        assert admin("disable", "carol") == 0
    database_away(stop in ("database", "plain purge"))
    more = [] if stop == "plain purge" else ["--deprovision"]
    assert admin("delete", "carol", "--purge", *more, "-y") == 1
    assert file.is_file()
    assert account_disabled("subject-carol") is True


def _carol(admin, tmp_path):
    """An administrator with a login link; returns her user file."""
    assert admin("add", "carol", "--role", "admin", "--oidc-subject", "subject-carol") == 0
    assert admin("add", "erin", "--role", "admin") == 0
    return tmp_path / "user_files" / "carol.json"


@pytest.mark.parametrize("more", [(), ("--deprovision",)])
@pytest.mark.parametrize("store", ["postgres"], indirect=True)
def test_a_purge_waits_for_the_database_record(
    institution, admin, database_away, tmp_path, monkeypatch, capsys, more
):
    """Without the file nothing would write the row again, and it opens logins."""
    # Its imports are heavy, and there is nothing to deprovision here.
    nothing_left = SimpleNamespace(deprovision_user=lambda *_: [])
    monkeypatch.setitem(sys.modules, "umrs.server.provisioning", nothing_left)
    place = institution()
    file = _carol(admin, tmp_path)
    grant = place.log_in(sub="subject-carol").grant
    delete = ("delete", "carol", "--purge", *more, "-y")
    database_away(True)
    assert admin(*delete) == 1
    said = capsys.readouterr()
    assert file.is_file()
    assert "run the command again" in said.err
    assert "deleted" not in said.out
    database_away(False)
    assert admin(*delete) == 0
    assert not file.exists()
    assert _refused(place.log_in, sub="subject-carol") == "identity_unknown"
    assert _refused(place.issuer.exchange, grant, "site-a") == "identity_ambiguous"


@pytest.mark.parametrize("store", ["postgres"], indirect=True)
def test_a_disable_the_database_refuses_is_no_success(institution, admin, tmp_path, monkeypatch):
    institution()
    file = _carol(admin, tmp_path)

    def refuse(*_args, **_kwargs):
        raise psycopg2.OperationalError("refused")

    monkeypatch.setattr("umrs.admin.user_store.mirror_record_to_pg", refuse)
    for command in ("disable", "delete"):
        assert admin(command, "carol") == 1
    assert json.loads(file.read_text(encoding="utf-8"))["disabled"] is True


@pytest.mark.parametrize("store", ["postgres"], indirect=True)
def test_a_downgrade_or_unlink_the_database_missed_is_no_success(
    institution, admin, database_away, tmp_path, capsys
):
    place = institution()
    _carol(admin, tmp_path)
    grant = place.log_in(sub="subject-carol").grant

    def missed_then_run_again(*command) -> None:
        database_away(True)
        assert admin(*command) == 1
        assert "run the command again" in capsys.readouterr().err
        place.issuer.exchange(grant, "site-a")  # still the old record
        database_away(False)
        assert admin(*command) == 0

    missed_then_run_again("remove-from-project", "carol", "p1")
    missed_then_run_again("set-role", "carol", "user")
    assert place.issuer.exchange(grant, "site-a").roles == ["user"]
    missed_then_run_again("set-oidc-subject", "carol")
    assert _refused(place.issuer.exchange, grant, "site-a") == "identity_ambiguous"


@pytest.mark.parametrize("missing", ["database", "site name"])
def test_a_purge_that_cannot_reach_the_record_says_so(
    admin, database, tmp_path, monkeypatch, capsys, missing
):
    """And the way out that the guide gives closes the record."""
    record = (
        "SELECT disabled, oidc_subject FROM users WHERE (venue, username) = ('site-a', 'carol')"
    )
    file = _carol(admin, tmp_path)
    if missing == "database":
        monkeypatch.setenv("UMRS_ADMIN_CLI_DB", "off")
    else:
        (tmp_path / "site.yaml").write_text("name: ''\n", encoding="utf-8")
    assert admin("delete", "carol", "--purge", "-y") == 0
    assert not file.exists()
    assert f"no {missing} is configured here" in capsys.readouterr().err
    assert database.run(record) == [(False, "subject-carol")]
    monkeypatch.setenv("UMRS_ADMIN_CLI_DB", "on")
    (tmp_path / "site.yaml").write_text("name: site-a\n", encoding="utf-8")
    assert admin("add", "carol") == 0
    assert admin("delete", "carol", "--purge", "-y") == 0
    assert database.run(record) == [(True, "")]
