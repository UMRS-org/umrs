"""The database side of the config file checks, on a real PostgreSQL: roles that
are not for experiences, metadata columns, long names and old databases.
"""

from __future__ import annotations

import os
from types import SimpleNamespace
from urllib.parse import urlsplit

import psycopg2
import pytest
from psycopg2 import sql as pgsql
from umrs.server import maintenance, old_databases, provisioning, sql
from umrs.shared.config_identity import ConfigRefused, stored_name

TAG = f"t{os.getpid()}"
MODEL = SimpleNamespace(model_name="m", embedding_vector_size=3, return_type=None)


def _experience(xp_name, role, meta_data=()):
    return {
        "xp_name": xp_name,
        "sql_username": role,
        "modalities": [
            {
                "modality": "image",
                "s3": {"bucket_alias": "photos"},
                "model": {"model_name": "m"},
                "sql": {
                    "table_name": "photos",
                    "store_embeddings": "yes",
                    "meta_data": list(meta_data),
                },
            }
        ],
    }


def _user(username, *experiences):
    return {
        "fullname": username,
        "username": username,
        "config_file_path": "/tmp/x.json",
        "s3_configuration_file": "/dev/null",
        "experiences": list(experiences),
    }


@pytest.fixture
def pg(monkeypatch):
    if os.environ.get("UMRS_TEST_DB_URL") is None:
        pytest.skip("UMRS_TEST_DB_URL is not set")
    url = urlsplit(os.environ["UMRS_TEST_DB_URL"])
    for name, value in {
        "DB_HOST": url.hostname,
        "DB_PORT": str(url.port or 5432),
        "DB_SUPERUSER": url.username,
        "DB_SUPERUSER_PASSWORD": url.password,
        "DB_USER_PASSWORD": "test",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(provisioning, "load_model", lambda *_a, **_k: MODEL)
    monkeypatch.setattr(provisioning, "connect_to_s3", lambda *_a: (None, None))
    monkeypatch.setattr(
        provisioning,
        "configure_bucket",
        lambda _s3, alias, xp, user, *_a, **_k: f"{user}.{xp}.{alias}",
    )

    def admin(query, *names, params=None, dbname="postgres"):
        with sql.admin_connection(dbname) as conn, conn.cursor() as cur:
            cur.execute(pgsql.SQL(query).format(*map(pgsql.Identifier, names)), params)
            return cur.fetchall() if cur.description else None

    def stop():
        """Forget the open pools, as a server that stops."""
        for name in [n for n in sql._db_pool_cache if TAG in n]:
            sql._db_pool_cache.pop(name).db_pool.closeall()

    def databases():
        query = "SELECT datname FROM pg_database WHERE datname LIKE %s"
        return {row[0] for row in admin(query, params=(f"%{TAG}%",))}

    yield SimpleNamespace(admin=admin, stop=stop, databases=databases, url=url)
    stop()
    for name in databases():
        sql.drop_db(name)
    query = "SELECT rolname FROM pg_roles WHERE rolname LIKE %s"
    for (role,) in admin(query, params=(f"%{TAG}%",)):
        admin("DROP ROLE {}", role)


def _rows(database, table="photos"):
    with sql.admin_connection(database) as conn, conn.cursor() as cur:
        cur.execute(pgsql.SQL("SELECT count(*) FROM {}").format(pgsql.Identifier(table)))
        return cur.fetchone()[0]


def _add_row(database):
    with sql.admin_connection(database) as conn, conn.cursor() as cur:
        cur.execute("INSERT INTO photos (s3_object) VALUES ('a')")


def _configure(*users):
    """What a start does with the config files, up to the buckets."""
    errors = []
    present = old_databases.present_databases(list(users))
    maintenance.check_duplicated_database(users, errors)
    server = provisioning.ServerCfg()
    for user in users:
        provisioning._create_roles(user, errors)
        provisioning.configure_user(user, server, errors)
    old_databases.log_old_databases(list(users), present)
    return server.buckets_cfg, errors


# -- roles ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "right", ["SUPERUSER", "CREATEROLE", "CREATEDB", "REPLICATION", "BYPASSRLS", "member"]
)
def test_a_role_with_more_rights_is_left_as_it_is(pg, right):
    role = f"r_{TAG}"
    pg.admin("CREATE ROLE {} LOGIN PASSWORD 'own'", role)
    if right == "member":
        pg.admin("GRANT pg_read_all_data TO {}", role)
    else:
        pg.admin(f"ALTER ROLE {{}} {right}", role)
    query = "SELECT rolpassword, rolsuper FROM pg_authid WHERE rolname = %s"
    before = pg.admin(query, params=(role,))
    for change in (
        lambda: sql.create_db_user(role),
        lambda: sql.create_db(role, f"xp_{TAG}", "alice"),
        lambda: sql.drop_db_user(role),
    ):
        with pytest.raises(ConfigRefused, match=role):
            change()
    assert pg.admin(query, params=(role,)) == before
    assert pg.databases() == set()


@pytest.fixture
def platform_role(pg):
    """A role of the platform, made here when the database has none."""
    made = []

    def role(name):
        if not pg.admin("SELECT 1 FROM pg_roles WHERE rolname = %s", params=(name,)):
            pg.admin("CREATE ROLE {} NOLOGIN", name)
            made.append(name)
        return name

    yield role
    for name in made:
        pg.admin("DROP ROLE {}", name)


@pytest.mark.parametrize("group", ["umrs_audit_reader", "umrs_infer", "umrs_api"])
def test_a_member_of_a_platform_role_is_left_as_it_is(pg, platform_role, group):
    role = f"w_{TAG}"
    pg.admin("CREATE ROLE {} LOGIN PASSWORD 'own' IN ROLE {}", role, platform_role(group))
    query = "SELECT rolpassword FROM pg_authid WHERE rolname = %s"
    before = pg.admin(query, params=(role,))
    for change in (
        lambda: sql.create_db_user(role),
        lambda: sql.create_db(role, f"xp_{TAG}", "alice"),
        lambda: sql.drop_db_user(role),
    ):
        with pytest.raises(ConfigRefused, match="member of a role"):
            change()
    assert pg.admin(query, params=(role,)) == before
    assert pg.databases() == set()


@pytest.mark.parametrize(
    "variable",
    [
        "UMRS_SECURITY_WATCH_READER_DSN",
        "UMRS_SECURITY_WATCH_EDGE_READER_DSN",
        "UMRS_RAG_DATABASE_URL",
    ],
)
def test_the_login_of_a_platform_service_is_left_as_it_is(pg, monkeypatch, variable):
    role = f"svc_{TAG}"
    pg.admin("CREATE ROLE {} LOGIN PASSWORD 'own'", role)
    monkeypatch.setenv(variable, f"postgresql://{role}:own@db/umrs")
    with pytest.raises(ConfigRefused, match="role of the server"):
        sql.create_db_user(role)
    buckets, errors = _configure(_user("alice", _experience("xp", role)))
    assert list(buckets.keys()) == [] and "platform" in errors[0]["error"]
    assert pg.databases() == set()


@pytest.mark.parametrize(
    "dsn",
    [
        "postgresql://{role}:own@db/umrs?search_path=catalog",
        "postgresql+psycopg2://{role}:own@db/umrs",
        "postgresql://{role}:100%own@db/umrs",
        "postgresql://db/umrs?user={role}",
        "host=db user={role} dbname=umrs",
    ],
)
def test_a_plain_login_named_by_a_service_is_left_as_it_is(pg, monkeypatch, dsn):
    role = f"svc_{TAG}"
    pg.admin("CREATE ROLE {} LOGIN PASSWORD 'own'", role)
    monkeypatch.setenv("UMRS_RAG_DATABASE_URL", dsn.format(role=role))
    query = "SELECT rolpassword FROM pg_authid WHERE rolname = %s"
    before = pg.admin(query, params=(role,))
    for change in (lambda: sql.create_db_user(role), lambda: sql.drop_db_user(role)):
        with pytest.raises(ConfigRefused, match="role of the server"):
            change()
    assert pg.admin(query, params=(role,)) == before


def test_no_role_is_changed_while_a_service_user_cannot_be_read(pg, monkeypatch):
    role = f"a_{TAG}"
    sql.create_db_user(role)
    monkeypatch.setenv("UMRS_DB_URL", "postgresql://db/umrs?sslmode=disable")
    with pytest.raises(ConfigRefused, match="reads no user .* UMRS_DB_URL"):
        sql.create_db_user(role)
    buckets, errors = _configure(_user("alice", _experience("xp", role)))
    assert list(buckets.keys()) == [] and "reads no user" in errors[0]["error"]
    assert pg.databases() == set()


def test_the_role_of_the_server_is_left_as_it_is(pg, monkeypatch):
    with pytest.raises(ConfigRefused, match="role of the server"):
        sql.create_db_user(pg.url.username)
    role = f"s_{TAG}"
    pg.admin("CREATE ROLE {} LOGIN", role)
    monkeypatch.setattr(sql, "get_umrs_server_db_user", lambda: role)
    with pytest.raises(ConfigRefused, match="role of the server"):
        sql.create_db_user(role)


def test_a_role_made_for_experiences_is_shared(pg):
    demo = f"demo_{TAG}"
    users = [_user(name, _experience("xp", demo)) for name in ("alice", "bob")]
    for _start in range(2):
        buckets, errors = _configure(*users)
        assert list(buckets.keys()) == ["alice.xp.photos", "bob.xp.photos"]
        assert errors == []
        pg.stop()


def test_a_refused_role_costs_only_its_experience(pg):
    role = f"r_{TAG}"
    pg.admin("CREATE ROLE {} CREATEDB", role)
    buckets, errors = _configure(
        _user("dave", _experience("bad", role), _experience("xp", f"a_{TAG}")),
        _user("alice", _experience("xp", f"a_{TAG}")),
    )
    assert list(buckets.keys()) == ["dave.xp.photos", "alice.xp.photos"]
    assert [(e["username"], e["xp_name"]) for e in errors] == [("dave", "bad")]


# -- tables --------------------------------------------------------------------


def test_metadata_columns_of_a_new_table(pg):
    columns = [{"name": "Pages", "type": "int"}, {"name": "order", "type": "VARCHAR(9)"}]
    role = f"a_{TAG}"
    for _start in range(2):  # the second one checks the table of the first one
        buckets, errors = _configure(_user("alice", _experience("xp", role, columns)))
        assert errors == []
        pg.stop()
    types = buckets.get("alice.xp.photos").data_base.tables["photos"]
    assert (types["pages"], types["order"]) == ("integer", "character varying")


def test_the_table_is_not_made_for_a_refused_type(pg):
    role = f"a_{TAG}"
    sql.create_db_user(role)
    data_base, name = sql.create_db(role, "xp", "alice")
    asked = {
        "table_name": "photos",
        "store_embeddings": "yes",
        "meta_data": [{"name": "p", "type": "TEXT); CREATE TABLE other (a TEXT"}],
    }
    with pytest.raises(ConfigRefused):
        sql.configure_table(data_base, asked, "image", MODEL)
    query = "SELECT tablename FROM pg_tables WHERE schemaname = 'public'"
    assert pg.admin(query, dbname=name) == []


def test_a_changed_config_file_does_not_end_the_server(pg):
    role, more = f"a_{TAG}", [{"name": "page", "type": "INT"}]
    _configure(_user("alice", _experience("xp", role)))
    buckets, errors = _configure(_user("alice", _experience("xp", role, more)))
    assert list(buckets.keys()) == []
    assert errors[0]["refused"] and "Missing column: page" in errors[0]["error"]


def test_a_long_name_opens_a_database_that_exists_and_makes_no_new_one(pg):
    # TAG first: PostgreSQL cuts the end off, and parallel runs share a server.
    role, xp_name = f"a_{TAG}", TAG.ljust(60, "x")
    sql.create_db_user(role)
    user = _user("alice", _experience(xp_name, role))
    buckets, errors = _configure(user)
    assert list(buckets.keys()) == [] and "too long" in errors[0]["error"]
    long = f"{xp_name}_{role}_alice"
    pg.admin("CREATE DATABASE {} OWNER {}", long, role)  # PostgreSQL cuts the name
    try:
        buckets, errors = _configure(user)
        assert len(list(buckets.keys())) == 1 and errors == []
    finally:
        sql._db_pool_cache.pop(long).db_pool.closeall()
        with pytest.raises(ConfigRefused):
            sql.drop_db(long)
        sql.drop_db(stored_name(long))


def test_a_deprovision_removes_a_database_with_a_long_name(pg, monkeypatch):
    monkeypatch.setattr(provisioning, "_forget_api_buckets", lambda _user: [])
    role, xp_name = f"a_{TAG}", "y" * 50
    sql.create_db_user(role)
    long = f"{xp_name}_{role}_alice"
    pg.admin("CREATE DATABASE {} OWNER {}", long, role)
    user = _user("alice", _experience(xp_name, role))
    assert provisioning.deprovision_user(user, "") == []
    assert pg.databases() == set()
    assert pg.admin("SELECT 1 FROM pg_roles WHERE rolname = %s", params=(role,)) == []


# -- old databases -------------------------------------------------------------


@pytest.fixture
def old(pg):
    """``xp_<role>`` with one row, from before usernames were in the names."""
    role = f"a_{TAG}"
    sql.create_db_user(role)
    data_base, name = sql.create_db(role, "xp")
    asked = {"table_name": "photos", "store_embeddings": "yes", "meta_data": []}
    sql.configure_table(data_base, asked, "image", MODEL)
    _add_row(name)
    pg.stop()
    return SimpleNamespace(name=name, role=role)


def _start_twice(pg, old):
    """Two starts with two config files that spell the old name of *old*."""
    users = [_user(name, _experience("xp", old.role)) for name in ("dave", "alice")]
    _configure(*users)
    pg.stop()
    started = _configure(*users)
    pg.stop()
    return started


def test_an_old_database_is_used_only_after_its_assignment(pg, old, caplog):
    buckets, errors = _start_twice(pg, old)  # the administrator reads it at every start
    assert [entry.num_objects for _bucket, entry in buckets.items()] == [0, 0]
    assert errors == []
    assert f"Old database '{old.name}'" in caplog.text
    assert "dave/xp, alice/xp" in caplog.text
    assert _rows(old.name) == 1


def test_an_assigned_old_database_is_the_one_of_its_owner(pg, old, caplog):
    user = _user("alice", _experience("xp", old.role))
    _configure(user)  # a start made an empty database meanwhile
    with pytest.raises(old_databases.AssignError, match="Stop the UMRS servers"):
        old_databases.assign_old_database(old.name, "alice", [user])
    assert _rows(old.name) == 1
    pg.stop()
    assert old_databases.assign_old_database(old.name, "alice", [user]) == f"{old.name}_alice"
    caplog.clear()
    buckets, _errors = _configure(user)
    assert buckets.get("alice.xp.photos").num_objects == 1
    assert "Old database" not in caplog.text
    assert pg.databases() == {f"{old.name}_alice"}


def test_newer_rows_are_never_lost(pg, old):
    user = _user("alice", _experience("xp", old.role))
    _configure(user)
    target = f"{old.name}_alice"
    _add_row(target)
    pg.admin("INSERT INTO photos (s3_object) VALUES ('b')", dbname=target)
    with pytest.raises(old_databases.AssignError, match="--set-aside"):
        old_databases.assign_old_database(old.name, "alice", [user])
    old_databases.assign_old_database(old.name, "alice", [user], set_aside=True, disconnect=True)
    (aside,) = pg.databases() - {target}
    assert (_rows(target), _rows(aside)) == (1, 2)


def test_only_an_old_database_can_be_assigned(pg, old):
    users = [_user("alice", _experience("xp", old.role))]
    used = sql.admin_connection(old.name)  # by a server of another site
    with used, pytest.raises(old_databases.AssignError, match="being accessed"):
        old_databases.assign_old_database(old.name, "alice", users, disconnect=True)
    for name, match in ((f"no_{TAG}", "spells"), ("postgres", "in use")):
        with pytest.raises(old_databases.AssignError, match=match):
            old_databases.assign_old_database(name, "alice", users)
    mine = _user(TAG, _experience("xp", "a"))  # its database is called like the old one
    with pytest.raises(old_databases.AssignError, match="in use"):
        old_databases.assign_old_database(old.name, "alice", [*users, mine])
    assert pg.databases() == {old.name}


def test_a_database_owned_by_another_role_is_not_an_old_one(pg, old):
    """Alice's config spells ``xp_<role>`` with a role that does not own it."""
    other = f"b_{TAG}"
    sql.create_db_user(other)
    pg.admin("ALTER DATABASE {} OWNER TO {}", old.name, other)
    users = [_user("alice", _experience("xp", old.role))]
    assert old_databases.find_old_databases(users, frozenset()) == []
    with pytest.raises(old_databases.AssignError, match="owned by the role"):
        old_databases.assign_old_database(old.name, "alice", users)
    assert pg.databases() == {old.name} and _rows(old.name) == 1


def test_a_database_of_a_platform_service_is_not_an_old_one(pg, old, monkeypatch):
    monkeypatch.setenv("UMRS_REGISTRY_POSTGRES_DSN", f"postgresql://r@db/{old.name}")
    users = [_user("alice", _experience("xp", old.role))]
    assert old_databases.find_old_databases(users, frozenset()) == []
    with pytest.raises(old_databases.AssignError, match="in use"):
        old_databases.assign_old_database(old.name, "alice", users)


def test_an_old_database_with_a_long_new_name_can_be_assigned(pg):
    role = f"a_{TAG}"
    sql.create_db_user(role)
    xp_name = "x" * 40
    data_base, name = sql.create_db(role, xp_name)
    sql.configure_table(
        data_base,
        {"table_name": "photos", "store_embeddings": "yes", "meta_data": []},
        "image",
        MODEL,
    )
    _add_row(name)
    pg.stop()
    user = _user("alice.longer-name", _experience(xp_name, role))
    target = old_databases.assign_old_database(name, "alice.longer-name", [user])
    assert target == stored_name(f"{name}_alice.longer-name")
    buckets, errors = _configure(user)
    assert errors == []
    assert [entry.num_objects for _bucket, entry in buckets.items()] == [1]


def test_a_long_new_name_another_user_shares_is_not_assigned(pg):
    role = f"a_{TAG}"
    sql.create_db_user(role)
    _data_base, name = sql.create_db(role, "x" * 40)
    pg.stop()
    users = [
        _user(username, _experience("x" * 40, role))
        for username in ("alice.longer-name1", "alice.longer-name2")
    ]
    with pytest.raises(old_databases.AssignError, match="longer than"):
        old_databases.assign_old_database(name, "alice.longer-name1", users)
    assert pg.databases() == {name}


def _comment(database):
    query = "SELECT shobj_description(oid, 'pg_database') FROM pg_database WHERE datname = %s"
    return [row[0] for row in sql_admin_rows(query, database)]


def sql_admin_rows(query, *params):
    with sql.admin_connection() as conn, conn.cursor() as cur:
        cur.execute(query, params)
        return cur.fetchall()


def test_a_server_marks_the_databases_it_uses(pg, old):
    _configure(_user("alice", _experience("xp", old.role)))
    assert _comment(f"{old.name}_alice") == [sql.CURRENT_DATABASE_MARK]
    assert _comment(old.name) == [None]
    pg.stop()
    target = old_databases.assign_old_database(
        old.name, "alice", [_user("alice", _experience("xp", old.role))], set_aside=True
    )
    assert _comment(target) == [sql.CURRENT_DATABASE_MARK]


@pytest.mark.parametrize("marked", [True, False])
def test_a_database_of_another_server_is_never_an_old_one(pg, marked):
    """Two servers share the PostgreSQL. On server 2, Bob's database is
    ``default_<bob>_<bob>``. On server 1, Alice names Bob's role and the xp_name
    ``default_<bob>``: the old name of her experience is Bob's database."""
    bob = f"b{TAG}"
    _configure(_user(bob, _experience("default", bob)))  # server 2
    pg.stop()
    live = f"default_{bob}_{bob}"
    _add_row(live)
    if not marked:  # made by a server from before the marks
        pg.admin("COMMENT ON DATABASE {} IS NULL", live)
    server_1 = [_user("alice", _experience(f"default_{bob}", bob))]
    present = old_databases.present_databases(server_1)
    assert old_databases.find_old_databases(server_1, present) == []
    with pytest.raises(old_databases.AssignError, match="may be in use by a server"):
        old_databases.assign_old_database(live, "alice", server_1)
    _configure(*server_1)
    assert live in pg.databases() and _rows(live) == 1


def test_a_marked_or_connected_database_is_not_offered(pg, old):
    users = [_user("alice", _experience("xp", old.role))]
    with sql.admin_connection(old.name):  # a server of another site uses it
        assert old_databases.find_old_databases(users, frozenset()) == []
    pg.admin("COMMENT ON DATABASE {} IS %s", old.name, params=(sql.CURRENT_DATABASE_MARK,))
    assert old_databases.find_old_databases(users, frozenset()) == []
    with pytest.raises(old_databases.AssignError, match="marked it"):
        old_databases.assign_old_database(old.name, "alice", users)
    assert pg.databases() == {old.name}


def test_a_name_postgresql_may_have_cut_is_not_an_old_one(pg):
    role = f"a_{TAG}"
    sql.create_db_user(role)
    # 61 bytes: a cut keeps whole characters, so a cut name may be that short
    xp_name = "z" * (old_databases.NAME_BYTES - 3 - len(role))
    _data_base, name = sql.create_db(role, xp_name)
    pg.stop()
    users = [_user("alice", _experience(xp_name, role))]
    assert old_databases.find_old_databases(users, frozenset()) == []
    with pytest.raises(old_databases.AssignError, match="cut by PostgreSQL"):
        old_databases.assign_old_database(name, "alice", users)


def test_old_databases_are_not_looked_up_without_a_server(monkeypatch, caplog):
    def _down(*_a):
        raise psycopg2.OperationalError("down")

    monkeypatch.setattr(old_databases, "admin_connection", _down)
    user = _user("alice", _experience("xp", "r"))
    old_databases.log_old_databases([user], frozenset())
    assert "not looked up" in caplog.text
