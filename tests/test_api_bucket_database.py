"""The database of an owner's API buckets (``server/bucket_pipeline.py``): no
user config file can open it, a failed setup gives its connection back, and it
goes with the user (parent ADR-128, step A3).
"""

from __future__ import annotations

import json
import os
from types import SimpleNamespace
from urllib.parse import urlsplit

import pytest
from umrs.server import bucket_pipeline, old_databases, provisioning, sql
from umrs.server.file_handling import persist_uploaded_user_config
from umrs.server.maintenance import check_duplicated_database
from umrs.shared.sql_helpers import create_db_name, reserved_for_api_buckets

ROLE = bucket_pipeline.owner_role("alice")
DIGEST = ROLE.removeprefix("ub_")
DATABASE = create_db_name(ROLE, "buckets")


def _experience(xp_name, sql_username, table="t"):
    return {
        "xp_name": xp_name,
        "sql_username": sql_username,
        "modalities": [
            {
                "modality": "text_file",
                "s3": {
                    "bucket_alias": "notes",
                    "data": {"type": "file", "mime_type": "text/plain"},
                },
                "model": {
                    "model_name": "m",
                    "vector_size": "3",
                    "model_type": "SentenceTransformer",
                    "return_type": None,
                },
                "sql": {"table_name": table, "store_embeddings": "yes", "meta_data": []},
            }
        ],
    }


def _user(*experiences, username="mallory"):
    return {
        "fullname": username,
        "username": username,
        "s3_configuration_file": "/dev/null",
        "experiences": list(experiences),
    }


#: Ways to spell the role or the database of Alice's API buckets.
STOLEN = [
    ("buckets", ROLE, "mallory"),
    ("other", ROLE, "mallory"),
    ("Buckets", ROLE.upper(), "mallory"),
    ("buckets ub", DIGEST, "mallory"),
    ("buckets", "ub", DIGEST),
]


@pytest.mark.parametrize(("xp_name", "sql_username", "username"), STOLEN)
def test_a_config_file_cannot_name_them(xp_name, sql_username, username):
    assert reserved_for_api_buckets(sql_username, xp_name, username)
    good = _experience("buckets", "ub_lab")
    stolen = _experience(xp_name, sql_username)
    users = [_user(stolen, stolen, good, username=username)]
    named = check_duplicated_database(users)  # at the start and at every reload
    assert users[0]["experiences"] == [good]
    assert named == frozenset()  # such a file turns off nobody's API settings


def test_an_upload_that_names_them_is_refused(tmp_path):
    upload, stored = tmp_path / "upload.json", tmp_path / "mallory.json"
    stored.write_text("before")
    (tmp_path / "conf.json").write_text(
        json.dumps({"admin_s3_configuration_file": "/dev/null", "users": [str(stored)]})
    )
    for experience, accepted in (
        (_experience("buckets", ROLE), False),
        (_experience("buckets", "mallory"), True),
    ):
        upload.write_text(json.dumps(_user(experience)))
        ok, _name, _path = persist_uploaded_user_config(
            str(upload),
            str(tmp_path / "conf.json"),
            {"mallory": str(stored)},
            expected_username="mallory",
        )
        assert ok is accepted
        assert (stored.read_text() == "before") is not accepted


def test_their_database_is_never_taken_for_an_old_one():
    users = [_user(_experience("buckets", ROLE))]
    assert old_databases._spelled_by(users, frozenset()) == {}
    with pytest.raises(old_databases.AssignError, match="in use"):
        old_databases.assign_old_database(DATABASE, "mallory", users)


# -- connections ---------------------------------------------------------------


class _Pool:
    def __init__(self, conn):
        self.conn, self.returned = conn, []

    def getconn(self):
        return self.conn

    def putconn(self, conn, close=False):
        self.returned.append((conn, close))


@pytest.mark.parametrize("failure", [SystemExit("wrong size"), OSError("down")])
def test_a_failed_table_setup_gives_its_connection_back(monkeypatch, failure):
    def _fail(_conn):
        raise failure

    monkeypatch.setattr(sql, "ensure_pgvector_enabled", _fail)
    pool = _Pool(SimpleNamespace(closed=0))
    sql_cfg = {"table_name": "T", "store_embeddings": "yes", "meta_data": []}
    model = SimpleNamespace(embedding_vector_size=3, return_type=None)
    with pytest.raises(type(failure)):
        sql.configure_table(sql.DataBase(pool, "db", "role"), sql_cfg, "image", model)
    assert pool.returned == [(pool.conn, True)]


# -- a deleted user ------------------------------------------------------------


def test_a_deprovisioned_user_loses_the_database_role_and_settings(monkeypatch):
    done = []
    monkeypatch.setattr(sql, "drop_db", lambda name: done.append(("db", name)))
    monkeypatch.setattr(sql, "drop_db_user", lambda name: done.append(("role", name)))
    monkeypatch.setattr(
        "umrs.shared.storage.user_buckets._store",
        SimpleNamespace(clear_pipelines=lambda owner: done.append(("settings", owner))),
    )
    provisioning.deprovision_user(_user(_experience("xp", "sqluser"), username="alice"), "")
    assert done == [
        ("db", "xp_sqluser_alice"),
        ("role", "sqluser"),
        ("settings", "alice"),
        ("db", DATABASE),
        ("role", ROLE),
    ]


def _drops(monkeypatch):
    done = []
    monkeypatch.setattr(sql, "drop_db", lambda name: done.append(("db", name)))
    monkeypatch.setattr(sql, "drop_db_user", lambda name: done.append(("role", name)))
    monkeypatch.setattr(provisioning, "_forget_api_buckets", lambda _user: [])
    return done


def test_a_long_database_name_is_dropped_by_the_name_postgresql_keeps(monkeypatch):
    done = _drops(monkeypatch)
    user = _user(_experience("y" * 50, "sqluser"), username="alice")
    assert provisioning.deprovision_user(user, "") == []
    assert done == [("db", f"{'y' * 50}_sqluser_alic"), ("role", "sqluser")]


def test_a_database_another_config_file_names_stays(monkeypatch):
    done = _drops(monkeypatch)
    user = _user(_experience("y" * 50, "sqluser"), username="alice")
    other = _user(_experience("y" * 50, "sqluser"), username="alicia")
    left = provisioning.deprovision_user(user, "", [other])
    assert done == [] and "another config file names it" in left[0]


def test_a_role_another_user_uses_stays(monkeypatch):
    done = _drops(monkeypatch)
    user = _user(_experience("xp", "lab"), _experience("two", "own"), username="alice")
    provisioning.deprovision_user(user, "", [_user(_experience("xp", "lab"))])
    assert ("role", "lab") not in done and ("role", "own") in done


def test_what_is_not_removed_is_reported(monkeypatch):
    def _fail(name):
        raise RuntimeError("busy")

    monkeypatch.setattr(sql, "drop_db", _fail)
    monkeypatch.setattr(sql, "drop_db_user", lambda _name: None)
    monkeypatch.setattr(provisioning, "_forget_api_buckets", lambda _user: [])
    user = _user(_experience("xp", "sqluser"), username="alice")
    assert provisioning.deprovision_user(user, "") == ["database 'xp_sqluser_alice': busy"]


def test_a_deprovision_removes_every_bucket_of_the_config_file(monkeypatch, tmp_path):
    with_output = _experience("xp", "s")
    with_output["modalities"][0]["s3"]["need_output_bucket"] = True
    (tmp_path / "admin").write_text("")
    removed = []
    for name in ("_drop_databases", "_forget_api_buckets"):
        monkeypatch.setattr(provisioning, name, lambda *_a: [])
    monkeypatch.setattr(
        "umrs.shared.storage.backends.get_backend",
        lambda: SimpleNamespace(
            remove_bucket=lambda bucket, _cfg: removed.append(bucket),
            delete_user=lambda user, _cfg: removed.append(user),
        ),
    )
    user = _user(with_output, _experience("two", "s"), username="alice")
    provisioning.deprovision_user(user, str(tmp_path / "admin"))
    assert removed == ["alice.xp.notes", "alice.xp.notes-output", "alice.two.notes", "alice"]


# -- PostgreSQL ----------------------------------------------------------------


@pytest.fixture
def database(monkeypatch):
    """A real server, and a "restart" that forgets its open pools."""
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
    state = SimpleNamespace(size=3)
    model = lambda *_a, **_k: SimpleNamespace(  # noqa: E731
        model_name="m", embedding_vector_size=state.size, return_type=None
    )
    for module in (bucket_pipeline, provisioning):
        monkeypatch.setattr(module, "load_model", model)
    monkeypatch.setattr(provisioning, "connect_to_s3", lambda *_a: (None, None))
    monkeypatch.setattr(
        provisioning,
        "configure_bucket",
        lambda _s3, alias, xp, user, *_a, **_k: f"{user}.{xp}.{alias}",
    )
    owner = f"db-{os.getpid()}"
    role = bucket_pipeline.owner_role(owner)

    def restart():
        for name in [n for n in sql._db_pool_cache if role in n]:
            sql._db_pool_cache.pop(name).db_pool.closeall()
        bucket_pipeline._ready_roles.discard(role)

    yield SimpleNamespace(owner=owner, role=role, restart=restart, state=state)
    restart()
    for name in (f"buckets_{role}", f"buckets_{role}_mallory"):
        sql.drop_db(name)
    sql.drop_db_user(role)


def _objects(entry):
    return entry.data_base.count_s3_objects(entry.table_name)


def test_a_config_file_does_not_take_the_index_at_a_restart(database):
    settings = bucket_pipeline.checked_settings("text_file")
    bucket = f"{database.owner}.proj.notes"
    entry = bucket_pipeline.build_entry(bucket, database.owner, settings, None)
    conn = entry.data_base.get_conn()
    with conn.cursor() as cur:
        cur.execute(f"INSERT INTO {entry.table_name} (s3_object, chunk_start) VALUES ('a', 0)")
    conn.commit()
    entry.data_base.put_conn(conn)
    database.restart()

    stolen = {
        **_user(_experience("buckets", database.role, table=entry.table_name)),
        "config_file_path": "/tmp/x.json",
    }
    server = provisioning.ServerCfg()
    provisioning.configure_user(stolen, server, [])  # as if no check had stopped it
    assert _objects(server.buckets_cfg.get("mallory.buckets.notes")) == 0
    assert _objects(bucket_pipeline.build_entry(bucket, database.owner, settings, None)) == 1


def test_failed_setups_leave_the_other_buckets_of_the_owner_alone(database):
    settings = bucket_pipeline.checked_settings("text_file")
    one, two = (f"{database.owner}.proj.{alias}" for alias in ("one", "two"))
    healthy = bucket_pipeline.build_entry(one, database.owner, settings, None)
    bucket_pipeline.build_entry(two, database.owner, settings, None)
    database.state.size = 4  # the table of the second one no longer fits
    for _attempt in range(6):  # the pool holds five connections
        with pytest.raises(bucket_pipeline.PipelineSetupError, match="vector size 4"):
            bucket_pipeline.build_entry(two, database.owner, settings, None)
    assert _objects(healthy) == 0


def test_an_index_made_before_the_hnsw_index_gets_one(database):
    settings = bucket_pipeline.checked_settings("image")
    build = lambda: bucket_pipeline.build_entry(  # noqa: E731
        f"{database.owner}.proj.old", database.owner, settings, None
    )
    entry = build()
    index = f"idx_{entry.table_name}_embedding_hnsw"
    conn = entry.data_base.get_conn()
    with conn.cursor() as cur:
        cur.execute(f"DROP INDEX {index}")
        conn.commit()
        build()
        cur.execute("SELECT count(*) FROM pg_indexes WHERE indexname = %s", (index,))
        assert cur.fetchone() == (1,)
    entry.data_base.put_conn(conn)
