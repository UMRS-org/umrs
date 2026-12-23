"""What a user config file may name in the database (``umrs.shared.config_identity``)
is checked at the upload, the start, a reload and in the RAG service, and one
refused experience costs nobody else anything.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from umrs.server import maintenance, old_databases, provisioning
from umrs.server.file_handling import persist_uploaded_user_config
from umrs.shared.buckets import BucketsCfg
from umrs.shared.config_identity import (
    NAME_BYTES,
    ConfigRefused,
    config_problems,
    metadata_columns,
)
from umrs.shared.sql_helpers import create_db_name

NAMES = ("xp_name", "sql_username")
ROOT = Path(__file__).resolve().parent.parent


def experience(xp_name="notes", sql_username="lab", meta_data=(), **names):
    return {
        "xp_name": xp_name,
        "sql_username": sql_username,
        "modalities": [
            {
                "modality": "text_file",
                "s3": {
                    "bucket_alias": names.get("alias", "notes"),
                    "data": {"type": "file", "mime_type": "text/plain"},
                },
                "model": {
                    "model_name": "m",
                    "vector_size": "3",
                    "model_type": "SentenceTransformer",
                    "return_type": None,
                },
                "sql": {
                    "table_name": names.get("table", "t"),
                    "store_embeddings": "yes",
                    "meta_data": list(meta_data),
                },
            }
        ],
    }


def config(*experiences, username="alice"):
    return {
        "fullname": username,
        "username": username,
        "s3_configuration_file": "/dev/null",
        "experiences": list(experiences),
    }


def column(name="keywords", kind="TEXT"):
    return {"name": name, "type": kind}


# -- the configs of this repository --------------------------------------------


def _parsed(block):
    """A shortened example of a document is no JSON: its names alone."""
    try:
        return json.loads(block)
    except ValueError:
        names = [re.search(rf'"{key}": "(.*?)"', block)[1] for key in NAMES]
        types = re.findall(r'\{\s*"name": "(.*?)", "type": "(.*?)"\s*\}', block)
        return experience(*names, meta_data=[column(*pair) for pair in types])


def _shipped_json():
    files = subprocess.run(
        ["git", "ls-files", "*.json", "*.md", "*.sh"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    for name in files:
        text = (ROOT / name).read_text(encoding="utf-8")
        blocks = [text]
        if not name.endswith(".json"):
            blocks = re.findall(r"^\{\n.*?^\}", text, re.DOTALL | re.MULTILINE)
        for block in blocks:
            if '"sql_username": "' in block and '"..."' not in block:
                yield name, _parsed(block)


def _templates():
    from client_umrs import _build_user_config_template as client_template
    from umrs.cli.admin.main import _build_client_config_template as admin_template

    for build in (admin_template, client_template):
        for username in ("alice", "first.last", "first-last", "u0001", *LONG_USERNAMES):
            yield build.__module__, build(username, "Full Name")


#: Valid usernames whose database name is too long with ``default`` and the
#: username as role.
LONG_USERNAMES = ("firstname.lastname-institute", "a" * 40, "b" * 51, "c" * 52, "d" * 59)


def test_a_new_user_keeps_the_usual_experience_when_its_name_fits():
    from umrs.shared.config_identity import default_experience

    assert default_experience("first.last") == ("default", "first.last")
    for username in LONG_USERNAMES:
        xp_name, role = default_experience(username)
        assert role != username and role == default_experience(username)[1]
        assert config_problems(config(experience(xp_name, role), username=username)) == []


@pytest.mark.parametrize("username", ["e" * 60, "f" * 63])
def test_no_account_is_made_for_a_username_no_database_name_fits(
    username, tmp_path, capsys
):
    from client_umrs import _build_user_config_template
    from umrs.cli.admin.main import main
    from umrs.shared.config_identity import default_experience

    for build in (default_experience, lambda name: _build_user_config_template(name, "")):
        with pytest.raises(ConfigRefused, match="at most 59 bytes"):
            build(username)
    files = tmp_path / "users"
    add = ["--user-files-dir", str(files), "--no-reload", "user", "add", username]
    assert main(add) == 2
    assert "too long" in capsys.readouterr().err
    assert not list(tmp_path.rglob(f"{username}*"))


def test_every_config_of_the_repository_is_accepted():
    checked = []
    for name, content in [*_shipped_json(), *_templates()]:
        if "experiences" not in content:  # one experience, added to a user's file
            content = config(content, username="first.last")
        assert config_problems(content, ["pg_admin_of_the_site"]) == [], name
        checked.append(name)
    assert sum(name.startswith("demos/") for name in checked) >= 7
    assert {"docker/user_files/user1.json", "deploy/umrs-front/start.sh"} <= set(checked)
    assert len(checked) >= 22


# -- names ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "role",
    [
        "postgres",
        "Postgres",
        "umrs",
        "UMRS_server_db_user",
        "umrs_api",
        "umrs_infer",
        "umrs_audit_reader",
        "litellm",
        "pg_read_all_data",
        "PG_monitor",
        "public",
        "site_admin",
        "Site_Admin",
        "",
        "a b",
        'a"b',
        "a;b",
        "a\n",
        "-a",
        "ub_" + "0" * 24,
    ],
)
def test_a_role_that_is_not_for_experiences_is_refused(role):
    problems = config_problems(config(experience(sql_username=role)), ["site_admin"])
    assert len(problems) == 1
    assert "'notes'" in problems[0] and repr(role) in problems[0]


@pytest.mark.parametrize(
    "variable",
    [
        "UMRS_SECURITY_WATCH_READER_DSN",
        "UMRS_SECURITY_WATCH_EDGE_READER_DSN",
        "UMRS_RAG_DATABASE_URL",
        "UMRS_REGISTRY_POSTGRES_DSN",
        "DATABASE_URL",
    ],
)
@pytest.mark.parametrize(
    "dsn", ["postgresql://svc_login:pw@db:5432/svc_db", "host=db user=svc_login dbname=svc_db"]
)
def test_the_roles_of_the_platform_services_are_refused(monkeypatch, variable, dsn):
    from umrs.server.config import database_service_names, database_service_roles

    monkeypatch.setenv(variable, dsn)
    assert {"svc_login"} <= database_service_roles()
    assert {"svc_db"} <= database_service_names()
    (problem,) = config_problems(
        config(experience(sql_username="svc_login")), database_service_roles()
    )
    assert "role of the database server or the platform" in problem


#: The forms of a connection string the services accept, each with the role
#: ``svc_login`` in it.
SERVICE_DSNS = [
    "postgresql://svc_login:pw@db:5432/svc_db?search_path=catalog",
    "postgresql+psycopg2://svc_login:pw@db/svc_db",
    "postgresql+asyncpg://svc_login:pw@db/svc_db?server_settings=x",
    "postgres://svc_login:100%pure@db/svc_db",
    "postgresql://svc%5Flogin:pw@db/svc_db",
    "postgresql://svc_login:p@ss@db/svc_db",
    "postgresql://svc_login@h1:5432,h2:5433/svc_db?target_session_attrs=any",
    "postgresql://db/svc_db?user=svc_login",
    "postgresql://:pw@db/svc_db?sslmode=require&user=svc_login",
    "postgresql:///svc_db?host=/run/postgresql&PGUSER=svc_login",
    "host=db user=svc_login dbname=svc_db",
    "host=db port=5432 user = 'svc_login' password='a b\\'c' dbname=svc_db",
    "dbname=svc_db options='-c search_path=x' user=svc_login",
    # A query parameter comes after the user before ``@``, and wins.
    "postgresql://other:pw@db/svc_db?%75ser=svc_login",
    "postgresql:///svc_db?%75%73%65%72=svc_login",
    # A backslash makes the next character plain, in quotes or not.
    "host=db user=svc\\_login dbname=svc\\_db",
    "host=db dbname=svc_db user=svc_login\\",
    "host=db password=a\\ user=other user=svc_login dbname=svc_db",
]


@pytest.mark.parametrize("dsn", SERVICE_DSNS)
def test_every_form_of_a_service_connection_string_names_its_role(monkeypatch, dsn):
    from umrs.server.config import database_service_names, database_service_roles

    monkeypatch.setenv("UMRS_RAG_DATABASE_URL", dsn)
    assert "svc_login" in database_service_roles()
    assert "svc_db" in database_service_names()
    problems = config_problems(
        config(experience(sql_username="svc_login")), database_service_roles()
    )
    assert problems and "role of the database server or the platform" in problems[0]


#: The forms above that libpq itself reads: no driver, no bad escape, no unknown key.
LIBPQ_DSNS = [
    dsn
    for dsn in SERVICE_DSNS
    if not dsn.startswith(("postgresql+", "postgres://"))
    and not any(key in dsn for key in ("search_path=catalog", "PGUSER"))
]


@pytest.mark.parametrize("dsn", LIBPQ_DSNS)
def test_the_role_libpq_connects_as_is_read(dsn):
    from umrs.server.config import dsn_keywords

    extensions = pytest.importorskip("psycopg2.extensions")
    role = extensions.parse_dsn(dsn)["user"]
    assert ("user", role) in dsn_keywords(dsn)


@pytest.mark.parametrize(
    "dsn",
    [
        "postgresql://db/svc_db",
        "postgresql+asyncpg://db:5432/svc_db?ssl=true",
        "host=db dbname=svc_db",
        "service=svc",
        "not a connection string",
    ],
)
def test_a_service_connection_string_without_a_user_refuses_every_experience(
    server, monkeypatch, dsn
):
    from umrs.server.config import database_service_roles

    monkeypatch.setenv("UMRS_DB_URL", dsn)
    (problem,) = config_problems(config(experience()), database_service_roles())
    assert "reads no user in the connection string of UMRS_DB_URL" in problem
    started = server.start(config(experience("mine")), config(experience(), username="bob"))
    assert list(started.keys()) == []
    assert [e["username"] for e in started.config_errors] == ["alice", "bob"]


def test_the_connection_string_of_another_database_names_no_role(monkeypatch):
    from umrs.server.config import database_service_roles

    monkeypatch.setenv("DATABASE_URL", "sqlite:///var/lib/x.db")
    assert config_problems(config(experience()), database_service_roles()) == []


@pytest.mark.parametrize("xp_name", ["", " a", "a/b", 'a"b', "a\nb", "日本"])
def test_an_experience_needs_a_plain_name(xp_name):
    (problem,) = config_problems(config(experience(xp_name)))
    assert "is not a plain name" in problem


def test_the_length_of_the_database_name_is_bounded():
    fits = NAME_BYTES - len("_lab_alice")
    assert config_problems(config(experience("x" * fits))) == []
    long = config(experience("x" * (fits + 1)))
    (problem,) = config_problems(long)
    assert "longer than 63 bytes" in problem
    name = create_db_name("lab", "x" * (fits + 1), "alice")
    assert config_problems(long, long_names_in_use={name}) == []
    role = config(experience(sql_username="r" * 64))
    assert "sql_username" in config_problems(role)[0]


def test_metadata_columns_come_in_one_spelling():
    asked = [
        column("Keywords", "text"),
        column("x_resolution", "INT"),
        column("größe", "double  precision"),
        column("code", "varchar( 20 )"),
        column("price", "numeric(10,2)"),
    ]
    assert [(c["name"], c["type"]) for c in metadata_columns({"meta_data": asked})] == [
        ("keywords", "TEXT"),
        ("x_resolution", "INT"),
        ("größe", "DOUBLE PRECISION"),
        ("code", "VARCHAR(20)"),
        ("price", "NUMERIC(10, 2)"),
    ]


@pytest.mark.parametrize(
    "asked",
    [
        [column(kind="TEXT); SELECT (1")],
        [column(kind="TEXT DEFAULT 'a'")],
        [column(kind="SERIAL")],
        [column(kind="INT(4)")],
        [column(kind="")],
        [column("a b")],
        [column("a, b")],
        [column('a"')],
        [column("")],
        [column("c" * 64)],
        [column("id")],
        [column("a"), column("A")],
    ],
)
def test_other_metadata_columns_are_refused(asked):
    with pytest.raises(ConfigRefused):
        metadata_columns({"meta_data": asked})
    assert config_problems(config(experience(meta_data=asked))) != []


def test_a_refused_type_lists_the_allowed_ones():
    (problem,) = config_problems(config(experience(meta_data=[column(kind="MONEY")])))
    assert "'MONEY'" in problem and "TEXT" in problem and "INTEGER" in problem


# -- upload --------------------------------------------------------------------


@pytest.fixture
def stored(tmp_path):
    """A server that has Alice's config file."""
    path = tmp_path / "alice.json"
    path.write_text(json.dumps(config(experience())))
    conf = tmp_path / "conf.json"
    conf.write_text(json.dumps({"admin_s3_configuration_file": "/dev/null", "users": [str(path)]}))

    def upload(content, name="alice", **options):
        file = tmp_path / "upload.json"
        file.write_text(json.dumps(content))
        users = {"alice": str(path)}
        return persist_uploaded_user_config(str(file), str(conf), users, name, **options)

    return SimpleNamespace(path=path, conf=conf, upload=upload)


@pytest.mark.parametrize("name", ["alice", None])  # FILE and reload, ENROLL_USER
def test_an_upload_with_a_refused_name_is_not_stored(stored, name):
    before = stored.path.read_text()
    reasons = []
    bad = config(experience(sql_username="postgres"))
    assert stored.upload(bad, name, allow_create=True, reasons=reasons)[0] is False
    assert stored.path.read_text() == before
    assert "'postgres'" in reasons[0]
    assert stored.upload(config(experience("other")), name)[0] is True


def test_the_configured_superuser_is_refused(stored, monkeypatch):
    mine = config(experience(sql_username="dba"))
    assert stored.upload(mine)[0] is True
    monkeypatch.setenv("DB_SUPERUSER", "DBA")
    assert stored.upload(mine)[0] is False


def test_a_long_database_name_in_use_can_be_uploaded_again(stored):
    long = experience("x" * 40, "y" * 40)
    assert stored.upload(config(long))[0] is False
    stored.path.write_text(json.dumps(config(long)))  # from before the check
    assert stored.upload(config(long, experience("more")))[0] is True
    assert stored.upload(config(long, experience("z" * 41, "y" * 40)))[0] is False


def test_a_recovered_upload_gets_the_same_check(stored, tmp_path):
    import server_umrs

    before = stored.path.read_text()
    file = tmp_path / "left.json"
    for role, accepted in (("postgres", False), ("other", True)):
        file.write_text(json.dumps(config(experience(sql_username=role))))
        users = {"alice": str(stored.path)}
        server_umrs._recover_uploaded_files([str(file)], "alice", str(stored.conf), users)
        assert (stored.path.read_text() != before) is accepted


def test_the_file_command_fails_for_a_refused_name(stored, tmp_path):
    from umrs.core.TaskCmdStatus import TaskStatus
    from umrs.server.commands.file_upload import FileHandler

    status = []
    handler = FileHandler()
    handler._make_task = lambda *_a: (1, status.append)
    ctx = SimpleNamespace(
        configure_file=str(stored.conf), user_config_map={"alice": str(stored.path)}
    )
    file = tmp_path / "upload.json"
    for role in ("postgres", "other"):
        file.write_text(json.dumps(config(experience(sql_username=role))))
        handler.execute(("alice", [str(file)]), ctx)
    assert status == [TaskStatus.ERROR, TaskStatus.COMPLETED]


# -- start, reload and the RAG service -----------------------------------------


class _Tables:
    db_name = "d"

    def count_s3_objects(self, _table):
        return 0


@pytest.fixture
def server(monkeypatch, tmp_path):
    """The real start and reload, without PostgreSQL, models or object store."""
    import server_umrs

    state = SimpleNamespace(opened=[], old=set(), roles=[])

    def create_db(role, xp_name, username):
        state.opened.append((username, role))
        return _Tables(), "d"

    def create_db_user(role):
        if role == "privileged":
            raise ConfigRefused("it is a role of the server")
        state.roles.append(role)

    model = SimpleNamespace(return_type=None)
    for name, value in {
        "create_db": create_db,
        "create_db_user": create_db_user,
        "connect_to_s3": lambda *_a: (SimpleNamespace(close=lambda: None), "x"),
        "configure_bucket": lambda _s3, alias, xp, user, _l: f"{user}.{xp}.{alias}",
        "s3_create_users_and_buckets": lambda *_a: "",
        "load_model": lambda *_a, **_k: model,
        "configure_table": lambda _db, sql_cfg, *_a: (sql_cfg["table_name"], True, {}),
        "pretty_print_thread_status": lambda *_a, **_k: "",
    }.items():
        monkeypatch.setattr(provisioning, name, value)
    for name, value in {
        "enforce_model_paths": lambda **_k: None,
        "_init_session_curve_provider": lambda: None,
        "_log_zmq_bind": lambda _q: None,
        "MessageQueue": lambda **_k: SimpleNamespace(
            set_debug=lambda _on: None, close=lambda: None
        ),
        "add_stored_buckets": lambda _cfg: [],
    }.items():
        monkeypatch.setattr(server_umrs, name, value)
    monkeypatch.setattr(maintenance, "add_stored_buckets", lambda *_a, **_k: [])
    monkeypatch.setattr(maintenance, "pretty_print_cfg", lambda *_a, **_k: "buckets")
    monkeypatch.setattr(
        old_databases,
        "find_old_databases",
        lambda users, present: [
            old_databases.OldDatabase(name, spelled[0][2], [s[:2] for s in spelled])
            for name, spelled in old_databases._spelled_by(users, present).items()
            if name in state.old
        ],
    )
    conf = tmp_path / "conf.json"

    def write(*users):
        paths = []
        for user in users:
            user = {**user, "s3_configuration_file": str(conf)}
            paths.append(str(tmp_path / f"{user['username']}.json"))
            Path(paths[-1]).write_text(json.dumps(user))
        conf.write_text(json.dumps({"admin_s3_configuration_file": "/dev/null", "users": paths}))
        return str(conf)

    state.start = lambda *users: (
        server_umrs.perform_initial_config(write(*users), None)[1].buckets_cfg
    )

    def reload(*users):
        state.cfg = BucketsCfg()
        return maintenance.reload_configuration(write(*users), state.cfg, {}, False)

    state.reload, state.write = reload, write
    return state


REFUSED = [
    experience("bad", "postgres", alias="b"),
    experience("bad", "privileged", alias="b"),
    experience("bad", "x", [column(kind="TEXT NOT NULL")], alias="b"),
    experience("x" * 40, "y" * 40, alias="b"),
]


@pytest.mark.parametrize("bad", REFUSED[:3])
def test_a_refused_experience_costs_only_itself(server, capsys, bad):
    users = (
        config(bad, experience("mine"), username="dave"),
        config(experience("hers"), username="alice"),
    )
    buckets = ["dave.mine.notes", "alice.hers.notes"]
    started = server.start(*users)
    assert list(started.keys()) == buckets
    (error,) = started.config_errors
    assert (error["username"], error["xp_name"]) == ("dave", "bad")
    assert "NOT USED" in capsys.readouterr().out

    outcome = server.reload(*users)
    assert list(server.cfg.keys()) == buckets
    assert "dave/bad" in outcome["error"]
    assert ("dave", bad["sql_username"]) not in server.opened


def test_a_table_that_does_not_fit_does_not_stop_the_start(server, monkeypatch):
    def configure_table(_db, sql_cfg, *_a):
        if sql_cfg["table_name"] == "old":
            raise ConfigRefused("Missing column: page (INT) in 'old'")
        return sql_cfg["table_name"], True, {}

    monkeypatch.setattr(provisioning, "configure_table", configure_table)
    user = config(experience("a", table="old"), experience("b"))
    started = server.start(user)
    assert list(started.keys()) == ["alice.b.notes"]
    assert "Missing column" in started.config_errors[0]["error"]


def test_a_broken_model_still_stops_the_start(server, monkeypatch):
    def _fail(*_a, **_k):
        raise OSError("no weights")

    monkeypatch.setattr(provisioning, "load_model", _fail)
    with pytest.raises(SystemExit, match="server not started"):
        server.start(config(experience()))


def test_a_long_name_of_one_user_is_kept_and_a_shared_one_is_not(server):
    long = REFUSED[3]
    assert list(server.start(config(long)).keys()) != []  # create_db decides then
    both = server.start(config(long), config(long, username="bob"))
    assert list(both.keys()) == []
    assert {e["username"] for e in both.config_errors} == {"alice", "bob"}


def test_the_rag_service_makes_the_same_check(server):
    from umrs.api import rag_service

    store = rag_service._build_cfg_store(server.write(config(REFUSED[0], experience("mine"))))[
        "db_model_store"
    ]
    assert list(store) == ["alice.mine.notes"]
    assert server.opened == [("alice", "lab")]


# -- where a user finds it -----------------------------------------------------


def _recorded(buckets_cfg):
    recorded = {}
    threads = SimpleNamespace(
        record_status=lambda user, key, outcome: recorded.update({(user, key): outcome}),
        _json_safe_thread_status=lambda status: status,
    )
    provisioning.reconcile_status_on_startup(threads, buckets_cfg)
    return {user: value for (user, key), value in recorded.items() if key == "RELOAD"}


def test_each_user_finds_their_own_problem_in_the_status(server, caplog):
    """An old database is for the administrator to assign: no user is told."""
    server.old = {"hers_lab"}
    started = server.start(
        config(REFUSED[0], username="dave"),
        config(experience("hers"), username="alice"),
        config(experience("fine"), username="bob"),
    )
    status = _recorded(started)
    assert set(status) == {"dave"}
    assert "'postgres'" in status["dave"]["error"]
    assert "hers_lab" not in json.dumps(status)
    assert "assign hers_lab --user USERNAME" in caplog.text


def test_the_http_reload_fails_only_for_the_user_concerned(server, monkeypatch):
    from umrs.api import ops

    server.old = {"hers_lab"}
    outcome = server.reload(
        config(REFUSED[0], username="dave"),
        config(experience("hers"), username="alice"),
    )
    monkeypatch.setattr(ops, "_reload_buckets_cfg", server.cfg)
    monkeypatch.setattr(
        "umrs.shared.pretty_print.pretty_print_cfg_for_user", lambda *_a, **_k: "buckets"
    )
    hers = ops._build_reload_response(outcome, "alice", [])
    assert hers["status"] == "ok" and "hers_lab" not in json.dumps(hers)
    theirs = ops._build_reload_response(outcome, "dave", [])
    assert theirs["status"] == "error" and "'postgres'" in theirs["error"]
    everything = ops._build_reload_response(outcome, None, [])
    assert everything["status"] == "error" and "dave/bad" in everything["error"]
    broken = {"summary": "Reload failed", "error": "no such file"}
    assert ops._build_reload_response(broken, "alice", [])["error"] == "no such file"


def test_the_http_reload_takes_a_solved_problem_out_of_the_status(server, monkeypatch):
    from umrs.api import buckets, ops

    status = {}
    threads = SimpleNamespace(
        record_status=lambda user, _key, outcome: status.update({user: outcome})
    )
    context = SimpleNamespace(task_manager=SimpleNamespace(active_threads=threads))
    monkeypatch.setattr(buckets, "_pipeline_ctx", context)
    for experiences, failed in (([REFUSED[0]], True), ([experience()], False)):
        outcome = server.reload(config(*experiences))
        monkeypatch.setattr(ops, "_reload_buckets_cfg", server.cfg)
        ops._record_reload(outcome)
        assert ("error" in status["alice"]) is failed


def test_the_http_reload_says_why_an_upload_is_refused(stored, monkeypatch):
    from umrs.api import ops

    monkeypatch.setattr(ops, "_reload_configure_file", str(stored.conf))
    monkeypatch.setattr(ops, "_reload_user_config_map", {"alice": str(stored.path)})
    bad = config(experience(sql_username="umrs"))
    (error,) = ops._persist_user_config_for_reload(bad, "alice")
    assert "'umrs'" in error


def test_the_database_somebody_uses_now_is_not_an_old_one(server):
    """``a_b_carol`` is Carol's database, and the old name of another config."""
    server.old = {"a_b_carol"}
    started = server.start(
        config(experience("a", "b"), username="carol"),
        config(experience("a", "b_carol"), username="dave"),
    )
    assert started.config_errors == []


# -- the admin command ---------------------------------------------------------


def test_the_admin_can_check_the_config_files(server, capsys):
    from umrs.cli.admin.main import main

    good, bad = config(experience()), config(REFUSED[0])
    assert main(["--config", server.write(good), "config", "check"]) == 0
    assert main(["--config", server.write(bad), "config", "check"]) == 1
    assert "'postgres'" in capsys.readouterr().out


def test_an_old_database_needs_a_known_user_and_a_yes(server, monkeypatch, capsys):
    from umrs.cli.admin.main import main

    done = []
    monkeypatch.setattr(
        old_databases,
        "assign_old_database",
        lambda name, user, *_a, **_k: done.append((name, user)) or f"{name}_{user}",
    )
    conf = server.write(config(experience("hers")))
    assign = ["--config", conf, "database", "assign", "hers_lab", "--user"]
    assert main([*assign, "nobody", "--yes"]) == 2
    monkeypatch.setattr("builtins.input", lambda _q: "n")
    assert main([*assign, "alice"]) == 1
    assert done == []
    assert main([*assign, "alice", "--yes"]) == 0
    assert done == [("hers_lab", "alice")]
    assert "hers_lab_alice" in capsys.readouterr().out


def test_only_a_database_the_user_config_spells_is_assigned(server, monkeypatch, capsys):
    from umrs.cli.admin.main import main

    called = []
    monkeypatch.setattr(old_databases, "assign_old_database", lambda *a, **_k: called.append(a))
    conf = server.write(config(experience("hers")))
    assign = ["--config", conf, "database", "assign", "front_cluster", "--user", "alice"]
    assert main([*assign, "--yes"]) == 1
    assert called == [] and "spells" in capsys.readouterr().err
