"""Recovery of interrupted uploads, and text objects marked complete at the end.

``--check-incomplete-command`` used to replay a PROCESS_OBJECTS task from its
payload, which holds the number of S3 events, not the objects: the server
crashed at start (``'int' object is not iterable``). The objects are in S3,
hence the task is now resumed as an UPDATE of its client, which indexes what
the database lacks.

A text object is written one chunk (one commit) at a time: its chunks carry a
"pending:" checksum until the last one is in, hence an object cut in the middle
reads as a mismatch and is written again.

Hermetic, plus one test against Postgres that skips when ``POSTGRES_HOST`` is
unset.
"""

from __future__ import annotations

import json
import os
import uuid
from types import SimpleNamespace

import pytest
from umrs.core.TaskCmdStatus import TaskCmd, TaskStatus
from umrs.server import sql

# --- --check-incomplete-command ----------------------------------------------


class _TaskStatus:
    def __init__(self, tasks):
        self.tasks = tasks
        self.updates: list = []

    def list_incomplete_tasks(self, mark_override):  # noqa: ARG002 — real signature
        return self.tasks

    def update_status(self, task_id, status):
        self.updates.append((task_id, status))


def _recover(monkeypatch, tasks, configured):
    import server_umrs

    launched: list = []

    def maintenance(_threads, cmd, client_id, *_a, update_status_callback):
        launched.append((cmd, client_id, update_status_callback))
        return f"thread-{len(launched)}"

    monkeypatch.setattr(server_umrs, "is_client_configured", lambda c, _cfg: c in configured)
    monkeypatch.setattr(server_umrs, "_handle_maintenance_command", maintenance)
    status = _TaskStatus(tasks)
    task_manager = SimpleNamespace(
        tasks_status=status,
        active_threads=object(),
        associate_thread_with_task=lambda *_a: None,
    )
    args = SimpleNamespace(
        force_recompute=False,
        force_update=False,
        check_objects=False,
        check_incomplete_command=True,
    )
    cfg = SimpleNamespace(user_config_map={})
    server_umrs.handle_maintenance_flags(task_manager, args, {}, "cpu", None, None, cfg)
    return launched, status.updates


def _po(client, payload, task_id):
    return (client, TaskCmd.PROCESS_OBJECTS, payload), {"id": str(task_id), "status": "Aborted"}


def test_an_interrupted_upload_is_resumed_as_an_update_of_its_client(monkeypatch):
    tasks = dict(
        [
            _po("user2", json.dumps(65), 1),  # before a23f0f08: the bare count
            _po("user1", json.dumps({"n": 3, "_ts": 1}), 2),  # since a23f0f08
        ]
    )
    launched, updates = _recover(monkeypatch, tasks, configured={"user1", "user2"})
    assert [(cmd, client) for cmd, client, _ in launched] == [
        (TaskCmd.UPDATE, "user2"),
        (TaskCmd.UPDATE, "user1"),
    ]
    launched[1][2](TaskStatus.COMPLETED)  # the UPDATE finishes: so does the upload task
    assert updates == [(2, TaskStatus.COMPLETED)]


def test_a_client_no_longer_configured_is_set_to_error(monkeypatch):
    tasks = dict([_po("user1_30", json.dumps(4), 7)])
    launched, updates = _recover(monkeypatch, tasks, configured=set())
    assert launched == []
    assert updates == [(7, TaskStatus.ERROR)]


# --- text objects: from scratch, complete only once every chunk is in -------


def _chunks(*starts):
    return [
        {"embedding": [0.0], "text": f"c{s}", "start": s, "end": s + 1, "md5": f"m{s}"}
        for s in starts
    ]


def test_a_text_object_is_written_pending_then_marked_complete(monkeypatch):
    calls: list = []
    monkeypatch.setattr(
        sql,
        "store_one_embedding_in_db",
        lambda _db, **kw: calls.append(("chunk", kw["start"], kw["checksum"])),
    )
    monkeypatch.setattr(
        sql,
        "set_file_checksum",
        lambda _db, _table, s3_object, checksum: calls.append(("complete", s3_object, checksum)),
    )
    sql.store_embeddings_in_db(
        object(), [_chunks(20, 0, 10)], "t", "b", ["doc.txt"], [None], "text", ["sum"], "m"
    )
    assert calls == [
        ("chunk", 0, "pending:sum"),
        ("chunk", 10, "pending:sum"),
        ("chunk", 20, "pending:sum"),
        ("complete", "b/doc.txt", "sum"),
    ]


def test_an_image_is_still_one_row_with_its_real_checksum(monkeypatch):
    stored: list = []
    monkeypatch.setattr(
        sql, "store_one_embedding_in_db", lambda _db, **kw: stored.append(kw["checksum"])
    )
    sql.store_embeddings_in_db(
        object(), [[0.0]], "t", "b", ["cat.jpeg"], [None], "image", ["sum"], "m"
    )
    assert stored == ["sum"]


# --- Postgres: the real statements -------------------------------------------

_PG = os.environ.get("POSTGRES_HOST")


@pytest.fixture
def text_table():
    if not _PG:
        pytest.skip("POSTGRES_HOST unset")
    from psycopg2 import pool as pg_pool

    db_pool = pg_pool.SimpleConnectionPool(
        1,
        3,
        host=_PG,
        port=os.environ.get("POSTGRES_PORT", "5432"),
        user=os.environ.get("POSTGRES_USER", "postgres"),
        password=os.environ.get("POSTGRES_PASSWORD", ""),
        dbname=os.environ.get("POSTGRES_DB", "postgres"),
    )
    table = f"recovery_{uuid.uuid4().hex[:10]}"
    data_base = sql.DataBase(db_pool, os.environ.get("POSTGRES_DB", "postgres"), "test")
    columns = {
        "id": "int",
        "s3_object": "text",
        "date": "text",
        "time": "text",
        "checksum": "text",
        "_content": "text",
        "chunk_start": "int",
        "chunk_end": "int",
        "chunk_md5": "text",
    }
    conn = data_base.get_conn()
    with conn.cursor() as cur:
        cur.execute(
            f"CREATE TABLE {table} (id SERIAL PRIMARY KEY, s3_object TEXT, date TEXT, "
            "time TEXT, checksum TEXT, _content TEXT, chunk_start INT, chunk_end INT, "
            "chunk_md5 TEXT, UNIQUE (s3_object, chunk_start))"
        )
    conn.commit()
    data_base.put_conn(conn)
    data_base.add_table(table, columns)
    yield data_base, table
    conn = data_base.get_conn()
    with conn.cursor() as cur:
        cur.execute(f"DROP TABLE IF EXISTS {table}")
    conn.commit()
    data_base.put_conn(conn)
    db_pool.closeall()


def _rows(data_base, table):
    conn = data_base.get_conn()
    with conn.cursor() as cur:
        cur.execute(f"SELECT chunk_start, checksum FROM {table} ORDER BY chunk_start")
        rows = cur.fetchall()
    data_base.put_conn(conn)
    return rows


def _status(data_base, table, checksum):
    return sql.check_status_db("b", "doc.txt", checksum, data_base, table)["status"]


def test_postgres_a_cut_file_is_a_mismatch_until_written_in_full(text_table):
    data_base, table = text_table

    # first indexing, cut after its first chunk: UPDATE will redo it
    sql.store_one_embedding_in_db(
        data_base, [0.0], table, "b", "doc.txt", checksum="pending:v1", content="c0", start=0
    )
    assert _status(data_base, table, "v1") == "mismatch"

    # written in full: every chunk has the file's checksum
    sql.store_embeddings_in_db(
        data_base, [_chunks(0, 10, 20)], table, "b", ["doc.txt"], [None], "text", ["v1"], None
    )
    assert _rows(data_base, table) == [(0, "v1"), (10, "v1"), (20, "v1")]
    assert _status(data_base, table, "v1") == "match"

    # the file changed (v2): only its own chunks get v2, older ones keep v1
    sql.store_embeddings_in_db(
        data_base, [_chunks(0, 15)], table, "b", ["doc.txt"], [None], "text", ["v2"], None
    )
    assert _rows(data_base, table) == [(0, "v2"), (10, "v1"), (15, "v2"), (20, "v1")]
