"""UMRSTask keeps the uncompleted tasks in memory: STATUS and STATUS_ALL,
answered on the ZMQ control loop, read them without any SQL.

The PostgreSQL pool is a fake that implements the few statements UMRSTask
sends (INSERT/UPDATE ... RETURNING, the start-up SELECT) on a dict table.
"""

from datetime import datetime, timezone

import pytest
from umrs.core.TaskCmdStatus import TaskCmd, TaskStatus
from umrs.core.UMRSTask import UMRSTask


class _Table:
    def __init__(self, rows=()):
        self.rows = {r[0]: list(r) for r in rows}  # id -> [id, client, cmd, payload, status, sub, upd]
        self.next_id = max(self.rows, default=0) + 1
        self.dedup_id = None  # set: the next INSERT conflicts with this active task
        self.sql_count = 0


class _Cursor:
    def __init__(self, table):
        self.t = table
        self._one = None
        self._all = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=()):
        self.t.sql_count += 1
        sql = " ".join(sql.split())
        now = datetime.now(timezone.utc)
        self._one, self._all = None, []
        if sql.startswith("INSERT INTO tasks"):
            if self.t.dedup_id is None:
                row = [self.t.next_id, *params, now, now]
                self.t.rows[row[0]] = row
                self.t.next_id += 1
                self._one = tuple(row)
        elif sql.startswith("SELECT id FROM tasks"):
            self._one = (self.t.dedup_id,)
        elif sql.startswith("UPDATE tasks SET status = %s, updated_at = now() WHERE id = %s RETURNING"):
            status, task_id = params
            row = self.t.rows.get(task_id)
            if row is not None:
                row[4], row[6] = status, now
                self._one = tuple(row)
        elif sql.startswith("SELECT id, client_id, cmd, payload, status, submitted_at FROM tasks ORDER BY submitted_at DESC"):
            ordered = sorted(self.t.rows.values(), key=lambda r: r[5], reverse=True)
            self._all = [tuple(r[:6]) for r in ordered]
        elif sql.startswith("SELECT id, client_id, cmd, payload, status, submitted_at, updated_at FROM tasks WHERE status NOT IN"):
            self._all = [tuple(r) for r in self.t.rows.values() if r[4] not in params]

    def fetchone(self):
        return self._one

    def fetchall(self):
        return self._all


class _Conn:
    def __init__(self, table):
        self.t = table

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def cursor(self):
        return _Cursor(self.t)


class _Pool:
    def __init__(self, table):
        self.t = table

    def getconn(self):
        return _Conn(self.t)

    def putconn(self, conn):
        pass


def _tasks(rows=()):
    table = _Table(rows)
    return UMRSTask(_Pool(table)), table


def _ids(tasks):
    return [(t["id"], t["status"]) for t in tasks]


def test_a_task_is_in_the_view_from_its_insert_to_its_completion():
    tasks, _ = _tasks()
    tid = tasks.add_task("alice", TaskCmd.PROCESS_OBJECTS, "{}", TaskStatus.SUBMITTED)
    assert _ids(tasks.all_uncompleted_task("alice", TaskCmd.ALL)) == [(tid, "Submitted")]

    tasks.update_status(tid, TaskStatus.RUNNING)
    assert _ids(tasks.all_uncompleted_task("alice", TaskCmd.ALL)) == [(tid, "Running")]

    tasks.update_status(tid, TaskStatus.COMPLETED)
    assert tasks.all_uncompleted_task("alice", TaskCmd.ALL) == []
    assert tasks.all_tasks_summary_by_client() == {}


def test_status_reads_never_touch_postgresql():
    tasks, table = _tasks()
    tasks.add_task("alice", TaskCmd.PROCESS_OBJECTS, "{}", TaskStatus.SUBMITTED)
    before = table.sql_count
    tasks.all_uncompleted_task("alice", TaskCmd.ALL)
    tasks.all_tasks_summary_by_client()
    assert table.sql_count == before


def test_error_tasks_stay_in_the_view():
    tasks, _ = _tasks()
    tid = tasks.add_task("alice", TaskCmd.PROCESS_OBJECTS, "{}", TaskStatus.SUBMITTED)
    tasks.update_status(tid, TaskStatus.ERROR)
    assert _ids(tasks.all_uncompleted_task("alice", TaskCmd.ALL)) == [(tid, "Error")]


def test_the_view_is_loaded_at_start_from_the_table():
    old = datetime(2026, 12, 1, tzinfo=timezone.utc)
    tasks, _ = _tasks([
        (1, "alice", TaskCmd.PROCESS_OBJECTS, "{}", TaskStatus.ABORTED, old, old),
        (2, "alice", TaskCmd.PROCESS_OBJECTS, "{}", TaskStatus.COMPLETED, old, old),
        (3, "bob", TaskCmd.KNN, "{}", TaskStatus.ERROR, old, old),
    ])
    assert _ids(tasks.all_uncompleted_task("alice", TaskCmd.ALL)) == [(1, "Aborted")]
    assert sorted(tasks.all_tasks_summary_by_client()) == ["alice", "bob"]


def test_a_command_filter_and_the_summary_shape():
    tasks, _ = _tasks()
    a = tasks.add_task("alice", TaskCmd.PROCESS_OBJECTS, "{}", TaskStatus.SUBMITTED)
    k = tasks.add_task("alice", TaskCmd.KNN, "{}", TaskStatus.SUBMITTED)
    assert _ids(tasks.all_uncompleted_task("alice", TaskCmd.KNN)) == [(k, "Submitted")]
    summary = tasks.all_tasks_summary_by_client()
    assert {t["id"] for t in summary["alice"]} == {a, k}
    assert all("payload" not in t for t in summary["alice"])


def test_a_deduplicated_insert_returns_the_active_task_and_adds_nothing():
    tasks, table = _tasks()
    tid = tasks.add_task("alice", TaskCmd.KNN, "{}", TaskStatus.SUBMITTED)
    table.dedup_id = tid
    assert tasks.add_task("alice", TaskCmd.KNN, "{}", TaskStatus.SUBMITTED) == tid
    assert _ids(tasks.all_uncompleted_task("alice", TaskCmd.ALL)) == [(tid, "Submitted")]


def test_an_update_of_an_unknown_task_changes_nothing():
    tasks, _ = _tasks()
    tasks.update_status(999, TaskStatus.RUNNING)
    assert tasks.all_tasks_summary_by_client() == {}


@pytest.mark.parametrize("finished", [TaskStatus.COMPLETED, TaskStatus.OVERRIDDEN])
def test_finished_statuses_leave_the_view(finished):
    tasks, _ = _tasks()
    tid = tasks.add_task("alice", TaskCmd.PROCESS_OBJECTS, "{}", TaskStatus.SUBMITTED)
    tasks.update_status(tid, finished)
    assert tasks.all_uncompleted_task("alice", "*") == []


def test_tasks_overridden_at_start_leave_the_view():
    """An Error task superseded by a newer Completed one of the same request."""
    t1, t2 = datetime(2026, 12, 1, tzinfo=timezone.utc), datetime(2026, 12, 2, tzinfo=timezone.utc)
    tasks, _ = _tasks([
        (1, "alice", TaskCmd.RECOMPUTE, '""', TaskStatus.ERROR, t1, t1),
        (2, "alice", TaskCmd.RECOMPUTE, '""', TaskStatus.COMPLETED, t2, t2),
    ])
    assert _ids(tasks.all_uncompleted_task("alice", TaskCmd.ALL)) == [(1, "Error")]
    tasks.list_incomplete_tasks(mark_override=True)
    assert tasks.all_uncompleted_task("alice", TaskCmd.ALL) == []
