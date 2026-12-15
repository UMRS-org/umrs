"""UMRSTask keeps every task in memory: STATUS (all the client's tasks, and
the uncompleted ones), STATUS_ALL and the reaper, run on the ZMQ control
loop, read them without any SQL.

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
        self._one, self._all = None, []
        for start, statement in _STATEMENTS:
            if sql.startswith(start):
                statement(self, params, datetime.now(timezone.utc))
                return

    def _insert(self, params, now):
        if self.t.dedup_id is None:
            row = [self.t.next_id, *params, now, now]
            self.t.rows[row[0]] = row
            self.t.next_id += 1
            self._one = tuple(row)

    def _abort_at_restart(self, params, now):
        status, aborted_at_restart = params
        for row in self.t.rows.values():
            if row[4] is None or row[4] in aborted_at_restart:
                row[4], row[6] = status, now

    def _dedup_id(self, _params, _now):
        self._one = (self.t.dedup_id,)

    def _set_status(self, params, now):
        status, task_id = params
        row = self.t.rows.get(task_id)
        if row is not None:
            row[4], row[6] = status, now
            self._one = tuple(row)

    def _select_for_recovery(self, _params, _now):
        ordered = sorted(self.t.rows.values(), key=lambda r: r[5], reverse=True)
        self._all = [tuple(r[:6]) for r in ordered]

    def _select_view(self, params, _now):
        self._all = [
            (r[0], r[1], r[2], None if r[4] in params else r[3], *r[4:])
            for r in self.t.rows.values()
        ]

    def fetchone(self):
        return self._one

    def fetchall(self):
        return self._all


# Start of each statement UMRSTask sends, and the method that applies it.
_STATEMENTS = (
    ("INSERT INTO tasks", _Cursor._insert),
    ("UPDATE tasks SET status = %s, updated_at = now() WHERE status IS NULL OR status IN",
     _Cursor._abort_at_restart),
    ("SELECT id FROM tasks", _Cursor._dedup_id),
    ("UPDATE tasks SET status = %s, updated_at = now() WHERE id = %s RETURNING", _Cursor._set_status),
    ("SELECT id, client_id, cmd, payload, status, submitted_at FROM tasks ORDER BY submitted_at DESC",
     _Cursor._select_for_recovery),
    ("SELECT id, client_id, cmd, CASE WHEN status IN", _Cursor._select_view),
)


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
    # ... but STATUS still sends it, with its final status.
    assert _ids(tasks.all_tasks("alice")) == [(tid, "Completed")]


def test_status_reads_never_touch_postgresql():
    tasks, table = _tasks()
    tasks.add_task("alice", TaskCmd.PROCESS_OBJECTS, "{}", TaskStatus.SUBMITTED)
    before = table.sql_count
    tasks.all_uncompleted_task("alice", TaskCmd.ALL)
    tasks.all_tasks_summary_by_client()
    tasks.all_tasks("alice")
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
    assert _ids(tasks.all_tasks("alice")) == [(1, "Aborted"), (2, "Completed")]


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
def test_finished_tasks_are_no_longer_uncompleted_and_drop_their_payload(finished):
    tasks, _ = _tasks()
    tid = tasks.add_task("alice", TaskCmd.PROCESS_OBJECTS, '{"n": 32}', TaskStatus.SUBMITTED)
    assert tasks.all_uncompleted_task("alice", "*")[0]["payload"] == '{"n": 32}'
    tasks.update_status(tid, finished)
    assert tasks.all_uncompleted_task("alice", "*") == []
    assert tasks._tasks["alice"][tid]["payload"] is None


def test_all_tasks_sends_no_payload_and_only_the_clients_tasks():
    tasks, _ = _tasks()
    a = tasks.add_task("alice", TaskCmd.PROCESS_OBJECTS, "{}", TaskStatus.SUBMITTED)
    tasks.add_task("bob", TaskCmd.PROCESS_OBJECTS, "{}", TaskStatus.SUBMITTED)
    assert [t["id"] for t in tasks.all_tasks("alice")] == [a]
    assert all("payload" not in t for t in tasks.all_tasks("alice"))
    assert tasks.all_tasks("nobody") == []


def test_tasks_overridden_at_start_leave_the_view():
    """An Aborted task superseded by a newer Completed one of the same request."""
    t1, t2 = datetime(2026, 12, 1, tzinfo=timezone.utc), datetime(2026, 12, 2, tzinfo=timezone.utc)
    tasks, _ = _tasks([
        (1, "alice", TaskCmd.RECOMPUTE, '""', TaskStatus.ABORTED, t1, t1),
        (2, "alice", TaskCmd.RECOMPUTE, '""', TaskStatus.COMPLETED, t2, t2),
    ])
    assert _ids(tasks.all_uncompleted_task("alice", TaskCmd.ALL)) == [(1, "Aborted")]
    tasks.list_incomplete_tasks(mark_override=True)
    assert tasks.all_uncompleted_task("alice", TaskCmd.ALL) == []
    assert _ids(tasks.all_tasks("alice")) == [(1, "Overridden"), (2, "Completed")]


def test_status_reply_carries_every_task_of_the_client():
    """STATUS (MessageQueue._get_status_payload) sends ``tasks``: the
    client's tasks whatever their status, Completed included."""
    import json
    from types import SimpleNamespace

    from umrs.core.MessageQueue import MessageQueue

    tasks, _ = _tasks()
    done = tasks.add_task("alice", TaskCmd.PROCESS_OBJECTS, "{}", TaskStatus.SUBMITTED)
    tasks.update_status(done, TaskStatus.COMPLETED)
    running = tasks.add_task("alice", TaskCmd.PROCESS_OBJECTS, "{}", TaskStatus.SUBMITTED)
    tasks.update_status(running, TaskStatus.RUNNING)

    mq = MessageQueue.__new__(MessageQueue)  # only the STATUS payload is used
    mq.status_store = {"alice": {"PROCESS_OBJECTS": {"summary": "idle"}}}
    mq.task_manager = SimpleNamespace(tasks_status=tasks, active_threads=None)
    reply = json.loads(mq._get_status_payload("alice", TaskCmd.ALL))
    assert _ids(reply["tasks"]) == [(done, "Completed"), (running, "Running")]
    assert _ids(reply["uncompleted_key_list"]) == [(running, "Running")]

    # The CLI sends the key in lowercase: the status key and the task filter
    # are the command, in uppercase.
    reply = json.loads(mq._get_status_payload("alice", "process_objects"))
    assert reply["summary"] == {"summary": "idle"}
    assert _ids(reply["uncompleted_key_list"]) == [(running, "Running")]


def test_task_counts_follow_every_write():
    old = datetime(2026, 12, 1, tzinfo=timezone.utc)
    tasks, table = _tasks([
        (1, "alice", TaskCmd.PROCESS_OBJECTS, "{}", TaskStatus.ABORTED, old, old),
        (2, "alice", TaskCmd.PROCESS_OBJECTS, "{}", TaskStatus.COMPLETED, old, old),
    ])
    assert tasks.task_counts() == {"alice": {"PROCESS_OBJECTS": {"Aborted": 1, "Completed": 1}}}

    tid = tasks.add_task("alice", TaskCmd.PROCESS_OBJECTS, "{}", TaskStatus.SUBMITTED)
    tasks.update_status(tid, TaskStatus.LAUNCHED)
    assert tasks.task_counts()["alice"]["PROCESS_OBJECTS"] == {
        "Aborted": 1, "Completed": 1, "Launched": 1,
    }
    tasks.update_status(tid, TaskStatus.RUNNING)
    tasks.update_status(tid, TaskStatus.COMPLETED)
    assert tasks.task_counts()["alice"]["PROCESS_OBJECTS"] == {"Aborted": 1, "Completed": 2}

    before = table.sql_count
    counts = tasks.task_counts()
    counts["alice"]["PROCESS_OBJECTS"]["Completed"] = 99  # a copy: the view is untouched
    assert tasks.task_counts()["alice"]["PROCESS_OBJECTS"]["Completed"] == 2
    assert table.sql_count == before  # no SQL


def test_status_all_reply_copies_the_task_counts():
    import json
    from types import SimpleNamespace

    from umrs.core.MessageQueue import MessageQueue

    tasks, _ = _tasks()
    tid = tasks.add_task("alice", TaskCmd.PROCESS_OBJECTS, "{}", TaskStatus.SUBMITTED)
    tasks.update_status(tid, TaskStatus.RUNNING)

    mq = MessageQueue.__new__(MessageQueue)  # only the STATUS_ALL payload is used
    mq.status_store = {}
    mq.task_manager = SimpleNamespace(tasks_status=tasks)
    reply = json.loads(mq._build_status_all_payload())
    assert reply["clients"]["alice"]["task_counts"] == {"PROCESS_OBJECTS": {"Running": 1}}
    assert reply["clients"]["alice"]["run_task_counts"] == {"PROCESS_OBJECTS": {"Running": 1}}
    assert _ids(reply["clients"]["alice"]["uncompleted_key_list"]) == [(tid, "Running")]


def test_run_counters_hold_only_the_tasks_created_since_start():
    old = datetime(2026, 12, 1, tzinfo=timezone.utc)
    tasks, _ = _tasks([
        (1, "alice", TaskCmd.PROCESS_OBJECTS, "{}", TaskStatus.ABORTED, old, old),
    ])
    assert tasks.task_counts(run_only=True) == {}
    tid = tasks.add_task("alice", TaskCmd.PROCESS_OBJECTS, "{}", TaskStatus.SUBMITTED)
    tasks.update_status(tid, TaskStatus.RUNNING)
    tasks.update_status(1, TaskStatus.ERROR)  # an old task: not this run's
    assert tasks.task_counts(run_only=True) == {"alice": {"PROCESS_OBJECTS": {"Running": 1}}}
    tasks.update_status(tid, TaskStatus.COMPLETED)
    assert tasks.task_counts(run_only=True) == {"alice": {"PROCESS_OBJECTS": {"Completed": 1}}}
    assert tasks.task_counts()["alice"]["PROCESS_OBJECTS"] == {"Error": 1, "Completed": 1}


def test_start_aborts_running_tasks_and_keeps_aborted_and_error_ones():
    old = datetime(2026, 12, 1, tzinfo=timezone.utc)
    tasks, table = _tasks([
        (1, "alice", TaskCmd.PROCESS_OBJECTS, "{}", TaskStatus.RUNNING, old, old),
        (2, "alice", TaskCmd.PROCESS_OBJECTS, "{}", TaskStatus.ABORTED, old, old),
        (3, "alice", TaskCmd.PROCESS_OBJECTS, "{}", TaskStatus.COMPLETED, old, old),
        (4, "alice", TaskCmd.PROCESS_OBJECTS, "{}", TaskStatus.ERROR, old, old),
    ])
    assert [table.rows[i][4] for i in (1, 2, 3, 4)] == ["Aborted", "Aborted", "Completed", "Error"]
    assert table.rows[1][6] > old  # stopped by this restart
    assert table.rows[2][6] == old  # already Aborted: its date is kept
    assert table.rows[3][6] == old
    assert table.rows[4][6] == old  # Error: its status and date are kept
