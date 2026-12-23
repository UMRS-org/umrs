"""Per-bucket STATUS of a PROCESS_OBJECTS job: one job serves many clients,
hence each bucket (work) carries its own status, and a client's STATUS is
that of its own buckets, not the job's."""

import threading

import pytest
from umrs.core.ephemeral_store import EphemeralStore
from umrs.core.UMRSThreads import ThreadStatus, UMRSThreads
from umrs.shared.pretty_print import pretty_print_thread_status

KEY = "PROCESS_OBJECTS"
OWNERS = {"a": "alice", "b": "bob"}


class _Cfg:
    def get(self, path, fields=None):  # noqa: ARG002
        return OWNERS[path], "tbl", "image", "db"


@pytest.fixture
def threads():
    t = UMRSThreads(EphemeralStore(size_limit=1 << 20), EphemeralStore(size_limit=1 << 20))
    yield t
    t.close()


def _client(threads, user):
    """(status, [work statuses]) of the client's last entry in its STATUS."""
    data = threads.status_store[user][KEY]["data"]
    return data[-1]["status"], [w.get("status") for w in data[-1]["work"]]


def _thread_dict(threads):
    return {k: threads.thread_dict[k] for k in list(threads.thread_dict.iterkeys())}


def test_each_client_follows_its_own_bucket(threads):
    threads.update_thread_dict(_Cfg(), {"a": 2, "b": 3}, KEY, work_status=ThreadStatus.PENDING)
    assert _client(threads, "alice") == ("Pending", ["Pending"])

    threads.set_work_status("a", ThreadStatus.RUNNING, KEY)
    assert _client(threads, "alice") == ("Running", ["Running"])
    assert _client(threads, "bob") == ("Pending", ["Pending"])

    threads.set_work_status("a", ThreadStatus.DONE, KEY)
    threads.set_work_status("b", ThreadStatus.RUNNING, KEY)
    assert _client(threads, "alice") == ("Done", ["Done"])
    assert _client(threads, "bob") == ("Running", ["Running"])


def test_a_bucket_left_unfinished_ends_in_error(threads):
    threads.update_thread_dict(_Cfg(), {"a": 2, "b": 3}, KEY, work_status=ThreadStatus.PENDING)
    threads.set_work_status("a", ThreadStatus.DONE, KEY)
    threads.update_status_to_done()
    threads.record_status_for_users_by_key(["alice", "bob"], KEY)
    assert _client(threads, "alice") == ("Done", ["Done"])
    assert _client(threads, "bob") == ("Error", ["Error"])


def test_the_table_shows_each_buckets_status(threads):
    threads.update_thread_dict(_Cfg(), {"a": 2, "b": 3}, KEY, work_status=ThreadStatus.PENDING)
    threads.set_work_status("a", ThreadStatus.RUNNING, KEY)
    table = pretty_print_thread_status(
        _thread_dict(threads), running_only=False, print_output=False
    )
    row_a = next(line for line in table.splitlines() if " alice " in line)
    row_b = next(line for line in table.splitlines() if " bob " in line)
    assert "Running" in row_a and "Pending" in row_b
    running = pretty_print_thread_status(
        _thread_dict(threads), running_only=True, print_output=False
    )
    assert " alice " in running and " bob " not in running


def test_works_without_their_own_status_keep_the_entry_status(threads):
    """Other commands (one request, one thread): unchanged."""
    def register():
        threads.update_thread_dict(_Cfg(), {"a": 1}, KEY)

    worker = threading.Thread(target=register)
    worker.start()
    worker.join()
    assert _client(threads, "alice") == ("Running", [None])


def test_an_older_view_is_never_stored_last(threads, monkeypatch):
    """A writer that computed its view before the bucket was Done stored it
    after the Done one: STATUS then said Running until the user's next job."""
    threads.update_thread_dict(_Cfg(), {"a": 1}, KEY, "job", work_status=ThreadStatus.RUNNING)
    has_view, store_it = threading.Event(), threading.Event()
    to_json = threads._json_safe_thread_status

    def _slow(view):
        if threading.current_thread().name == "slow":
            has_view.set()
            store_it.wait(5)
        return to_json(view)

    def _finish():
        with threads.lock:
            entry = threads.thread_dict["job"]
            entry["work"][0]["status"] = ThreadStatus.DONE
            threads.thread_dict["job"] = entry
        threads.record_status_for_users_by_key(["alice"], KEY)

    monkeypatch.setattr(threads, "_json_safe_thread_status", _slow)
    slow = threading.Thread(
        target=threads.record_status_for_users_by_key, args=(["alice"], KEY), name="slow"
    )
    slow.start()
    assert has_view.wait(5)
    finish = threading.Thread(target=_finish)
    finish.start()
    finish.join(0.5)  # the old code stored Done here, then the older view over it
    store_it.set()
    slow.join(5)
    finish.join(5)
    assert _client(threads, "alice") == ("Done", ["Done"])
