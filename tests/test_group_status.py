"""Per-client statuses of a group job (_GroupStatus): Running when a client's
objects enter a forward pass, Completed/Error once they are all stored."""

from umrs.core.TaskCmdStatus import TaskStatus
from umrs.server.processing import _GroupStatus

R, C, E = TaskStatus.RUNNING, TaskStatus.COMPLETED, TaskStatus.ERROR


class _Buckets:
    def __init__(self):
        self.updated = []

    def update_num_objects(self, path):
        self.updated.append(path)


def _setup(client_sets, clients):
    seen = {cid: [] for cid in clients}
    callbacks = {cid: seen[cid].append for cid in clients}
    items = [{"path_to_bucket": f"b{i}"} for i in range(len(client_sets))]
    buckets = _Buckets()
    return _GroupStatus(items, client_sets, callbacks, buckets), seen, buckets


def test_nothing_is_sent_before_a_client_starts():
    status, seen, _ = _setup([{"alice"}, {"bob"}], ["alice", "bob"])
    status.bucket_started(0)
    assert seen == {"alice": [R], "bob": []}
    status.bucket_done(0, True)
    assert seen == {"alice": [R, C], "bob": []}
    status.bucket_started(1)
    status.bucket_done(1, True)
    status.finish([True, True])
    assert seen == {"alice": [R, C], "bob": [R, C]}


def test_a_client_on_two_buckets_completes_with_the_last_one():
    status, seen, buckets = _setup([{"alice"}, {"alice"}], ["alice"])
    status.bucket_started(0)
    status.bucket_done(0, True)
    status.bucket_started(1)
    assert seen["alice"] == [R]
    status.bucket_done(1, True)
    assert seen["alice"] == [R, C]
    assert buckets.updated == ["b0", "b1"]


def test_a_failed_bucket_gives_error():
    status, seen, _ = _setup([{"alice"}, {"alice", "bob"}], ["alice", "bob"])
    for idx, ok in ((0, True), (1, False)):
        status.bucket_started(idx)
        status.bucket_done(idx, ok)
    status.finish([True, False])
    assert seen == {"alice": [R, E], "bob": [R, E]}


def test_a_bucket_purged_meanwhile_does_not_stop_the_job():
    status, seen, buckets = _setup([{"alice"}, {"bob"}], ["alice", "bob"])

    def _gone(path):
        raise KeyError(path)

    buckets.update_num_objects = _gone
    status.finish([True, True])
    assert seen == {"alice": [R, C], "bob": [R, C]}


def test_finish_closes_what_the_callbacks_did_not():
    """A backend without callbacks, or a client without buckets."""
    status, seen, buckets = _setup([{"alice"}], ["alice", "carol"])
    status.finish([True])
    assert seen == {"alice": [R, C], "carol": [R, C]}
    assert buckets.updated == ["b0"]


def test_each_bucket_status_follows_its_slices():
    moves = []
    items = [{"path_to_bucket": "b0"}, {"path_to_bucket": "b1"}]
    status = _GroupStatus(
        items, [{"alice"}, {"bob"}], {"alice": print, "bob": print}, _Buckets(),
        set_work_status=lambda path, st: moves.append((path, st)),
    )
    status.bucket_started(0)
    status.bucket_done(0, True)
    status.bucket_started(1)
    status.bucket_done(1, False)
    assert moves == [("b0", "Running"), ("b0", "Done"), ("b1", "Running"), ("b1", "Error")]
