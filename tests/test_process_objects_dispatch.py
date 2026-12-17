"""PROCESS_OBJECTS and the ModelBatchDispatcher: STATUS of queued and merged
groups, and the overload path of the direct (``UMRS_MODEL_DISPATCHER=0``) lane.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest
from umrs.core.ephemeral_store import EphemeralStore
from umrs.core.TaskCmdStatus import TaskStatus
from umrs.core.thread_pool import ServerOverloadedError
from umrs.core.UMRSThreads import ThreadStatus, UMRSThreads
from umrs.server import processing
from umrs.server.commands import process_objects
from umrs.shared.buckets import BucketsCfg, ServerBucketEntry

_KEY = "PROCESS_OBJECTS"
TIMEOUT = 5.0


class _Model:
    model_name = "clip"
    type = None
    return_type = "embedding"


class _Backend:
    """Records the items of each job; a job waits for ``release``."""

    def __init__(self):
        self.jobs: list[list[dict]] = []
        self.started = threading.Semaphore(0)
        self.release = threading.Event()

    def compute_and_store_batch(self, items, on_bucket_start=None, on_bucket_done=None):
        self.jobs.append([dict(item) for item in items])
        for bucket in range(len(items)):  # as the real backend: Running at its forward pass
            on_bucket_start(bucket)
        self.started.release()
        assert self.release.wait(TIMEOUT)
        for bucket in range(len(items)):
            on_bucket_done(bucket, True)
        return [True] * len(items)


@pytest.fixture
def stack(monkeypatch):
    monkeypatch.setenv("UMRS_SERVICE_LIFECYCLE", "manual")
    monkeypatch.delenv("UMRS_MODEL_DISPATCHER", raising=False)
    monkeypatch.setattr(processing, "_client_may_use", lambda _b, _c: True)
    cfg = BucketsCfg()
    for bucket in ("a", "b"):
        cfg.store(
            bucket,
            ServerBucketEntry(
                bucket_alias=bucket,
                s3_username="alice",
                sql_username="alice",
                data_base=None,
                db_name="db",
                table_name=f"tbl_{bucket}",
                model=_Model(),
                store_embeddings_flag=True,
                modality_name="image",
                task="embedding",
                s3_connection=None,
                metadata={},
                xp_name="xp",
                num_objects=0,
                return_type="embedding",
            ),
        )
    monkeypatch.setattr(cfg, "update_num_objects", lambda _bucket: None)
    threads = UMRSThreads(
        EphemeralStore(size_limit=10 * 1024 * 1024),
        EphemeralStore(size_limit=10 * 1024 * 1024),
    )
    backend = _Backend()
    stack = SimpleNamespace(threads=threads, backend=backend, cfg=cfg, statuses=[])
    yield stack
    backend.release.set()
    threads.close()


def _launch(stack, bucket, keys, skipped=None):
    stack.threads.launch_s3_threads_batch(
        [("alice", [f"s3://{bucket}/{key}" for key in keys])],
        stack.cfg,
        "cpu",
        stack.backend,
        _KEY,
        client_callbacks={"alice": stack.statuses.append},
        skipped_indexed=skipped,
    )


def _status(stack):
    """``[(status, bucket, nb_objects)]`` as STATUS reports it to alice."""
    data = stack.threads.status_store["alice"][_KEY]["data"]
    return sorted(
        (info["status"], work["bucket"], work["nb_objects"])
        for info in data
        for work in info["work"]
    )


def _skipped(stack):
    """``{bucket: nb_skipped_indexed}`` as STATUS reports it to alice."""
    data = stack.threads.status_store["alice"][_KEY]["data"]
    works = [work for info in data for work in info["work"]]
    return {w["bucket"]: w["nb_skipped_indexed"] for w in works if "nb_skipped_indexed" in w}


def test_a_group_waiting_in_the_dispatcher_is_queued_in_status(stack):
    _launch(stack, "a", ["k0"])
    assert stack.backend.started.acquire(timeout=TIMEOUT)  # job 1 holds the local slot
    _launch(stack, "b", ["k0", "k1"])

    # No job for bucket b yet: without a Queued entry STATUS showed no work
    # for it, which download_results reads as "nothing in progress".
    assert _status(stack) == [
        (ThreadStatus.QUEUED, "b", 2),
        (ThreadStatus.RUNNING, "a", 1),
    ]

    stack.backend.release.set()
    stack.threads.waitall()
    assert _status(stack) == [(ThreadStatus.DONE, "a", 1), (ThreadStatus.DONE, "b", 2)]
    assert all("_queued_key" not in item for job in stack.backend.jobs for item in job)


def test_merged_requests_for_one_bucket_add_up_in_status(stack):
    _launch(stack, "a", ["k0"])
    assert stack.backend.started.acquire(timeout=TIMEOUT)
    # Two more requests for bucket b while job 1 runs: merged into one job.
    _launch(stack, "b", ["k1", "k2"], skipped={"b": 1})
    _launch(stack, "b", ["k3", "k4", "k5"], skipped={"b": 2})
    assert _status(stack)[:2] == [(ThreadStatus.QUEUED, "b", 3), (ThreadStatus.QUEUED, "b", 5)]

    stack.backend.release.set()
    stack.threads.waitall()

    assert [len(job) for job in stack.backend.jobs] == [1, 2]
    # 2+1 and 3+2 submitted objects: 8, not the 5 of the last request.
    assert _status(stack) == [(ThreadStatus.DONE, "a", 1), (ThreadStatus.DONE, "b", 8)]
    assert _skipped(stack) == {"b": 3}


def test_failed_submission_ends_the_queued_entry_in_error(stack, monkeypatch):
    def refuse(*_args, **_kwargs):
        raise ServerOverloadedError("pool full")

    monkeypatch.setattr(stack.threads.pool, "submit", refuse)
    _launch(stack, "a", ["k0"])
    assert stack.threads.model_dispatcher.wait_idle(TIMEOUT)
    for _ in range(100):  # the Error callback follows the release of the slot
        if TaskStatus.ERROR in stack.statuses:
            break
        threading.Event().wait(0.02)
    assert stack.statuses[-1] == TaskStatus.ERROR
    # Only removed, the entry left STATUS with the bucket's earlier work, a Done.
    assert _status(stack) == [(ThreadStatus.ERROR, "a", 1)]


@pytest.mark.parametrize("error", [ServerOverloadedError("pool full"), RuntimeError("no worker")])
def test_direct_lane_overload_sets_the_clients_to_error(error):
    """UMRS_MODEL_DISPATCHER=0 submits from the batch thread, which may raise."""

    def launch(*_args, **_kwargs):
        raise error

    ctx = SimpleNamespace(
        task_manager=SimpleNamespace(
            active_threads=SimpleNamespace(launch_s3_threads_batch=launch)
        ),
        buckets_cfg=None,
        device="cpu",
        embedding_backend=None,
    )
    statuses: dict[str, list] = {"alice": [], "bob": []}
    callbacks = {cid: seen.append for cid, seen in statuses.items()}

    process_objects._launch_batch_threads(
        ctx, [("alice", ["s3://a/k0"]), ("bob", ["s3://b/k0"])], callbacks
    )

    assert statuses == {"alice": [TaskStatus.ERROR], "bob": [TaskStatus.ERROR]}
