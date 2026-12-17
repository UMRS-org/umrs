"""``POST /umrs/buckets/{bucket}/ready``: PROCESS_OBJECTS over HTTPS, with the
same dispatch as over ZeroMQ, and an optional size check before any task."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest
from botocore.exceptions import ClientError
from pipeline_http_fakes import IMAGES, OWNER, bucket_entry, client, make_pipeline
from umrs.api import buckets as buckets_api
from umrs.core.MessageQueue import MAX_PROCESS_OBJECTS
from umrs.server.commands import process_objects
from umrs.server.commands.process_objects import ProcessObjectsBatchHandler

CODE = "x-platform-error-code"
SHA = "a" * 64
TIMEOUT = 5


class Store:
    """``head_object`` for ``{key: size}``; counts the HEADs in flight."""

    def __init__(self, sizes):
        self.sizes = sizes
        self.heads: list[str] = []
        self.threads: set[str] = set()
        self.error: Exception | None = None

    def head_object(self, Bucket, Key):  # noqa: N803 — boto3 signature
        assert Bucket == IMAGES
        self.heads.append(Key)
        self.threads.add(threading.current_thread().name)
        if self.error is not None:
            raise self.error
        if Key not in self.sizes:
            raise ClientError({"Error": {"Code": "404"}}, "HeadObject")
        return {"ETag": '"e"', "ContentLength": self.sizes[Key]}


@pytest.fixture
def store():
    return Store({"a/1.png": 10, "a/2.png": 20})


@pytest.fixture
def pipeline(monkeypatch, store):
    stack = make_pipeline(
        monkeypatch, {IMAGES: bucket_entry(IMAGES, num_objects=7, s3_connection=store)}
    )
    yield stack
    stack.backend.release.set()
    stack.threads.close()


def _post(objects, bucket=IMAGES, user=OWNER):
    return client(user).post(f"/umrs/buckets/{bucket}/ready", json={"objects": objects})


def _keys(*keys):
    return [{"key": key} for key in keys]


def _status():
    return client().get(f"/umrs/buckets/{IMAGES}/status").json()


def _refused(response, pipeline, http_status, code):
    assert response.status_code == http_status, response.text
    assert response.headers[CODE] == code
    assert pipeline.tasks.rows == []
    return response.json()["detail"]


# -- the request runs ----------------------------------------------------------


def _run_over_zmq(pipeline, uris):
    """The same objects through the ZeroMQ handler and its data queue."""
    queue = SimpleNamespace(wait_for_s3_events=lambda _count, timeout_s: uris)  # noqa: ARG005
    ctx = SimpleNamespace(
        task_manager=pipeline.ctx.task_manager,
        control_mq=SimpleNamespace(client_dictionary={OWNER: {"data_queue": queue}}),
        buckets_cfg=pipeline.cfg,
        device="cpu",
        embedding_backend=pipeline.backend,
    )
    ProcessObjectsBatchHandler().execute([(OWNER, len(uris))], ctx)


def test_an_accepted_request_answers_with_its_task(pipeline):
    response = _post(_keys("a/1.png", "a/2.png"))
    assert response.status_code == 202, response.text
    assert response.json() == {
        "task_id": 1,
        "bucket": IMAGES,
        "accepted": 2,
        "sizes_checked": 0,
        "sha256_verified": False,
        "status": "Submitted",
    }
    task = pipeline.tasks.rows[0]
    assert (task["cmd"], task["payload"]) == ("PROCESS_OBJECTS", (OWNER, 2))


def test_https_and_zeromq_run_the_same_job(pipeline):
    pipeline.backend.release.set()
    _post(_keys("a/1.png", "a/2.png"))
    assert pipeline.tasks.finished.wait(TIMEOUT)
    pipeline.tasks.finished.clear()
    _run_over_zmq(pipeline, [f"s3://{IMAGES}/a/1.png", f"s3://{IMAGES}/a/2.png"])
    assert pipeline.tasks.finished.wait(TIMEOUT)

    over_https, over_zmq = pipeline.backend.jobs
    assert over_https == over_zmq
    assert over_https[0]["s3_keys"] == ["a/1.png", "a/2.png"]
    https_task, zmq_task = pipeline.tasks.rows
    assert https_task == zmq_task
    assert https_task["statuses"][-1] == "Completed"


def test_status_shows_the_request_as_soon_as_it_is_accepted(pipeline, monkeypatch):
    """The pre-filter reads the database first: until it is done the bucket
    must not show the Done of its earlier work."""
    dispatch, go_on = process_objects._dispatch_entries, threading.Event()

    def _slow(*args):
        assert go_on.wait(TIMEOUT)
        dispatch(*args)

    monkeypatch.setattr(process_objects, "_dispatch_entries", _slow)
    assert _status()["status"] == "Done"
    assert _post(_keys("a/1.png", "a/2.png")).status_code == 202
    body = _status()
    assert (body["status"], body["submitted"], body["waiting"]) == ("Queued", 2, 2)

    go_on.set()
    assert pipeline.backend.started.acquire(timeout=TIMEOUT)
    pipeline.backend.release.set()
    pipeline.threads.waitall()
    assert pipeline.tasks.finished.wait(TIMEOUT)
    _join_dispatch_threads()
    body = _status()
    assert (body["status"], body["submitted"], body["status_source"]) == ("Done", 0, "live")


def _join_dispatch_threads():
    for thread in threading.enumerate():
        if thread.name == "process-objects-list":
            thread.join(TIMEOUT)


def test_a_failed_dispatch_ends_the_task_in_error(pipeline, monkeypatch):
    def _broken(*_args):
        raise ValueError("boom")

    monkeypatch.setattr(process_objects, "_dispatch_entries", _broken)
    assert _post(_keys("a/1.png")).status_code == 202
    assert pipeline.tasks.finished.wait(TIMEOUT)
    _join_dispatch_threads()
    assert pipeline.tasks.rows[0]["statuses"] == ["Submitted", "Error"]
    assert _status()["submitted"] == 0


def test_a_status_failure_does_not_stop_the_request(pipeline, monkeypatch):
    def _broken(*_args):
        raise RuntimeError("status store down")

    monkeypatch.setattr(process_objects, "_dispatch_entries", lambda *_args: None)
    monkeypatch.setattr(pipeline.threads, "register_queued_work", _broken)
    assert _post(_keys("a/1.png")).status_code == 202


def test_a_task_that_cannot_be_recorded_is_503(pipeline, monkeypatch):
    def _broken(*_args):
        raise RuntimeError("database down")

    monkeypatch.setattr(pipeline.tasks, "create_task", _broken)
    _refused(_post(_keys("a/1.png")), pipeline, 503, "files.pipeline_unavailable")


def test_no_thread_left_closes_the_task(pipeline, monkeypatch):
    class _NoThread:
        def __init__(self, **_kwargs):
            pass

        def start(self):
            raise RuntimeError("can't start new thread")

    monkeypatch.setattr(process_objects, "threading", SimpleNamespace(Thread=_NoThread))
    assert _post(_keys("a/1.png")).status_code == 503
    assert pipeline.tasks.rows[0]["statuses"] == ["Submitted", "Error"]
    assert _status()["submitted"] == 0


# -- sizes ---------------------------------------------------------------------


def test_declared_sizes_are_checked_and_the_rest_is_not(pipeline, store):
    objects = [{"key": "a/1.png", "size": 10, "sha256": SHA}, {"key": "a/other.png"}]
    response = _post(objects)
    assert response.status_code == 202, response.text
    body = response.json()
    assert (body["accepted"], body["sizes_checked"]) == (2, 1)
    assert body["sha256_verified"] is False
    assert store.heads == ["a/1.png"]


def test_a_wrong_size_or_a_missing_object_refuses_the_whole_request(pipeline):
    objects = [
        {"key": "a/1.png", "size": 10},
        {"key": "a/2.png", "size": 21},
        {"key": "a/gone.png", "size": 0},
    ]
    detail = _refused(_post(objects), pipeline, 409, "files.object_mismatch")
    assert "2 of 3 objects" in detail
    assert "'a/2.png' has 20 bytes, not 21" in detail
    assert "'a/gone.png' is missing" in detail
    assert "a/1.png" not in detail


def test_a_refusal_names_at_most_twenty_keys(pipeline):
    objects = [{"key": f"gone{i:02d}", "size": 1} for i in range(25)]
    detail = _refused(_post(objects), pipeline, 409, "files.object_mismatch")
    assert detail.count("is missing") == 20
    assert detail.endswith("; and 5 more")


def test_a_store_that_does_not_answer_is_not_a_missing_object(pipeline, store):
    store.error = ClientError({"Error": {"Code": "503"}}, "HeadObject")
    objects = [{"key": f"k{i}", "size": 1} for i in range(500)]
    _refused(_post(objects), pipeline, 500, "files.bucket_unreachable")
    assert len(store.heads) <= 11  # the first failure stops the rest


def test_sizes_are_read_by_a_bounded_number_of_threads(pipeline, store):
    store.sizes = {f"k{i}": i for i in range(200)}
    assert _post([{"key": k, "size": n} for k, n in store.sizes.items()]).status_code == 202
    assert len(store.heads) == 200
    assert len(store.threads) <= 10


# -- refusals before any task --------------------------------------------------


@pytest.mark.parametrize("bucket", ["alice.proj.made-by-api", f"{IMAGES}-output"])
def test_a_bucket_without_pipeline_settings_is_409(pipeline, bucket):
    pipeline.personal.owners["alice.proj.made-by-api"] = OWNER
    _refused(_post(_keys("k"), bucket), pipeline, 409, "files.pipeline_not_configured")


def test_another_users_bucket_is_not_found(pipeline):
    _refused(_post(_keys("k"), user="bob"), pipeline, 404, "files.not_found")


@pytest.mark.parametrize(
    ("objects", "code"),
    [
        ([], "files.object_list_invalid"),
        (_keys("k", "k"), "files.object_list_invalid"),
        (_keys("/k"), "files.object_list_invalid"),
        (_keys("k "), "files.object_list_invalid"),
        (_keys("a/../b"), "files.traversal"),
        (_keys(""), "files.traversal"),
        (_keys(*(f"k{i}" for i in range(MAX_PROCESS_OBJECTS + 1))), "files.object_list_invalid"),
        (
            [{"key": "k", "size": 1}, *_keys(*(f"k{i}" for i in range(1000)))],
            "files.object_list_invalid",
        ),
    ],
    ids=["empty", "twice", "slash", "space", "traversal", "no-key", "long", "long-with-size"],
)
def test_a_bad_list_is_refused(pipeline, store, objects, code):
    _refused(_post(objects), pipeline, 400, code)
    assert store.heads == []


@pytest.mark.parametrize(
    "obj",
    [
        {"key": "k", "sise": 3},
        {"key": "k", "size": -1},
        {"key": "k", "sha256": "md5?"},
        {"key": "k" * 1025},
    ],
    ids=["unknown-field", "negative", "not-a-hash", "long-key"],
)
def test_a_bad_object_is_refused(pipeline, obj):
    assert _post([obj]).status_code == 422
    assert pipeline.tasks.rows == []


def test_a_server_without_a_pipeline_answers_503(pipeline, monkeypatch):
    monkeypatch.setattr(buckets_api, "_pipeline_ctx", None)
    _refused(_post(_keys("k")), pipeline, 503, "files.pipeline_unavailable")


@pytest.mark.parametrize("mode", ["mvp", "strict"])
def test_a_call_without_identity_is_refused(pipeline, monkeypatch, mode):
    monkeypatch.setenv("UMRS_AUTH_MODE", mode)
    assert _post(_keys("k"), user=None).status_code == 401
    assert pipeline.tasks.rows == []
