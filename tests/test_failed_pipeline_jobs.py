"""A PROCESS_OBJECTS, UPDATE or RECOMPUTE job that fails, in part or whole:
every task and every bucket status ends, in Error where something was lost, and
the users merged into the same job are not affected."""

from __future__ import annotations

import io
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import boto3
import pytest
from botocore.config import Config
from botocore.exceptions import ClientError, EndpointConnectionError
from PIL import Image
from umrs.core.ephemeral_store import EphemeralStore
from umrs.core.thread_pool import PoolConfig, ThreadPoolManager
from umrs.core.UMRSThreads import UMRSThreads
from umrs.inference.embeddings import compute_and_store_embedding_batch
from umrs.server import maintenance, processing, rivault_launcher
from umrs.shared.buckets import BucketsCfg, ServerBucketEntry
from umrs.shared.storage.s3 import is_store_failure

KEY = "PROCESS_OBJECTS"
TIMEOUT = 5.0


class _S3:
    """``get_object`` for the given keys; everything else is missing."""

    def __init__(self, *keys):
        self.keys = keys
        self.listed = keys
        self.bodies: dict[str, bytes] = {}
        self.asked: list[str] = []
        self.error: Exception | None = None
        self.list_error: Exception | None = None
        self.exceptions = SimpleNamespace(NoSuchBucket=KeyError)

    def list_objects_v2(self, **_kwargs):
        if self.list_error is not None:
            raise self.list_error
        return {"Contents": [{"Key": k, "ETag": '"e"', "Size": 1} for k in self.listed]}

    def get_object(self, Bucket, Key):  # noqa: N803 — boto3 signature
        self.asked.append(Key)
        if self.error is not None:
            raise self.error
        if Key not in self.keys:
            raise ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject")
        body = self.bodies.get(Key, f"{Bucket}/{Key}".encode())
        return {"ETag": '"e"', "ContentLength": len(body), "Body": io.BytesIO(body)}


class _Model:
    model_name = "text-model"
    return_type = "embedding"

    def __init__(self, kind=None):
        self.type = kind
        self.model: dict = {}
        self.error: Exception | None = None

    def compute_embeddings(self, objects):
        if self.error is not None:
            raise self.error
        for obj in objects:
            if isinstance(obj, Image.Image):
                obj.convert("RGB")  # as the image models do
        return [[1.0] for _ in objects]


class _Backend:
    """The real batch code with a list for a database. The first job waits for
    ``go``, so the requests sent meanwhile are merged into the second one."""

    def __init__(self):
        self.go = threading.Event()
        self.jobs: list[list[str]] = []
        self.stored: list[str] = []

    def compute_and_store_batch(self, items, on_bucket_start=None, on_bucket_done=None):
        self.jobs.append([item["path_to_bucket"] for item in items])
        assert self.go.wait(TIMEOUT)
        return compute_and_store_embedding_batch(
            items,
            store_fn=self._store,
            on_bucket_start=on_bucket_start,
            on_bucket_done=on_bucket_done,
        )

    def _store(self, _db, _embeddings, _table, bucket, keys, *_args, **_kwargs):
        self.stored += [f"{bucket}/{key}" for key in keys]


def _entry(user, s3, model, store_embeddings=True):
    return ServerBucketEntry(
        bucket_alias="b",
        s3_username=user,
        sql_username=user,
        data_base=None,
        db_name="db",
        table_name="t",
        model=model,
        store_embeddings_flag=store_embeddings,
        modality_name="text",
        task="embedding",
        s3_connection=s3,
        metadata={},
        xp_name="xp",
        num_objects=0,
        return_type="embedding",
    )


@pytest.fixture
def site(monkeypatch):
    monkeypatch.setenv("UMRS_SERVICE_LIFECYCLE", "manual")
    monkeypatch.delenv("UMRS_MODEL_DISPATCHER", raising=False)
    monkeypatch.setattr(processing, "_client_may_use", lambda _b, _c: True)
    model, cfg = _Model(), BucketsCfg()
    stores = {"alice": _S3("k1", "k2"), "bob": _S3("k1", "k2")}
    for user, s3 in stores.items():
        cfg.store(user, _entry(user, s3, model))
    monkeypatch.setattr(cfg, "update_num_objects", lambda _bucket: None)
    threads = UMRSThreads(
        EphemeralStore(size_limit=1 << 20),
        EphemeralStore(size_limit=1 << 20),
        pool=ThreadPoolManager(PoolConfig(max_workers=4)),
    )
    site = SimpleNamespace(
        threads=threads, cfg=cfg, model=model, stores=stores, backend=_Backend(), tasks=[]
    )
    yield site
    site.backend.go.set()
    threads.close()


def _send(site, user, *keys) -> list[str]:
    """One PROCESS_OBJECTS request of *user* on their bucket; its statuses."""
    statuses: list[str] = []
    site.threads.launch_s3_threads_batch(
        [(user, [f"s3://{user}/{key}" for key in keys])],
        site.cfg,
        "cpu",
        site.backend,
        KEY,
        client_callbacks={user: statuses.append},
    )
    return statuses


def _finish(site):
    """Let the jobs run to their end, whatever it is."""
    site.backend.go.set()
    assert site.threads.model_dispatcher.wait_idle(TIMEOUT)


def _works(site, user) -> list[str]:
    data = site.threads.status_store[user][KEY]["data"]
    return [work["status"] for entry in data for work in entry["work"]]


def _first_job_started(site) -> None:
    """Wait until the first job holds the model (it then waits for ``go``),
    so every request sent after this is merged into the second job."""
    for _ in range(500):
        if site.backend.jobs:
            break
        threading.Event().wait(0.01)


def _merged(site, alice_keys, bob_keys=("k1",)):
    """Requests of alice and bob merged into one job behind a first one."""
    _send(site, "bob", "k2")
    _first_job_started(site)
    alice, bob = _send(site, "alice", *alice_keys), _send(site, "bob", *bob_keys)
    _finish(site)
    assert site.backend.jobs == [["bob"], ["alice", "bob"]]
    return alice, bob


def test_a_missing_key_does_not_stop_the_other_user_of_the_job(site):
    alice, bob = _merged(site, ["gone", "k1"])
    assert (alice[-1], bob[-1]) == ("Error", "Completed")
    assert (_works(site, "alice"), _works(site, "bob")) == (["Error"], ["Done", "Done"])
    assert site.backend.stored == ["bob/k2", "alice/k1", "bob/k1"]


def _jpeg() -> bytes:
    buffer = io.BytesIO()
    Image.effect_noise((64, 64), 50).convert("RGB").save(buffer, "JPEG")
    return buffer.getvalue()


def test_a_truncated_image_does_not_stop_the_other_user_of_the_job(site):
    """It opens (the header is whole) and fails when its pixels are decoded."""
    for user, s3 in site.stores.items():
        site.cfg.get(user).modality_name = "image"
        s3.bodies = {"k1": _jpeg(), "k2": _jpeg()}
    whole = _jpeg()
    cut = whole[: len(whole) // 2]
    assert Image.open(io.BytesIO(cut)).size == (64, 64)
    site.stores["alice"].bodies["k1"] = cut
    alice, bob = _merged(site, ["k1", "k2"])
    assert (alice[-1], bob[-1]) == ("Error", "Completed")
    assert (_works(site, "alice"), _works(site, "bob")) == (["Error"], ["Done", "Done"])
    assert site.backend.stored == ["bob/k2", "alice/k2", "bob/k1"]


def test_a_request_with_only_missing_keys_ends_in_error(site):
    statuses = _send(site, "alice", "gone")
    _finish(site)
    assert (statuses[-1], _works(site, "alice")) == ("Error", ["Error"])


def _http_error(status, code):
    response = {"Error": {"Code": code}, "ResponseMetadata": {"HTTPStatusCode": status}}
    return ClientError(response, "GetObject")


@pytest.mark.parametrize(
    "error",
    [
        EndpointConnectionError(endpoint_url="http://store"),
        _http_error(502, "502"),  # a proxy's page: no S3 code in it
        _http_error(504, "504"),
        _http_error(503, "SlowDown"),
        _http_error(404, "NoSuchBucket"),
    ],
    ids=["no-connection", "502", "504", "slow-down", "no-bucket"],
)
def test_a_store_that_does_not_answer_is_asked_once_per_bucket(site, monkeypatch, error):
    monkeypatch.setenv("UMRS_INFERENCE_BATCH_SIZE", "2")
    site.stores["alice"].error = error
    alice, bob = _merged(site, [f"k{i}" for i in range(20)])
    assert (alice[-1], bob[-1]) == ("Error", "Completed")
    assert len(site.stores["alice"].asked) == 1


def test_an_invalid_key_concerns_that_key_only(site):
    """``s3://alice/``: the client refuses the empty key and sends nothing."""
    client = boto3.client(
        "s3", region_name="us-east-1", aws_access_key_id="x", aws_secret_access_key="x"
    )
    with pytest.raises(Exception, match="Invalid length for parameter Key") as caught:
        client.get_object(Bucket="alice", Key="")
    assert not is_store_failure(caught.value)

    s3 = site.stores["alice"]
    found = s3.get_object

    def _get_object(Bucket, Key):  # noqa: N803 — boto3 signature
        return found(Bucket, Key) if Key else client.get_object(Bucket=Bucket, Key=Key)

    s3.get_object = _get_object
    alice, bob = _merged(site, ["", "k1"])
    assert (alice[-1], bob[-1]) == ("Error", "Completed")
    assert site.backend.stored == ["bob/k2", "alice/k1", "bob/k1"]


def test_a_job_that_raises_closes_every_task_and_bucket(site):
    site.model.error = RuntimeError("out of memory")
    alice, bob = _merged(site, ["k1"])
    assert (alice[-1], bob[-1]) == ("Error", "Error")
    assert (_works(site, "alice"), _works(site, "bob")) == (["Error"], ["Error", "Error"])
    assert site.cfg.get("alice").reentrant_lock.acquire(blocking=False)


def test_a_failed_job_is_closed_even_when_the_database_is_down(site, monkeypatch):
    def _down(_bucket):
        raise RuntimeError("database down")

    monkeypatch.setattr(site.cfg, "update_num_objects", _down)
    alice, bob = _merged(site, ["k1"])
    assert (alice[-1], bob[-1]) == ("Error", "Error")
    assert (_works(site, "alice"), _works(site, "bob")) == (["Error"], ["Error", "Error"])


def test_one_failed_request_shows_on_the_bucket_of_a_merged_job(site):
    """Two requests for one bucket in one job: the good one does not hide the
    bad one."""
    _send(site, "bob", "k2")
    # Without this wait the first job could start between the two requests
    # below, which then ran in two jobs (seen on CI, 2026-12-24).
    _first_job_started(site)
    bad, good = _send(site, "alice", "gone"), _send(site, "alice", "k1")
    _finish(site)
    assert (bad[-1], good[-1]) == ("Error", "Error")  # one client, one verdict per job
    assert set(_works(site, "alice")) == {"Error"}


def test_a_failed_launch_does_not_stay_pending(site, monkeypatch):
    def _no_node(_model):
        raise RuntimeError("no node")

    site.model.type = "rivault"
    monkeypatch.setattr(rivault_launcher, "launch_rivault_model", _no_node)
    failed = _send(site, "alice", "k1")
    _finish(site)
    assert (failed[-1], _works(site, "alice")) == ("Error", ["Error"])

    monkeypatch.setattr(rivault_launcher, "launch_rivault_model", lambda _model: site.model)
    retried = _send(site, "alice", "k1")
    _finish(site)
    assert (retried[-1], _works(site, "alice")) == ("Completed", ["Error", "Done"])


def test_a_bucket_the_pipeline_does_not_process_ends_its_task(site):
    site.cfg.store("alice", _entry("alice", site.stores["alice"], site.model, False))
    assert _send(site, "alice", "k1")[-1] == "Completed"
    assert site.backend.jobs == []


@pytest.fixture
def cut_body():
    """A real client and a store that cuts the body of the key ``cut``."""

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 — http.server name
            self.send_response(200)
            self.send_header("ETag", '"e"')
            self.send_header("Content-Length", "100" if self.path.endswith("cut") else "4")
            self.end_headers()
            self.wfile.write(b"text")

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield boto3.client(
        "s3",
        endpoint_url=f"http://127.0.0.1:{server.server_port}",
        region_name="us-east-1",
        aws_access_key_id="x",
        aws_secret_access_key="x",
        config=Config(
            retries={"total_max_attempts": 1}, s3={"addressing_style": "path"}, proxies={}
        ),
    )
    server.shutdown()
    server.server_close()


def test_a_cut_body_concerns_that_object_only(site, cut_body):
    site.stores["alice"].get_object = cut_body.get_object
    statuses = _send(site, "alice", "k1", "cut", "k2")
    _finish(site)
    assert (statuses[-1], _works(site, "alice")) == ("Error", ["Error"])
    assert site.backend.stored == ["alice/k1", "alice/k2"]


# -- UPDATE and RECOMPUTE ------------------------------------------------------


@pytest.fixture(params=["UPDATE", "RECOMPUTE"])
def maintain(request, site, monkeypatch):
    """Run the command for a user on the pool: ``(task statuses, stored status)``."""
    monkeypatch.setattr(
        maintenance,
        "check_S3_object_status_in_db",
        lambda _path, objects, *_args: [{"status": "not_found"} for _ in objects],
    )
    site.backend.go.set()

    def _run(user):
        statuses: list[str] = []
        maintenance.handle_maintenance_command(
            site.threads, request.param, user, site.cfg, "cpu", site.backend,
            "", {}, request.param, update_status_callback=statuses.append,
        )  # fmt: skip
        site.threads.waitall()
        return statuses, site.threads.status_store[user or "alice"][request.param]

    return _run


def test_maintenance_without_a_failure_ends_completed(site, maintain):
    statuses, stored = maintain("alice")
    assert statuses[-1] == "Completed"
    assert "error" not in stored and "Error" not in stored["summary"]
    assert stored["data"]["alice"]["status"] == "Done"
    assert site.backend.stored == ["alice/k1", "alice/k2"]


def _unreadable_object(site):
    site.stores["alice"].listed = ("k1", "gone", "k2")
    return ["alice/k1", "alice/k2"]


def _store_fails_after_the_listing(site):
    site.stores["alice"].error = _http_error(503, "503")
    return []


def _store_cannot_be_listed(site):
    site.stores["alice"].list_error = EndpointConnectionError(endpoint_url="http://store")
    return []


def _model_raises(site):
    site.model.error = RuntimeError("out of memory")
    return []


def _launch_fails(site):
    site.model.type = "rivault"
    return []


def test_a_quick_command_keeps_its_stored_outcome(site, maintain, monkeypatch):
    """The launcher registered the command after it had ended."""
    submit = site.threads.pool.submit

    def _ends_at_once(*args, **kwargs):
        future = submit(*args, **kwargs)
        future.result(TIMEOUT)
        return future

    monkeypatch.setattr(site.threads.pool, "submit", _ends_at_once)
    statuses, stored = maintain("alice")
    assert statuses[-1] == "Completed"
    assert stored["data"]["alice"]["nb_objects"] in (2, "0/2")


@pytest.mark.parametrize(
    "break_it",
    [
        _unreadable_object,
        _store_fails_after_the_listing,
        _store_cannot_be_listed,
        _model_raises,
        _launch_fails,
    ],
)
def test_maintenance_that_loses_objects_ends_in_error(site, maintain, monkeypatch, break_it):
    def _no_node(_model):
        raise RuntimeError("no node")

    monkeypatch.setattr(rivault_launcher, "launch_rivault_model", _no_node)
    stored_objects = break_it(site)
    statuses, stored = maintain("alice")
    assert statuses[-1] == "Error"
    assert "Completed" not in statuses
    assert stored["error"].startswith("Objects were not indexed in 1 bucket(s): alice.")
    assert stored["error"] in stored["summary"]
    assert stored["data"]["alice"]["status"] == "Error"
    assert site.backend.stored == stored_objects


def test_maintenance_of_all_users_goes_on_and_tells_each_user_their_own(site, maintain):
    """The server's own run (``--force-update``): alice's store is down."""
    site.stores["alice"].list_error = EndpointConnectionError(endpoint_url="http://store")
    statuses, stored = maintain(None)
    assert statuses[-1] == "Error"
    assert "alice" in stored["error"]
    assert site.backend.stored == ["bob/k1", "bob/k2"]
    bob = next(v for k, v in site.threads.status_store["bob"].items() if k != KEY)
    assert "error" not in bob and list(bob["data"]) == ["bob"]
