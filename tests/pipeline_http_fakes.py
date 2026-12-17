"""A live object pipeline without services, behind the HTTPS bucket routes:
the real status store, threads, bucket settings and ownership rule, with a
fake model, backend and task table.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient
from umrs.api import buckets as buckets_api
from umrs.core.ephemeral_store import EphemeralStore
from umrs.core.UMRSThreads import UMRSThreads
from umrs.server import step_staging
from umrs.server.commands import HandlerContext
from umrs.shared.buckets import BucketsCfg, ServerBucketEntry
from umrs.shared.storage import user_buckets

OWNER = "alice"
IMAGES = "alice.xp.images"
TEXTS = "alice.xp.texts"


class Model:
    model_name = "clip"
    type = None
    return_type = "embedding"


class Backend:
    """Records the items of each job; a job waits for ``release``."""

    def __init__(self):
        self.jobs: list[list[dict]] = []
        self.started = threading.Semaphore(0)
        self.release = threading.Event()

    def compute_and_store_batch(self, items, on_bucket_start=None, on_bucket_done=None):
        self.jobs.append([dict(item) for item in items])
        for index in range(len(items)):
            on_bucket_start(index)
        self.started.release()
        assert self.release.wait(5)
        for index in range(len(items)):
            on_bucket_done(index, True)
        return [True] * len(items)


class Tasks:
    """The task table: every row's command, payload and statuses in order."""

    def __init__(self):
        self.rows: list[dict] = []
        self.finished = threading.Event()

    def create_task(self, cmd, payload):
        self.rows.append({"cmd": cmd, "payload": payload, "statuses": ["Submitted"]})
        return len(self.rows)

    def update_status(self, task_id, status):
        self.rows[task_id - 1]["statuses"].append(status)
        if status in ("Completed", "Error"):
            self.finished.set()


class NoControlQueue:
    """``control_mq`` of the context: any use of it fails the request."""

    def __getattr__(self, name):
        raise AssertionError(f"HTTP code read control_mq.{name}")


class PersonalBuckets:
    """Ownership rows of buckets made through the API: ``{bucket: owner}``."""

    def __init__(self):
        self.owners: dict[str, str] = {}

    def owner_of(self, bucket):
        return self.owners.get(bucket.removesuffix("-output"))

    def can_access(self, _bucket, _user):
        return False

    def pipeline_of(self, _bucket):
        return None


def bucket_entry(bucket: str, num_objects: int = 0, **changes) -> ServerBucketEntry:
    values = {
        "bucket_alias": bucket.rsplit(".", 1)[-1],
        "s3_username": bucket.split(".", 1)[0],
        "sql_username": OWNER,
        "data_base": None,
        "db_name": "db",
        "table_name": "tbl",
        "model": Model(),
        "store_embeddings_flag": True,
        "modality_name": "image",
        "task": "embedding",
        "s3_connection": None,
        "metadata": {},
        "xp_name": "xp",
        "num_objects": num_objects,
        "return_type": "embedding",
    }
    return ServerBucketEntry(**{**values, **changes})


def make_pipeline(monkeypatch, entries: dict[str, ServerBucketEntry]) -> SimpleNamespace:
    """Publish a pipeline with *entries* to the routes (undone by
    *monkeypatch*); the caller closes ``threads``."""
    monkeypatch.setenv("UMRS_SERVICE_LIFECYCLE", "manual")
    monkeypatch.delenv("UMRS_MODEL_DISPATCHER", raising=False)
    cfg = BucketsCfg()
    for bucket, entry in entries.items():
        cfg.store(bucket, entry)
    monkeypatch.setattr(cfg, "update_num_objects", lambda _bucket: None)
    threads = UMRSThreads(
        EphemeralStore(size_limit=10 * 1024 * 1024),
        EphemeralStore(size_limit=10 * 1024 * 1024),
    )
    backend = Backend()
    personal = PersonalBuckets()
    tasks = Tasks()
    ctx = HandlerContext(
        task_manager=SimpleNamespace(active_threads=threads, tasks_status=tasks),
        control_mq=NoControlQueue(),
        server_cfg=SimpleNamespace(buckets_cfg=cfg),
        device="cpu",
        embedding_backend=backend,
        configure_file="",
    )
    monkeypatch.setattr(user_buckets, "_store", personal)
    monkeypatch.setattr(step_staging, "_bucket_registry", cfg)
    monkeypatch.setattr(buckets_api, "_pipeline_ctx", ctx)
    return SimpleNamespace(
        threads=threads, cfg=cfg, backend=backend, personal=personal, tasks=tasks, ctx=ctx
    )


def client(user: str | None = OWNER) -> TestClient:
    """The bucket routes, called with the headers the gateway sets."""
    app = FastAPI()
    app.include_router(buckets_api.router)
    headers = {"X-User-ID": user, "X-Verified-Project-ID": "default"} if user else {}
    return TestClient(app, headers=headers)
