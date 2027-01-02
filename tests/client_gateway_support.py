"""A small gateway on loopback for the tests of the Python client.

The file and bucket routes are the real UMRS routes over an object store in
memory, so a wrong upload body or route fails here. The workflow routes are
scripted: a test says what the workflow declares and how a run goes.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import socket
import threading
import time
from collections.abc import Callable, Iterator
from typing import Any

import uvicorn
from botocore.exceptions import ClientError
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from umrs.api import buckets as buckets_api
from umrs.api import files as files_api
from umrs.server import step_staging
from umrs.shared.storage import user_buckets

TOKEN = "test-token"
BUCKET = "alice.demo.count-words"
RUN = "wf-1"


class MemoryStore:
    """The part of an S3 client that the two routers use."""

    def __init__(self) -> None:
        self.buckets: set[str] = set()
        self.objects: dict[tuple[str, str], bytes] = {}
        #: The user metadata of each upload.
        self.metadata: dict[tuple[str, str], dict[str, str]] = {}
        self.page_size = 1000

    def keys(self, bucket: str) -> list[str]:
        return sorted(key for name, key in self.objects if name == bucket)

    def head_bucket(self, Bucket):  # noqa: N803 - the names of boto3
        if Bucket not in self.buckets:
            raise ClientError({"Error": {"Code": "404"}}, "HeadBucket")

    def create_bucket(self, Bucket):  # noqa: N803
        self.buckets.add(Bucket)

    def upload_fileobj(self, fileobj, bucket, key, ExtraArgs=None):  # noqa: N803
        blocks = iter(lambda: fileobj.read(1024 * 1024), b"")
        self.objects[(bucket, key)] = b"".join(blocks)
        self.metadata[(bucket, key)] = (ExtraArgs or {}).get("Metadata", {})

    def list_objects_v2(self, *, Bucket, Prefix, ContinuationToken="0", **_kw):  # noqa: N803
        keys = [key for key in self.keys(Bucket) if key.startswith(Prefix)]
        start = int(ContinuationToken)
        end = start + self.page_size
        rows = [self._row(key, self.objects[(Bucket, key)]) for key in keys[start:end]]
        return {
            "Contents": rows,
            "IsTruncated": end < len(keys),
            "NextContinuationToken": str(end),
        }

    @staticmethod
    def _row(key: str, body: bytes) -> dict[str, Any]:
        etag = hashlib.md5(body, usedforsecurity=False).hexdigest()
        return {"Key": key, "Size": len(body), "ETag": f'"{etag}"'}

    def head_object(self, Bucket, Key):  # noqa: N803
        if (Bucket, Key) not in self.objects:
            raise ClientError({"Error": {"Code": "404"}}, "HeadObject")
        return {"ContentLength": len(self.objects[(Bucket, Key)])}

    def get_object(self, Bucket, Key):  # noqa: N803
        return {"Body": io.BytesIO(self.objects[(Bucket, Key)])}


class _StoreConfig:
    bucket = "project-default"

    def __init__(self, store: MemoryStore) -> None:
        self._store = store

    def get_client(self) -> MemoryStore:
        return self._store


class _BucketRows:
    def __init__(self) -> None:
        self.rows: dict[str, user_buckets.UserBucket] = {}
        #: The ADR-080 access list of a bucket: the other people who may use it.
        self.members: dict[str, set[str]] = {}

    def add(self, entry: user_buckets.UserBucket) -> bool:
        self.rows[entry.bucket] = entry
        return True

    def get(self, bucket: str) -> user_buckets.UserBucket | None:
        return self.rows.get(bucket)

    def owner_of(self, bucket: str) -> str | None:
        row = self.rows.get(user_buckets.input_bucket_of(bucket))
        return row.owner_id if row else None

    def can_access(self, bucket: str, user_id: str) -> bool:
        members = self.members.get(user_buckets.input_bucket_of(bucket), set())
        return self.owner_of(bucket) == user_id or user_id in members


class Gateway:
    """What the tests set and read."""

    def __init__(self) -> None:
        self.url = ""
        self.user = "alice"  # the person the gateway names for each request
        self.app: FastAPI | None = None
        self.store = MemoryStore()
        self.requests: list[tuple[str, str]] = []
        self.started: list[dict[str, Any]] = []
        #: Answers that replace the next matching ones: (method, path end, status).
        self.refusals: list[tuple[str, str, int]] = []
        self.definition: dict[str, Any] = {
            "steps": [{"name": "count", "stage_inputs": {"prefixes": ["texts/"]}}]
        }
        self.states = ["submitted", "running", "succeeded"]
        self.error: str | None = None
        self.outputs = {"counts.csv": b"a,1\n", "plots/hist.txt": b"###"}

    def count(self, method: str, part: str) -> int:
        return sum(1 for verb, path in self.requests if verb == method and part in path)

    def refusal(self, method: str, path: str) -> int | None:
        for row in self.refusals:
            if method == row[0] and path.endswith(row[1]):
                self.refusals.remove(row)
                return row[2]
        return None

    def start(self, params: dict[str, Any]) -> None:
        self.started.append(params)
        for name, body in self.outputs.items():
            self.store.objects[(f"{params.get('bucket')}-output", f"runs/{RUN}/{name}")] = body

    def execution(self) -> dict[str, Any]:
        state = self.states.pop(0) if len(self.states) > 1 else self.states[0]
        params = self.started[-1] if self.started else {}
        return {"execution_id": RUN, "status": state, "error": self.error, "params": params}


def _workflow_routes(app: FastAPI, gateway: Gateway) -> None:
    base = "/umrs/workflows"

    @app.get(base + "/{name}/package")
    def package(name: str) -> dict[str, Any]:
        return {"status": "ok", "workflow_name": name, **gateway.definition}

    @app.post(base + "/{name}/trigger")
    async def trigger(name: str, request: Request) -> dict[str, Any]:
        gateway.start((await request.json())["parameters"])
        return {"status": "ok", "workflow_name": name, "execution_id": RUN}

    @app.get(base + "/executions/{run_id}")
    def status(run_id: str) -> dict[str, Any]:
        return {"status": "ok", "execution": gateway.execution()}

    @app.post(base + "/executions/{run_id}/cancel")
    def cancel(run_id: str) -> dict[str, Any]:
        return {"status": "ok", "execution": {"execution_id": run_id, "status": "cancelled"}}

    @app.get(base + "/executions/{run_id}/results")
    def results(run_id: str) -> dict[str, Any]:
        values = {"steps": {"count": {"words": 3}}, "final": None}
        return {"status": "ok", "execution_status": "succeeded", "results": values}


def _edge(app: FastAPI, gateway: Gateway) -> None:
    """What the gateway does: check the token, map ``/gw``, name the user."""

    @app.middleware("http")
    async def edge(request: Request, call_next):
        method, path = request.method, request.scope["path"]
        gateway.requests.append((method, path))
        if request.headers.get("authorization") != f"Bearer {TOKEN}":
            return JSONResponse({"message": "token refused"}, 401)
        refused = gateway.refusal(method, path)
        if refused is not None:
            await request.body()
            return JSONResponse({"message": "Rate limit exceeded"}, refused)
        request.scope["path"] = path.replace("/gw/", "/umrs/", 1)
        request.scope["headers"] = [
            *request.scope["headers"],
            (b"x-user-id", gateway.user.encode()),
            (b"x-verified-project-id", b"demo"),
            (b"x-project-id", b"demo"),
        ]
        return await call_next(request)


def _verified_provenance(store: MemoryStore):
    """Every stored object with a hash that the server computed."""

    def rows(_request, bucket, objects):
        return [
            item.model_copy(
                update={
                    "provenance": {
                        "sha256": hashlib.sha256(store.objects[(bucket, item.key)]).hexdigest(),
                        "sha256_state": "verified",
                    }
                }
            )
            for item in objects
        ]

    return rows


def _app(gateway: Gateway, more_routes: Callable[[FastAPI], None] | None) -> FastAPI:
    app = FastAPI()
    if more_routes is not None:  # first, so they win over the scripted ones
        more_routes(app)
    app.include_router(files_api.router)
    app.include_router(buckets_api.router)
    _workflow_routes(app, gateway)
    _edge(app, gateway)
    return app


@contextlib.contextmanager
def running_gateway(
    monkeypatch, more_routes: Callable[[FastAPI], None] | None = None
) -> Iterator[Gateway]:
    """Serve a fresh :class:`Gateway` on a free loopback port."""
    gateway = Gateway()
    config = _StoreConfig(gateway.store)
    for module in (files_api, buckets_api):
        monkeypatch.setattr(module, "get_s3_config", lambda: config)
    monkeypatch.setattr(files_api, "_with_provenance", _verified_provenance(gateway.store))
    monkeypatch.setattr(step_staging, "_bucket_registry", None)
    user_buckets.set_user_bucket_store(_BucketRows())  # type: ignore[arg-type]
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        gateway.url = f"http://127.0.0.1:{listener.getsockname()[1]}"
        app = gateway.app = _app(gateway, more_routes)
        server = uvicorn.Server(uvicorn.Config(app, log_level="error", lifespan="off"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            _wait_until(lambda: server.started)
            yield gateway
        finally:
            server.should_exit = True
            thread.join(timeout=10)
            user_buckets.set_user_bucket_store(None)


def _wait_until(ready) -> None:
    deadline = time.monotonic() + 10
    while not ready():
        assert time.monotonic() < deadline, "the test gateway did not start"
        time.sleep(0.01)
