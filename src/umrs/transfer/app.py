"""The transfer worker's HTTP surface, for the UMRS server only.

    GET  /health                   no authentication, says nothing else
    POST /v1/attempts              run one SOURCE_IMPORT attempt (idempotent)
    GET  /v1/attempts              every known attempt, and the free slots
    POST /v1/tree                  one directory of a source

Every ``/v1`` call carries the shared secret as a bearer token. A call names
identifiers; the worker reads the job, the source and the site setting itself
(``importer``), so a caller that holds the secret still cannot make it fetch
from a host the site does not list, or for a job that does not exist.

Attempts run in a small thread pool and are kept in memory: after a restart
the worker does not know them, and the server hands them over again.
"""

from __future__ import annotations

import contextlib
import hmac
import logging
import threading
from collections import OrderedDict
from collections.abc import AsyncIterator, Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from umrs.sources.slots import Slots, SlotsFull
from umrs.sources.worker_client import BUSY

from .importer import ImportFailed, Worker, import_file, list_tree

logger = logging.getLogger(__name__)

#: Files copied at once (each holds at most one 64 MiB part on disk).
CONCURRENT_FILES = 4
#: Attempts taken before they have a thread: the server keeps the rest, and
#: checks the owner's right to the destination when it hands one over.
WAITING_FILES = 4
#: Finished attempts kept for the server to collect.
KEPT_ATTEMPTS = 1000
#: Listings read at once, and of one source: a slow one leaves room for others.
CONCURRENT_LISTINGS = 16
LISTINGS_OF_A_SOURCE = 4
#: Reasons that mean "not yours, or not there".
_NOT_FOUND = frozenset({"not_found"})


class Attempts:
    """The attempts this process runs or ran."""

    def __init__(self, run: Callable[[str, str], dict[str, Any]]) -> None:
        self._run = run
        self._pool = ThreadPoolExecutor(CONCURRENT_FILES, thread_name_prefix="import")
        self._lock = threading.Lock()
        self._known: OrderedDict[str, dict[str, Any]] = OrderedDict()

    def _set(self, attempt_id: str, answer: dict[str, Any]) -> None:
        with self._lock:
            self._known[attempt_id] = answer

    def _prune(self) -> None:
        """Forget the oldest finished attempts (the lock is held)."""
        excess = len(self._known) - KEPT_ATTEMPTS
        if excess <= 0:
            return
        finished = [k for k, v in self._known.items() if v["state"] != "running"]
        for attempt_id in finished[:excess]:
            del self._known[attempt_id]

    def _work(self, job_id: str, attempt_id: str) -> None:
        self._set(attempt_id, {"state": "running", "detail": "copying"})
        try:
            metrics = self._run(job_id, attempt_id)
            answer = {"state": "succeeded", "metrics": metrics}
        except ImportFailed as exc:
            answer = {"state": "failed", "reason": str(exc)}
        except BaseException as exc:
            logger.exception("attempt %s", attempt_id)
            answer = {"state": "failed", "reason": f"failure: {type(exc).__name__}"}
        self._set(attempt_id, answer)
        logger.info("attempt %s of %s: %s", attempt_id, job_id, answer["state"])

    def start(self, job_id: str, attempt_id: str) -> bool:
        """Queue the attempt; False when this process has it already."""
        with self._lock:
            if attempt_id in self._known:
                return False
            self._known[attempt_id] = {"state": "running", "detail": "waiting"}
            self._prune()
        self._pool.submit(self._work, job_id, attempt_id)
        return True

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            known = {key: dict(value) for key, value in self._known.items()}
        running = sum(1 for value in known.values() if value["state"] == "running")
        free = max(0, CONCURRENT_FILES + WAITING_FILES - running)
        return {"attempts": known, "free": free}

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)


def _refusal(status: int, error: str, message: str) -> JSONResponse:
    return JSONResponse({"error": error, "message": message}, status_code=status)


async def _fields(request: Request, *names: str) -> dict[str, str] | None:
    """The body's *names*, all strings; None for any other body."""
    try:
        body = await request.json()
    except ValueError:
        return None
    if not isinstance(body, dict) or set(body) != set(names):
        return None
    return body if all(isinstance(value, str) for value in body.values()) else None


Handler = Callable[[Request], Awaitable[Response]]


def _guarded(token: str, handler: Handler) -> Handler:
    expected = f"Bearer {token}".encode()

    async def call(request: Request) -> Response:
        given = request.headers.get("authorization", "").encode()
        if not hmac.compare_digest(given, expected):
            return _refusal(401, "unauthorized", "the shared secret is required")
        return await handler(request)

    return call


def _tree(worker: Worker) -> Handler:
    """The listing call, bounded in all and for one source."""
    listings = Slots(CONCURRENT_LISTINGS, LISTINGS_OF_A_SOURCE)

    async def tree(request: Request) -> Response:
        body = await _fields(request, "source_id", "user_id", "project_id", "path")
        if body is None:
            return _refusal(
                400, "bad_request", "send source_id, user_id, project_id, path"
            )
        try:
            with listings.hold(body["source_id"]):
                entries = await run_in_threadpool(
                    list_tree,
                    worker,
                    body["source_id"],
                    body["user_id"],
                    body["project_id"],
                    body["path"],
                )
        except SlotsFull:
            return _refusal(409, BUSY, "too many listings now; try again")
        except ImportFailed as exc:
            return _refusal(
                404 if exc.code in _NOT_FOUND else 409, exc.code, exc.message
            )
        return JSONResponse({"entries": entries})

    return tree


def create_app(
    worker: Worker, token: str, *, attempts: Attempts | None = None
) -> Starlette:
    """The app over *worker*; *token* is the secret shared with the server."""
    if not token:
        raise ValueError("the transfer worker needs its shared secret")
    held = attempts or Attempts(lambda job, attempt: import_file(worker, job, attempt))

    async def health(_request: Request) -> Response:
        return JSONResponse({"status": "ok"})

    async def start(request: Request) -> Response:
        body = await _fields(request, "job_id", "attempt_id")
        if body is None:
            return _refusal(400, "bad_request", "send job_id and attempt_id")
        started = held.start(body["job_id"], body["attempt_id"])
        return JSONResponse({"state": "running", "started": started}, status_code=202)

    async def status(_request: Request) -> Response:
        return JSONResponse(held.snapshot())

    @contextlib.asynccontextmanager
    async def lifespan(_app: Starlette) -> AsyncIterator[None]:
        yield
        held.close()

    return Starlette(
        routes=[
            Route("/health", health),
            Route("/v1/attempts", _guarded(token, start), methods=["POST"]),
            Route("/v1/attempts", _guarded(token, status), methods=["GET"]),
            Route("/v1/tree", _guarded(token, _tree(worker)), methods=["POST"]),
        ],
        lifespan=lifespan,
    )


__all__ = ["Attempts", "create_app"]
