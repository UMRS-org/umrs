"""The server's side of the transfer worker (``umrs.transfer``).

The worker is a process of its own: it alone can open a stored credential
and it alone contacts a source. This client tells it which job attempt to
run, asks how its attempts stand, and asks for a directory listing. It
sends identifiers only; the worker reads the job and the source itself.

``UMRS_TRANSFER_URL`` names the worker on the internal network and
``UMRS_TRANSFER_TOKEN_PATH`` the file with the secret both sides hold.
Without both there is no worker (:func:`configured_client` is None).
"""

from __future__ import annotations

import os
from typing import Any

import httpx

URL_ENV = "UMRS_TRANSFER_URL"
TOKEN_PATH_ENV = "UMRS_TRANSFER_TOKEN_PATH"
MIN_TOKEN_CHARS = 32
_TIMEOUT = httpx.Timeout(10.0, connect=3.0)
#: How long the worker may take for one listing, all in all. The server waits
#: longer, so it never frees a slot while the worker is still at it.
LISTING_SECONDS = 35.0
_TREE_TIMEOUT = httpx.Timeout(LISTING_SECONDS + 10.0, connect=3.0)
#: The worker's refusal of a listing it has no slot for.
BUSY = "busy"


class WorkerUnavailable(RuntimeError):
    """The worker did not answer, or answered something else than expected."""


class WorkerRefused(RuntimeError):
    """The worker answered a refusal: ``code`` is its reason word."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


def read_token() -> str:
    """The shared secret, or ``""`` when it is not set up (or too short)."""
    path = os.environ.get(TOKEN_PATH_ENV, "").strip()
    if not path:
        return ""
    try:
        with open(path, encoding="utf-8") as handle:
            token = handle.read().strip()
    except (OSError, UnicodeDecodeError):
        return ""
    return token if len(token) >= MIN_TOKEN_CHARS else ""


class TransferWorkerClient:
    """Calls to one worker."""

    def __init__(self, url: str, token: str, *, transport: Any = None) -> None:
        self._http = {
            "base_url": url.rstrip("/"),
            "headers": {"Authorization": f"Bearer {token}"},
            "transport": transport,
            "trust_env": False,
        }

    def _call(
        self, method: str, path: str, *, timeout: Any = _TIMEOUT, **kw: Any
    ) -> Any:
        try:
            with httpx.Client(timeout=timeout, **self._http) as http:
                response = http.request(method, path, **kw)
                body = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise WorkerUnavailable(type(exc).__name__) from None
        if not isinstance(body, dict):
            raise WorkerUnavailable("not an answer of the transfer worker")
        if response.status_code >= 400:
            raise WorkerRefused(
                str(body.get("error") or "failure"), str(body.get("message") or "")
            )
        return body

    def start(self, job_id: str, attempt_id: str) -> None:
        """Hand one attempt over (again: the same attempt keeps running)."""
        self._call(
            "POST", "/v1/attempts", json={"job_id": job_id, "attempt_id": attempt_id}
        )

    def attempts(self) -> tuple[dict[str, dict[str, Any]], int]:
        """Every attempt the worker knows, and how many more it takes now."""
        body = self._call("GET", "/v1/attempts")
        known, free = body.get("attempts"), body.get("free")
        if not isinstance(known, dict) or not isinstance(free, int):
            raise WorkerUnavailable("not an answer of the transfer worker")
        return known, free

    def tree(
        self, source_id: str, user_id: str, project_id: str, path: str
    ) -> list[dict[str, Any]]:
        """The entries of one directory of a source the caller may see."""
        body = {
            "source_id": source_id,
            "user_id": user_id,
            "project_id": project_id,
            "path": path,
        }
        answer = self._call("POST", "/v1/tree", json=body, timeout=_TREE_TIMEOUT)
        return list(answer.get("entries") or [])


def configured_client() -> TransferWorkerClient | None:
    """The site's worker, or None when it has none."""
    url = os.environ.get(URL_ENV, "").strip()
    token = read_token()
    return TransferWorkerClient(url, token) if url and token else None


__all__ = [
    "BUSY",
    "LISTING_SECONDS",
    "TOKEN_PATH_ENV",
    "URL_ENV",
    "TransferWorkerClient",
    "WorkerRefused",
    "WorkerUnavailable",
    "configured_client",
    "read_token",
]
