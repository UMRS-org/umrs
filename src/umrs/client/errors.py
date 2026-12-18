"""The one exception of the Python client, and when a request is sent again."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from umrs.client.http_reply import data_reply
from umrs.client.transport import HTTPResult

_TOO_MANY_REQUESTS = 429
_MAX_DELAY = 30.0
# No answer, or a proxy in front of a server that restarts.
PASSING_FAILURES = frozenset({0, 502, 503, 504})


class UMRSError(Exception):
    """A request the server refused, or a step the client could not do.

    ``code`` is the server's error code, or a short word of the client such as
    ``token_missing``. ``http_status`` is 0 when no answer came, and None when
    no request was sent. ``run_id`` names the run when one was started.
    """

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        http_status: int | None = None,
        request_id: str | None = None,
        run_id: str | None = None,
    ):
        super().__init__(message)
        self.message = message
        self.code = code
        self.http_status = http_status
        self.request_id = request_id
        self.run_id = run_id

    def add_hint(self, hint: str) -> None:
        """Say after the reason what the person can do."""
        self.message = f"{self.message.rstrip('.')}. {hint}"
        self.args = (self.message,)


def checked(result: HTTPResult, key: str, action: str) -> dict[str, Any]:
    """The body of a good answer, which must hold *key*; else :class:`UMRSError`."""
    reply = data_reply(result, key)
    # Not ``reply["status"]``: an answer may carry a field of that name.
    if result.ok and reply.get("code") != "unexpected_reply":
        return dict(result.body)
    raise UMRSError(
        f"{action}: {reply['message']}",
        code=reply.get("code"),
        http_status=reply.get("http_status"),
        request_id=reply.get("request_id"),
    )


def _is_worth_repeating(result: HTTPResult, passing: frozenset[int]) -> bool:
    """The gateway's own rate limit (it has no UMRS code) refuses a request
    before UMRS sees it, so even an upload can be sent again."""
    if result.status == _TOO_MANY_REQUESTS:
        return result.platform_error_code is None
    return result.status in passing


def send(
    request: Callable[[], HTTPResult],
    *,
    passing: frozenset[int] = frozenset(),
    attempts: int = 5,
    deadline: float | None = None,
) -> HTTPResult:
    """Send *request*; again after a pause when the failure is a passing one.

    *passing* is only for requests that change nothing on the server. After
    *deadline* (a ``time.monotonic`` value) there is no further attempt.
    """
    for attempt in range(attempts - 1):
        result = request()
        if not _is_worth_repeating(result, passing):
            return result
        pause = min(2.0**attempt, _MAX_DELAY)
        if deadline is not None:
            pause = min(pause, deadline - time.monotonic())
        if pause <= 0:
            return result
        time.sleep(pause)
    return request()
