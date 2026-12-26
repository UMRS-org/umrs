"""The agent's calls to ``/umrs/hosts``: one signed token per call.

:class:`HttpTransport` is the only code that opens a connection. It verifies
the server certificate always (there is no switch), never follows a redirect
and refuses an answer larger than :data:`MAX_ANSWER_BYTES`. :class:`HostApi`
signs a fresh token for every call, also for a retry: the token names the
route (``use``), the SHA-256 of the exact body bytes sent and a new nonce.

What the server answers becomes one of four errors, so the loop needs no
status codes:

    Unreachable    try again later, backing off (network, 5xx, a redirect,
                   an answer too large or not JSON, the API switched off)
    TokenRefused   the token was refused as expired or invalid: most often
                   this host's clock; try again slowly
    Removed        the server no longer knows this host: stop and exit
    Refusal        a named answer the caller handles (``host_draining`` …)

No error text, log line or ``repr`` here holds a token, a key or a body.
"""

from __future__ import annotations

import http.client
import json
import logging
import re
import ssl
import time
from collections.abc import Callable
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import urlsplit

from umrs.hosts.agent.config import ConfigError, check_server_url
from umrs.hosts.enroll import enrollment_request
from umrs.hosts.identity import (
    ACK_STOP_USE,
    CLAIM_USE,
    REPORT_USE,
    sign_heartbeat_token,
    sign_host_token,
    sign_use_token,
)

logger = logging.getLogger(__name__)

#: A claim answer holds two documents of at most 64 KiB together.
MAX_ANSWER_BYTES = 256 * 1024
ERROR_CODE_HEADER = "x-platform-error-code"
#: The header a host token is sent in. Its own name here: the agent sends a
#: token and never reads one, and ``tests/test_hosts_api.py`` lists the
#: modules that read one by the server's name for it. The two are held equal
#: by ``tests/test_hostd_agent_guard.py``.
TOKEN_HEADER = "x-umrs-host-token"
TIMEOUT_SECONDS = 20.0
_CODE = re.compile(r"[a-z0-9_.-]{1,80}")
_REMOVED = ("hosts.not_registered", "hosts.host_unenrolled")
_TOKEN = ("hosts.host_token_expired", "hosts.host_token_invalid")
_HANDLED = (
    "hosts.host_draining",
    "hosts.host_down",
    "hosts.assignment_not_found",
    "hosts.assignment_conflict",
    "hosts.stop_not_requested",
)


class AgentError(Exception):
    """``name`` is the short reason; the text never holds a secret."""

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.name = name


class Unreachable(AgentError):
    """No usable answer: the call may be made again, later."""


class TokenRefused(AgentError):
    """The server refused a token this host signed. ``skew`` is the server's
    clock minus this host's, in seconds, when the answer carried a date."""

    def __init__(self, name: str, skew: float | None = None) -> None:
        super().__init__(name)
        self.skew = skew


class Removed(AgentError):
    """The server does not know this host (removed or unenrolled)."""


class Refusal(AgentError):
    """A named refusal of one call."""


@dataclass(frozen=True)
class Answer:
    status: int
    code: str = ""
    date: str = ""
    body: bytes = b""


# ── transport ─────────────────────────────────────────────────────────────


def tls_context(ca_file: str = "") -> ssl.SSLContext:
    """Certificate and host name are always checked."""
    try:
        context = ssl.create_default_context(cafile=ca_file or None)
    except (OSError, ssl.SSLError):
        raise ConfigError("ca_file_unreadable", "ca_file: not a CA bundle") from None
    context.check_hostname = True
    context.verify_mode = ssl.CERT_REQUIRED
    return context


def _read_capped(response: Any) -> bytes:
    declared = response.getheader("content-length") or ""
    if declared.isdigit() and int(declared) > MAX_ANSWER_BYTES:
        raise Unreachable("answer_too_large")
    data = response.read(MAX_ANSWER_BYTES + 1)
    if len(data) > MAX_ANSWER_BYTES:
        raise Unreachable("answer_too_large")
    return data


def _answer(response: Any) -> Answer:
    status = int(response.status)
    if 300 <= status < 400:
        # Never followed: the token is signed for this server only.
        raise Unreachable("redirect_refused")
    code = response.getheader(ERROR_CODE_HEADER) or ""
    return Answer(
        status=status,
        code=code if _CODE.fullmatch(code) else "",
        date=response.getheader("date") or "",
        body=_read_capped(response),
    )


class HttpTransport:
    """One connection per call to the configured server, nowhere else."""

    def __init__(
        self,
        server_url: str,
        *,
        ca_file: str = "",
        timeout: float = TIMEOUT_SECONDS,
        connect: Callable[[], Any] | None = None,
    ) -> None:
        parts = urlsplit(check_server_url(server_url))
        self._host = parts.hostname or ""
        self._port = parts.port
        self._prefix = parts.path.rstrip("/")
        self._timeout = timeout
        self.context = tls_context(ca_file) if parts.scheme == "https" else None
        self._connect = connect or self._connection

    def _connection(self) -> Any:
        if self.context is None:
            return http.client.HTTPConnection(
                self._host, self._port, timeout=self._timeout
            )
        return http.client.HTTPSConnection(
            self._host, self._port, timeout=self._timeout, context=self.context
        )

    def request(
        self, method: str, path: str, headers: dict[str, str], body: bytes
    ) -> Answer:
        connection = self._connect()
        try:
            connection.request(method, self._prefix + path, body=body, headers=headers)
            return _answer(connection.getresponse())
        except (OSError, http.client.HTTPException) as exc:
            # The class only: an error text may quote a header.
            raise Unreachable(f"network:{type(exc).__name__}") from None
        finally:
            connection.close()


# ── the routes ────────────────────────────────────────────────────────────


def _document(body: bytes) -> dict[str, Any]:
    try:
        data = json.loads(body)
    except (ValueError, RecursionError):
        raise Unreachable("bad_answer") from None
    if not isinstance(data, dict):
        raise Unreachable("bad_answer")
    return data


def _skew(answer: Answer, now: float) -> float | None:
    try:
        return parsedate_to_datetime(answer.date).timestamp() - now
    except (TypeError, ValueError, OverflowError):
        return None


def _refusal(answer: Answer, now: float) -> AgentError:
    code = answer.code
    short = code.partition(".")[2]
    if code in _REMOVED:
        return Removed(short)
    if code in _TOKEN:
        return TokenRefused(short, _skew(answer, now))
    if code in _HANDLED or code.startswith("enroll."):
        return Refusal(short if code in _HANDLED else code)
    return Unreachable(f"http_{answer.status}:{code or 'no_code'}")


def encode_body(body: dict[str, Any]) -> bytes:
    """The exact bytes that are hashed into the token and sent."""
    return json.dumps(body, separators=(",", ":"), sort_keys=True).encode("utf-8")


class HostApi:
    """The six calls of an agent host, and the token its sidecars present.
    ``wall`` is the clock tokens are stamped with; ``api_prefix`` is
    ``/gw`` through the HTTPS edge, ``/umrs`` at the server itself."""

    def __init__(
        self,
        *,
        site: str,
        host_id: str,
        private_key: Any,
        transport: Any,
        wall: Callable[[], float] = time.time,
        api_prefix: str = "/umrs",
    ) -> None:
        self._routes = f"{api_prefix}/hosts"
        self._site = site
        self._host_id = host_id
        self._key = private_key
        self._transport = transport
        self._wall = wall
        self._last_beat = 0

    def __repr__(self) -> str:
        return f"HostApi(site={self._site!r}, host_id={self._host_id!r})"

    def enroll(self, enrollment_token: str) -> dict[str, Any]:
        """Redeem the one-time token for this host's public key."""
        body = encode_body(enrollment_request(enrollment_token, self._key))
        return self._send("enroll", body, "")

    def heartbeat(self, profile: dict[str, Any]) -> dict[str, Any]:
        body = encode_body(profile)
        # The server takes a heartbeat token only when it is newer, by its
        # second, than the last one it spent.
        stamp = max(int(self._wall()), self._last_beat + 1)
        self._last_beat = stamp
        token = sign_heartbeat_token(
            self._key, body, venue=self._site, host_id=self._host_id, now=stamp
        )
        return self._send("heartbeat", body, token)

    def claim(self) -> dict[str, Any]:
        return self._work(CLAIM_USE, {})

    def report(
        self, assignment_id: str, event: str, reason: str = ""
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"assignment_id": assignment_id, "event": event}
        if reason:
            body["reason"] = reason
        return self._work(REPORT_USE, body)

    def ack_stop(self, assignment_id: str) -> dict[str, Any]:
        return self._work(ACK_STOP_USE, {"assignment_id": assignment_id})

    def relay_token(self) -> str:
        """A fresh host token for a sandbox's sidecar: what the worker rail
        and the inference relay take beside a lease bound to this host. It
        is not sent from here (``umrs.hosts.agent.relay``)."""
        return sign_host_token(
            self._key, venue=self._site, host_id=self._host_id, now=self._wall()
        )

    def _work(self, use: str, document: dict[str, Any]) -> dict[str, Any]:
        body = encode_body(document)
        token = sign_use_token(
            self._key,
            use,
            body,
            venue=self._site,
            host_id=self._host_id,
            now=self._wall(),
        )
        return self._send(use, body, token)

    def _send(self, route: str, body: bytes, token: str) -> dict[str, Any]:
        headers = {"content-type": "application/json", "accept": "application/json"}
        if token:
            headers[TOKEN_HEADER] = token
        answer = self._transport.request(
            "POST", f"{self._routes}/{route}", headers, body
        )
        logger.debug("POST %s -> %s %s", route, answer.status, answer.code or "ok")
        if answer.status == 200:
            return _document(answer.body)
        raise _refusal(answer, self._wall())


__all__ = [
    "MAX_ANSWER_BYTES",
    "TOKEN_HEADER",
    "AgentError",
    "Answer",
    "HostApi",
    "HttpTransport",
    "Refusal",
    "Removed",
    "TokenRefused",
    "Unreachable",
    "encode_body",
    "tls_context",
]
