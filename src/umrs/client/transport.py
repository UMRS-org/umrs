"""Small stdlib HTTPS transport from UMRS clients to the UMRS gateway.

The `umrs` command, the Python client and the MCP adapter share this module.
It imports only the standard library: no server, MCP, ZeroMQ or S3 code.
"""

from __future__ import annotations

import http.client
import json
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol

_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


def validate_gateway_url(value: str) -> str:
    """Return the cleaned address; refuse one that would expose the token."""
    url = value.strip().rstrip("/")
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("UMRS gateway URL must be an absolute http(s) URL")
    if parsed.query or parsed.fragment or parsed.username or parsed.password:
        raise ValueError(
            "UMRS gateway URL must not contain credentials, a query or fragment"
        )
    if parsed.scheme != "https" and parsed.hostname not in _LOOPBACK_HOSTS:
        raise ValueError("UMRS gateway URL must use HTTPS except on loopback")
    return url


def _is_header_text(token: str) -> bool:
    """False for a token http.client would refuse, with the token in its message."""
    return all("!" <= char <= "~" for char in token)


class GatewayConfig(Protocol):
    """What the transport reads from a configuration object."""

    @property
    def gateway_url(self) -> str: ...

    @property
    def api_key(self) -> str | None: ...

    @property
    def timeout(self) -> float: ...

    @property
    def api_prefix(self) -> str: ...


@dataclass(frozen=True)
class TransportConfig:
    """Connection settings of an ordinary client. The address is checked here."""

    gateway_url: str
    api_key: str | None = field(default=None, repr=False)
    timeout: float = 30.0
    api_prefix: str = "/gw"

    def __post_init__(self) -> None:
        object.__setattr__(self, "gateway_url", validate_gateway_url(self.gateway_url))
        if self.api_prefix not in ("/gw", "/umrs"):
            raise ValueError("API prefix must be /gw (edge) or /umrs (direct sidecar)")
        if self.timeout <= 0:
            raise ValueError("UMRS request timeout must be positive")
        if not _is_header_text(self.api_key or ""):
            raise ValueError("UMRS token contains a space or a control character")


@dataclass(frozen=True)
class HTTPResult:
    status: int
    body: Any
    platform_error_code: str | None = None
    request_id: str | None = None

    @property
    def ok(self) -> bool:
        return 200 <= self.status < 300

    def payload(self) -> dict[str, Any]:
        payload = {
            "ok": self.ok,
            "http_status": self.status,
            "platform_error_code": self.platform_error_code,
            "request_id": self.request_id,
        }
        payload["result" if self.ok else "error"] = self.body
        return payload


def gateway_path(path: str, api_prefix: str) -> str:
    if not path.startswith("/umrs/"):
        raise ValueError(f"Refusing non-UMRS tool path: {path}")
    if api_prefix == "/umrs":
        return path
    if path.startswith("/umrs/k2"):
        return "/gw/knowledge/ingest" + path[len("/umrs/k2") :]
    return "/gw" + path[len("/umrs") :]


def _response_body(raw: bytes) -> Any:
    if not raw:
        return {}
    text = raw.decode("utf-8", errors="replace")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"detail": text}


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Keep one-request mutations on the configured site and preserve their method."""

    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


def _connection_failed(error: Exception, headers: Any = None) -> HTTPResult:
    known = headers or {}
    return HTTPResult(
        0,
        {"error": "connection_failed", "message": str(error)},
        known.get("x-platform-error-code"),
        known.get("x-request-id"),
    )


def _response_result(response: Any, status: int) -> HTTPResult:
    headers = response.headers or {}
    try:
        body = _response_body(response.read())
    except (OSError, http.client.HTTPException) as exc:
        return _connection_failed(exc, headers)
    return HTTPResult(
        status,
        body,
        headers.get("x-platform-error-code"),
        headers.get("x-request-id"),
    )


class GatewayTransport:
    """One request at a time; an HTTP error is a result, not an exception.

    ``actor`` names a non-human caller in the ``X-R4-Actor`` header. An ordinary
    client leaves it out and no such header is sent.
    """

    def __init__(self, config: GatewayConfig, actor: str | None = None):
        self.config = config
        self.actor = actor
        self._opener = urllib.request.build_opener(_NoRedirectHandler)

    def _headers(self) -> dict[str, str]:
        headers = {"Accept": "application/json"}
        if self.actor:
            headers["X-R4-Actor"] = self.actor
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        return headers

    def request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: Any = None,
        content: bytes | None = None,
        content_type: str | None = None,
    ) -> HTTPResult:
        route = gateway_path(path, self.config.api_prefix)
        url = self.config.gateway_url + route
        query = {
            key: value for key, value in (params or {}).items() if value is not None
        }
        if query:
            url += "?" + urllib.parse.urlencode(query, doseq=True)
        data = content
        headers = self._headers()
        if json_body is not None:
            data = json.dumps(json_body).encode("utf-8")
            content_type = "application/json"
        if content_type:
            headers["Content-Type"] = content_type
        request = urllib.request.Request(url, data=data, headers=headers, method=method)
        return self._open(request)

    def _open(self, request: urllib.request.Request) -> HTTPResult:
        try:
            with self._opener.open(request, timeout=self.config.timeout) as response:
                return _response_result(response, response.status)
        except urllib.error.HTTPError as exc:
            return _response_result(exc, exc.code)
        except (
            urllib.error.URLError,
            TimeoutError,
            OSError,
            http.client.HTTPException,
        ) as exc:
            return _connection_failed(exc)
