"""Small stdlib HTTP transport from UMRS MCP tools to the UMRS edge."""

from __future__ import annotations

import http.client
import json
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass
from typing import Any

from .config import MCPConfig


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
    def __init__(self, config: MCPConfig):
        self.config = config
        self._opener = urllib.request.build_opener(_NoRedirectHandler)

    def _headers(self) -> dict[str, str]:
        headers = {"Accept": "application/json", "X-R4-Actor": "agent"}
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


def multipart_archive(
    *, workflow_name: str, archive_name: str, archive: bytes
) -> tuple[bytes, str]:
    boundary = f"umrs-{uuid.uuid4().hex}"
    safe_archive_name = "".join(
        char if char.isalnum() or char in "._-" else "_" for char in archive_name
    )
    disposition = 'Content-Disposition: form-data; name="{name}"\r\n\r\n'
    fields = disposition.format(name="workflow_name").encode() + workflow_name.encode()
    file_header = (
        f'Content-Disposition: form-data; name="file"; filename="{safe_archive_name}"\r\n'
        "Content-Type: application/zip\r\n\r\n"
    ).encode()
    body = b"".join(
        (
            f"--{boundary}\r\n".encode(),
            fields,
            b"\r\n",
            f"--{boundary}\r\n".encode(),
            file_header,
            archive,
            f"\r\n--{boundary}--\r\n".encode(),
        )
    )
    return body, f"multipart/form-data; boundary={boundary}"
