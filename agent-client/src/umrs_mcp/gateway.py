"""Thin asynchronous HTTP client for the authenticated UMRS gateway."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx


@dataclass(frozen=True)
class GatewayResult:
    """A gateway response with transport and correlation metadata."""

    status: int
    body: Any
    platform_error_code: str | None = None
    request_id: str | None = None

    @property
    def ok(self) -> bool:
        """Whether an HTTP response was successful."""
        return 200 <= self.status < 300

    def payload(self) -> dict[str, Any]:
        """Return a JSON-safe envelope without flattening typed errors."""
        payload = {
            "ok": self.ok,
            "http_status": self.status,
            "platform_error_code": self.platform_error_code,
            "request_id": self.request_id,
        }
        payload["result" if self.ok else "error"] = self.body
        return payload


class GatewayClient:
    """Make one request per call; network failures never trigger a retry."""

    def __init__(self, config: Any, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self._base_url = config.gateway_url
        self._timeout = config.timeout_seconds
        self._transport = transport
        self._headers = {
            "Accept": "application/json",
            "Authorization": f"Bearer {config.gateway_token}",
        }

    async def request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> GatewayResult:
        """Call the gateway and preserve status, body and typed error headers."""
        query = {key: value for key, value in (params or {}).items() if value is not None}
        try:
            async with httpx.AsyncClient(
                timeout=self._timeout, transport=self._transport
            ) as client:
                response = await client.request(
                    method,
                    f"{self._base_url}{path}",
                    headers=self._headers,
                    params=query or None,
                    json=json_body,
                )
        except httpx.HTTPError as exc:
            return GatewayResult(status=0, body={"message": str(exc), "kind": "transport_error"})
        return GatewayResult(
            status=response.status_code,
            body=self._response_body(response),
            platform_error_code=response.headers.get("x-platform-error-code"),
            request_id=response.headers.get("x-request-id"),
        )

    @staticmethod
    def _response_body(response: httpx.Response) -> Any:
        try:
            return response.json()
        except ValueError:
            return {"detail": response.text}
