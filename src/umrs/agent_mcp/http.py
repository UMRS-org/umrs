"""MCP side of the shared UMRS HTTPS transport (``umrs.client.transport``)."""

from __future__ import annotations

import uuid

from umrs.client.transport import GatewayConfig, HTTPResult, gateway_path
from umrs.client.transport import GatewayTransport as _ClientTransport

__all__ = ["GatewayTransport", "HTTPResult", "gateway_path", "multipart_archive"]


class GatewayTransport(_ClientTransport):
    """The shared transport with the agent actor header on every request."""

    def __init__(self, config: GatewayConfig, actor: str | None = "agent"):
        super().__init__(config, actor)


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
