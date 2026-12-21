"""The caller's projects over HTTPS."""

from __future__ import annotations

from typing import Any
from urllib.parse import quote

from umrs.client.http_reply import data_reply
from umrs.client.transport import GatewayTransport


def list_projects(transport: GatewayTransport) -> dict[str, Any]:
    """Read the projects visible to the authenticated caller."""
    result = transport.request("GET", "/umrs/projects")
    return data_reply(result, "projects")


def get_project(transport: GatewayTransport, project_id: str) -> dict[str, Any]:
    """Read one project visible to the authenticated caller."""
    path = f"/umrs/projects/{quote(project_id, safe='')}"
    result = transport.request("GET", path)
    return data_reply(result, "project")
