"""The caller's own HPC account and project links over HTTPS.

Adding, verifying, rotating and revoking the account are not here: they need
the person's SSH and local signing.
"""

from __future__ import annotations

import os
from typing import Any
from urllib.parse import quote

from umrs.client.http_reply import data_reply
from umrs.client.transport import GatewayTransport

_HPC = "/umrs/sites/me/hpc"
#: Set in every command an r4 assistant runs (``r4.knowledge.COMPANION_SHELL_ENV``).
_ASSISTANT_SHELL = "R4_COMPANION_SESSION"


def _mark_assistant(transport: GatewayTransport) -> None:
    """A link is the person's own act: the server refuses a marked request."""
    if os.environ.get(_ASSISTANT_SHELL, "").strip() not in ("", "0"):
        transport.actor = "agent"


def show(transport: GatewayTransport) -> dict[str, Any]:
    """Read the caller's account and links at this site."""
    return data_reply(transport.request("GET", _HPC), "account")


def link(
    transport: GatewayTransport, project_id: str, slurm_account: str
) -> dict[str, Any]:
    """Link one of the caller's projects to an allocation the site lists."""
    _mark_assistant(transport)
    body = {"project_id": project_id, "slurm_account": slurm_account}
    return data_reply(
        transport.request("POST", f"{_HPC}/links", json_body=body), "link"
    )


def unlink(transport: GatewayTransport, project_id: str) -> dict[str, Any]:
    """Remove the caller's link of one project."""
    _mark_assistant(transport)
    path = f"{_HPC}/links/{quote(project_id, safe='')}"
    reply = data_reply(transport.request("DELETE", path), "status")
    # The answer's own status is "deleted"; the printers read "ok" as success.
    if reply["status"] == "deleted":
        return {"status": "ok", "unlinked": project_id}
    return reply
