"""Request headers read under their neutral and R4 names (U3 S6b, ADR-117).

FastAPI dependencies over :mod:`umrs.shared.compat_names`, so a route keeps
its parameter and body while reading ``x-umrs-<name>`` first, then
``x-r4-<name>``. A leaf module: ``identity`` imports ``workflows``, so the
routes cannot depend on ``identity`` for these.
"""

from __future__ import annotations

from fastapi import Request

from umrs.knowledge.actors import AGENT_ACTOR, HUMAN_ACTOR
from umrs.shared.compat_names import header, is_agent_request, is_scoped_request


def session_id_header(request: Request) -> str | None:
    """The caller's companion session id under either name; None when absent."""
    return header(request.headers, "session-id") or None


def caller_actor(request: Request) -> str:
    """``agent`` for a request an actor header marks or a work level's scope
    token accompanies, else ``user``. The scope token is not checked here: it
    only lowers the sender's own rights (ADR-118 D-7)."""
    marked = is_agent_request(request.headers) or is_scoped_request(request.headers)
    return AGENT_ACTOR if marked else HUMAN_ACTOR


__all__ = ["caller_actor", "session_id_header"]
