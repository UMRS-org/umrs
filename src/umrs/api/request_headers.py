"""Request headers read under their neutral and R4 names (U3 S6b, ADR-117).

FastAPI dependencies over :mod:`umrs.shared.compat_names`, so a route keeps
its parameter and body while reading ``x-umrs-<name>`` first, then
``x-r4-<name>``. A leaf module: ``identity`` imports ``workflows``, so the
routes cannot depend on ``identity`` for these.
"""

from __future__ import annotations

from collections.abc import Callable

from fastapi import Request

from umrs.knowledge.actors import AGENT_ACTOR, HUMAN_ACTOR
from umrs.shared.compat_names import header, is_agent_request, is_scoped_request

from .typed_errors import PlatformError, raise_typed


def session_id_header(request: Request) -> str | None:
    """The caller's companion session id under either name; None when absent."""
    return header(request.headers, "session-id") or None


def caller_actor(request: Request) -> str:
    """``agent`` for a request an actor header marks or a work level's scope
    token accompanies, else ``user``. The scope token is not checked here: it
    only lowers the sender's own rights (ADR-118 D-7)."""
    marked = is_agent_request(request.headers) or is_scoped_request(request.headers)
    return AGENT_ACTOR if marked else HUMAN_ACTOR


def refuse_agent(
    request: Request, error: Callable[[str, str], PlatformError], what: str
) -> None:
    """Refuse (``forbidden`` of *error*'s family) a request marked as an
    agent's. A work level alone is let through: a client passes on its user's
    own answer from inside one too."""
    if is_agent_request(request.headers):
        raise_typed(
            error("forbidden", f"{what} is a person's decision, not an agent's")
        )


def require_person(
    request: Request, error: Callable[[str, str], PlatformError], what: str
) -> None:
    """Refuse (``forbidden`` of *error*'s family) an agent's request and one
    made inside a work level: *what* is for a person to decide."""
    if caller_actor(request) == AGENT_ACTOR:
        raise_typed(
            error("forbidden", f"{what} is a person's decision, not an agent's")
        )


__all__ = ["caller_actor", "refuse_agent", "require_person", "session_id_header"]
