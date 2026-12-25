"""Which key a built-in model step sends to its ``api_base``."""

from __future__ import annotations

import os
from typing import Any

from umrs.shared.compat_names import PLATFORM_GATEWAY_NAMES

_PLATFORM_BASES = ("OPENAI_BASE_URL", *PLATFORM_GATEWAY_NAMES)


def step_model_key(config: dict[str, Any], api_base: str | None) -> str | None:
    """The key for *api_base*, or None.

    The config's own ``api_key`` first. A site endpoint the router chose gets
    the site's service key, read here so that the config, the payload and the
    results never hold it. ``OPENAI_API_KEY`` goes only to the platform's own
    base, never to a host a workflow pinned.
    """
    if config.get("api_key"):
        return str(config["api_key"])
    if not api_base:
        return None
    routing = config.get("_routing") or {}
    if routing.get("uses_site_key") and api_base == routing.get("api_base"):
        from umrs.knowledge.llm_chat import resolve_service_key

        return resolve_service_key()
    bases = {os.environ.get(name, "").rstrip("/") for name in _PLATFORM_BASES}
    if api_base.rstrip("/") in bases:
        return os.environ.get("OPENAI_API_KEY")
    return None
