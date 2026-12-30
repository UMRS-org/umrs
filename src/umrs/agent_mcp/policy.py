"""Local workflow veto for UMRS's agent MCP adapter.

Server-side authorization remains authoritative. This optional mirror of the
companion policy lets an operator confine a particular agent installation.

The ``read_only`` switch owner is the UMRS agent-MCP maintainer (D-66). End
date: 2027-06-30, when the switch must be renewed or removed.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from umrs_protocol.workflows import WORKFLOW_MUTATION_OPERATIONS, WORKFLOW_OPERATIONS

DEFAULT_POLICY: dict[str, Any] = {
    "version": "1",
    "defaults": {operation: True for operation in WORKFLOW_OPERATIONS},
    "projects": {},
    "agents": {},
}


def _mutations_denied() -> dict[str, bool]:
    operations = {operation: True for operation in WORKFLOW_OPERATIONS}
    operations.update({operation: False for operation in WORKFLOW_MUTATION_OPERATIONS})
    return operations


def _read_raw_policy() -> dict[str, Any] | None:
    path = os.environ.get("UMRS_WORKFLOW_POLICY_FILE", "")
    if not path:
        return dict(DEFAULT_POLICY)
    try:
        loaded = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(loaded, dict):
        return None
    raw = dict(DEFAULT_POLICY)
    raw.update(loaded)
    return raw if _valid_policy_flags(raw) else None


def _valid_operation_flags(override: Any) -> bool:
    if not isinstance(override, dict):
        return False
    return all(
        isinstance(value, bool)
        for name, value in override.items()
        if name in WORKFLOW_OPERATIONS
    )


def _valid_policy_flags(raw: dict[str, Any]) -> bool:
    if "read_only" in raw and not isinstance(raw["read_only"], bool):
        return False
    if not _valid_operation_flags(raw.get("defaults")):
        return False
    for section in ("projects", "agents"):
        overrides = raw.get(section)
        if not isinstance(overrides, dict):
            return False
        if not all(_valid_operation_flags(override) for override in overrides.values()):
            return False
    return True


def _merge_operations(target: dict[str, Any], override: object) -> None:
    if not isinstance(override, dict):
        return
    for name, value in override.items():
        if name in WORKFLOW_OPERATIONS:
            target[name] = value


def read_only_enabled() -> bool:
    """Return the global mutation veto, failing closed on an invalid policy."""
    raw = _read_raw_policy()
    return raw is None or raw.get("read_only", False) is True


def load_policy(
    project_id: str | None = None, agent_id: str | None = None
) -> dict[str, bool]:
    raw = _read_raw_policy()
    if raw is None:
        return _mutations_denied()
    operations = dict(raw.get("defaults", {}))
    projects = raw.get("projects") if isinstance(raw.get("projects"), dict) else {}
    agents = raw.get("agents") if isinstance(raw.get("agents"), dict) else {}
    _merge_operations(operations, projects.get(project_id or ""))
    _merge_operations(operations, agents.get(agent_id or ""))
    return {
        operation: operations.get(operation, False)
        for operation in WORKFLOW_OPERATIONS
    }
