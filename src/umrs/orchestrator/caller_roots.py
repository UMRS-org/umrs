"""Per-caller host-path roots for endpoint launches (H-1, 2026-10-18).

A non-admin may bind into an endpoint container only host paths under its own
project and user data roots: the mount sources and a model path it names
itself. The site-wide prefixes (``endpoint_mounts.validate_mount_source``)
admit every user's home and every project's data, so they are not enough.

Shared by ``POST /umrs/endpoints/provision``, ``POST /umrs/endpoints/{job_id}/
upgrade`` and ``POST /umrs/jobs`` (``job_type=endpoint_provision``). The
check is lexical at request time on the UMRS host; the compute-node launcher
must re-check realpaths (symlink TOCTOU, paths only the node sees).
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

# The defaults follow the model registry's per-scope roots (PathValidator
# DEFAULT_ALLOWED_PATHS: /shared/projects/{project_id}, /shared/users/
# {owner_id}, /home/{owner_id}) plus the /projects/{project_id} layout the
# site prefixes carry; a site names its own with a comma-separated
# UMRS_ENDPOINT_CALLER_MOUNT_ROOTS ({project_id}, {user_id} placeholders).
DEFAULT_CALLER_MOUNT_ROOTS = (
    "/home/{user_id}",
    "/shared/users/{user_id}",
    "/shared/projects/{project_id}",
    "/projects/{project_id}",
)


def _safe_path_segment(value: str) -> bool:
    """A placeholder value that names exactly one directory."""
    return (
        bool(value)
        and value not in (".", "..")
        and not any(ch in value for ch in ("/", "\\", "\x00"))
    )


def _expand_mount_root(template: str, values: dict[str, str]) -> Path | None:
    """*template* with its placeholders filled, or None when one is unsafe."""
    for key, value in values.items():
        token = "{" + key + "}"
        if token not in template:
            continue
        if not _safe_path_segment(value):
            return None
        template = template.replace(token, value)
    if not template.startswith("/") or "{" in template:
        return None
    return Path(template).resolve(strict=False)


def caller_mount_roots(project_id: str, user_id: str) -> list[Path]:
    """The caller's own mount roots on this site."""
    raw = os.environ.get("UMRS_ENDPOINT_CALLER_MOUNT_ROOTS")
    templates = raw.split(",") if raw is not None else DEFAULT_CALLER_MOUNT_ROOTS
    values = {"project_id": project_id, "user_id": user_id}
    roots = [_expand_mount_root(t.strip(), values) for t in templates]
    return [root for root in roots if root is not None]


def under_root(source: str, roots: list[Path]) -> bool:
    path = Path(source).resolve(strict=False)
    return any(path == root or root in path.parents for root in roots)


def foreign_sources(sources: list[str], project_id: str, user_id: str) -> list[str]:
    """The *sources* outside the caller's own roots."""
    roots = caller_mount_roots(project_id, user_id)
    return [source for source in sources if not under_root(source, roots)]


def _source_of(spec: Any) -> str | None:
    if not isinstance(spec, dict):
        return None
    return str(spec.get("source") or "").strip() or None


def raw_mount_sources(mounts: Any) -> list[str]:
    """Mount sources of a raw ``mounts`` dict (the job spec shape), read the
    way ``endpoint_mounts.normalize_mounts`` reads it (non-dict items are
    dropped there, so they are skipped here)."""
    if not isinstance(mounts, dict):
        return []
    mcp = mounts.get("mcp_servers")
    specs = [*(mcp if isinstance(mcp, list) else [])]
    specs += [mounts.get("project_data"), mounts.get("rag_index")]
    return [source for source in map(_source_of, specs) if source is not None]


def caller_named_host_path(resolved: str, model_entry: dict[str, Any] | None) -> bool:
    """True when *resolved* is a host path the caller named itself: not a
    remote URI and not the authorised catalog entry's own ``storage_ref``."""
    if "://" in resolved:
        return False
    catalog_ref = str((model_entry or {}).get("storage_ref") or "")
    if not catalog_ref or "://" in catalog_ref:
        return True
    catalog_path = Path(catalog_ref).resolve(strict=False)
    return catalog_path != Path(resolved).resolve(strict=False)


def model_path_in_scope(
    resolved: str,
    model_entry: dict[str, Any] | None,
    *,
    project_id: str,
    user_id: str,
) -> bool:
    """A model path the caller may bind: not caller-named, or under its roots."""
    if not caller_named_host_path(resolved, model_entry):
        return True
    return under_root(resolved, caller_mount_roots(project_id, user_id))


# ── own models in approved folders (ADR-128 B5, 2026-12-22) ───────────────────
#
# A site's ``model_folders.approved_roots`` may lie outside the mount roots
# above. They count for one path only, the stored folder of the caller's own
# user-scope catalog entry, and never for a mount source or a path the caller
# names. A root without {user_id} is shared by every user of the site: a model
# may be registered below it, but it is nobody's own folder, so it never
# widens a launch. Such a model runs only if the caller mount roots cover it.


def _own_model_policy(
    model_entry: dict[str, Any] | None, user_id: str
) -> list[str] | None:
    """The site's approved root templates when they govern this entry: a
    user-scope model of *user_id* with a stored folder, on a site with the
    block. A malformed site file raises, as it does at registration."""
    entry = model_entry or {}
    own = entry.get("scope") == "user" and entry.get("owner_id") == user_id
    if not (own and user_id and entry.get("storage_ref")):
        return None
    from .site_config import get_site_config

    policy = get_site_config().model_folders
    return None if policy is None else policy.approved_roots


def _own_approved_roots(folder: str, templates: list[str], user_id: str) -> list[Path]:
    """The caller's own expanded roots that hold *folder* (registration rule)."""
    from umrs.model_registry.store.path_validator import (
        _approved_model_roots,
        _below_approved_root,
    )

    own = [template for template in templates if "{user_id}" in template]
    holding = []
    for root in _approved_model_roots(own, user_id):
        try:
            _below_approved_root(folder, [root])
        except ValueError:
            continue
        holding.append(root)
    return holding


def own_model_launch_roots(
    model_entry: dict[str, Any] | None,
    model_path: str | None,
    *,
    project_id: str,
    user_id: str,
) -> list[Path]:
    """The approved roots a launch of *model_path* needs beside the mount roots.

    Empty unless *model_path* is the stored folder of the caller's own model.
    Also empty when the mount roots already cover the folder: the node gate
    resolves the roots too, so a redundant root inside a directory the caller
    can write (``/home/alice/models``) could be re-pointed to pass anything.
    The root is stamped, not the model folder, for the same reason."""
    templates = _own_model_policy(model_entry, user_id)
    if not templates or not model_path:
        return []
    if caller_named_host_path(model_path, model_entry):
        return []
    if under_root(model_path, caller_mount_roots(project_id, user_id)):
        return []
    return _own_approved_roots(model_path, templates, user_id)


def own_model_folder_refusal(
    model_entry: dict[str, Any] | None, *, project_id: str, user_id: str
) -> str | None:
    """Why the caller's own model may not be launched from its stored folder.

    None when it may, and for every entry the approved roots do not govern
    (another scope, or a site without ``model_folders``)."""
    templates = _own_model_policy(model_entry, user_id)
    if templates is None:
        return None
    from umrs.model_registry.store.errors import PathNotAllowedError
    from umrs.model_registry.store.path_validator import validate_model_folder

    folder = str((model_entry or {}).get("storage_ref"))
    try:
        validate_model_folder(folder, templates, user_id)
    except PathNotAllowedError:
        return "is not a folder below this site's approved model roots"
    if under_root(folder, caller_mount_roots(project_id, user_id)):
        return None
    if _own_approved_roots(folder, templates, user_id):
        return None
    return (
        "is below an approved root shared by all users and outside your own "
        "project and user data roots"
    )


# ── launcher leg (H-1, 2026-10-19) ────────────────────────────────────────────


def caller_roots_json(
    project_id: str, user_id: str, extra_roots: Sequence[Path] = ()
) -> str:
    """The caller's mount roots as a JSON array for ``RIVAULT_CALLER_ROOTS_JSON``,
    then *extra_roots* (``own_model_launch_roots``).

    Blank project/user ids yield a *smaller* root list (the placeholder
    expansion rejects unsafe values), never a wider one — the compute-node
    gate then enforces only what survives."""
    import json as _json

    roots = [*caller_mount_roots(project_id, user_id), *extra_roots]
    return _json.dumps([str(root) for root in roots])


def apply_caller_roots_env(
    env_vars: dict[str, str],
    *,
    tier: str | None = None,
    is_admin: bool | None = None,
    project_id: str,
    user_id: str | None,
    model_entry: dict[str, Any] | None = None,
    model_path: str | None = None,
) -> dict[str, str]:
    """Stamp ``RIVAULT_CALLER_ROOTS_JSON`` into a launch env for non-admin
    seams (HTTP provision and the durable adapter both call here with a bare
    keyword instead of an inline branch — the fat callers stay at baseline,
    and this layer stays jobs/api-neutral for the import boundary).

    Admins (``is_admin``) and system tiers (``tier == "system"``) skip the
    gate — their launch carries no caller root list and the worker's
    realpath gate then stays off (legacy path).

    *model_entry* and *model_path* are what this launch serves: an own model
    in an approved folder adds the approved root that holds it."""
    if is_admin is True or tier == "system":
        return env_vars
    caller = user_id or ""
    extra = own_model_launch_roots(
        model_entry, model_path, project_id=project_id, user_id=caller
    )
    env_vars.setdefault(
        "RIVAULT_CALLER_ROOTS_JSON", caller_roots_json(project_id, caller, extra)
    )
    return env_vars


def caller_mount_escapes(named_sources: dict[str, str], roots: list[Path]) -> list[str]:
    """Names of resolved sources escaping every root (cross-check of the
    compute-node launcher gate in ``mini-rivault-llm/serve-model.slurm`` —
    keep the bucket there in literal sync).

    Empty sources are skipped (legacy fallbacks); each remaining path is
    fully resolved (symlinks + ``..``) before its prefix test, so a symlink
    that points elsewhere after the request-time approval (TOCTOU) is
    caught here."""
    violations: list[str] = []
    for name, source in named_sources.items():
        if not source:
            continue
        resolved = Path(source).expanduser().resolve()
        if not any(root == resolved or root in resolved.parents for root in roots):
            violations.append(f"{name}={resolved}")
    return violations


__all__ = [
    "DEFAULT_CALLER_MOUNT_ROOTS",
    "apply_caller_roots_env",
    "caller_mount_escapes",
    "caller_mount_roots",
    "caller_named_host_path",
    "caller_roots_json",
    "foreign_sources",
    "model_path_in_scope",
    "own_model_folder_refusal",
    "own_model_launch_roots",
    "raw_mount_sources",
    "under_root",
]
