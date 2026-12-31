"""
Workflow Registry Handler — bridges ZMQ protocol to workflow registry operations.

Provides handle_workflow_command() for the server to call from its ZMQ loop.
Uses a JSON file catalog for lightweight workflow registration (mirrors the
model_registry_handler.py pattern).

Supported commands (via TaskCmd):
  LIST_WORKFLOWS  — list all registered workflows (with optional scope/user filter)

Also provides register_workflow() for internal use (auto-registration on upload).

Catalog file: <resolved UMRS config dir>/workflow_catalog.json
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from umrs_protocol.endpoint_policy import is_gate_step

from umrs.knowledge.run_graph import admitted_run_graph
from umrs.server import workflow_batch
from umrs.server.run_endpoint_listing import (
    check_trigger_overrides,
    run_starts_endpoints,
    trigger_endpoint_plan,
)
from umrs.server.selection_verify import queue_verification
from umrs.server.workflow_catalog_versions import (
    CATALOG_LAYOUT,
    PENDING_KEY,
    file_lock,
    migrate_catalog,
    retire_version_files,
    sweep_pending_removals,
)
from umrs.server.workflow_selection import admit_run as admit_selection
from umrs.server.workflow_serving_view import job_only_serving, safe_serving
from umrs.server.workflow_versions import (
    CODE_UNAVAILABLE,
    WorkflowVersionError,
    default_entry,
    requested_version,
    sort_versions_desc,
    split_version_ref,
    tree_digest_or_none,
    version_sort_key,
)
from umrs.shared.access_scopes import ResourceCaller, access_admits, share_project
from umrs.shared.config import get_resolved_umrs_subdir
from umrs.shared.workflow_execution_access import (
    SIGNED_STEP_IMAGES_SPEC_KEY,
    VERIFIED_PROJECT_SPEC_KEY,
)

if TYPE_CHECKING:
    from umrs.server.job_tracking_handler import DurableJobCommandBackend

logger = logging.getLogger(__name__)


def _iso_utc(timestamp: float | None = None) -> str:
    """Naive UTC ISO text, preserving this API's existing timestamp shape."""
    value = (
        datetime.now(UTC)
        if timestamp is None
        else datetime.fromtimestamp(timestamp, UTC)
    )
    return value.replace(tzinfo=None).isoformat()


_CATALOG_LOCK = threading.Lock()

# ADR-080: circle membership resolver hook for access-admit decisions.
# The default resolves through the UMRS default pool (0119 authority,
# ADR-086); tests replace it via ``set_workflow_circles_resolver``.
_circles_resolver_hook: Callable[[str], list[str]] | None = None
_circles_resolver_ready = False
_circles_resolver_lock = threading.Lock()


def set_workflow_circles_resolver(resolver: Callable[[str], list[str]] | None) -> None:
    """Tests / boot code replace the circle resolver (None = default pool)."""
    global _circles_resolver_hook, _circles_resolver_ready
    with _circles_resolver_lock:
        _circles_resolver_hook = resolver
        _circles_resolver_ready = True


def _default_circles_resolver() -> Callable[[str], list[str]]:
    def resolve(user_id: str) -> list[str]:
        from umrs.shared.pg import get_default_sync_pool, pg_configured_from_env

        if not pg_configured_from_env():
            return []
        from umrs.shared.circle_membership import circle_refs_for_user

        pool = get_default_sync_pool()
        conn = pool.getconn()
        try:
            return circle_refs_for_user(conn, user_id)
        finally:
            pool.putconn(conn)

    return resolve


def _resolve_circles(user_id: str) -> list[str]:
    """Active circle refs for an access decision; fail-closed ([]) on error."""
    global _circles_resolver_ready, _circles_resolver_hook
    with _circles_resolver_lock:
        if not _circles_resolver_ready:
            _circles_resolver_hook = _default_circles_resolver()
            _circles_resolver_ready = True
        resolver = _circles_resolver_hook
    if resolver is None or not user_id:
        return []
    try:
        return resolver(user_id)
    except Exception:
        logger.warning(
            "workflow circle resolution failed for %s", user_id, exc_info=True
        )
        return []


def _catalog_path() -> str:
    """Return path to the JSON workflow catalog file.

    ``UMRS_WORKFLOW_STATE_DIR`` (set in umrs-front compose to a bind-mounted
    dir) relocates the catalog off container tmpfs so registrations survive
    restarts; default preserves the legacy config-dir location.
    """
    state_dir = os.environ.get("UMRS_WORKFLOW_STATE_DIR", "").strip()
    if state_dir:
        return os.path.join(state_dir, "workflow_catalog.json")
    return get_resolved_umrs_subdir("workflow_catalog.json")


def _read_catalog() -> dict[str, Any]:
    """The catalog file as stored; a missing one is an empty, current-layout
    catalog (nothing to migrate)."""
    path = _catalog_path()
    if not os.path.exists(path):
        return {"workflows": [], "layout": CATALOG_LAYOUT}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _load_catalog() -> dict[str, Any]:
    """Load the workflow catalog; one written before ADR-113 is migrated to
    per-version directories first (D-8, :mod:`workflow_catalog_versions`)."""
    catalog = _read_catalog()
    if catalog.get("layout") != CATALOG_LAYOUT:
        catalog = _migrated_catalog()
    return catalog


def ensure_catalog_layout() -> None:
    """Migrate a pre-ADR-113 catalog now (D-8): an upload writes its
    version directory inside the name's directory, which must not still be
    the name's shared tree."""
    with _CATALOG_LOCK:
        _load_catalog()


def _migrated_catalog() -> dict[str, Any]:
    """Migrate under a cross-process lock (the fronts share the state dir);
    the catalog is re-read inside it, so only the first process moves files."""
    with file_lock(f"{_catalog_path()}.migrate.lock"):
        catalog = _read_catalog()
        if migrate_catalog(catalog):
            _save_catalog(catalog)
    return catalog


def _save_catalog(catalog: dict[str, Any]) -> None:
    """Save workflow catalog to JSON file.

    All four umrs-front cluster servers share one state dir; writes go
    tmp-then-os.replace so the four process writers never truncate each
    other's concurrent read.
    """
    path = _catalog_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = f"{path}.{os.getpid()}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(catalog, f, indent=2, ensure_ascii=False, default=str)
    os.replace(tmp_path, path)


#: Name-level fields a new version inherits from the name's current rows
#: (ADR-113 D-5 access, D-7 trigger pin, D-8 adoption).
_NAME_LEVEL_FIELDS = ("access", "trigger_version", "triggers_disabled", "adopted_as")


def _step_meta(step: dict[str, Any]) -> dict[str, Any]:
    depends_on = step.get("depends_on")
    meta = {
        "name": step.get("name", ""),
        "entrypoint": step.get("entrypoint", ""),
        "depends_on": list(depends_on) if isinstance(depends_on, list) else [],
        "description": step.get("description", ""),
    }
    meta.update(_step_endpoint_meta(step))
    return meta


def _step_endpoint_meta(step: dict[str, Any]) -> dict[str, Any]:
    """What ``workflow show`` needs to draw a serving step: the model it
    routes to (``model`` / ``model_type`` / ``requires``), whether it is a
    gate, and its ``endpoint`` block as uploaded. Only the keys the step
    sets, so a step without them keeps its old catalog shape."""
    keys = ("model", "model_type", "requires", "endpoint")
    meta = {key: step[key] for key in keys if step.get(key) is not None}
    if is_gate_step(step):
        meta["gate"] = True
    step_type = _step_type(step)
    if step_type:
        meta["step_type"] = step_type
    return meta


def _step_type(step: dict[str, Any]) -> str | None:
    """``manual_gate`` / ``gate`` / ``model`` (it routes to a model), else
    None (a plain step keeps its old catalog shape)."""
    if step.get("manual_gate"):
        return "manual_gate"
    if is_gate_step(step):
        return "gate"
    if any(step.get(key) for key in ("model", "model_type", "requires")):
        return "model"
    return None


def public_results(results: dict[str, Any]) -> dict[str, Any]:
    """A run's results without its runner-private ``_``-prefixed keys
    (``_routing``, ``_endpoint_ensure``, ``_serving_plan``: endpoint ids, an
    api base, ensure rows). The run's status carries the allowlisted
    ``serving`` view instead (slice 5a)."""
    return {k: v for k, v in dict(results or {}).items() if not str(k).startswith("_")}


def catalog_steps(workflow_json: dict[str, Any]) -> list[dict[str, Any]]:
    """The steps a catalog row and the describe carry: name, entrypoint, the
    DAG edges and the description. Before, only name and entrypoint were
    kept, so ``r4 workflow show --graph`` / ``watch`` put every step at the
    first level (tutorial dry run 2026-11-23)."""
    steps = workflow_json.get("steps")
    if not isinstance(steps, list):
        return []
    return [_step_meta(step) for step in steps if isinstance(step, dict)]


def _catalog_entry(
    workflow_name: str,
    version: str,
    user_id: str,
    source_path: str,
    workflow_json: dict[str, Any],
    scope: str,
    description: str | None,
    source_sha256: str | None,
) -> dict[str, Any]:
    """A catalog row as :func:`register_workflow` writes it."""
    steps_meta = catalog_steps(workflow_json)
    return {
        "name": workflow_name,
        "version": version,
        "user_id": user_id,
        "source_path": source_path,
        "source_sha256": source_sha256,
        "scope": scope,
        "access": [],
        "description": description or workflow_json.get("description", ""),
        "steps": steps_meta,
        "requirements": workflow_json.get("requirements", []),
        "registered_at": _iso_utc(),
    }


def _name_rows(
    entries: list[dict[str, Any]], workflow_name: str, owner: str
) -> list[dict[str, Any]]:
    return [
        e
        for e in entries
        if e.get("name") == workflow_name and e.get("user_id") == owner
    ]


def _inherited_fields(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """What a new version takes over from (owner, name)'s current default
    row: its access list (D-5), trigger pin and adoption marks."""
    current = default_entry(rows)
    if current is None:
        return {}
    return {k: current[k] for k in _NAME_LEVEL_FIELDS if k in current}


def _same_version_row(
    entries: list[dict[str, Any]], entry: dict[str, Any]
) -> dict[str, Any] | None:
    key = ("name", "version", "scope", "user_id")
    for existing in entries:
        if all(existing.get(k) == entry[k] for k in key):
            return existing
    return None


def _version_conflict(
    existing: dict[str, Any], entry: dict[str, Any]
) -> dict[str, Any] | None:
    """Other files under a registered version: refused by name (D-2); a
    row without code (D-8) may get any files back."""
    old, new = existing.get("source_sha256"), entry.get("source_sha256")
    if not (old and new) or old == new or existing.get("code") == CODE_UNAVAILABLE:
        return None
    return {
        "status": "error",
        "code": "workflows.version_exists",
        "message": (
            f"Workflow '{entry['name']}' version {entry['version']} already "
            "exists with different content; bump `version`"
        ),
    }


def _reregistered(existing: dict[str, Any], entry: dict[str, Any]) -> dict[str, Any]:
    """The same (name, version, scope, owner) again. Versions are immutable
    (ADR-113 D-2): other files are refused by name; the same files are a
    no-op (``unchanged``); a row without code (D-8) gets its files back.
    An unchanged row also keeps the provenance (ADR-108 D-6) it was first
    registered with: a re-upload never rewrites the recorded commit."""
    conflict = _version_conflict(existing, entry)
    if conflict is not None:
        return conflict
    unchanged = (
        existing.get("code") != CODE_UNAVAILABLE
        and bool(existing.get("source_sha256"))
        and existing.get("source_sha256") == entry.get("source_sha256")
    )
    kept = {k: existing[k] for k in _NAME_LEVEL_FIELDS if k in existing}
    if unchanged:
        kept["registered_at"] = existing.get("registered_at")
        entry = {k: v for k, v in entry.items() if k != "provenance"}
    existing.pop("code", None)
    existing.update(entry)
    existing.update(kept)
    return {"status": "ok", "unchanged": unchanged, "workflow": existing}


def register_workflow(
    workflow_name: str,
    version: str,
    user_id: str,
    source_path: str,
    workflow_json: dict[str, Any],
    scope: str = "user",
    description: str | None = None,
    *,
    source_sha256: str | None = None,
    provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Register one version of a workflow in the catalog.

    Called by the upload handler (auto-registration) and the adopt route.
    ``source_path`` is that version's own directory; ``source_sha256`` its
    digest (computed here when not given). A version is immutable (ADR-113
    D-2): registering (name, version, scope, owner) again with other files
    is refused (``code: workflows.version_exists``), with the same files it
    is a no-op (``unchanged: true``). A new version inherits the name's
    access list and trigger pin (D-5, D-7). ``provenance`` is the upload's
    cleaned, client-reported source commit (ADR-108 D-6), kept on the row;
    an unchanged re-registration keeps the provenance it first recorded.

    Returns a dict with "status" ("ok" or "error") and details.
    """
    digest = source_sha256 or tree_digest_or_none(source_path)
    entry = _catalog_entry(
        workflow_name,
        version,
        user_id,
        source_path,
        workflow_json,
        scope,
        description,
        digest,
    )
    if provenance:
        entry["provenance"] = dict(provenance)
    with _CATALOG_LOCK:
        catalog = _load_catalog()
        rows = catalog.setdefault("workflows", [])
        existing = _same_version_row(rows, entry)
        if existing is not None:
            result = _reregistered(existing, entry)
        else:
            entry.update(_inherited_fields(_name_rows(rows, workflow_name, user_id)))
            rows.append(entry)
            result = {"status": "ok", "unchanged": False, "workflow": entry}
        if result["status"] == "ok":
            sweep_pending_removals(catalog)
            _save_catalog(catalog)
    if result["status"] == "ok":
        _log_registration(result, scope)
    return result


def _log_registration(result: dict[str, Any], scope: str) -> None:
    entry = result["workflow"]
    verb = "unchanged" if result["unchanged"] else "registered"
    result["message"] = f"Workflow '{entry['name']}' v{entry['version']} {verb}"
    logger.info(
        "Workflow %s: %s v%s (user=%s, scope=%s, %d steps)",
        verb,
        entry["name"],
        entry["version"],
        entry["user_id"],
        scope,
        len(entry.get("steps") or []),
    )


def _row_matches(
    entry: dict[str, Any],
    workflow_name: str,
    user_id: str,
    scope: str | None,
    version: str | None,
) -> bool:
    return (
        entry.get("name") == workflow_name
        and entry.get("user_id") == user_id
        and (scope is None or entry.get("scope", "user") == scope)
        and (version is None or str(entry.get("version")) == version)
    )


def _drop_rows(catalog: dict[str, Any], removed: list[dict[str, Any]]) -> list[str]:
    """Drop *removed* from *catalog*; their files go now or once no run
    references them (D-6). Returns the deferred paths."""
    catalog["workflows"] = [
        e for e in catalog.get("workflows", []) if not any(e is r for r in removed)
    ]
    deferred = retire_version_files(catalog, removed)
    sweep_pending_removals(catalog)
    return deferred


def unregister_workflow(
    workflow_name: str,
    *,
    user_id: str,
    scope: str | None = None,
    version: str | None = None,
) -> dict[str, Any]:
    """Remove workflow registrations from the catalog.

    Deletes exactly the entries that match ``(name, user_id, scope?,
    version?)``: one version, or every version of the name (ADR-113 D-6).
    Ownership is decided by the caller (REST layer checks admin OR owner;
    system scope requires admin); this function enforces the match. The
    removed versions' files go too, unless a queued or running run still
    references them: then they are removed once no run does.

    Returns ``{"status": "ok", "removed": n, "versions": [...], "deferred":
    m}``; ``removed == 0`` when no matching registration exists (caller maps
    to 404).
    """
    deferred: list[str] = []
    with _CATALOG_LOCK:
        catalog = _load_catalog()
        removed = [
            e
            for e in catalog.get("workflows", [])
            if _row_matches(e, workflow_name, user_id, scope, version)
        ]
        if removed:
            deferred = _drop_rows(catalog, removed)
            _save_catalog(catalog)
    logger.info(
        "Unregistered workflow: %s (user=%s, scope=%s, version=%s, removed=%d, "
        "files deferred=%d)",
        workflow_name,
        user_id,
        scope or "*",
        version or "*",
        len(removed),
        len(deferred),
    )
    return {
        "status": "ok",
        "removed": len(removed),
        "versions": sort_versions_desc(e.get("version") for e in removed),
        "deferred": len(deferred),
    }


def sweep_removed_versions(ignore_job_ids: frozenset[str] = frozenset()) -> None:
    """Remove the files of deleted versions no run references any more
    (ADR-113 D-6); a run that just ended passes its own durable job, which
    the job store still shows running. Best effort, never raises."""
    try:
        with _CATALOG_LOCK:
            catalog = _load_catalog()
            if catalog.get(PENDING_KEY) and sweep_pending_removals(
                catalog, ignore_job_ids=ignore_job_ids
            ):
                _save_catalog(catalog)
    except Exception:  # a later sweep retries
        logger.warning("sweeping deleted workflow versions failed", exc_info=True)


def _list_payload(payload_str: str) -> dict[str, Any]:
    try:
        payload = json.loads(payload_str) if payload_str else {}
    except json.JSONDecodeError:
        payload = {}
    return payload if isinstance(payload, dict) else {}


def _handle_list_workflows(client_id: str, payload_str: str) -> str:
    """List registered workflows, optionally filtered by scope or user.

    One row per (owner, name, scope) with ``version`` = the default version
    (ADR-113 D-3) and ``versions`` = every registered version, highest
    first; ``all_versions: true`` lists one row per version instead.

    Payload JSON (all optional):
      - scope: "user" | "system" — filter by scope
      - user_id: str — filter by owner
      - name: str — filter by workflow name (substring match)
      - include_shared_for: str — also append entries whose ADR-080 access
        list admits this caller (marked ``shared: true``)
      - verified_project: str — the caller's gateway-verified project (for
        project-scoped access entries)
      - include_system: bool — also append the platform's ``system``-scope
        workflows (every user may run them; an owner filter used to hide them)
      - all_versions: bool — one row per registered version
    """
    payload = _list_payload(payload_str)
    with _CATALOG_LOCK:
        catalog = _load_catalog()
    workflows = _filtered_workflows(catalog.get("workflows", []), payload)
    _append_shared_workflows(workflows, catalog.get("workflows", []), payload)
    _append_system_workflows(workflows, catalog.get("workflows", []), payload)
    workflows = rows_by_name(workflows, all_versions=bool(payload.get("all_versions")))

    return json.dumps(
        {
            "status": "ok",
            "count": len(workflows),
            "workflows": workflows,
        },
        default=str,
    )


def rows_by_name(
    rows: list[dict[str, Any]], *, all_versions: bool = False
) -> list[dict[str, Any]]:
    """Group catalog rows by (owner, name, scope): the default version's row
    with ``versions`` (ADR-113 D-3), or every version's row (highest first)
    when *all_versions*; groups keep their first row's order."""
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in rows:
        key = (row.get("user_id"), row.get("name"), row.get("scope"))
        groups.setdefault(key, []).append(row)
    out: list[dict[str, Any]] = []
    for group in groups.values():
        versions = sort_versions_desc(r.get("version") for r in group)
        chosen = (
            sorted(
                group, key=lambda r: version_sort_key(r.get("version")), reverse=True
            )
            if all_versions
            else [default_entry(group) or group[0]]
        )
        out.extend({**row, "versions": versions} for row in chosen)
    return out


def _filtered_workflows(
    workflows: list[dict[str, Any]], payload: dict[str, Any]
) -> list[dict[str, Any]]:
    """Scope/user/name filters straight from the list payload."""
    scope_f = payload.get("scope")
    user_f = payload.get("user_id")
    name_f = (payload.get("name") or "").lower()
    return [
        w
        for w in workflows
        if (not scope_f or w.get("scope") == scope_f)
        and (not user_f or w.get("user_id") == user_f)
        and (not name_f or name_f in w.get("name", "").lower())
    ]


def _shared_candidate(entry: dict[str, Any], seen: set, name_f: str) -> bool:
    """May this catalog entry even be offered as a shared row?"""
    key = (entry.get("name"), entry.get("version"), entry.get("user_id"))
    return (
        key not in seen
        and entry.get("scope") != "system"
        and (not name_f or name_f in entry.get("name", "").lower())
    )


def _append_shared_workflows(
    workflows: list[dict[str, Any]],
    catalog_entries: list[dict[str, Any]],
    payload: dict[str, Any],
) -> None:
    """ADR-080: append entries whose access list admits the payload's
    caller, marked ``shared: true`` (never silently)."""
    include_for = (
        payload.get("include_shared_for") if isinstance(payload, dict) else None
    )
    if not include_for:
        return
    caller = ResourceCaller(
        str(include_for),
        share_project(payload.get("verified_project")) or "",
        circles_resolver=lambda: _resolve_circles(str(include_for)),
    )
    name_f = (payload.get("name") or "").lower()
    seen = {(w.get("name"), w.get("version"), w.get("user_id")) for w in workflows}
    for entry in catalog_entries:
        if not _shared_candidate(entry, seen, name_f):
            continue
        if access_admits(entry.get("access"), caller):
            marked = dict(entry)
            marked["shared"] = True
            workflows.append(marked)
            seen.add((entry.get("name"), entry.get("version"), entry.get("user_id")))


def _append_system_workflows(
    workflows: list[dict[str, Any]],
    catalog_entries: list[dict[str, Any]],
    payload: dict[str, Any],
) -> None:
    """Append ``system``-scope entries when the payload asks (a caller's own
    list is owner-filtered, which dropped the platform workflows every user
    may run — review 2026-10-04). The name filter still applies."""
    if not (isinstance(payload, dict) and payload.get("include_system")):
        return
    name_f = (payload.get("name") or "").lower()
    seen = {(w.get("name"), w.get("version"), w.get("user_id")) for w in workflows}
    for entry in catalog_entries:
        if _system_candidate(entry, seen, name_f):
            workflows.append(entry)
            seen.add((entry.get("name"), entry.get("version"), entry.get("user_id")))


def _system_candidate(entry: dict[str, Any], seen: set, name_f: str) -> bool:
    """A system-scope entry not listed yet that matches the name filter."""
    key = (entry.get("name"), entry.get("version"), entry.get("user_id"))
    return (
        entry.get("scope") == "system"
        and key not in seen
        and (not name_f or name_f in entry.get("name", "").lower())
    )


def _handle_unregister_workflow(client_id: str, payload_str: str) -> str:
    """ZMQ command path mirroring the REST DELETE.

    Payload JSON:
      - name (required): workflow name (``name@X`` names one version)
      - scope (optional): only delete entries with this scope
      - version (optional): only this version (ADR-113 D-6)

    Authorization (admin/owner) is enforced by the authenticated caller
    identity that reaches this handler — same trust as REGISTER/UPLOAD.
    """
    try:
        payload = json.loads(payload_str) if payload_str else {}
        name, version = requested_version(
            str(payload.get("name", "")).strip(), payload.get("version")
        )
    except (json.JSONDecodeError, AttributeError, ValueError) as exc:
        return json.dumps({"status": "error", "message": f"invalid payload: {exc}"})
    if not name:
        return json.dumps({"status": "error", "message": "name is required"})
    result = unregister_workflow(
        name, user_id=client_id, scope=payload.get("scope"), version=version
    )
    if result["removed"] == 0:
        shown = f"'{name}'" + (f" version {version}" if version else "")
        return json.dumps({"status": "error", "message": f"Workflow {shown} not found"})
    return json.dumps(result)


def _workflow_identity_provenance(
    params: dict[str, Any],
    *,
    identity_verified: bool = False,
) -> str:
    from umrs.api.workflow_auth import strict_auth_mode

    project_id = _workflow_project_id(params)
    if project_id == "default":
        return "unverified"
    if strict_auth_mode():
        return "gateway_verified" if identity_verified else "unverified"
    return "mvp_claim"


def _workflow_project_id(params: Any) -> str:
    if isinstance(params, dict) and isinstance(params.get("project_id"), str):
        project_id = params["project_id"].strip()
        if project_id:
            return project_id
    return "default"


def _verified_caller_project(params: Any, identity_verified: bool) -> str | None:
    """ADR-080: project-scoped sharing admits only a gateway-verified
    project (never an unverified claim, never the ``default`` bucket)."""
    if not identity_verified:
        return None
    return share_project(_workflow_project_id(params))


def _workflow_run_context(
    workflow_name: str,
    client_id: str,
    source_path: str | None = None,
    *,
    caller_project: str | None = None,
    version: str | None = None,
) -> tuple[str, dict[str, Any], int]:
    if source_path is None:
        # A durable job without a usable source_path: resolved like a
        # trigger (ADR-074 D-8, ADR-080), never another owner's same-named
        # workflow, and the version the job pinned (ADR-113 D-4).
        # *caller_project* is the job's own project only when the server
        # recorded it as gateway-verified (:func:`durable_job_verified_project`).
        entry = resolve_workflow_for_caller(
            workflow_name, client_id, caller_project=caller_project, version=version
        )
        if entry is None:
            raise ValueError(f"Workflow '{workflow_name}' not found in registry")
        require_code(entry)
        source_path = entry.get("source_path", "")

    if not source_path or not os.path.isdir(source_path):
        raise ValueError(f"Workflow source path not found: {source_path}")

    wf_json_path = os.path.join(source_path, "workflow.json")
    if not os.path.isfile(wf_json_path):
        raise ValueError(f"workflow.json missing at {source_path}")

    try:
        with open(wf_json_path, encoding="utf-8") as handle:
            workflow_json = json.load(handle)
    except Exception as exc:
        raise ValueError(f"Failed to load workflow.json: {exc}") from exc

    return source_path, workflow_json, len(workflow_json.get("steps", []))


def require_code(entry: dict[str, Any]) -> None:
    """Refuse by name a version whose files are gone (ADR-113 D-8)."""
    if entry.get("code") == CODE_UNAVAILABLE:
        raise WorkflowVersionError(
            "workflows.code_unavailable",
            f"Workflow '{entry.get('name')}' version {entry.get('version')} has no "
            "code on this server: its files were overwritten while every version "
            "shared one directory (before ADR-113); upload that version again "
            "or run another",
        )


def check_pinned_source(
    source_path: str, expected: str | None, workflow_name: str, version: Any
) -> None:
    """The files a run reads still have the digest it pinned (ADR-113 D-4);
    a retry or a re-dispatch of changed files fails by name."""
    if not expected:
        return
    if tree_digest_or_none(source_path) != expected:
        raise WorkflowVersionError(
            "workflows.source_mismatch",
            f"Workflow '{workflow_name}' version {version}: its files no longer "
            f"match the digest the run pinned ({expected[:12]}); the run does "
            "not start",
        )


@dataclass(frozen=True)
class ResolvedWorkflow:
    """A caller's resolution: the catalog row and every version of its
    (owner, name) the caller's rung offers, highest first."""

    entry: dict[str, Any]
    versions: tuple[str, ...]


_Rungs = tuple[list[dict[str, Any]], ...]


def _rung_index(entry: dict[str, Any], client_id: str, caller: ResourceCaller) -> int:
    """0 own, 1 system, 2 shared (the ADR-080 access list admits the
    caller), 3 another owner's (admins only)."""
    if entry.get("user_id") == client_id:
        return 0
    if entry.get("scope") == "system":
        return 1
    return 2 if access_admits(entry.get("access"), caller) else 3


def _caller_rungs(
    entries: list[dict[str, Any]],
    workflow_name: str,
    client_id: str,
    caller: ResourceCaller,
) -> _Rungs:
    rungs: _Rungs = ([], [], [], [])
    for entry in entries:
        if entry.get("name") == workflow_name:
            rungs[_rung_index(entry, client_id, caller)].append(entry)
    return rungs


def _winning_group(rungs: _Rungs, is_admin: bool) -> list[dict[str, Any]]:
    """The first non-empty rung (another owner's only for admins), narrowed
    to the owner of its first row: one owner's versions of the name."""
    for index, rung in enumerate(rungs):
        if rung and (index < 3 or is_admin):
            owner = rung[0].get("user_id")
            return [e for e in rung if e.get("user_id") == owner]
    return []


def _with_version(rungs: _Rungs, version: str) -> _Rungs:
    return tuple(
        [e for e in rung if str(e.get("version")) == version] for rung in rungs
    )


def _group_versions(rungs: _Rungs, entry: dict[str, Any]) -> tuple[str, ...]:
    for rung in rungs:
        if any(e is entry for e in rung):
            owner = entry.get("user_id")
            mine = (e.get("version") for e in rung if e.get("user_id") == owner)
            return tuple(sort_versions_desc(mine))
    return ()


def _pinned_entry(
    workflow_name: str, version: str, rungs: _Rungs, is_admin: bool
) -> dict[str, Any] | None:
    """The exact version, the ladder restricted to it; an unknown version of
    a known name is refused by name with the versions there are."""
    group = _winning_group(_with_version(rungs, version), is_admin)
    if group:
        return group[0]
    available = sort_versions_desc(
        e.get("version") for e in _winning_group(rungs, is_admin)
    )
    if not available:
        return None
    raise WorkflowVersionError(
        "workflows.version_not_found",
        f"Workflow '{workflow_name}' has no version {version}; available "
        f"versions: {', '.join(available)}",
    )


def resolve_workflow_version(
    workflow_name: str,
    client_id: str,
    *,
    is_admin: bool = False,
    caller_project: str | None = None,
    version: str | None = None,
) -> ResolvedWorkflow | None:
    """The workflow version a caller may trigger or describe (ADR-074 D-8,
    ADR-080, ADR-113 D-3); None when the caller may see no such name.

    Rungs, in order: the caller's own rows, ``system`` rows, rows whose
    ADR-080 access list admits the caller (user/project/circle scopes),
    another owner's rows only for admins — never a blind cross-owner name
    fallback, which let a normal user run another owner's code against their
    own buckets. Within the winning rung: *version* exactly (also given as
    ``name@X``; an unknown one raises ``workflows.version_not_found``), else
    the highest SemVer, releases before prereleases. Circle membership
    resolves lazily; ``project:`` scopes admit only a verified
    ``caller_project``.
    """
    name, version = requested_version(workflow_name, version)
    with _CATALOG_LOCK:
        catalog = _load_catalog()
    caller = ResourceCaller(
        client_id,
        share_project(caller_project) or "",
        is_admin=is_admin,
        circles_resolver=lambda: _resolve_circles(client_id),
    )
    rungs = _caller_rungs(catalog.get("workflows", []), name, client_id, caller)
    if version is None:
        entry = default_entry(_winning_group(rungs, is_admin))
    else:
        entry = _pinned_entry(name, version, rungs, is_admin)
    return ResolvedWorkflow(entry, _group_versions(rungs, entry)) if entry else None


def _resolve_workflow_catalog_entry(
    workflow_name: str,
    client_id: str,
) -> dict[str, Any] | None:
    """Resolve a workflow by caller-owned entry, then system, then any-name.

    Scopes ("user"/"system") are advisory — durable-jobs run under varying
    runtime identities (upload client, scheduler-side execution engine,
    deployment umbrella). A registered workflow shall be resolvable by
    everyone; otherwise different legacies of upload user vs execution user
    resurface as spurious "not found in registry" errors deep in the chain.

    INTERNAL ONLY (delete's owner check). A run — a caller-facing trigger,
    describe, or a durable job without a usable ``source_path`` — resolves
    through :func:`resolve_workflow_for_caller` (ADR-074 D-8): the any-name
    fallback here would run another owner's code.
    """
    with _CATALOG_LOCK:
        catalog = _load_catalog()

    owned: dict[str, Any] | None = None
    system: dict[str, Any] | None = None
    any_name: dict[str, Any] | None = None
    for workflow_entry in catalog.get("workflows", []):
        if workflow_entry.get("name") != workflow_name:
            continue
        if any_name is None:
            any_name = workflow_entry
        if workflow_entry.get("user_id") == client_id:
            owned = workflow_entry
            break
        if workflow_entry.get("scope") == "system" and system is None:
            system = workflow_entry

    return owned or system or any_name


def resolve_workflow_for_caller(
    workflow_name: str,
    client_id: str,
    *,
    is_admin: bool = False,
    caller_project: str | None = None,
    version: str | None = None,
) -> dict[str, Any] | None:
    """The catalog row :func:`resolve_workflow_version` resolves, or None
    (an unknown version too)."""
    try:
        resolved = resolve_workflow_version(
            workflow_name,
            client_id,
            is_admin=is_admin,
            caller_project=caller_project,
            version=version,
        )
    except WorkflowVersionError:
        return None
    return resolved.entry if resolved else None


def workflow_access_entries(workflow_name: str, owner_id: str) -> list[dict[str, Any]]:
    """Catalog entries owned by *owner_id* under *workflow_name* (all
    versions/scopes) — the rows one ``access`` update touches."""
    with _CATALOG_LOCK:
        catalog = _load_catalog()
    return [
        entry
        for entry in catalog.get("workflows", [])
        if entry.get("name") == workflow_name and entry.get("user_id") == owner_id
    ]


def set_workflow_access(
    workflow_name: str, owner_id: str, access: list[str]
) -> list[dict[str, Any]]:
    """Replace the ADR-080 access list on every (name, owner) entry
    (validated upstream). Returns the updated entries ([] when none)."""
    with _CATALOG_LOCK:
        catalog = _load_catalog()
        updated: list[dict[str, Any]] = []
        for entry in catalog.get("workflows", []):
            if entry.get("name") == workflow_name and entry.get("user_id") == owner_id:
                entry["access"] = list(access)
                updated.append(entry)
        if updated:
            _save_catalog(catalog)
    return updated


def set_trigger_version(
    workflow_name: str, owner_id: str, version: str | None
) -> list[dict[str, Any]]:
    """Pin the version (owner, name)'s ingest triggers run (ADR-113 D-7), or
    unpin it (None: the default version). Returns the rows ([] when none);
    an unregistered version is refused by name."""
    with _CATALOG_LOCK:
        catalog = _load_catalog()
        rows = _name_rows(catalog.get("workflows", []), workflow_name, owner_id)
        known = sort_versions_desc(r.get("version") for r in rows)
        if rows and version is not None and version not in known:
            raise WorkflowVersionError(
                "workflows.version_not_found",
                f"Workflow '{workflow_name}' has no version {version}; available "
                f"versions: {', '.join(known)}",
            )
        for row in rows:
            row["trigger_version"] = version
        if rows:
            _save_catalog(catalog)
    return rows


def _adopt_source(from_name: str, caller: str, is_admin: bool) -> dict[str, Any]:
    """The row whose files an adopt copies: the default version of the old
    name's owner (the caller, or any owner for an admin)."""
    found = _resolve_workflow_catalog_entry(from_name, caller)
    if found is None:
        raise LookupError(f"Workflow '{from_name}' not found")
    owner = str(found.get("user_id") or "")
    if owner != caller and not is_admin:
        raise PermissionError(f"Workflow '{from_name}' is owned by another user")
    with _CATALOG_LOCK:
        rows = _name_rows(_load_catalog().get("workflows", []), from_name, owner)
    source = default_entry(rows)
    if source is None:
        raise LookupError(f"Workflow '{from_name}' not found")
    require_code(source)
    return source


def _disable_adopted_triggers(from_name: str, owner: str, adopted_as: str) -> None:
    with _CATALOG_LOCK:
        catalog = _load_catalog()
        for row in _name_rows(catalog.get("workflows", []), from_name, owner):
            row["triggers_disabled"] = True
            row["adopted_as"] = adopted_as
        _save_catalog(catalog)


def adopt_workflow(
    from_name: str, workflow_name: str, version: str, *, caller: str, is_admin: bool
) -> dict[str, Any]:
    """Re-register a name-versioned workflow's files as (*workflow_name*,
    *version*) of the same owner (ADR-113 D-8): access is carried over when
    the new name is new (an existing name keeps its own, D-5), triggers come
    with the files, and the old name's triggers stop firing. Raises
    LookupError (unknown), PermissionError (not the owner nor an admin) or
    :class:`WorkflowVersionError` (by name)."""
    from umrs.server.file_handling import adopt_version_tree, workflow_name_refusal
    from umrs.server.workflow_versions import invalid_version_message, is_semver

    if not is_semver(version):
        raise WorkflowVersionError(
            "workflows.invalid_version", invalid_version_message(version)
        )
    refusal = workflow_name_refusal(workflow_name)
    if refusal:
        raise WorkflowVersionError("workflows.bad_request", refusal)
    source = _adopt_source(from_name, caller, is_admin)
    owner = str(source.get("user_id") or "")
    stored = adopt_version_tree(
        owner, str(source["source_path"]), workflow_name, version
    )
    if not stored.ok:
        raise WorkflowVersionError(
            stored.code or "workflows.failure", str(stored.message)
        )
    new_name = not workflow_access_entries(workflow_name, owner)
    result = _register_adopted(source, workflow_name, version, stored)
    if new_name and source.get("access"):
        set_workflow_access(workflow_name, owner, list(source["access"]))
    if from_name != workflow_name:
        _disable_adopted_triggers(from_name, owner, f"{workflow_name}@{version}")
    return {
        "name": workflow_name,
        "version": version,
        "source_sha256": stored.source_sha256,
        "from_name": from_name,
        "owner": owner,
        "unchanged": bool(result.get("unchanged")),
    }


def _register_adopted(
    source: dict[str, Any], workflow_name: str, version: str, stored: Any
) -> dict[str, Any]:
    with open(os.path.join(stored.dest, "workflow.json"), encoding="utf-8") as fh:
        workflow_json = json.load(fh)
    result = register_workflow(
        workflow_name,
        version,
        str(source.get("user_id") or ""),
        stored.dest,
        workflow_json,
        scope=str(source.get("scope") or "user"),
        description=source.get("description"),
        source_sha256=stored.source_sha256,
    )
    if result.get("status") != "ok":
        raise WorkflowVersionError(
            str(result.get("code") or "workflows.failure"), str(result.get("message"))
        )
    return result


@dataclass(frozen=True)
class _RunTarget:
    """What a run executes: the resolved row and its loaded definition."""

    entry: dict[str, Any]
    source_path: str
    workflow_json: dict[str, Any]
    step_count: int

    @property
    def version(self) -> str | None:
        value = self.entry.get("version")
        return None if value in (None, "") else str(value)

    @property
    def digest(self) -> str | None:
        return self.entry.get("source_sha256") or None


def _caller_run_context(
    workflow_name: str,
    client_id: str,
    *,
    is_admin: bool,
    caller_project: str | None = None,
    version: str | None = None,
) -> _RunTarget:
    """The run a caller-facing trigger starts: owner-scoped resolution of the
    version asked for, else the default (ADR-113 D-3); the resolved version
    directory is what the run (and a durable job's spec) carries from here on."""
    resolved = resolve_workflow_version(
        workflow_name,
        client_id,
        is_admin=is_admin,
        caller_project=caller_project,
        version=version,
    )
    if resolved is None:
        name = split_version_ref(workflow_name)[0]
        raise ValueError(f"Workflow '{name}' not found in registry")
    entry = resolved.entry
    require_code(entry)
    source_path, workflow_json, steps = _workflow_run_context(
        str(entry.get("name")),
        client_id,
        source_path=str(entry.get("source_path") or ""),
    )
    return _RunTarget(entry, source_path, workflow_json, steps)


def _take_over_prior_run(prior: Any, record: Any) -> None:
    """A durable re-dispatch reuses the execution id: the record it replaces
    (read through to Postgres after a restart) may name step jobs still on
    the cluster, and they move to the new record. A dispatch whose durable
    job the user cancelled meanwhile runs nothing, and its launch ends those
    jobs (peer review F2). The cancel handlers cancel the durable job before
    the registry record, and this check follows *record*'s registration: a
    dispatch racing a cancel either finds the job cancelled here, or the
    registry cancel that follows finds *record*
    (``WorkflowExecutionRegistry.cancel``). A requeued job (an admin retry,
    a reproduce) runs again: only the durable job's status counts, never an
    earlier record's cancel."""
    from umrs.server.step_reaper import carry_step_jobs, durable_job_cancelled

    if prior is not None:
        carry_step_jobs(prior, record)
        _keep_run_spec(prior, record)
    if durable_job_cancelled(record.durable_job_id):
        logger.info(
            "workflow execution %s was cancelled; its dispatch runs nothing",
            record.execution_id,
        )
        record.update(cancel_requested=True)


def _keep_run_spec(prior: Any, record: Any) -> None:
    """Wave C (K19): a grant run's spec may be composed again before its
    first submit; a re-dispatch keeps the one the record already holds
    (the durable job spec carries the first)."""
    same = getattr(prior, "grant_id", None) and prior.grant_id == getattr(
        record, "grant_id", None
    )
    if same and prior.run_spec_b64 and prior.run_spec_id != record.run_spec_id:
        record.update(run_spec_b64=prior.run_spec_b64, run_spec_id=prior.run_spec_id)


#: ``record.results`` key listing what the trigger-time ensure started
#: (the same key as ``step_endpoint_ensure.ENSURE_RESULTS_KEY``).
ENDPOINT_ENSURE_RESULTS_KEY = "_endpoint_ensure"


def _endpoint_plan_factory(
    workflow_json: dict[str, Any],
    router: Any,
    client_id: str,
    verified_project: str | None,
    params: dict[str, Any] | None = None,
    intent: dict[str, str] | None = None,
) -> Any:
    """ADR-123 slice 3: the run's endpoint-plan factory, or None when the
    run starts no endpoint.

    Only for a gateway-verified project (ADR-080): a provision spends that
    project's quota and GPU, so an unverified project claim (or the
    ``default`` bucket) starts nothing and the steps route as before.
    ``UMRS_STEP_ENDPOINT_ENSURE=false`` turns it off. A run under the
    person's own HPC account (it carries a signed intent or a grant, ADR-112
    B2) starts none either: its steps cannot reach an endpoint, and its
    signature covers no endpoint spend. The trigger's ``endpoint_overrides``
    (*params*; refused at trigger for an agent-originated run) apply to
    every endpoint the run starts.

    The factory, ``factory(record, canonical_specs, levels)``, builds the
    dispatch's :class:`~umrs.server.run_endpoint_plan.EndpointPlan`: each
    key starts when a consumer's ``start`` condition holds (ADR-109 D-4
    when it is ``at_trigger``), with the run's interest leases.
    """
    if not run_starts_endpoints(
        client_id=client_id, verified_project=verified_project, intent=intent
    ):
        return None
    from umrs.server.step_endpoint_ensure import run_overrides

    overrides = run_overrides(params)

    def _factory(record: Any, specs: list[dict[str, Any]], levels: list[Any]) -> Any:
        from umrs.server.run_endpoint_plan import EndpointPlan, run_plan_hooks

        hooks = run_plan_hooks(
            record,
            router,
            project_id=str(verified_project),
            user_id=client_id,
            overrides=overrides,
        )
        return EndpointPlan(
            specs,
            levels,
            hooks=hooks,
            execution_id=record.execution_id,
            token=str(getattr(record, "dispatch_token", "") or ""),
        )

    return _factory


def _endpoint_prelaunch(
    workflow_json: dict[str, Any],
    router: Any,
    client_id: str,
    verified_project: str | None,
    params: dict[str, Any] | None = None,
    intent: dict[str, str] | None = None,
) -> Any:
    """The plan's run-start half as a ``prelaunch(record)`` hook (interest
    leases, then the keys ready at run start), for a caller holding only a
    record; None when the run starts no endpoint
    (:func:`_endpoint_plan_factory`). A run launched here uses the factory.

    Run-start keys ONLY: the plan built here is never registered with the
    runner, so a key deferred by its consumers' ``start`` (after a gate,
    before a step) never fires through it, and its interest leases are
    dropped only at the run's end. No production caller is left (tests
    drive the run-start half through it)."""
    factory = _endpoint_plan_factory(
        workflow_json, router, client_id, verified_project, params, intent
    )
    if factory is None:
        return None
    steps = list(workflow_json.get("steps") or [])

    def _prelaunch(record: Any) -> None:
        from umrs.server.run_endpoint_plan import plan_from_steps

        plan_from_steps(factory, record, steps).initial()

    return _prelaunch


@dataclass(frozen=True)
class _DispatchPin:
    """What a dispatch runs: the run's identity and the pinned version."""

    workflow_name: str
    client_id: str
    params: dict[str, Any]
    execution_id: str | None
    durable_job_id: str | None
    workflow_version: str | None
    source_sha256: str | None


def _refused_durable_dispatch(pin: _DispatchPin, source_path: str) -> Any:
    """Check the pinned digest (ADR-113 D-4). A direct call raises the
    :class:`WorkflowVersionError`; a durable dispatch instead registers the
    run as failed with that error, so ``workflow status`` and ``logs`` name
    it and the monitor ends the job (before: a scheduler submission failure,
    retried and visible only in the server log). None when the files match.
    """
    try:
        check_pinned_source(
            source_path, pin.source_sha256, pin.workflow_name, pin.workflow_version
        )
    except WorkflowVersionError as exc:
        if not pin.durable_job_id:
            raise
        logger.warning("workflow dispatch refused: %s", exc)
        return _failed_record(pin, f"{exc.code}: {exc}")
    return None


def _failed_record(pin: _DispatchPin, error: str) -> Any:
    from umrs.server.workflow_execution_registry import get_execution_registry

    record = get_execution_registry().create(
        workflow_name=pin.workflow_name,
        user_id=pin.client_id,
        params=pin.params,
        execution_id=pin.execution_id,
        durable_job_id=pin.durable_job_id,
        workflow_version=pin.workflow_version,
        source_sha256=pin.source_sha256,
    )
    record.update(status="failed", error=error, finished_at=time.time())
    return record


def _launch_workflow_from_catalog(
    *,
    workflow_name: str,
    client_id: str,
    params: dict[str, Any],
    execution_id: str | None = None,
    durable_job_id: str | None = None,
    source_path: str | None = None,
    identity_verified: bool = False,
    caller_project: str | None = None,
    user_work_project: str | None = None,
    workflow_version: str | None = None,
    source_sha256: str | None = None,
    intent: dict[str, str] | None = None,
    signed_step_images: dict[str, Any] | None = None,
):
    source_path, workflow_json, step_count = _workflow_run_context(
        workflow_name,
        client_id,
        source_path=source_path,
        caller_project=caller_project,
        version=workflow_version,
    )
    # ADR-113 D-4: a dispatch (a retry, a re-dispatch after a restart) runs
    # only the files the trigger pinned.
    refused = _refused_durable_dispatch(
        _DispatchPin(
            workflow_name=workflow_name,
            client_id=client_id,
            params=params,
            execution_id=execution_id,
            durable_job_id=durable_job_id,
            workflow_version=workflow_version,
            source_sha256=source_sha256,
        ),
        source_path,
    )
    if refused is not None:
        return refused, source_path, step_count

    logger.info(
        "Running workflow '%s' v%s for user '%s' with %d steps (params=%s, durable_job_id=%s)",
        workflow_name,
        workflow_version or "?",
        client_id,
        step_count,
        params,
        durable_job_id,
    )

    from umrs.server.step_router import build_registry_backed_router
    from umrs.server.workflow_execution_registry import get_execution_registry
    from umrs.server.workflow_runner import run_workflow_record

    registry = get_execution_registry()
    # A second dispatch of a run still running here (a scheduler requeue after
    # a lost submit acknowledgement, a boot reconcile) attaches to it: two live
    # runs of one execution id would cancel each other's step jobs and race on
    # the record (peer review 2026-09-26).
    live = registry.running_here(execution_id) if execution_id else None
    if live is not None:
        logger.info(
            "workflow execution %s is still running in this process; the dispatch attaches to it",
            execution_id,
        )
        return live, source_path, step_count
    prior = registry.get(execution_id) if execution_id else None
    record = registry.create(
        workflow_name=workflow_name,
        user_id=client_id,
        params=params,
        execution_id=execution_id,
        durable_job_id=durable_job_id,
        identity_provenance=_workflow_identity_provenance(
            params,
            identity_verified=identity_verified,
        ),
        workflow_version=workflow_version,
        source_sha256=source_sha256,
        intent=intent,
    )
    # ADR-139 D-3: what the run's plan signed for each step's image; the
    # staged lane compares the image a step's job loaded with it.
    record.signed_step_images = signed_step_images
    _take_over_prior_run(prior, record)

    project_id = _workflow_project_id(params)
    router = build_registry_backed_router(project_id=project_id, user_id=client_id)
    # The gateway-verified project (never the params claim): endpoint
    # sharing and the HPC lane's project rule (ADR-080, ADR-112) use it.
    verified_project = caller_project or _verified_caller_project(
        params, identity_verified
    )
    plan_factory = _endpoint_plan_factory(
        workflow_json, router, client_id, verified_project, params, intent
    )
    # The HPC lane rule and the stager may also use an ingest event's project.
    hpc_project = verified_project or user_work_project

    def _runner(record_to_run):
        try:
            run_workflow_record(
                record_to_run,
                source_path=source_path,
                workflow_json=workflow_json,
                router=router,
                project_id=project_id,
                user_id=client_id,
                verified_project=hpc_project,
                endpoint_plan=plan_factory,
            )
        finally:
            # ADR-113 D-6: a deleted version this run kept goes now.
            sweep_removed_versions(frozenset({str(durable_job_id or "")}))

    registry.launch(record, _runner)
    return record, source_path, step_count


def _workflow_run_job_payload(
    params: dict[str, Any], spec: dict[str, Any], idempotency_key: str | None
) -> str:
    """The internal submit's payload; a plan commit carries its plan id as
    the idempotency key (ADR-105 D-4), so a retried commit enqueues once."""
    payload: dict[str, Any] = {
        "project_id": _workflow_project_id(params),
        "job_type": "workflow_run",
        "spec": spec,
        "max_attempts": 4,
        "restart_policy": "on_crash",
    }
    if idempotency_key:
        payload["idempotency_key"] = idempotency_key
    return json.dumps(payload)


def _job_execution_id(job: dict[str, Any], execution_id: str) -> str:
    """The run's execution id: the job's own (an idempotent re-submit answers
    the existing job, whose spec names the run it started), else *execution_id*."""
    spec = job.get("spec") if isinstance(job.get("spec"), dict) else {}
    existing = spec.get("execution_id")
    return existing if isinstance(existing, str) and existing else execution_id


def _serialized_durable_job(store: Any, job: Any) -> dict[str, Any]:
    from umrs.server.job_tracking_handler import _serialize_job

    attempts = store.get_attempts_for_job(job.job_id)
    return _serialize_job(job, attempts)


def _existing_durable_job(
    job_backend: DurableJobCommandBackend | None,
    params: dict[str, Any],
    idempotency_key: str | None,
) -> dict[str, Any] | None:
    """A read-only lookup for an already accepted plan commit. In particular,
    a budget-only denial must not submit again merely to discover its row."""
    if job_backend is None or not idempotency_key:
        return None
    store = getattr(job_backend, "_job_store", None)
    finder = getattr(store, "get_job_by_idempotency_key", None)
    if finder is None:
        return None
    job = finder(_workflow_project_id(params), idempotency_key)
    return _serialized_durable_job(store, job) if job is not None else None


def _run_graph(
    job_backend: DurableJobCommandBackend | None,
    existing_job: dict[str, Any] | None,
    graph_id: Any,
    **identity: Any,
) -> str | None:
    """The graph a run names, checked. A repeated plan commit is answered from
    the caller's own row of that plan (*identity*), whatever became of the
    graph since: it starts nothing, and each job that writes checks again."""
    if (
        graph_id
        and existing_job
        and _job_matches_grant_replay(existing_job, allow_planned=True, **identity)
        and existing_job["spec"].get("graph_id") == graph_id
    ):
        return graph_id
    return admitted_run_graph(
        getattr(job_backend, "store_pool", None),
        graph_id,
        user_id=identity["client_id"],
        project_id=identity["verified_project"],
    )


def _stamp_graph(spec: dict[str, Any], graph_id: str | None) -> None:
    """Record where the ingest of the outputs writes (plan slice K5); a run
    that names no graph keeps the spec, and so the key, it had."""
    if graph_id:
        spec["graph_id"] = graph_id


def _submit_durable_workflow_run(
    *,
    client_id: str,
    workflow_name: str,
    params: dict[str, Any],
    execution_id: str,
    source_path: str,
    step_count: int,
    job_backend: DurableJobCommandBackend,
    verified_project: str | None = None,
    origin_session_id: Any = None,
    idempotency_key: str | None = None,
    workflow_version: str | None = None,
    source_sha256: str | None = None,
    intent: dict[str, str] | None = None,
    scope: dict[str, str] | None = None,
    origin_actor: Any = None,
    approved_by: Any = None,
    existing_job: dict[str, Any] | None = None,
    graph_id: str | None = None,
    signed_step_images: dict[str, Any] | None = None,
) -> str:
    spec: dict[str, Any] = {
        "workflow_name": workflow_name,
        "execution_id": execution_id,
        "params": params,
        # ADR-113 D-4: the run pins its version, that version's own
        # directory and the digest of its files.
        "source_path": source_path,
        "workflow_version": workflow_version,
        "source_sha256": source_sha256,
        # Auto-ingest (TASK-035): completed workflow outputs flow
        # into the knowledge pipeline. "step" "*" marks run-level
        # provenance (not a single named step).
        "ingest_results": True,
        "workflow": workflow_name,
        "step": "*",
    }
    if verified_project:
        spec[VERIFIED_PROJECT_SPEC_KEY] = verified_project
    idempotency_key = _stamp_intent(spec, intent, idempotency_key)
    # ADR-105 D-5: the triggering session tags its own durable job.
    from umrs.jobs.job_events import stamp_origin_session
    from umrs.server.job_tracking_handler import stamp_origin_actor

    stamp_origin_session(spec, origin_session_id)
    _stamp_scope(spec, scope)
    _stamp_approval(spec, approved_by)
    _stamp_signed_images(spec, signed_step_images)
    _stamp_graph(spec, graph_id)
    # ADR-118 D-7: the ingest of the run's outputs inherits who asked for it.
    stamp_origin_actor("workflow_run", spec, origin_actor)
    if existing_job is None:
        raw = workflow_batch.submit_run(
            job_backend,
            client_id,
            _workflow_run_job_payload(params, spec, idempotency_key),
        )
    else:
        raw = json.dumps(
            {
                "status": "ok",
                "message": f"Job already exists: {existing_job.get('job_id')}",
                "job": existing_job,
            },
            default=str,
        )
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        return json.dumps(
            {"status": "error", "message": f"Invalid durable job response: {exc}"}
        )

    if data.get("status") == "error":
        return raw

    job = data.get("job") if isinstance(data.get("job"), dict) else {}
    durable_job_id = job.get("job_id")
    run_id = _job_execution_id(job, execution_id)
    existing = _existing_run(data, run_id, execution_id)
    job, intent, refused = _grant_replay(
        job_backend=job_backend,
        job=job,
        existing=existing,
        intent=intent,
        client_id=client_id,
        workflow_name=workflow_name,
        params=params,
        step_count=step_count,
        workflow_version=workflow_version,
        source_sha256=source_sha256,
        verified_project=verified_project,
        idempotency_key=idempotency_key,
    )
    if refused is not None:
        return refused
    source_path = _replayed_source_path(job, existing, intent, source_path)
    body: dict[str, Any] = {
        "status": "ok",
        "action": "run-workflow",
        "workflow_name": workflow_name,
        "workflow_version": workflow_version,
        "source_sha256": source_sha256,
        "source_path": source_path,
        "steps": step_count,
        "params": params,
        "execution_id": run_id,
        "durable_job_id": durable_job_id,
        "durable_job": job,
        "message": (
            f"Workflow '{workflow_name}' execution queued as durable job "
            f"{durable_job_id or '<unknown>'} ({step_count} steps)"
        ),
        # ADR-115 S8: the runs of a chunked selection.
        **workflow_batch.answer_chunks(job_backend, job),
    }
    if existing:
        # The idempotency key matched an existing job: no new run started.
        body["existing_run"] = True
    return _submit_answer(body, intent)


#: The scope fields a run records (ADR-108 D-6), each bounded.
_SCOPE_FIELDS = {"path": 600, "repo": 512, "branch": 255, "commit": 64}


def _scope_record(scope: Any) -> dict[str, str]:
    """The bounded, known string fields of a run's verified scope."""
    if not isinstance(scope, dict):
        return {}
    out = {
        key: str(scope.get(key) or "")[:limit] for key, limit in _SCOPE_FIELDS.items()
    }
    return {key: value for key, value in out.items() if value}


def _stamp_scope(spec: dict[str, Any], scope: Any) -> None:
    """ADR-108 D-6: a scoped run records its work level. ``scope_path`` is
    the key the knowledge ingest of the run's outputs stamps on each
    artifact (``attach_scope_path``); ``scope`` adds the repo, branch and
    commit the scope token was issued for. Unscoped: *spec* is untouched."""
    record = _scope_record(scope)
    if record.get("path"):
        spec["scope_path"] = record["path"]
        spec["scope"] = record


def _stamp_approval(spec: dict[str, Any], approved_by: Any) -> None:
    """Record the verified approver, when this was an approved agent plan."""
    if approved_by:
        spec["approved_by"] = str(approved_by)


def _stamp_signed_images(spec: dict[str, Any], images: Any) -> None:
    """Record the step images the committed plan signed (ADR-139 D-3), for
    the lane that compares a loaded image with them. A run without them
    keeps the spec, and so the key set, it had."""
    if isinstance(images, dict) and images:
        spec[SIGNED_STEP_IMAGES_SPEC_KEY] = images


def _verified_scope(payload: dict[str, Any], identity_verified: bool) -> Any:
    """The payload's ``_scope`` only on the server's own verified path (the
    HTTP trigger puts it there from checked scope claims); a ZMQ client's
    claim is ignored, as its ``_identity_verified`` is."""
    return payload.get("_scope") if identity_verified else None


def _verified_approval(payload: dict[str, Any], identity_verified: bool) -> Any:
    """The server-stamped approver, never an untrusted payload assertion."""
    return payload.get("_approved_by") if identity_verified else None


def _existing_run(data: dict[str, Any], run_id: str, execution_id: str) -> bool:
    """The submit answered an existing job: another run id, or (a run id the
    trigger fixed, as an intent's ``run_id``) the store's own duplicate."""
    duplicate = str(data.get("message") or "").startswith("Job already exists")
    return run_id != execution_id or duplicate


def _decoded_grant_body(gated: dict[str, str]) -> dict[str, Any] | None:
    """A grant run spec whose recorded id is the digest of its exact bytes."""
    try:
        raw = base64.b64decode(gated.get("run_spec_b64", ""), validate=True)
        body = json.loads(raw)
    except (TypeError, ValueError):
        return None
    if not isinstance(body, dict) or hashlib.sha256(raw).hexdigest() != gated.get(
        "run_spec_id"
    ):
        return None
    return body


def _grant_execution_matches(
    body: dict[str, Any], spec: dict[str, Any], step_count: int
) -> bool:
    """The job's execution pointer is the run spec's own immutable run."""
    steps = body.get("steps")
    return (
        body.get("run_id") == spec.get("execution_id")
        and isinstance(steps, list)
        and len(steps) == step_count
    )


#: Signed-plan and identity fields that two compositions of one grant run must
#: share. Nonce, issue/expiry times and run id deliberately differ between
#: compositions; the durable winner supplies their replayed values.
_GRANT_REPLAY_BODY_FIELDS = (
    "site",
    "principal",
    "login",
    "account",
    "project",
    "workflow",
    "version",
    "source_sha256",
    "params",
)


def _grant_intent_matches(
    spec: dict[str, Any], current: dict[str, str], steps: int
) -> bool:
    """The durable grant envelope and the new admission name the same run."""
    persisted = spec.get("intent")
    if not isinstance(persisted, dict) or persisted.get("grant_id") != current.get(
        "grant_id"
    ):
        return False
    if persisted.get("workflow_steps_b64") != current.get("workflow_steps_b64"):
        return False
    old_body, new_body = _decoded_grant_body(persisted), _decoded_grant_body(current)
    if old_body is None or new_body is None:
        return False
    return _grant_execution_matches(old_body, spec, steps) and all(
        old_body.get(field) == new_body.get(field)
        for field in _GRANT_REPLAY_BODY_FIELDS
    )


def _job_matches_grant_replay(
    job: dict[str, Any],
    *,
    client_id: str,
    workflow_name: str,
    params: dict[str, Any],
    workflow_version: str | None,
    source_sha256: str | None,
    verified_project: str | None,
    idempotency_key: str | None,
    allow_planned: bool = False,
) -> bool:
    """No replay across users, projects, plans or another signed workflow.
    ``allow_planned`` is only for the bounded enqueue reconciliation; the
    final replay always requires one of the durable, queued-or-later states."""
    spec = job.get("spec")
    if not isinstance(spec, dict):
        return False
    actual = (
        job.get("user_id"),
        job.get("project_id"),
        job.get("job_type"),
        job.get("idempotency_key"),
        spec.get("workflow_name"),
        spec.get("workflow_version"),
        spec.get("source_sha256"),
        spec.get("params"),
        spec.get(VERIFIED_PROJECT_SPEC_KEY),
    )
    expected = (
        client_id,
        _workflow_project_id(params),
        "workflow_run",
        idempotency_key,
        workflow_name,
        workflow_version,
        source_sha256,
        params,
        verified_project,
    )
    committed_states = {
        *("queued", "running", "completed", "failed", "cancelled"),
        "all_complete",  # the parent of a chunked selection
    }
    states = committed_states | {"planned"} if allow_planned else committed_states
    source_path = spec.get("source_path")
    valid_source = isinstance(source_path, str) and bool(source_path)
    return actual == expected and valid_source and job.get("status") in states


def _replayed_source_path(
    job: dict[str, Any], existing: bool, intent: dict[str, str] | None, current: str
) -> str:
    """The response names the source reference accepted with the durable run,
    not the catalog's later (equivalent-digest) location."""
    if not existing or not intent or not intent.get("grant_id"):
        return current
    spec = job.get("spec") if isinstance(job.get("spec"), dict) else {}
    return str(spec["source_path"])


_GRANT_PLANNED_WAIT_SECONDS = 2.0
_GRANT_PLANNED_POLL_SECONDS = 0.01


def _reconcile_planned_grant_job(
    job_backend: DurableJobCommandBackend,
    job: dict[str, Any],
    expected_winner: Callable[[dict[str, Any]], bool],
) -> dict[str, Any]:
    """Refresh an exact winner's short create→enqueue window. Each store read
    is independent (no transaction spans a wait), and a broken PLANNED row
    reaches the same fail-closed conflict instead of being accepted."""
    store = getattr(job_backend, "_job_store", None)
    if job.get("status") != "planned" or store is None or not expected_winner(job):
        return job
    deadline = time.monotonic() + _GRANT_PLANNED_WAIT_SECONDS
    waiter = threading.Event()
    while job.get("status") == "planned" and expected_winner(job):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        waiter.wait(min(_GRANT_PLANNED_POLL_SECONDS, remaining))
        refreshed = store.get_job(str(job.get("job_id") or ""))
        job = _serialized_durable_job(store, refreshed)
    return job


def _grant_conflict(idempotency_key: str | None) -> str:
    body = {"status": "error", "message": "idempotency_key already in use"}
    if idempotency_key:
        # The run-intent API's existing typed 409 is the commit route's one
        # conflict mapping. A still PLANNED row is not an accepted execution
        # and never returns its ids; ``workflows.plan_stale`` is a route-local
        # error and cannot be mapped from this handler response.
        body["code"] = "hpcaccess.intent_used"
    return json.dumps(body)


def _grant_replay(
    *,
    job_backend: DurableJobCommandBackend,
    job: dict[str, Any],
    existing: bool,
    intent: dict[str, str] | None,
    client_id: str,
    workflow_name: str,
    params: dict[str, Any],
    step_count: int,
    workflow_version: str | None,
    source_sha256: str | None,
    verified_project: str | None,
    idempotency_key: str | None,
) -> tuple[dict[str, Any], dict[str, str] | None, str | None]:
    """A duplicate grant commit returns the persisted envelope, not the new
    composition. One-shot intents and ordinary runs keep their old behavior;
    a corrupt or foreign pointer fails closed without ids."""
    if not existing or not intent or not intent.get("grant_id"):
        return job, intent, None

    def expected_winner(candidate: dict[str, Any]) -> bool:
        spec = candidate.get("spec") if isinstance(candidate.get("spec"), dict) else {}
        identity = _job_matches_grant_replay(
            candidate,
            client_id=client_id,
            workflow_name=workflow_name,
            params=params,
            workflow_version=workflow_version,
            source_sha256=source_sha256,
            verified_project=verified_project,
            idempotency_key=idempotency_key,
            allow_planned=True,
        )
        return identity and _grant_intent_matches(spec, intent, step_count)

    job = _reconcile_planned_grant_job(job_backend, job, expected_winner)
    if expected_winner(job) and job.get("status") != "planned":
        spec = job["spec"]
        return job, dict(spec["intent"]), None
    return job, None, _grant_conflict(idempotency_key)


def _stamp_intent(
    spec: dict[str, Any], intent: dict[str, str] | None, key: str | None
) -> str | None:
    """ADR-112 B2: a gated run's signed intent rides in its spec, so every
    dispatch (a retry, a restart) hands the same payload to the gate. Its id
    keys the durable job, so a second trigger of one intent finds it. The
    durable job's idempotency key (a plan's id, else the intent's)."""
    if not intent:
        return key
    spec["intent"] = dict(intent)
    if key:
        return key
    if intent.get("grant_id"):  # wave C: one durable job per grant run
        return _durable_key(
            f"grant-run:{intent['grant_id']}:{spec.get('execution_id')}"
        )
    return _durable_key(f"intent:{intent['id']}")


#: ``jobs.idempotency_key`` is VARCHAR(64) (jobs/schema.py).
_IDEMPOTENCY_KEY_MAX = 64


def _durable_key(raw: str) -> str:
    """``raw`` when it fits the column, else a stable digest of it.

    2026-11-14: ``intent:<64 hex>`` is 71 characters, so the first live
    signed run (bdrt) failed its insert with ``value too long for type
    character varying(64)``. The digest is deterministic, so a second
    trigger of one intent still finds its durable job."""
    if len(raw) <= _IDEMPOTENCY_KEY_MAX:
        return raw
    return "sha256:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:57]


def _gated_answer(gated: dict[str, str]) -> dict[str, str]:
    """The answer's ids of a gated run: ``intent_id``, or (wave C) the
    run's ``grant_id`` and ``run_spec_id``."""
    if gated.get("grant_id"):
        return {
            "grant_id": gated["grant_id"],
            "run_spec_id": gated.get("run_spec_id", ""),
        }
    return {"intent_id": gated["id"]}


def _submit_answer(body: dict[str, Any], intent: dict[str, str] | None) -> str:
    """The submit's answer (with its gated ids). A repeated grant-backed plan
    commit returns its existing execution; a second trigger of a one-shot
    signed intent remains ``intent_used``."""
    if intent:
        body.update(_gated_answer(intent))
    reused = bool(intent and body.get("existing_run"))
    if not reused or bool(intent and intent.get("grant_id")):
        return json.dumps(body, default=str)
    from umrs.server.run_intent_admission import error_json

    return error_json(
        "hpcaccess.intent_used",
        f"run {body.get('execution_id')} of this intent already exists: sign a new one",
    )


def _run_workflow_request(payload_str: str) -> tuple[dict[str, Any], str | None]:
    """(payload, error JSON): the RUN_WORKFLOW payload, shape-checked."""
    try:
        payload = json.loads(payload_str) if payload_str else {}
    except json.JSONDecodeError:
        return {}, json.dumps({"status": "error", "message": "Invalid JSON payload"})
    if not isinstance(payload, dict) or not payload.get("workflow_name"):
        return {}, json.dumps(
            {"status": "error", "message": "workflow_name is required"}
        )
    if not isinstance(payload.get("params", {}), dict):
        return {}, json.dumps(
            {"status": "error", "message": "workflow params must be an object"}
        )
    return payload, None


def _require_plan_refusal(
    workflow_name: str,
    params: dict[str, Any],
    job_backend: DurableJobCommandBackend | None,
    signed: bool = False,
) -> str | None:
    """Error JSON when the run's project requires plan -> commit (ADR-105
    D-4) or its policy is unreadable (fail closed); None otherwise.

    The project is the one the durable job is recorded under
    (``params.project_id``, ``default`` when absent). Without a durable
    store there is no policy table, so nothing is refused. A *signed* run
    (it carries the person's signed intent, ADR-112 B2) is not refused: the
    signature over the exact run is the explicit approval a plan asks for,
    and the intent admission accepts it or refuses it by name (plan §5 B2.0
    §10.3, fixer amendment 2026-11-08).
    """
    if signed:
        return None
    from umrs.workflow_plans import (
        PlanPolicyUnavailable,
        plan_required_message,
        read_project_plan_policy,
    )

    project_id = _workflow_project_id(params)
    # Duck-typed: a backend without the property (a stub) has no policy table.
    pool = getattr(job_backend, "store_pool", None)
    try:
        policy = read_project_plan_policy(pool, project_id)
    except PlanPolicyUnavailable as exc:  # a generic text; the log has the error
        return json.dumps({"status": "error", "message": str(exc)})
    if not policy.require_plan:
        return None
    return json.dumps(
        {
            "status": "error",
            "code": "workflows.plan_required",
            "message": plan_required_message(project_id, workflow_name),
        }
    )


def _composed_grant_admission(
    identity: Any,
    payload: dict[str, Any],
    params: dict[str, Any],
    run: dict[str, Any],
    target: _RunTarget,
) -> Any:
    """The unchanged first-submission grant checks, stopping with the
    composed run in hand immediately before its advisory budget check."""
    from umrs.hpc_accounts.grants import signed_body
    from umrs.server import grant_admission as grant

    rows, ctx = grant.grant_rows(identity)
    row = grant.choose_grant(
        rows,
        ctx,
        str(payload.get("grant_id") or ""),
        run,
        str(identity.slurm_account or ""),
    )
    signed = signed_body(row)
    grant.check_params(signed, run, params)
    body = grant.composed_run_spec(
        target, identity, run, params, signed, payload.get("inputs")
    )
    gated = grant.encode_run(row["grant_id"], body, target.workflow_json)
    grant.check_covers(row, gated)
    return gated


def _grant_hpc_admission(
    identity: Any,
    payload: dict[str, Any],
    params: dict[str, Any],
    run: dict[str, Any],
    target: _RunTarget,
) -> tuple[Any, str | None]:
    """A grant run retains its verified composition when *only* the budget
    rejects the retry. The caller may then replay its exact durable row; every
    grant/signature/coverage check above still runs on every attempt."""
    from umrs.hpc_accounts.site_profile import published
    from umrs.hpc_accounts.usage_ledger import BudgetExceeded, LedgerUnavailable
    from umrs.server import grant_admission as grant
    from umrs.server.run_intent_admission import RunAdmission

    try:
        gated = _composed_grant_admission(identity, payload, params, run, target)
    except Exception as exc:
        refused = grant.refusal_json(exc)
        if refused is None:
            raise
        return None, refused
    try:
        grant.check_run_budget(gated.body, published(grant.ctx_site())[0])
    except (BudgetExceeded, LedgerUnavailable) as exc:
        admitted = RunAdmission(dict(gated.body["params"]), grant=gated)
        return (
            admitted if isinstance(exc, BudgetExceeded) else None,
            grant.refusal_json(exc),
        )
    return RunAdmission(dict(gated.body["params"]), grant=gated), None


def _is_grant_admission(identity: Any, payload: dict[str, Any]) -> bool:
    from umrs.server.hpc_user_work import is_user_account

    signed = payload.get("intent") or payload.get("signature")
    return is_user_account(identity) and not signed


def _replay_admission(
    identity: Any,
    payload: dict[str, Any],
    params: dict[str, Any],
    run: dict[str, Any],
    target: _RunTarget,
) -> tuple[Any, str | None]:
    """The admission of a repeated plan commit. When *only* the budget rejects
    a run outside a person's own HPC account, the admission is kept beside the
    refusal, as :func:`_grant_hpc_admission` does: the first commit may have
    used the hours, and its row is then the answer."""
    from umrs.server.hpc_user_work import is_user_account
    from umrs.server.run_intent_admission import (
        RunAdmission,
        admit_run,
        execution_exists,
    )

    if _is_grant_admission(identity, payload):
        return _grant_hpc_admission(identity, payload, params, run, target)
    admission, refused = admit_run(
        identity, payload, params, run, execution_exists, target
    )
    over_budget = _response_field(refused or "", "code") == "hpcaccess.budget_exceeded"
    if over_budget and not is_user_account(identity):
        return RunAdmission(params), refused
    return admission, refused


def _committed_plan_digest(payload: dict[str, Any], idempotency_key: str | None) -> str:
    """The digest of the plan this run is committed from, else ``""``.

    Only :func:`commit_workflow_run` sets an idempotency key, and it is the
    plan id of the digest the commit route verified. A payload's
    ``_plan_digest`` counts only when it is the digest of that plan id, so
    no ZMQ client and no plain trigger can name a plan for its run: the
    gate records the digest in the person's log and cannot check it."""
    from umrs.workflow_plans import plan_id_for

    digest = payload.get("_plan_digest")
    if not idempotency_key or not isinstance(digest, str):
        return ""
    return digest if plan_id_for(digest) == idempotency_key else ""


def _committed_step_images(
    payload: dict[str, Any], idempotency_key: str | None
) -> dict[str, Any] | None:
    """The step images the plan this run is committed from signed, else None.

    The commit route puts them in ``_plan_step_images`` beside the plan's
    digest, from the plan it verified. They count only where that digest
    counts (:func:`_committed_plan_digest`: the idempotency key is the plan
    id of the digest, and only the commit sets one), so no ZMQ client and no
    plain trigger can say which image its run is checked against."""
    images = payload.get("_plan_step_images")
    committed = _committed_plan_digest(payload, idempotency_key)
    return images if committed and isinstance(images, dict) else None


def _hpc_admission(
    target: _RunTarget,
    client_id: str,
    projects: tuple[str | None, str | None],
    payload: dict[str, Any],
    *,
    replay_aware: bool = False,
    plan_digest: str = "",
) -> tuple[Any, str | None]:
    """``(admission, None)`` or ``(None, error JSON)``: the typed
    ``hpcaccess.*`` refusal when the run would use this site's HPC lane and
    the site's ``hpc_access`` does not admit the caller's **verified**
    project (ADR-112 A.3.4), and the signed-intent admission of a run under
    the person's own account (B2 §10.3). *projects* is ``(verified caller
    project, ingest event project)``; the HPC lane rule may use the second,
    an intent binds only the first. The admin bit is the caller's user
    record, the same source the runner reads. *plan_digest* is the plan a
    commit starts the run from (gate v6): a grant run's spec names it."""
    from umrs.orchestrator.hpc_identity import HpcAccessRefused, refusal_message
    from umrs.server.hpc_user_work import workflow_user_work_identity
    from umrs.server.run_intent_admission import admit_run, error_json, execution_exists

    caller_project, user_work_project = projects
    try:
        identity = workflow_user_work_identity(
            target.workflow_json,
            target.source_path,
            user_id=client_id,
            project_id=caller_project or user_work_project,
        )
    except HpcAccessRefused as refused:
        return None, error_json(refused.code, refusal_message(refused))
    run = {
        "workflow": str(target.entry.get("name") or ""),
        "version": target.version or "",
        "project": caller_project or "",
        "principal": client_id,
        "plan_digest": plan_digest,
    }
    params = payload.get("params", {})
    refused = workflow_batch.refuse_for_identity(identity, params)
    if refused:
        return None, refused
    if replay_aware:
        return _replay_admission(identity, payload, params, run, target)
    return admit_run(identity, payload, params, run, execution_exists, target)


def _replayed_row(
    admission: Any,
    refused: str | None,
    existing_job: dict[str, Any] | None,
    **identity: Any,
) -> dict[str, Any] | None:
    """The row an accepted plan commit is answered from. A grant run's row is
    checked against its grant later (:func:`_grant_replay`); another run needs
    one only when it was refused, and then it must be this caller's own row of
    this very plan (*identity*)."""
    if admission is None or existing_job is None:
        return None
    if admission.grant is not None:
        return existing_job
    if refused and _job_matches_grant_replay(
        existing_job, params=admission.params, allow_planned=True, **identity
    ):
        return existing_job
    return None


def _durable_admission_answer(
    *,
    target: _RunTarget,
    admission: Any,
    refused: str | None,
    client_id: str,
    payload: dict[str, Any],
    identity_verified: bool,
    job_backend: DurableJobCommandBackend,
    verified_project: str | None,
    idempotency_key: str | None,
    existing_job: dict[str, Any] | None,
) -> str | None:
    """Answer from a new submit or the exact existing row of a plan. A failed
    budget-only replay returns None so the original owner error survives."""
    existing_job = _replayed_row(
        admission,
        refused,
        existing_job,
        client_id=client_id,
        workflow_name=str(target.entry.get("name")),
        workflow_version=target.version,
        source_sha256=target.digest,
        verified_project=verified_project,
        idempotency_key=idempotency_key,
    )
    budget_retry = _response_field(refused or "", "code")
    if refused and (
        existing_job is None or budget_retry != "hpcaccess.budget_exceeded"
    ):
        return None
    answer = _submit_durable_workflow_run(
        client_id=client_id,
        workflow_name=str(target.entry.get("name")),
        params=admission.params,
        execution_id=admission.new_execution_id(),
        source_path=target.source_path,
        step_count=target.step_count,
        job_backend=job_backend,
        verified_project=verified_project,
        origin_session_id=payload.get("_origin_session_id"),
        idempotency_key=idempotency_key,
        workflow_version=target.version,
        source_sha256=target.digest,
        intent=admission.intent_spec(),
        scope=_verified_scope(payload, identity_verified),
        # No trust needed: the stamp only ever lowers the tier.
        origin_actor=payload.get("_origin_actor"),
        approved_by=_verified_approval(payload, identity_verified),
        existing_job=existing_job,
        graph_id=payload.get("graph_id"),
        signed_step_images=_committed_step_images(payload, idempotency_key),
    )
    if refused and _response_field(answer, "status") != "ok":
        return None
    return answer


def _response_field(raw: str, field: str) -> Any:
    try:
        body = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return body.get(field) if isinstance(body, dict) else None


def _audit_run_refusal(
    refused: str,
    *,
    target: _RunTarget,
    client_id: str,
    verified_project: str | None,
) -> None:
    """Audit a typed admission refusal at its final response boundary.

    Direct ZMQ runs have no HTTP precheck. The HTTP identity precheck raises
    before dispatch, so its event and this one cannot both describe a refusal.
    """
    from umrs.audit.step_events import HPC_REFUSAL_CODES, emit_step_refusal

    code = _response_field(refused, "code")
    if code not in HPC_REFUSAL_CODES:
        return
    emit_step_refusal(
        reason=code,
        stage="run",
        actor=client_id,
        project_id=verified_project or "",
        workflow_name=str(target.entry.get("name") or ""),
    )


def _run_refusal(exc: ValueError) -> str:
    """A run refusal as JSON; a version refusal keeps its typed code."""
    body = {"status": "error", "message": str(exc)}
    code = getattr(exc, "code", None)
    if code:
        body["code"] = code
    verification = getattr(exc, "verification", None)
    if verification:
        body["verification"] = verification
    return json.dumps(body)


def _handle_run_workflow(
    client_id: str,
    payload_str: str,
    job_backend: DurableJobCommandBackend | None = None,
    *,
    trusted_identity: bool = False,
    caller_is_admin: bool = False,
    idempotency_key: str | None = None,
    user_work_project: str | None = None,
    ingest: bool = False,
) -> str:
    """Trigger execution of a registered workflow.

    Payload JSON:
      - workflow_name: str — name of the workflow to run (``name@X`` names
        a version)
      - version: str — optional, the version to run (ADR-113 D-3); without
        one, the caller's default version
      - params: dict — additional runtime parameters (e.g. bucket alias)
      - graph_id: str — optional, the knowledge graph the outputs go to; only
        with a verified project, so refused by name for a ZMQ client

    Resolution is owner-scoped (ADR-074 D-8): the caller's own workflow or a
    ``system`` one; another owner's only when ``caller_is_admin``.

    ``idempotency_key`` is set only by :func:`commit_workflow_run` (a
    verified plan commit, ADR-105 D-4): that run skips the project's
    ``require_plan`` refusal, which every other caller (HTTP trigger,
    run-definition trigger, ZMQ ``RUN_WORKFLOW``) gets.

    ``user_work_project`` is set only by :func:`run_ingest_workflow`: the
    ingest event's project, which the HPC lane rule (ADR-112) uses when no
    verified caller project exists. A staged step may also use the bucket
    that project bound (ADR-077), if the owner is a live member. It grants
    nothing else (no ADR-080 project share, no verified provenance).

    A workflow that declares ``selection`` (ADR-115 D-7) has the selected
    objects read and frozen here, for every caller (HTTP trigger, plan
    commit, run definition, ZMQ): the run's parameters then carry the input
    manifest the server built, and a selection it cannot attest is refused
    by name (``selection.*``); never-hashed objects are queued for
    verification then (``selection.input_verifying``). ``ingest`` is set only by
    :func:`run_ingest_workflow`, whose parameters the server composed: it
    freezes nothing.
    """
    payload, error = _run_workflow_request(payload_str)
    if error:
        return error
    params = payload.get("params", {})
    if idempotency_key is None:
        refusal = _require_plan_refusal(
            payload["workflow_name"],
            params,
            job_backend,
            signed=bool(payload.get("intent")),
        )
        if refusal:
            return refusal

    identity_verified = trusted_identity and bool(payload.get("_identity_verified"))
    caller_project = _verified_caller_project(params, identity_verified)

    try:
        target = _caller_run_context(
            payload["workflow_name"],
            client_id,
            is_admin=caller_is_admin,
            caller_project=caller_project,
            version=payload.get("version"),
        )
        # Per-step endpoint policy: the trigger's overrides checked (shape,
        # origin; EndpointPlanRefused is a ValueError with a typed code)
        # before anything is accepted.
        check_trigger_overrides(params, payload)
        # ADR-115 D-7: the selection, read and frozen by the server.
        payload["params"] = params = admit_selection(
            target.workflow_json,
            params,
            owner=client_id,
            project=caller_project,
            internal=ingest,
        )
        existing_job = _existing_durable_job(job_backend, params, idempotency_key)
        payload["graph_id"] = _run_graph(
            job_backend,
            existing_job,
            payload.get("graph_id"),
            client_id=client_id,
            workflow_name=str(target.entry.get("name")),
            params=params,
            workflow_version=target.version,
            source_sha256=target.digest,
            verified_project=caller_project,
            idempotency_key=idempotency_key,
        )
    except ValueError as exc:
        return _run_refusal(
            queue_verification(
                exc,
                getattr(job_backend, "job_store", None),
                owner=client_id,
                project=caller_project,
                graph_id=payload.get("graph_id"),
            )
        )
    admission, refused = _hpc_admission(
        target,
        client_id,
        (caller_project, user_work_project),
        payload,
        replay_aware=existing_job is not None,
        plan_digest=_committed_plan_digest(payload, idempotency_key),
    )
    echo, refused = _endpoint_echo(
        target, payload, (admission, refused), client_id, caller_project
    )
    if job_backend is not None:
        answer = _durable_admission_answer(
            target=target,
            admission=admission,
            refused=refused,
            client_id=client_id,
            payload=payload,
            identity_verified=identity_verified,
            job_backend=job_backend,
            verified_project=caller_project,
            idempotency_key=idempotency_key,
            existing_job=existing_job,
        )
        if answer is not None:
            return _with_endpoint_echo(answer, echo)
    if refused:
        # A different plan/project behind this key never changes the owner's
        # original budget error into a replay (or reveals the durable ids).
        _audit_run_refusal(
            refused,
            target=target,
            client_id=client_id,
            verified_project=caller_project,
        )
        return refused

    answer = _run_in_process(
        target,
        client_id,
        admission,
        identity_verified=identity_verified,
        user_work_project=user_work_project,
    )
    return _with_endpoint_echo(answer, echo)


def _endpoint_echo(
    target: _RunTarget,
    payload: dict[str, Any],
    admitted: tuple[Any, str | None],
    client_id: str,
    verified_project: str | None,
) -> tuple[dict[str, Any], str | None]:
    """``(echo, refused)``: the endpoints the run starts, and the run's
    refusal (*admitted*'s, else a ``--serve-for`` above the ceiling).

    Listed, and the ceiling checked, only when the run starts endpoints at
    all (the prelaunch's own rule, :func:`run_starts_endpoints`: verified
    project, no intent or grant, ensure on). A refused admission starts
    nothing. The ceiling refusal is no HPC code, so it is never audited as
    one."""
    admission, refused = admitted
    if admission is None or refused:
        return {}, refused
    starts = run_starts_endpoints(
        client_id=client_id,
        verified_project=verified_project,
        intent=admission.intent_spec(),
    )
    try:
        params = payload.get("params", {})
        echo = trigger_endpoint_plan(
            target.workflow_json, params, payload, starts_endpoints=starts
        )
    except ValueError as exc:
        return {}, _run_refusal(exc)
    return echo, None


def _with_endpoint_echo(answer: str, echo: dict[str, Any]) -> str:
    """An accepted run's answer with its ``endpoint_plan`` /
    ``endpoint_overrides_applied`` (a refusal or an empty echo: unchanged)."""
    if not echo or _response_field(answer, "status") != "ok":
        return answer
    return json.dumps({**json.loads(answer), **echo}, default=str)


def _run_in_process(
    target: _RunTarget,
    client_id: str,
    admission: Any,
    *,
    identity_verified: bool,
    user_work_project: str | None,
) -> str:
    """Start the run in this process (no durable job store). *admission* is
    the run's :class:`~umrs.server.run_intent_admission.RunAdmission`."""
    workflow_name = str(target.entry.get("name"))
    params = admission.params
    refused = workflow_batch.refuse_without_store(params)
    if refused:
        return refused
    record, source_path, step_count = _launch_workflow_from_catalog(
        workflow_name=workflow_name,
        client_id=client_id,
        params=params,
        execution_id=admission.execution_id,
        source_path=target.source_path,
        identity_verified=identity_verified,
        user_work_project=user_work_project,
        workflow_version=target.version,
        source_sha256=target.digest,
        intent=admission.intent_spec(),
    )
    return json.dumps(
        {
            "status": "ok",
            "action": "run-workflow",
            "workflow_name": workflow_name,
            "workflow_version": target.version,
            "source_sha256": target.digest,
            "source_path": source_path,
            "steps": step_count,
            "params": params,
            "execution_id": record.execution_id,
            "durable_job_id": record.durable_job_id,
            "intent_id": record.intent_id,
            "grant_id": getattr(record, "grant_id", None),
            "run_spec_id": getattr(record, "run_spec_id", None),
            "message": f"Workflow '{workflow_name}' execution accepted ({step_count} steps)",
        },
        default=str,
    )


def run_ingest_workflow(
    client_id: str, payload_str: str, *, event_project: str | None
) -> str:
    """RUN_WORKFLOW for a W4 ``on: ingest`` subscription (server-side only).

    *client_id* is the workflow's owner and *event_project* the project the
    upload route recorded for the ingested object, passed only when the owner
    belongs to it (:mod:`umrs.server.workflow_triggers`). It counts for the
    HPC lane rule (ADR-112 A.3.4, review 2026-11-08) and for the bucket that
    project bound (ADR-077), and nothing else: before, an ingest
    run had no verified project and every allow-listed upload's staged run
    was refused. No ZMQ payload reaches this entry, and a payload's
    ``_identity_verified`` claim is dropped as on every untrusted path.
    """
    payload_str = _drop_untrusted_identity_claim(payload_str, False)
    try:
        return _handle_run_workflow(
            client_id, payload_str, user_work_project=event_project, ingest=True
        )
    except Exception as exc:  # as _dispatch_workflow_command
        logger.exception("ingest-triggered workflow run failed")
        return json.dumps({"status": "error", "message": str(exc)})


def commit_workflow_run(
    client_id: str,
    payload_str: str,
    job_backend: DurableJobCommandBackend | None,
    *,
    trusted_identity: bool,
    caller_is_admin: bool,
    idempotency_key: str,
) -> str:
    """RUN_WORKFLOW for a verified plan commit (ADR-105 D-4).

    Server-side only (the HTTP commit route, after the plan's signature,
    expiry, caller and staleness checks); no ZMQ payload reaches it. The
    plan id is the durable job's idempotency key, so a durable store is
    required: without one a retried commit would start a second run. The
    HTTP request's correlation id stays in scope (no ZMQ scope is opened).
    """
    if job_backend is None or not idempotency_key:
        return json.dumps(
            {"status": "error", "message": "a plan commit needs the durable job store"}
        )
    payload_str = _drop_untrusted_identity_claim(payload_str, trusted_identity)
    try:
        return _handle_run_workflow(
            client_id,
            payload_str,
            job_backend,
            trusted_identity=trusted_identity,
            caller_is_admin=caller_is_admin,
            idempotency_key=idempotency_key,
        )
    except Exception as exc:  # as _dispatch_workflow_command
        logger.exception("workflow plan commit failed")
        return json.dumps({"status": "error", "message": str(exc)})


def _drop_untrusted_identity_claim(payload_str: str, trusted_identity: bool) -> str:
    """*payload_str* without ``_identity_verified`` unless the caller is the
    server's own verified path (ADR-097 D-7, 2026-10-22). The status family
    (``zmq_caller_from_payload``) read the flag from any payload, so a ZMQ
    client could assert gateway-verified provenance for its project claim."""
    if trusted_identity or "_identity_verified" not in (payload_str or ""):
        return payload_str
    try:
        payload = json.loads(payload_str)
    except json.JSONDecodeError:
        return payload_str
    if not isinstance(payload, dict):
        return payload_str
    payload.pop("_identity_verified", None)
    return json.dumps(payload)


def handle_workflow_command(
    cmd: str,
    client_id: str,
    payload_str: str,
    job_backend: DurableJobCommandBackend | None = None,
    *,
    trusted_identity: bool = False,
    caller_is_admin: bool = False,
) -> str:
    """Dispatch a workflow registry command and return a JSON response string.

    Called from the server main loop when a LIST_WORKFLOWS command is received.

    ``trusted_identity`` must be set ONLY by server-side callers that already
    verified identity (the HTTP trigger route after HMAC signature validation).
    For ZMQ-exposed commands the payload's ``_identity_verified`` flag is a
    client-supplied claim and is ignored unless ``trusted_identity`` is set
    (wave-4 audit fix). ``caller_is_admin`` likewise comes only from the
    server's own verification (the gateway-signed admin flag, the ZMQ auth
    session's role), never from the payload.
    """
    from umrs.server.correlation import correlation_scope

    payload_str = _drop_untrusted_identity_claim(payload_str, trusted_identity)
    try:
        _payload = json.loads(payload_str) if payload_str else {}
    except json.JSONDecodeError:
        _payload = {}

    with correlation_scope(
        (_payload or {}).get("_request_id") or (_payload or {}).get("_correlation_id")
    ):
        return _dispatch_workflow_command(
            cmd, client_id, payload_str, job_backend, trusted_identity, caller_is_admin
        )


def _dispatch_workflow_command(
    cmd,
    client_id,
    payload_str,
    job_backend,
    trusted_identity,
    caller_is_admin=False,
):  # pragma: no cover - factored from handle_workflow_command body
    """Command dispatch under a fresh correlation scope (Q-05/G-001)."""
    from umrs.core.TaskCmdStatus import TaskCmd

    try:
        if cmd == TaskCmd.LIST_WORKFLOWS:
            return _handle_list_workflows(client_id, payload_str)
        elif cmd == TaskCmd.RUN_WORKFLOW:
            return _handle_run_workflow(
                client_id,
                payload_str,
                job_backend=job_backend,
                trusted_identity=trusted_identity,
                caller_is_admin=caller_is_admin,
            )
        elif cmd == TaskCmd.WORKFLOW_STATUS:
            return _handle_workflow_status(client_id, payload_str)
        elif cmd == TaskCmd.WORKFLOW_EXECUTIONS:
            return _handle_workflow_executions(client_id, payload_str)
        elif cmd == TaskCmd.WORKFLOW_RESULTS:
            return _handle_workflow_results(client_id, payload_str)
        elif cmd == TaskCmd.WORKFLOW_CANCEL:
            return _handle_workflow_cancel(client_id, payload_str)
        elif cmd == TaskCmd.WORKFLOW_ERRORS:
            return _handle_workflow_errors(client_id, payload_str)
        elif cmd == TaskCmd.WORKFLOW_LOGS:
            return _handle_workflow_logs(client_id, payload_str)
        elif cmd == TaskCmd.UNREGISTER_WORKFLOW:
            return _handle_unregister_workflow(client_id, payload_str)
        else:
            return json.dumps(
                {
                    "status": "error",
                    "message": f"Unknown workflow command: {cmd}",
                }
            )
    except Exception as e:
        logger.exception("Workflow command '%s' failed", cmd)
        return json.dumps({"status": "error", "message": str(e)})


def _parse_execution_id(payload_str: str) -> tuple[str | None, dict[str, Any]]:
    """Parse execution_id from payload. Returns (execution_id, payload)."""
    try:
        payload = json.loads(payload_str) if payload_str else {}
    except json.JSONDecodeError:
        return None, {}
    if not isinstance(payload, dict):
        return None, {}
    return payload.get("execution_id"), payload


def _zmq_execution_access(
    client_id: str,
    payload: dict[str, Any],
    execution_id: str,
) -> tuple[Any | None, Any | None, str | None]:
    """Resolve execution context and return an access-denied JSON string when needed."""
    from umrs.api.workflow_auth import (
        check_zmq_execution_access,
        resolve_execution_context,
        zmq_caller_from_payload,
    )
    from umrs.server.step_reaper import durable_job_store

    # The sidecar's job store, else the durable runtime's: the job is found
    # also where only the runtime dispatches the runs.
    store = durable_job_store()
    record, job = resolve_execution_context(execution_id, store=store)
    if record is None and job is None:
        return None, None, None
    caller = zmq_caller_from_payload(client_id, payload)
    denied = check_zmq_execution_access(caller, record=record, job=job)
    if denied is not None:
        return record, job, denied
    return record, job, None


def _handle_workflow_executions(client_id: str, payload_str: str) -> str:
    """Handle WORKFLOW_EXECUTIONS — list workflow execution ids.

    Source of truth: the in-process execution registry — executions
    submitted since UMRS start. Durable jobs owned by the scheduler
    (job-store rows) are listed separately under ``umrs job list``.

    Visibility uses the same per-record ACL as WORKFLOW_STATUS
    (can_access_execution): records with ``unverified`` provenance are
    invisible even to their owner (fail-closed); records carrying a
    ``project_id`` show only to callers whose payload claims the same
    project — pass the same ``project_id`` the status path receives.
    The ZMQ rail has no admin promotion today, so admins on the HTTP rail
    should use the REST layer instead.

    Payload JSON (all optional):
      - user_id: str  — owner filter (admins only; regular users are always
        pinned to their own scope)
      - status: str   — exact status filter (submitted|running|succeeded|failed|cancelled)
      - project_id: str — caller project context (visibility depends on it)
      - limit: int    — max rows, newest first (default 50, max 500)
    """
    try:
        payload = json.loads(payload_str) if payload_str and payload_str.strip() else {}
    except json.JSONDecodeError:
        payload = None
    if not isinstance(payload, dict):
        return json.dumps({"status": "error", "message": "invalid JSON payload"})

    from umrs.api.workflow_auth import can_access_execution, zmq_caller_from_payload
    from umrs.server.workflow_execution_registry import get_execution_registry

    caller = zmq_caller_from_payload(client_id, payload)
    limit = payload.get("limit")
    if not isinstance(limit, int) or limit < 1 or limit > 500:
        limit = 50
    status_filter = payload.get("status")
    if isinstance(status_filter, str):
        status_filter = status_filter.strip().lower() or None
    else:
        status_filter = None
    # Regular users are pinned to their own scope. Admins may ask for a
    # specific owner or leave it unset for a system-wide listing.
    user_filter = payload.get("user_id")
    if not caller.is_admin:
        user_filter = caller.user_id

    registry = get_execution_registry()
    records = registry.list(
        user_id=user_filter if isinstance(user_filter, str) and user_filter else None
    )

    visible = []
    for record in records:
        if not can_access_execution(
            caller.user_id,
            caller.project_id,
            is_admin=caller.is_admin,
            caller_project_provenance=caller.project_provenance,
            record=record,
        ):
            continue
        if status_filter and record.status.lower() != status_filter:
            continue
        steps = list(record.steps.values())
        done = sum(1 for s in steps if s.status in ("succeeded", "failed", "skipped"))
        visible.append(
            {
                "execution_id": record.execution_id,
                "workflow_name": record.workflow_name,
                "user_id": record.user_id,
                "status": record.status,
                "progress": record.progress,
                "submitted_at": record.submitted_at,
                "started_at": record.started_at,
                "finished_at": record.finished_at,
                "error": record.error,
                "steps_done": done,
                "steps_total": len(steps),
                "durable_job_id": record.durable_job_id,
            }
        )
        if len(visible) >= limit:
            break

    return json.dumps(
        {"status": "ok", "count": len(visible), "executions": visible},
        default=str,
    )


def _handle_workflow_status(client_id: str, payload_str: str) -> str:
    """Handle WORKFLOW_STATUS — show execution status for a workflow run."""
    execution_id, payload = _parse_execution_id(payload_str)
    if not execution_id:
        return json.dumps({"status": "error", "message": "execution_id is required"})

    record, job, denied = _zmq_execution_access(client_id, payload, execution_id)
    if denied is not None:
        return denied
    if record is None and job is None:
        return json.dumps(
            {
                "status": "error",
                "message": (f"No workflow execution exists with ID '{execution_id}'."),
            }
        )
    if record is not None:
        # Slice 5a: the run's serving status (the status routes only).
        execution = {**record.to_dict(), "serving": safe_serving(record, job)}
        return json.dumps({"status": "ok", "execution": execution}, default=str)
    from umrs.api.workflow_auth import execution_payload_from_job
    from umrs.server.step_reaper import durable_job_store

    execution = {**execution_payload_from_job(job), "serving": job_only_serving()}
    execution = workflow_batch.with_chunks(execution, durable_job_store(), job)
    return json.dumps({"status": "ok", "execution": execution}, default=str)


def _handle_workflow_results(client_id: str, payload_str: str) -> str:
    """Handle WORKFLOW_RESULTS — fetch results for a completed workflow run."""
    execution_id, payload = _parse_execution_id(payload_str)
    if not execution_id:
        return json.dumps({"status": "error", "message": "execution_id is required"})

    record, job, denied = _zmq_execution_access(client_id, payload, execution_id)
    if denied is not None:
        return denied
    if record is None and job is None:
        return json.dumps(
            {
                "status": "error",
                "message": (f"No workflow execution exists with ID '{execution_id}'."),
            }
        )
    if record is None:
        from umrs.api.workflow_auth import execution_payload_from_job

        return json.dumps(
            {
                "status": "ok",
                "execution": execution_payload_from_job(job),
                "results": {"steps": {}, "final": None},
                "artifacts": [],
            },
            default=str,
        )

    return json.dumps(
        {
            "status": "ok",
            "execution": record.to_dict(),
            "results": public_results(record.results),
            "artifacts": record.artifacts,
        },
        default=str,
    )


def _record_durable_job(store: Any, record: Any) -> Any:
    """The durable job *record* names (the execution-id lookup scans only the
    newest workflow_run jobs); None when there is none."""
    job_id = getattr(record, "durable_job_id", None)
    if store is None or not job_id:
        return None
    from umrs.jobs.store import JobNotFoundError

    try:
        return store.get_job(job_id)
    except JobNotFoundError:
        return None


def _reread_job(store: Any, job: Any) -> Any:
    """*job* as the store has it now, for the reply; the loaded one when there
    is no job or store, or the store cannot say."""
    if job is None or store is None:
        return job
    try:
        return store.get_job(job.job_id)
    except Exception:  # noqa: BLE001 — only the reply's status is at stake
        logger.warning("durable job %s unreadable after its cancel", job.job_id)
        return job


def _handle_workflow_cancel(client_id: str, payload_str: str) -> str:
    """Handle WORKFLOW_CANCEL — cancel a running workflow execution."""
    execution_id, payload = _parse_execution_id(payload_str)
    if not execution_id:
        return json.dumps({"status": "error", "message": "execution_id is required"})

    record, job, denied = _zmq_execution_access(client_id, payload, execution_id)
    if denied is not None:
        return denied
    if record is None and job is None:
        return json.dumps(
            {
                "status": "error",
                "message": (f"No workflow execution exists with ID '{execution_id}'."),
            }
        )

    from umrs.jobs.workflow_run import cancel_workflow_execution
    from umrs.server.step_reaper import durable_job_store

    store = durable_job_store()
    if job is None:
        job = _record_durable_job(store, record)
    # The durable job, then the registry record whatever the lookup above
    # found (peer review F2); the reply's re-read comes last.
    record = cancel_workflow_execution(execution_id, store=store, job=job)
    job = _reread_job(store, job)

    if record is None and job is not None:
        from umrs.api.workflow_auth import execution_payload_from_job

        return json.dumps(
            {
                "status": "ok",
                "message": f"Execution '{execution_id}' cancelled",
                "execution": execution_payload_from_job(job),
            },
            default=str,
        )

    if record is None:
        return json.dumps(
            {
                "status": "error",
                "message": (f"No workflow execution exists with ID '{execution_id}'."),
            }
        )

    return json.dumps(
        {
            "status": "ok",
            "message": f"Execution '{execution_id}' cancelled",
            "execution": record.to_dict(),
        },
        default=str,
    )


def _handle_workflow_errors(client_id: str, payload_str: str) -> str:
    """Handle WORKFLOW_ERRORS — show error logs for a failed workflow execution.

    This command surfaces error logs for failed Attempts, including:
    - Workflow-level error message
    - Per-step error details for failed steps
    - Error log entries (if available)
    """

    execution_id, payload = _parse_execution_id(payload_str)
    if not execution_id:
        return json.dumps({"status": "error", "message": "execution_id is required"})

    tail = 50
    if isinstance(payload, dict):
        tail_val = payload.get("tail")
        if isinstance(tail_val, int) and tail_val > 0:
            tail = tail_val

    record, _job, denied = _zmq_execution_access(client_id, payload, execution_id)
    if denied is not None:
        return denied
    if record is None:
        return json.dumps(
            {
                "status": "error",
                "message": (f"No workflow execution exists with ID '{execution_id}'."),
            }
        )

    # Collect error logs from the execution record
    error_logs: list[dict[str, Any]] = []

    # Workflow-level error
    if record.error:
        error_logs.append(
            {
                "timestamp": _iso_utc(record.finished_at or record.submitted_at),
                "level": "ERROR",
                "source": "workflow",
                "message": record.error,
            }
        )

    # Per-step errors
    for step_name, step in record.steps.items():
        if step.status == "failed" and step.error:
            error_logs.append(
                {
                    "timestamp": _iso_utc(
                        step.finished_at or step.started_at or record.submitted_at
                    ),
                    "level": "ERROR",
                    "source": f"step:{step_name}",
                    "message": step.error,
                }
            )

    # Limit to tail
    error_logs = error_logs[-tail:]

    return json.dumps(
        {
            "status": "ok",
            "execution": record.to_dict(),
            "error_logs": error_logs,
            "count": len(error_logs),
        },
        default=str,
    )


def _handle_workflow_logs(client_id: str, payload_str: str) -> str:
    """Handle WORKFLOW_LOGS — stream execution logs for a workflow run.

    Returns a structured log timeline including:
    - Workflow lifecycle events (submitted, started, finished)
    - Per-step events (started, routing, succeeded/failed)
    - Workflow-level error
    - Per-step errors

    The CLI can poll this endpoint with ``--follow`` to stream updates
    until the workflow reaches a terminal state.
    """
    execution_id, payload = _parse_execution_id(payload_str)
    if not execution_id:
        return json.dumps({"status": "error", "message": "execution_id is required"})

    tail = 200
    if isinstance(payload, dict):
        tail_val = payload.get("tail")
        if isinstance(tail_val, int) and tail_val > 0:
            tail = tail_val

    record, job, denied = _zmq_execution_access(client_id, payload, execution_id)
    if denied is not None:
        return denied
    if record is None and job is None:
        return json.dumps(
            {
                "status": "error",
                "message": (f"No workflow execution exists with ID '{execution_id}'."),
            }
        )
    if record is None:
        from umrs.api.workflow_auth import execution_payload_from_job

        return json.dumps(
            {
                "status": "ok",
                "execution": execution_payload_from_job(job),
                "logs": [],
                "count": 0,
            },
            default=str,
        )

    # Build log timeline
    log_entries: list[dict[str, Any]] = []

    # Workflow lifecycle
    log_entries.append(
        {
            "timestamp": _iso_utc(record.submitted_at),
            "level": "INFO",
            "source": "workflow",
            "message": f"Workflow '{record.workflow_name}' submitted",
        }
    )
    if record.started_at:
        log_entries.append(
            {
                "timestamp": _iso_utc(record.started_at),
                "level": "INFO",
                "source": "workflow",
                "message": "Workflow execution started",
            }
        )
    if record.finished_at:
        log_entries.append(
            {
                "timestamp": _iso_utc(record.finished_at),
                "level": "INFO" if record.status == "succeeded" else "ERROR",
                "source": "workflow",
                "message": f"Workflow finished with status '{record.status}'",
            }
        )

    # Per-step events
    for step_name, step in record.steps.items():
        if step.started_at:
            log_entries.append(
                {
                    "timestamp": _iso_utc(step.started_at),
                    "level": "INFO",
                    "source": f"step:{step_name}",
                    "message": f"Step '{step_name}' started",
                }
            )
        if step.finished_at:
            level = "ERROR" if step.status == "failed" else "INFO"
            log_entries.append(
                {
                    "timestamp": _iso_utc(step.finished_at),
                    "level": level,
                    "source": f"step:{step_name}",
                    "message": (
                        f"Step '{step_name}' {step.status}"
                        + (f": {step.error}" if step.error else "")
                    ),
                }
            )

    # Sort by timestamp
    log_entries.sort(key=lambda e: e.get("timestamp", ""))

    # Limit to tail
    log_entries = log_entries[-tail:]

    return json.dumps(
        {
            "status": "ok",
            "execution": record.to_dict(),
            "logs": log_entries,
            "count": len(log_entries),
        },
        default=str,
    )


# ADR-053 (1.1/1.2): register the catalog launcher behind
# shared.workflow_execution_access so jobs/workflow_run never imports
# umrs.server.workflow_registry_handler again.
# The wrapper resolves the module-global name at every CALL, so a test
# patching `umrs.server.workflow_registry_handler._launch_workflow_from_catalog`
# keeps the old lazy-import semantics.
from umrs.shared.workflow_execution_access import (
    register_workflow_handler,
)


def _workflow_launch_factory(**kwargs):
    return _launch_workflow_from_catalog(**kwargs)


register_workflow_handler(_workflow_launch_factory)
