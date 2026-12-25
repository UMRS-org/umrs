"""Durable projects registry (ADR-051 D-1) — store + routes.

Invariants pinned below:

- creation is casual (``POST /umrs/projects`` is ensure-shape, idempotent,
  an existing row is returned as-is); issued accounts are never a ceiling.
- every row carries the owner (creator); admin may mint for another user.
- retire is a tombstone, never a DELETE.
- unknown project ids 404 — never a smudged empty payload.

psycopg2-shaped sync pool (satellite pattern); store is a foundation
module (no imports from umrs.api).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from typing import Any, NamedTuple, NoReturn

from fastapi import APIRouter, Depends, Request, status
from pydantic import BaseModel, Field, field_validator

from .jobs import CallerIdentity, get_caller_identity
from .project_providers import PROVIDER_ACTIONS, change_provider_list, hosts_or_none
from .typed_errors import PlatformError, raise_typed

logger = logging.getLogger(__name__)


class ProjectNotFound(Exception):
    """Raised when a project id does not exist (never silent)."""


# Two-key PostgreSQL advisory-lock class for project admission. The account key
# beside it serializes count-and-insert across every front and uvicorn worker.
PROJECT_ADMISSION_LOCK_CLASS = 0x50524A43  # "PRJC"


# Maintainer 2026-12-04: raised from 5 to 30.
DEFAULT_ACTIVE_PROJECTS_PER_USER_MAX = 30


def active_projects_per_user_max() -> int:
    """Active projects an account may own platform-wide (0 = uncapped)."""
    default = DEFAULT_ACTIVE_PROJECTS_PER_USER_MAX
    raw = os.environ.get("UMRS_ACTIVE_PROJECTS_PER_USER_MAX", str(default))
    try:
        value = int(raw)
    except ValueError:
        value = -1
    if value < 0:
        logger.warning(
            "invalid UMRS_ACTIVE_PROJECTS_PER_USER_MAX=%r; using %d", raw, default
        )
        return default
    return value


def _owner_ids_for_creation(conn: Any, owner_id: str) -> list[str]:
    """Canonical aliases for one account across every venue's user registry.

    Per-front JSON files are intentionally venue-local. The shared Postgres
    users table is the only lookup that cannot turn one person's username and
    OIDC subject into separate quota buckets or separate advisory locks when a
    different front cannot resolve the alias locally.

    A blank ``oidc_subject`` is no alias (2026-12-03): accounts created
    without an identity provider store ``''`` there, and matching that value
    linked every such account to every other, so each of them was refused as
    "conflicting identities". The query reads a blank subject as NULL, which
    never matches.
    """
    cur = conn.cursor()
    cur.execute(
        "WITH RECURSIVE known(username, oidc_subject) AS ("
        " SELECT username, NULLIF(BTRIM(oidc_subject), '') FROM users"
        "), account_aliases(username, oidc_subject) AS ("
        " SELECT username, oidc_subject FROM known"
        " WHERE username = %s OR oidc_subject = %s"
        " UNION"
        " SELECT u.username, u.oidc_subject FROM known u"
        " JOIN account_aliases a"
        " ON u.username IN (a.username, a.oidc_subject)"
        " OR u.oidc_subject IN (a.username, a.oidc_subject)"
        ") SELECT DISTINCT username, oidc_subject FROM account_aliases",
        (owner_id, owner_id),
    )
    rows = cur.fetchall()
    if not rows:
        raise_typed(
            PlatformError.projects(
                "unavailable", f"project owner account {owner_id!r} is not registered"
            )
        )
    usernames = {str(row[0]).strip() for row in rows}
    subjects = {str(row[1] or "").strip() for row in rows} - {""}
    if len(usernames) != 1 or len(subjects) > 1:
        raise_typed(
            PlatformError.projects(
                "unavailable",
                f"project owner account {owner_id!r} has conflicting identities",
            )
        )
    return sorted(usernames | subjects)


def _project_admission_lock_key(owners: list[str]) -> int:
    canonical = "\x00".join(sorted(owners)).encode("utf-8")
    digest = hashlib.sha256(canonical).digest()
    return int.from_bytes(digest[:4], byteorder="big") & 0x7FFFFFFF


def _check_active_project_quota(
    cur: Any, owners: list[str], owner_id: str, limit: int
) -> None:
    if limit <= 0:
        return
    cur.execute(
        "SELECT COUNT(*) FROM projects WHERE owner_id = ANY(%s) AND status = 'active'",
        (owners,),
    )
    row = cur.fetchone()
    current = int(row[0]) if row else 0
    if current < limit:
        return
    raise_typed(
        PlatformError.quota(
            "active_projects_exceeded",
            f"active project budget exceeded for {owner_id}: current={current} limit={limit}",
            owner=owner_id,
            current=current,
            limit=limit,
        )
    )


def _as_triggers(raw: Any) -> list[str]:
    """0111 JSONB column: list through psycopg, JSON string in fakes."""
    if isinstance(raw, list):
        return [str(t) for t in raw]
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            return [str(t) for t in parsed] if isinstance(parsed, list) else []
        except ValueError:
            return []
    return []


def _listed_row(row: Any) -> dict[str, Any]:
    """Map one list() SELECT row (the _row() columns)."""
    return {
        "project_id": row[0],
        "name": row[1],
        "owner_id": row[2],
        "status": row[3],
        "retired_at": row[4].isoformat() if row[4] else None,
        "created_at": row[5].isoformat() if row[5] else None,
        "updated_at": row[6].isoformat() if row[6] else None,
        "data_class": row[7] if len(row) > 7 else "sensitive",
        "ask_mode": row[8] if len(row) > 8 else "",
        "pause_triggers": _as_triggers(row[9] if len(row) > 9 else None),
        "declined_proposal_retention_days": row[10] if len(row) > 10 else None,
    }


class ProjectStore:
    """psycopg2-backed durable store over the 0095 registry."""

    def __init__(self, conn: Any) -> None:
        self._conn = conn

    def _row(self, project_id: str) -> dict[str, Any] | None:
        cur = self._conn.cursor()
        cur.execute(
            "SELECT project_id, name, owner_id, status, retired_at, created_at,"
            " updated_at, data_class, ask_mode, pause_triggers,"
            " declined_proposal_retention_days"
            " FROM projects WHERE project_id = %s",
            (project_id,),
        )
        row = cur.fetchone()
        if not row:
            return None
        return {
            "project_id": row[0],
            "name": row[1],
            "owner_id": row[2],
            "status": row[3],
            "retired_at": row[4].isoformat() if row[4] else None,
            "created_at": row[5].isoformat() if row[5] else None,
            "updated_at": row[6].isoformat() if row[6] else None,
            "data_class": row[7] if len(row) > 7 else "sensitive",
            "ask_mode": row[8] if len(row) > 8 else "",
            "pause_triggers": _as_triggers(row[9] if len(row) > 9 else None),
            "declined_proposal_retention_days": row[10] if len(row) > 10 else None,
        }

    def create(
        self,
        project_id: str,
        *,
        name: str = "",
        owner_id: str,
    ) -> dict[str, Any]:
        """Ensuring-shape: returns the existing row if the id is taken (and
        never writes an invented mutation on a known id)."""
        pid = project_id.strip()
        if not pid:
            raise ValueError("project_id must be non-empty")
        existing = self._row(pid)
        if existing:
            self._conn.rollback()
            return existing
        from umrs.shared.project_data_class import default_project_data_class

        try:
            owners = _owner_ids_for_creation(self._conn, owner_id)
            limit = active_projects_per_user_max()
            cur = self._conn.cursor()
            cur.execute(
                "SELECT pg_advisory_xact_lock(%s, %s)",
                (PROJECT_ADMISSION_LOCK_CLASS, _project_admission_lock_key(owners)),
            )
            # A same-id request may have won while this one resolved its owner
            # and waited for the account lock: re-registration stays idempotent.
            existing = self._row(pid)
            if existing:
                self._conn.commit()
                return existing
            _check_active_project_quota(cur, owners, owner_id, limit)
            cur.execute(
                """INSERT INTO projects (project_id, name, owner_id, data_class)
                   VALUES (%s, %s, %s, %s)
                   ON CONFLICT (project_id) DO NOTHING""",
                # ADR-062 amendment D-4: the deployment's default for NEW rows
                # (stand-alone: non_sensitive). DO NOTHING + the ensuring-shape
                # return mean an owner's later choice is never rewritten here.
                (pid, name, owner_id, default_project_data_class()),
            )
            row = self._row(pid)
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise
        if row is None:
            raise RuntimeError(f"project insert lost (project_id={pid})")
        return row

    def get(self, project_id: str) -> dict[str, Any]:
        row = self._row(project_id)
        if row is None:
            raise ProjectNotFound(project_id)
        return row

    def circle_affiliated(self, project_id: str, user_id: str) -> bool:
        """True when the user holds an active circle in the project (ADR-086:
        project affiliation derives from circle membership). Fails closed."""
        if not user_id:
            return False
        from .circles import CirclesStore

        try:
            return CirclesStore(self._conn).affiliated(project_id, user_id)
        except Exception:  # noqa: BLE001 - an unreadable roster grants nothing
            logger.warning("circle affiliation unreadable for %s", project_id)
            self._conn.rollback()
            return False

    def list(
        self, *, owner: str | None = None, include_retired: bool = False
    ) -> list[dict[str, Any]]:
        cur = self._conn.cursor()
        clauses: list[str] = []
        params: list[Any] = []
        if not include_retired:
            clauses.append("status != 'retired'")
        if owner:
            clauses.append("owner_id = %s")
            params.append(owner)
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        cur.execute(
            "SELECT project_id, name, owner_id, status, retired_at, created_at,"
            " updated_at, data_class, ask_mode, pause_triggers,"
            " declined_proposal_retention_days"
            " FROM projects" + where + " ORDER BY created_at",
            tuple(params),
        )
        return [_listed_row(row) for row in cur.fetchall()]

    def retire(self, project_id: str) -> dict[str, Any]:
        row = self.get(project_id)  # raises ProjectNotFound
        if row["status"] == "retired":
            return row
        cur = self._conn.cursor()
        cur.execute(
            """UPDATE projects
               SET status = 'retired', retired_at = now(), updated_at = now()
               WHERE project_id = %s""",
            (project_id,),
        )
        self._conn.commit()
        return self._row(project_id)

    # -- budget caps (ADR-067, gap row D-36) --------------------------------

    def set_ask_policy(
        self, project_id: str, ask_mode: str, pause_triggers: list[str]
    ) -> dict[str, Any]:
        """D-33 tail: persist the project's ask-policy default (owner-or-admin
        enforced at the ROUTE; explicit loop requests always win)."""
        if ask_mode not in ("", "auto", "ask", "profile"):
            raise ValueError(f"invalid ask_mode {ask_mode!r}")
        if not isinstance(pause_triggers, list) or not all(
            isinstance(t, str) and t.strip() for t in pause_triggers
        ):
            raise ValueError("pause_triggers must be a list of non-empty strings")
        if self._row(project_id) is None:
            raise ProjectNotFound(project_id)
        cur = self._conn.cursor()
        cur.execute(
            "UPDATE projects SET ask_mode = %s, pause_triggers = %s,"
            " updated_at = now() WHERE project_id = %s",
            (ask_mode, json.dumps(pause_triggers), project_id),
        )
        self._conn.commit()
        row = self._row(project_id)
        if row is None:
            raise RuntimeError(f"project update lost (project_id={project_id})")
        return row

    def set_data_class(self, project_id: str, data_class: str) -> dict[str, Any]:
        """ADR-062: set the project's data class (widening/narrowing both
        ride this verb; the ROUTE enforces owner-or-admin)."""
        if data_class not in ("sensitive", "non_sensitive"):
            raise ValueError(f"invalid data_class {data_class!r}")
        if self._row(project_id) is None:
            raise ProjectNotFound(project_id)
        cur = self._conn.cursor()
        cur.execute(
            "UPDATE projects SET data_class = %s, updated_at = now()"
            " WHERE project_id = %s",
            (data_class, project_id),
        )
        self._conn.commit()
        row = self._row(project_id)
        if row is None:
            raise RuntimeError(f"project update lost (project_id={project_id})")
        return row

    def set_proposal_retention(
        self, project_id: str, days: int | None
    ) -> dict[str, Any]:
        """ADR-118 D-6: days a declined knowledge proposal is kept (None = the
        default; the ROUTE enforces owner-or-admin, the column its limits)."""
        cur = self._conn.cursor()
        cur.execute(
            "UPDATE projects SET declined_proposal_retention_days = %s,"
            " updated_at = now() WHERE project_id = %s",
            (days, project_id),
        )
        self._conn.commit()
        return self.get(project_id)

    def get_budget(self, project_id: str) -> dict[str, Any]:
        """Budget row for the project (zeros = uncapped when absent; no
        auto-commit threshold and ``require_plan`` false, ADR-105 D-4)."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT project_id, max_gpu_hours, max_wall_clock_hours, updated_at,"
            " auto_commit_max_gpu_hours, require_plan"
            " FROM project_budgets WHERE project_id = %s",
            (project_id,),
        )
        row = cur.fetchone()
        if not row:
            return {
                "project_id": project_id,
                "max_gpu_hours": 0.0,
                "max_wall_clock_hours": 0.0,
                "updated_at": None,
                "auto_commit_max_gpu_hours": None,
                "require_plan": False,
            }
        return {
            "project_id": row[0],
            "max_gpu_hours": float(row[1]),
            "max_wall_clock_hours": float(row[2]),
            "updated_at": row[3].isoformat() if row[3] else None,
            "auto_commit_max_gpu_hours": None if row[4] is None else float(row[4]),
            "require_plan": bool(row[5]),
        }

    def set_plan_policy(
        self,
        project_id: str,
        *,
        auto_commit_max_gpu_hours: float | None,
        require_plan: bool,
    ) -> dict[str, Any]:
        """Upsert the plan -> commit policy (ADR-105 D-4, migration 0131):
        the loop caps of an existing row are kept; a new row starts uncapped."""
        if auto_commit_max_gpu_hours is not None and auto_commit_max_gpu_hours < 0:
            raise ValueError("auto_commit_max_gpu_hours must be >= 0")
        self.get(project_id)  # raises ProjectNotFound — no orphan budgets
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO project_budgets (project_id, auto_commit_max_gpu_hours,
                                          require_plan, updated_at)
               VALUES (%s, %s, %s, NOW())
               ON CONFLICT (project_id) DO UPDATE SET
                   auto_commit_max_gpu_hours = EXCLUDED.auto_commit_max_gpu_hours,
                   require_plan = EXCLUDED.require_plan,
                   updated_at = NOW()""",
            (project_id, auto_commit_max_gpu_hours, bool(require_plan)),
        )
        self._conn.commit()
        return self.get_budget(project_id)

    def set_budget(
        self,
        project_id: str,
        *,
        max_gpu_hours: float,
        max_wall_clock_hours: float,
    ) -> dict[str, Any]:
        """Upsert budget caps (0 = uncapped; the row says what it enforces)."""
        self.get(project_id)  # raises ProjectNotFound — no orphan budgets
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO project_budgets (project_id, max_gpu_hours,
                                          max_wall_clock_hours, updated_at)
               VALUES (%s, %s, %s, NOW())
               ON CONFLICT (project_id) DO UPDATE SET
                   max_gpu_hours = EXCLUDED.max_gpu_hours,
                   max_wall_clock_hours = EXCLUDED.max_wall_clock_hours,
                   updated_at = NOW()""",
            (project_id, max_gpu_hours, max_wall_clock_hours),
        )
        self._conn.commit()
        return self.get_budget(project_id)


# -- HTTP routes ---------------------------------------------------------------

router = APIRouter(prefix="/umrs/projects", tags=["projects"])


class ProjectCreateBody(BaseModel):
    project_id: str = Field(..., min_length=1)
    name: str = Field(default="")
    for_user: str | None = Field(
        default=None,
        description="Admin-only: owner differs from the caller (minting-on-behalf)",
    )


class ProjectPatchBody(BaseModel):
    action: str = Field(default="")
    data_class: str | None = Field(
        default=None,
        description="ADR-062: with action='set_data_class' — 'sensitive' | 'non_sensitive'",
    )
    ask_mode: str | None = Field(
        default=None,
        description=(
            "D-33: with action='set_ask_policy' — '' | 'auto' | 'ask' | 'profile'"
            " (the project's persisted loop-start default; explicit requests win)"
        ),
    )
    pause_triggers: list[str] | None = Field(
        default=None,
        description="D-33: trigger classes persisted for ask_mode='profile'",
    )
    maturity_stage: str | None = Field(
        default=None,
        description=(
            "ADR-066 amendment 3: with action='set_ask_policy' — a named preset "
            "('bootstrapped' | 'learning' | 'competent' | 'autonomous') that "
            "expands to ask_mode + pause_triggers; not combinable with them"
        ),
    )
    host: str | None = Field(
        default=None,
        max_length=2048,
        description=(
            "With action='allow_provider' | 'remove_provider' — one exact "
            "provider host (a port or path is dropped; no wildcard, userinfo "
            "or non-http(s) scheme)"
        ),
    )
    # The limits are the column's CHECK (migration 0173). Strict: ``true`` is not 1.
    declined_proposal_retention_days: int | None = Field(
        default=None,
        strict=True,
        ge=1,
        le=36500,
        description=(
            "ADR-118 D-6: with action='set_proposal_retention' — days a declined "
            "knowledge proposal is kept; null = the default"
        ),
    )


def _store_dep(request: Request):
    """FastAPI generator dependency — pool conn is always returned on every
    path (the 2026-09-09 exhaustion class; the prior plain factory leaked
    one conn per route call)."""
    app = request.app
    pool = getattr(app.state, "umrs_db_pool", None)
    if pool is None:
        raise_typed(
            PlatformError.projects(
                "unavailable",
                "projects store unavailable — shared umrs_db pool absent",
            )
        )
    conn = pool.getconn()
    try:
        yield ProjectStore(conn)
    finally:
        pool.putconn(conn)


def _requested_ask_policy(body: ProjectPatchBody) -> tuple[str, list[str]]:
    """(ask_mode, pause_triggers) from explicit fields or a maturity stage."""
    from umrs.knowledge.ask_policy import stage_preset

    stage = str(body.maturity_stage or "").strip()
    if not stage:
        return _explicit_ask_policy(body)
    if body.ask_mode or body.pause_triggers:
        raise_typed(
            PlatformError.projects(
                "bad_request",
                "give either maturity_stage or ask_mode/pause_triggers, not both",
            )
        )
    try:
        return stage_preset(stage)
    except KeyError as exc:
        raise_typed(PlatformError.projects("bad_request", str(exc.args[0])))


def _explicit_ask_policy(body: ProjectPatchBody) -> tuple[str, list[str]]:
    triggers = [str(t).strip() for t in (body.pause_triggers or []) if str(t).strip()]
    return str(body.ask_mode or "").strip(), triggers


def _authorize_patch(row: dict[str, Any], action: str, identity: Any) -> None:
    """The PATCH action is known and the caller is the owner or an admin."""
    if action not in (
        "retire",
        "set_data_class",
        "set_ask_policy",
        "set_proposal_retention",
        *PROVIDER_ACTIONS,
    ):
        raise_typed(
            PlatformError.projects(
                "bad_request",
                "action must be 'retire', 'set_data_class', 'set_ask_policy', "
                "'set_proposal_retention', 'allow_provider' or 'remove_provider'",
            )
        )
    if not identity.is_admin and (identity.user_id or "") != row["owner_id"]:
        raise_typed(
            PlatformError.projects(
                "forbidden", "only the owner or an admin may modify this project"
            )
        )


def _set_data_class_audited(
    store: ProjectStore, row: dict[str, Any], body: ProjectPatchBody, identity: Any
) -> dict[str, Any]:
    """'set_data_class' (ADR-062): write the class and audit the act.

    Widening must be attributable: the audit trail records who changed the
    class (owner or admin), on whose project, from which class to which.
    """
    data_class = str(body.data_class or "").strip()
    if data_class not in ("sensitive", "non_sensitive"):
        raise_typed(
            PlatformError.projects(
                "bad_request",
                "set_data_class requires 'sensitive' or 'non_sensitive'",
            )
        )
    before = str(row.get("data_class") or "sensitive")
    updated = store.set_data_class(row["project_id"], data_class)
    from .audit_events import emit_audit

    actor = (identity.user_id or "").strip()
    emit_audit(
        "project.data_class_changed",
        actor=actor,
        project_id=row["project_id"],
        outcome="success",
        scope="project",
        details={
            "from_class": before,
            "to_class": data_class,
            "widening": before == "sensitive" and data_class == "non_sensitive",
            "owner_id": row["owner_id"],
            "by_admin": bool(identity.is_admin) and actor != row["owner_id"],
        },
    )
    return updated


def _require_person(request: Request) -> None:
    """Refuse an agent's request and one made inside a work-level scope."""
    from umrs.shared.compat_names import is_agent_request, is_scoped_request

    if is_agent_request(request.headers) or is_scoped_request(request.headers):
        raise_typed(
            PlatformError.projects(
                "forbidden",
                "the retention of declined proposals is set by a person, not by an agent",
            )
        )


def _set_proposal_retention_audited(
    store: ProjectStore, row: dict[str, Any], body: ProjectPatchBody, identity: Any
) -> dict[str, Any]:
    """'set_proposal_retention' (ADR-118 D-6): write the days and audit the act.

    A shorter time makes the next purge delete more, so the audit event keeps
    the stored value before and after (None = the default).
    """
    if "declined_proposal_retention_days" not in body.model_fields_set:
        raise_typed(
            PlatformError.projects(
                "bad_request",
                "set_proposal_retention requires declined_proposal_retention_days: "
                "a number of days, or null for the default",
            )
        )
    days = body.declined_proposal_retention_days
    updated = store.set_proposal_retention(row["project_id"], days)
    from .audit_events import emit_audit

    actor = (identity.user_id or "").strip()
    emit_audit(
        "project.proposal_retention_changed",
        actor=actor,
        project_id=row["project_id"],
        outcome="success",
        scope="project",
        details={
            "from_days": row.get("declined_proposal_retention_days"),
            "to_days": days,
            "owner_id": row["owner_id"],
            "by_admin": bool(identity.is_admin) and actor != row["owner_id"],
        },
    )
    return updated


def _row_response(row: dict[str, Any]) -> dict[str, Any]:
    from umrs.knowledge.ask_policy import stage_for
    from umrs.knowledge.proposal_retention import DEFAULT_RETENTION_DAYS

    return {
        "project_id": row["project_id"],
        "name": row.get("name", ""),
        "owner_id": row["owner_id"],
        "status": row["status"],
        "data_class": row.get("data_class", "sensitive"),
        "ask_mode": row.get("ask_mode", ""),
        "pause_triggers": row.get("pause_triggers", []),
        # ADR-066 amendment 3: the stage the stored policy corresponds to
        "maturity_stage": stage_for(
            row.get("ask_mode", ""), list(row.get("pause_triggers") or [])
        ),
        # ADR-118 D-6: the days in effect (the project's own or the default)
        "declined_proposal_retention_days": row.get("declined_proposal_retention_days")
        or DEFAULT_RETENTION_DAYS,
        "retired_at": row.get("retired_at"),
        "created_at": row.get("created_at"),
        "updated_at": row.get("updated_at"),
    }


@router.post("", status_code=status.HTTP_201_CREATED)
def create_project(
    body: ProjectCreateBody,
    store: ProjectStore = Depends(_store_dep),
    identity: CallerIdentity = Depends(get_caller_identity),
) -> dict[str, Any]:
    """Ensuring-shape creation (idempotent — existing row returned as-is).
    # auth: verified
    """
    actor = (identity.user_id or "").strip()
    if body.for_user and body.for_user != actor:
        if not identity.is_admin:
            raise_typed(
                PlatformError.projects(
                    "forbidden",
                    "minting projects for another user requires the admin role",
                )
            )
    owner = body.for_user if body.for_user else actor
    if not owner:
        raise_typed(PlatformError.projects("bad_request", "caller identity required"))
    row = store.create(
        body.project_id,
        name=body.name,
        owner_id=owner,
    )
    # H-1 (2026-10-18): an id already taken returned that project's row to
    # anyone, while GET hides it as 404; a caller who may not read it learns
    # only that the id is taken.
    row = _readable_project(store, row["project_id"], identity, refusal=_ID_TAKEN)
    return {"status": "ok", "project": _row_response(row), "created": True}


@router.get("")
def list_my_projects(
    include_retired: bool = False,
    standing_only: bool = False,
    store: ProjectStore = Depends(_store_dep),
    identity: CallerIdentity = Depends(get_caller_identity),
) -> dict[str, Any]:
    """Mine only; admin sees every row. ``standing_only`` skips the listing
    (the gateway's per-user standing lookup: an admin's listing is every
    row, too slow for its timeout; ADR-097 Amendment D-8, 2026-10-23).
    # auth: verified
    """
    user = (identity.user_id or "").strip()
    standing = live_standing(store, user)
    body: dict[str, Any] = {
        "status": "ok",
        "memberships": standing.memberships,
        # ADR-097 Amendment D-8 (2026-10-23): the gateway refuses a disabled
        # account's tokens; null = the record could not be read.
        "disabled": standing.disabled,
        # The caller's role in this venue's record ("" = no record, null =
        # unreadable): the gateway's GATEWAY_VENUE_ADMIN reads it.
        "role": standing.role,
    }
    if standing_only:
        return {**body, "standing_only": True}
    owner = None if identity.is_admin else user
    rows = store.list(owner=owner, include_retired=include_retired)
    return {**body, "projects": [_row_response(r) for r in rows], "count": len(rows)}


def _record_projects(record: Any) -> list[str]:
    """The project list of the venue's user record (what ``umrs admin user
    add-to-project`` edits); [] for an unknown (None) or disabled user."""
    if record is None or record.disabled:
        return []
    return [p.strip() for p in record.projects if isinstance(p, str) and p.strip()]


class Standing(NamedTuple):
    """The caller's live standing: memberships, whether the account is
    disabled, and its role here ("" = no record). None = unreadable."""

    memberships: list[str] | None
    disabled: bool | None
    role: str | None = None


def _standing_record(user: str) -> Any:
    """The caller's record (``account_cascade.read_record``): an IdP subject
    resolves through ``oidc_subject``, a disable in the JSON lane is read
    before the row. None for an unknown user; raises when unreadable."""
    from ..admin.account_cascade import read_record

    return read_record(user)


def live_standing(store: ProjectStore, user: str) -> Standing:
    """ADR-097 D-1 memberships plus the account's standing (Amendment D-8,
    2026-10-23). A disabled account has no memberships at all, owned
    projects included: an older gateway that reads only ``memberships``
    then refuses every project but the token's own."""
    if not user:
        return Standing([], False, "")
    try:
        record = _standing_record(user)
        if record is not None and record.disabled:
            return Standing([], True, record.role)
        owned = _owned_projects(store, record, user)
        listed = [pid for pid in _record_projects(record) if not _retired(store, pid)]
    except Exception as exc:  # noqa: BLE001 — unreadable is not "none"
        from ..admin.account_cascade import warn_unreadable

        warn_unreadable(logger, exc, "live memberships unreadable for %s", user)
        return Standing(None, None)
    role = "" if record is None else record.role
    return Standing(sorted(set(owned) | set(listed)), False, role)


def _owned_projects(store: ProjectStore, record: Any, user: str) -> list[str]:
    """The active projects the caller owns under any of its ids: the
    identity it called with, and, for a known account, its username and
    ``oidc_subject`` (``account_cascade.owner_ids``). A gateway-created
    project is owned by the token ``sub``; under JWKS/SAML that is the IdP
    subject while the CLI names the username (ADR-097 Amendment D-8,
    2026-10-23)."""
    from ..admin.account_cascade import owner_ids

    owners = owner_ids(record, user) if record is not None else [user]
    return [row["project_id"] for owner in owners for row in store.list(owner=owner)]


def live_memberships(store: ProjectStore, user: str) -> list[str] | None:
    """ADR-097 D-1: the caller's live project ids — the user record's
    projects plus the active projects they own, a retired row dropped.
    None when either source is unreadable: the gateway then fails closed
    instead of reading "no memberships". [] for a disabled account."""
    return live_standing(store, user).memberships


def _retired(store: ProjectStore, project_id: str) -> bool:
    """A listed project whose row is retired grants nothing; an id with no
    row (``default``, pre-registry projects) stays a membership."""
    row = store._row(project_id)
    return bool(row) and row["status"] == "retired"


def _may_read_project(
    store: ProjectStore, row: dict[str, Any], identity: CallerIdentity
) -> bool:
    """Owner, admin, a caller verified into the project, or a circle member."""
    user = (identity.user_id or "").strip()
    if identity.is_admin or (user and user == row["owner_id"]):
        return True
    if (identity.project_id or "").strip() == row["project_id"]:
        return True
    return store.circle_affiliated(row["project_id"], user)


_ID_TAKEN = PlatformError.projects("conflict", "project id is taken")


def _readable_project(
    store: ProjectStore,
    project_id: str,
    identity: CallerIdentity,
    *,
    refusal: PlatformError | None = None,
) -> dict[str, Any]:
    """The project row for its owner, members and admins; anyone else reads
    "not found" (H-1, 2026-10-17: these reads took no identity at all), or
    ``refusal`` when the caller already knows the id exists (create)."""
    try:
        row = store.get(project_id)
    except ProjectNotFound:
        row = None
    if row is None or not _may_read_project(store, row, identity):
        raise_typed(
            refusal
            or PlatformError.projects("not_found", f"project {project_id} not found")
        )
    return row


@router.get("/{project_id}")
def get_project(
    project_id: str,
    store: ProjectStore = Depends(_store_dep),
    identity: CallerIdentity = Depends(get_caller_identity),
) -> dict[str, Any]:
    """Owner, member or admin (another project reads as not found).
    # auth: verified
    """
    row = _readable_project(store, project_id, identity)
    project = _row_response(row)
    # None = the list could not be read (every gate then allows nothing).
    project["allowed_providers"] = hosts_or_none(store._conn, project_id)
    return {"status": "ok", "project": project}


@router.patch("/{project_id}")
def patch_project(
    project_id: str,
    body: ProjectPatchBody,
    request: Request,
    store: ProjectStore = Depends(_store_dep),
    identity: CallerIdentity = Depends(get_caller_identity),
) -> dict[str, Any]:
    """Owner-or-admin actions: 'retire' (tombstone, never DELETE),
    'set_data_class' (ADR-062), 'set_ask_policy' (D-33 default; explicit
    fields or an ADR-066 amendment 3 maturity stage), 'allow_provider' /
    'remove_provider' (the project's own provider hosts, migration 0164) and
    'set_proposal_retention' (ADR-118 D-6: days a declined knowledge proposal
    is kept, null = the default; never on an agent's request).
    # auth: verified
    """
    try:
        row = store.get(project_id)
    except ProjectNotFound:
        raise_typed(
            PlatformError.projects("not_found", f"project {project_id} not found")
        )
    _authorize_patch(row, body.action, identity)
    if body.action in PROVIDER_ACTIONS:
        change = change_provider_list(store._conn, row, body.action, body.host, identity)
        project = {**_row_response(row), "allowed_providers": change["allowed_providers"]}
        return {"status": "ok", "project": project, "provider": change}
    if body.action == "set_ask_policy":
        ask_mode, triggers = _requested_ask_policy(body)
        row = store.set_ask_policy(project_id, ask_mode, triggers)
        return {"status": "ok", "project": _row_response(row)}
    if body.action == "set_data_class":
        row = _set_data_class_audited(store, row, body, identity)
        return {"status": "ok", "project": _row_response(row)}
    if body.action == "set_proposal_retention":
        _require_person(request)
        row = _set_proposal_retention_audited(store, row, body, identity)
        return {"status": "ok", "project": _row_response(row)}
    row = store.retire(project_id)
    return {"status": "ok", "project": _row_response(row)}


class BudgetBody(BaseModel):
    """Loop budget caps (0 = uncapped; ADR-067) and the plan -> commit
    policy (ADR-105 D-4).

    The loop caps are written as before (an omitted cap is 0), except by a
    body that names only plan fields. The plan fields are written only when
    named: an omitted one keeps its stored value, and
    ``auto_commit_max_gpu_hours: null`` clears the threshold.
    """

    max_gpu_hours: float = Field(default=0.0, ge=0.0)
    max_wall_clock_hours: float = Field(default=0.0, ge=0.0)
    auto_commit_max_gpu_hours: float | None = Field(
        default=None,
        ge=0.0,
        description=(
            "GPU hours under which a commit flagged `auto` may start a run "
            "(null = no threshold: every `auto` commit is refused)"
        ),
    )
    require_plan: bool | None = Field(
        default=None,
        description=(
            "True refuses direct workflow triggers and script jobs: plan then "
            "commit is the only way"
        ),
    )

    @field_validator("require_plan", mode="before")
    @classmethod
    def _require_plan_not_null(cls, value: Any) -> Any:
        """Omit ``require_plan`` to keep it; an explicit null is an error."""
        if value is None:
            raise ValueError("require_plan must be true or false (omit it to keep)")
        return value


_LOOP_CAP_FIELDS = frozenset({"max_gpu_hours", "max_wall_clock_hours"})
_PLAN_POLICY_FIELDS = frozenset({"auto_commit_max_gpu_hours", "require_plan"})


def _writes_loop_caps(body: BudgetBody) -> bool:
    named = body.model_fields_set
    return bool(named & _LOOP_CAP_FIELDS) or not (named & _PLAN_POLICY_FIELDS)


def _plan_policy_update(
    body: BudgetBody, current: dict[str, Any]
) -> dict[str, Any] | None:
    """The policy to store (named fields over *current*), or None."""
    named = body.model_fields_set & _PLAN_POLICY_FIELDS
    if not named:
        return None
    policy = {
        "auto_commit_max_gpu_hours": current.get("auto_commit_max_gpu_hours"),
        "require_plan": bool(current.get("require_plan")),
    }
    if "auto_commit_max_gpu_hours" in named:
        policy["auto_commit_max_gpu_hours"] = body.auto_commit_max_gpu_hours
    if "require_plan" in named:  # never null: the validator refuses it
        policy["require_plan"] = body.require_plan
    return policy


@router.get("/{project_id}/budget")
def get_project_budget(
    project_id: str,
    store: ProjectStore = Depends(_store_dep),
    identity: CallerIdentity = Depends(get_caller_identity),
) -> dict[str, Any]:
    """Loop budget caps for a project (zeros = uncapped when absent);
    owner, member or admin (another or unknown project reads as not found).
    # auth: verified
    """
    _readable_project(store, project_id, identity)
    return {"status": "ok", "budget": store.get_budget(project_id)}


@router.put("/{project_id}/budget")
def put_project_budget(
    project_id: str,
    body: BudgetBody,
    store: ProjectStore = Depends(_store_dep),
    identity: CallerIdentity = Depends(get_caller_identity),
) -> dict[str, Any]:
    """Set loop budget caps — owner-or-admin; 0 clears the cap — and the
    plan -> commit policy (ADR-105 D-4; see ``BudgetBody``). A caller who
    cannot read the project gets "not found", as on GET (H-1, 2026-10-18).
    # auth: verified
    """
    row = _readable_project(store, project_id, identity)
    if not identity.is_admin and (identity.user_id or "") != row["owner_id"]:
        raise_typed(
            PlatformError.projects(
                "forbidden", "only the owner or an admin may set budgets"
            )
        )
    budget = store.get_budget(project_id)
    if _writes_loop_caps(body):
        budget = store.set_budget(
            project_id,
            max_gpu_hours=body.max_gpu_hours,
            max_wall_clock_hours=body.max_wall_clock_hours,
        )
    policy = _plan_policy_update(body, budget)
    if policy is not None:
        budget = store.set_plan_policy(project_id, **policy)
    _audit_budget_change(project_id, body, identity)
    return {"status": "ok", "budget": budget}


def _audit_budget_change(
    project_id: str, body: BudgetBody, identity: CallerIdentity
) -> None:
    """ADR-088 W0 ``admin.quota_changed`` for a project budget write: which
    fields were named and whether an admin wrote them (no values)."""
    from umrs.audit.security_events import emit_security

    emit_security(
        "admin.quota_changed",
        actor=identity.user_id or "",
        project_id=project_id,
        scope="project",
        subject_kind="project",
        subject=project_id,
        fields=sorted(body.model_fields_set)
        or ["max_gpu_hours", "max_wall_clock_hours"],
        by_admin=bool(identity.is_admin),
    )


# -- external storage binding (ADR-077, gap row D-17) -------------------------


class StorageBindingBody(BaseModel):
    """Bind a project's stores by locator; ``None`` keeps, ``""`` unbinds."""

    s3_url: str | None = Field(
        default=None,
        description=(
            "http(s)://ACCESS_KEY:SECRET_KEY@host:port[/bucket][?region=&verify=&backend=]"
            " — '' unbinds the object store"
        ),
    )
    postgres_uri: str | None = Field(
        default=None,
        description="postgresql://user:password@host:port/db[?sslmode=] — '' unbinds Postgres",
    )
    check: bool = Field(
        default=True,
        description="probe the resulting binding from this server first; a failing probe refuses",
    )


class _BindingStores:
    """The project row store and the binding store over one pooled conn."""

    def __init__(self, conn: Any) -> None:
        from umrs.shared.storage.project_storage import ProjectStorageStore

        self.projects = ProjectStore(conn)
        self.bindings = ProjectStorageStore(conn)


def _binding_stores_dep(request: Request):
    """Borrow one conn for the request; always returned (2026-09-09 class)."""
    pool = getattr(request.app.state, "umrs_db_pool", None)
    if pool is None:
        raise_typed(
            PlatformError.projects(
                "unavailable", "projects store unavailable — shared umrs_db pool absent"
            )
        )
    conn = pool.getconn()
    try:
        yield _BindingStores(conn)
    finally:
        try:
            conn.rollback()  # reads must not leave the conn idle in transaction
        finally:
            pool.putconn(conn)


def _project_or_404(stores: _BindingStores, project_id: str) -> dict[str, Any]:
    try:
        return stores.projects.get(project_id)
    except ProjectNotFound:
        raise_typed(
            PlatformError.projects("not_found", f"project {project_id} not found")
        )


def _require_owner_or_admin(row: dict[str, Any], identity: Any) -> None:
    if not identity.is_admin and (identity.user_id or "") != row["owner_id"]:
        raise_typed(
            PlatformError.projects(
                "forbidden",
                "only the owner or an admin may manage this project's storage",
            )
        )


def _binding_error(exc: Exception) -> NoReturn:
    """Typed refusal for a locator/sealing failure (never echoes credentials)."""
    reason = getattr(exc, "reason", "invalid")
    if reason in ("sealing_key_unavailable", "sealing_key_changed"):
        raise_typed(
            PlatformError.projects("unavailable", f"storage binding: {exc}"), cause=exc
        )
    raise_typed(
        PlatformError.projects("bad_request", f"storage binding: {exc}"), cause=exc
    )


def _empty_binding(project_id: str) -> dict[str, Any]:
    from umrs.shared.storage.project_storage import StorageBinding

    return StorageBinding(project_id).redacted()


def _current_binding(stores: _BindingStores, project_id: str):
    from umrs.shared.storage.project_storage import StorageBindingError

    try:
        return stores.bindings.get(project_id)
    except StorageBindingError as exc:
        _binding_error(exc)


def _parsed_locators(body: StorageBindingBody) -> tuple[Any, Any]:
    """Parse + host-check the locators the body sets (None/'' carry no locator)."""
    from umrs.shared.storage.project_storage import (
        check_target_host,
        parse_postgres_uri,
        parse_s3_url,
    )

    s3 = parse_s3_url(body.s3_url) if (body.s3_url or "").strip() else None
    pg = (
        parse_postgres_uri(body.postgres_uri)
        if (body.postgres_uri or "").strip()
        else None
    )
    for locator in (s3, pg):
        if locator is not None:
            check_target_host(locator.host)
    return s3, pg


def _candidate(
    project_id: str, body: StorageBindingBody, current: Any, s3: Any, pg: Any
):
    """The binding the PUT would leave behind (for the pre-save probe)."""
    from umrs.shared.storage.project_storage import StorageBinding

    def pick(value: str | None, parsed: Any, kept: Any) -> Any:
        if value is None:
            return kept
        return parsed  # None when value is blank (unbind)

    return StorageBinding(
        project_id,
        s3=pick(body.s3_url, s3, current.s3 if current else None),
        postgres=pick(body.postgres_uri, pg, current.postgres if current else None),
    )


def _default_bucket() -> str:
    from umrs.shared.storage.s3_config import get_s3_config

    return get_s3_config().bucket


def _probe_or_refuse(candidate: Any) -> dict[str, Any] | None:
    from umrs.shared.storage.project_storage import probe_binding

    if not candidate.bound:
        return None
    report = probe_binding(candidate, default_bucket=_default_bucket())
    if not report["ok"]:
        failed = {
            name: (report[name] or {}).get("detail")
            or (report[name] or {}).get("error")
            for name in ("s3", "postgres")
            if report[name] is not None and not report[name].get("ok")
        }
        raise_typed(
            PlatformError.projects(
                "conflict", f"storage binding probe failed — nothing saved: {failed}"
            )
        )
    return report


def _invalidate_binding_cache(project_id: str) -> None:
    from umrs.shared.storage.project_storage import get_project_storage_resolver

    get_project_storage_resolver().invalidate(project_id)


@router.get("/{project_id}/storage")
def get_project_storage(
    project_id: str,
    stores: _BindingStores = Depends(_binding_stores_dep),
    identity: CallerIdentity = Depends(get_caller_identity),
) -> dict[str, Any]:
    """The project's storage binding, redacted (owner-or-admin).
    # auth: verified
    """
    row = _project_or_404(stores, project_id)
    _require_owner_or_admin(row, identity)
    binding = _current_binding(stores, project_id)
    return {
        "status": "ok",
        "storage": binding.redacted() if binding else _empty_binding(project_id),
    }


@router.put("/{project_id}/storage")
def put_project_storage(
    project_id: str,
    body: StorageBindingBody,
    stores: _BindingStores = Depends(_binding_stores_dep),
    identity: CallerIdentity = Depends(get_caller_identity),
) -> dict[str, Any]:
    """Bind the project's object store and/or Postgres by locator.

    Owner-or-admin; an owner needs the operator allowlist
    (``UMRS_PROJECT_STORAGE_ALLOWED``). With ``check`` (default) the
    resulting binding is probed from this server first. Credentials are
    sealed at rest and never returned.
    # auth: verified
    """
    from umrs.shared.storage.project_storage import (
        StorageBindingError,
        allowed_targets,
        binding_refusal,
    )

    row = _project_or_404(stores, project_id)
    refusal = binding_refusal(
        is_admin=bool(identity.is_admin),
        is_owner=(identity.user_id or "") == row["owner_id"],
        allowed=allowed_targets(),
    )
    if refusal:
        raise_typed(PlatformError.projects("forbidden", _REFUSAL_TEXT[refusal]))
    try:
        binding, probe = _save_binding(stores, project_id, body, actor=identity.user_id)
    except StorageBindingError as exc:
        _binding_error(exc)
    _invalidate_binding_cache(project_id)
    return {
        "status": "ok",
        "storage": binding.redacted() if binding else _empty_binding(project_id),
        "probe": probe,
    }


def _save_binding(
    stores: _BindingStores,
    project_id: str,
    body: StorageBindingBody,
    *,
    actor: str | None,
) -> tuple[Any, dict[str, Any] | None]:
    """Validate, optionally probe, then persist; returns (binding, probe report)."""
    s3, pg = _parsed_locators(body)
    probe = None
    if body.check:
        # The stored side is read only when the body keeps one of the stores.
        keeps_one = body.s3_url is None or body.postgres_uri is None
        current = stores.bindings.get(project_id) if keeps_one else None
        probe = _probe_or_refuse(_candidate(project_id, body, current, s3, pg))
    binding = stores.bindings.put(
        project_id,
        s3_url=body.s3_url,
        postgres_uri=body.postgres_uri,
        updated_by=(actor or "").strip(),
    )
    return binding, probe


_REFUSAL_TEXT = {
    "forbidden": "only the owner or an admin may bind this project's storage",
    "admin_required": (
        "binding external storage requires the admin role unless the operator "
        "allowlists targets (UMRS_PROJECT_STORAGE_ALLOWED)"
    ),
}


@router.delete("/{project_id}/storage")
def delete_project_storage(
    project_id: str,
    stores: _BindingStores = Depends(_binding_stores_dep),
    identity: CallerIdentity = Depends(get_caller_identity),
) -> dict[str, Any]:
    """Unbind both stores — the project returns to the server's own stores.

    Objects already written to the external stores stay there.
    # auth: verified
    """
    row = _project_or_404(stores, project_id)
    _require_owner_or_admin(row, identity)
    existed = stores.bindings.clear(project_id)
    _invalidate_binding_cache(project_id)
    return {"status": "ok", "cleared": existed, "storage": _empty_binding(project_id)}


@router.post("/{project_id}/storage/check")
def check_project_storage(
    project_id: str,
    stores: _BindingStores = Depends(_binding_stores_dep),
    identity: CallerIdentity = Depends(get_caller_identity),
) -> dict[str, Any]:
    """Probe the saved binding from this server (owner-or-admin).

    S3: project bucket + ``-output`` ensured, then a put/get/delete
    round-trip; Postgres: connect, server facts, TLS, pgvector round-trip.
    # auth: verified
    """
    from umrs.shared.storage.project_storage import (
        StorageBindingError,
        check_target_host,
        probe_binding,
    )

    row = _project_or_404(stores, project_id)
    _require_owner_or_admin(row, identity)
    binding = _current_binding(stores, project_id)
    if binding is None:
        raise_typed(
            PlatformError.projects(
                "not_found", f"project {project_id} has no storage binding"
            )
        )
    try:
        for locator in (binding.s3, binding.postgres):
            if locator is not None:
                check_target_host(locator.host)
    except StorageBindingError as exc:
        _binding_error(exc)
    report = probe_binding(binding, default_bucket=_default_bucket())
    return {"status": "ok", "storage": binding.redacted(), "probe": report}


# -- session policy: the project owner's layer (ADR-099 D-3) ------------------


class SessionPolicyBody(BaseModel):
    """The owner's narrowing rule (a partial ADR-099 policy document)."""

    doc: dict[str, Any] = Field(default_factory=dict)
    note: str = ""


def _policy_project(
    store: ProjectStore, project_id: str, identity: CallerIdentity
) -> dict[str, Any]:
    """The project row for its owner or an admin; a caller who cannot read
    the project reads "not found" (H-1), a reader who is neither owner nor
    admin is refused."""
    refusal = PlatformError.sessionpolicy(
        "not_found", f"project {project_id} not found"
    )
    row = _readable_project(store, project_id, identity, refusal=refusal)
    if not identity.is_admin and (identity.user_id or "") != row["owner_id"]:
        raise_typed(
            PlatformError.sessionpolicy(
                "forbidden",
                "only the project owner or an admin may manage its session policy",
            )
        )
    return row


@router.get("/{project_id}/session-policy")
def get_project_session_policy(
    project_id: str,
    request: Request,
    store: ProjectStore = Depends(_store_dep),
    identity: CallerIdentity = Depends(get_caller_identity),
) -> dict[str, Any]:
    """The owner's rule and the caller's effective session limits here
    (owner or admin).
    # auth: verified
    """
    from .admin_session_policy import owner_policy_view

    _policy_project(store, project_id, identity)
    return owner_policy_view(request, project_id, caller=(identity.user_id or ""))


@router.put("/{project_id}/session-policy")
def put_project_session_policy(
    project_id: str,
    body: SessionPolicyBody,
    request: Request,
    store: ProjectStore = Depends(_store_dep),
    identity: CallerIdentity = Depends(get_caller_identity),
) -> dict[str, Any]:
    """Write the owner's narrowing rule (owner or admin); wider than the
    admin layer is ``sessionpolicy.widening_refused``.
    # auth: verified
    """
    from .admin_session_policy import put_owner_rule

    _policy_project(store, project_id, identity)
    return put_owner_rule(
        request, project_id, body.doc, body.note, actor=(identity.user_id or "")
    )


# -- HPC usage of the project (ADR-112 wave D, plan §6 C/D.0 D4) ---------------


def _usage_role(row: dict[str, Any], identity: CallerIdentity) -> str:
    """``admin``, ``owner`` or ``member`` (a reader of the project)."""
    if identity.is_admin:
        return "admin"
    return "owner" if (identity.user_id or "") == row["owner_id"] else "member"


@router.get("/{project_id}/hpc-usage")
def get_project_hpc_usage(
    project_id: str,
    since: str | None = None,
    venue: str | None = None,
    store: ProjectStore = Depends(_store_dep),
    identity: CallerIdentity = Depends(get_caller_identity),
) -> dict[str, Any]:
    """The project's HPC usage: budget (lifetime, across venues), totals,
    members and rows per role (members see their own rows; an owner who is
    not an admin sees other members' rows without their HPC identifiers);
    another or unknown project reads as not found.
    # auth: verified
    """
    from umrs.hpc_accounts.usage_ledger import LedgerUnavailable, get_usage_ledger
    from umrs.hpc_accounts.usage_reports import parse_since, project_usage

    row = _readable_project(store, project_id, identity)
    try:
        when = parse_since(since)
    except ValueError:
        raise_typed(
            PlatformError.projects("bad_request", f"since: not an ISO date: {since!r}")
        )
    try:
        ledger = get_usage_ledger()
    except LedgerUnavailable as exc:
        raise_typed(PlatformError.hpcaccess("ledger_unavailable", str(exc)), cause=exc)
    return project_usage(
        ledger,
        project_id,
        caller=identity.user_id or "",
        role=_usage_role(row, identity),
        since=when,
        venue=venue,
    )


__all__ = ["ProjectNotFound", "ProjectStore", "router"]
