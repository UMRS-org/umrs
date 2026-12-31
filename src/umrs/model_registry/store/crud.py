"""
Model Registry data access layer — ModelStore (U-803, U-804, U-805).

CRUD operations for model catalog entries and model policies,
with ACL enforcement and path validation.
"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone
from typing import Any

import psycopg2

from umrs.metrics import METRICS
from umrs.model_registry.capabilities import resolve_capabilities

from ..certification import CertificationResult
from ..models import (
    ExecutionAuthority,
    ModelCapabilities,
    ModelEntry,
    ModelPolicy,
    ModelRef,
    ModelScope,
    ModelStatus,
    ModelType,
    ServingProfile,
    check_model_name,
    check_model_place,
    check_script_for_type,
    generate_model_id,
    generate_policy_id,
)
from ..runtime_config import RuntimeConfig
from ..script_contract import ModelScript
from ..versions import (
    ModelVersion,
    VersionHistory,
    VersionStatus,
)
from .acl import AccessContext, ACLEnforcer
from .errors import DuplicateModelError, ModelNotFoundError, PermissionDeniedError
from .path_validator import PathValidator, validate_model_folder

logger = logging.getLogger(__name__)


def _require_admin(ctx: AccessContext | None, target: str, action: str) -> None:
    """Admin-only guard for policy/system-model mutations (no ctx = trusted caller)."""
    if ctx and not ctx.is_admin:
        raise PermissionDeniedError(ctx.user_id, target, action, "Admin only")


def _script_json(script: ModelScript | None) -> str | None:
    """The stored ``script`` value; SQL NULL (not JSON null) without one."""
    return json.dumps(script.to_dict()) if script else None


def _approved_own_model_path(
    validator: PathValidator,
    storage_ref: str,
    scope: ModelScope,
    owner_id: str | None,
    project_id: str | None,
    ctx: AccessContext | None,
) -> str:
    """Apply the site's own-model roots, or retain legacy scope validation."""
    if scope is not ModelScope.USER or ctx is None or ctx.is_admin:
        validator.validate_scope_path(storage_ref, scope, owner_id, project_id)
        return storage_ref

    from umrs.orchestrator.site_config import get_site_config

    # Configuration errors propagate: a malformed policy must not fail open.
    policy = get_site_config().model_folders
    if policy is None:
        validator.validate_scope_path(storage_ref, scope, owner_id, project_id)
        return storage_ref
    return validate_model_folder(storage_ref, policy.approved_roots, ctx.user_id)


def _initial_capabilities(
    name: str,
    storage_ref: str,
    capabilities: ModelCapabilities | None,
    model_type: ModelType,
) -> ModelCapabilities:
    """Explicit capabilities win; otherwise detect from the storage ref.

    Nothing is guessed for a science model: the name rules and the config
    files describe language models that are served."""
    if model_type is ModelType.SCIENCE:
        return capabilities or ModelCapabilities()
    caps = resolve_capabilities(name, capabilities or ModelCapabilities())
    if storage_ref and capabilities is None:
        from ..detect import merge_detected_capabilities

        caps = merge_detected_capabilities(caps, storage_ref, model_name=name)
    return caps


def _visibility_condition(ctx: AccessContext) -> tuple[str, list[Any]]:
    """Non-admin visibility: system rows, member projects' rows, own user rows."""
    parts = ["scope = 'system'"]
    params: list[Any] = []
    if ctx.project_memberships:
        placeholders = ", ".join(["%s"] * len(ctx.project_memberships))
        parts.append(f"(scope = 'project' AND project_id IN ({placeholders}))")
        params.extend(ctx.project_memberships)
    parts.append("(scope = 'user' AND owner_id = %s)")
    params.append(ctx.user_id)
    return f"({' OR '.join(parts)})", params


def _matches_model_filters(
    model: ModelEntry,
    *,
    scope: ModelScope | None,
    model_type: ModelType | None,
    status: ModelStatus | None,
    project_id: str | None,
) -> bool:
    """Apply the public list filters to a grant-derived row as well."""
    return all(
        (
            scope is None or model.scope == scope,
            model_type is None or model.model_type == model_type,
            status is None or model.status == status,
            project_id is None or model.project_id == project_id,
        )
    )


def _model_sort_key(model: ModelEntry) -> tuple[str, str, str]:
    """Match both SQL listings' deterministic order for their merged page."""
    return model.scope.value, model.name, model.model_id


class ModelStore:
    """
    Model Registry data access layer.

    Provides CRUD operations with ACL enforcement and path validation.
    """

    def __init__(
        self,
        conn: psycopg2.extensions.connection,
        path_validator: PathValidator | None = None,
        acl_enforcer: ACLEnforcer | None = None,
        pool: psycopg2.pool.AbstractConnectionPool | None = None,
    ):
        self._conn = conn
        self._pool = pool
        self.path_validator = path_validator or PathValidator()
        self.acl = acl_enforcer or ACLEnforcer()

    @property
    def conn(self) -> psycopg2.extensions.connection:
        """Return a live connection, reconnecting if stale.

        psycopg2 connections held for long periods (e.g. the model store's
        persistent connection) can go stale when Postgres drops idle
        sessions or the network interrupts.  Before every cursor() call
        we check ``conn.closed`` and, if the connection is dead, borrow a
        fresh one from the pool (if available) or reconnect directly.
        """
        if self._conn is None or self._conn.closed:
            if self._pool is not None:
                # Return the dead connection to the pool (closed) and get a new one
                if self._conn is not None:
                    try:
                        self._pool.putconn(self._conn, close=True)
                    except psycopg2.Error as exc:
                        logger.debug(
                            "Could not return stale model connection to pool: %s", exc
                        )
                self._conn = self._pool.getconn()
            else:
                # No pool — reconnect with the same DSN
                if self._conn is not None:
                    try:
                        self._conn.close()
                    except psycopg2.Error as exc:
                        logger.debug("Could not close stale model connection: %s", exc)
                from umrs.shared.pg_settings import pg_connect_kwargs

                self._conn = psycopg2.connect(
                    dbname=self._conn.info.dbname if self._conn else None,
                    **pg_connect_kwargs("model-registry"),
                )
        return self._conn

    # -------------------------------------------------------------------------
    # Create
    # -------------------------------------------------------------------------

    def create_model(
        self,
        name: str,
        scope: ModelScope,
        storage_ref: str,
        model_type: ModelType = ModelType.LLM,
        owner_id: str | None = None,
        project_id: str | None = None,
        huggingface_id: str | None = None,
        description: str | None = None,
        serving_profile: ServingProfile | None = None,
        capabilities: ModelCapabilities | None = None,
        runtime_config: RuntimeConfig | None = None,
        status: ModelStatus = ModelStatus.AVAILABLE,
        model_ref: ModelRef | None = None,
        execution_authority_default: ExecutionAuthority = ExecutionAuthority.COMPOSE,
        script: ModelScript | None = None,
        ctx: AccessContext | None = None,
    ) -> ModelEntry:
        """
        Create a new model entry.

        Raises:
            ValueError: If the script block or the bucket folder and the model
                type do not match
            PermissionDeniedError: If user cannot create in scope
            PathNotAllowedError: If storage path is not allowed
            DuplicateModelError: If model name already exists in scope
        """
        if ctx:
            self.acl.enforce_create(scope, ctx, project_id)
        check_model_name(name)
        check_script_for_type(model_type, script)

        if not check_model_place(model_type, storage_ref, model_ref):
            storage_ref = _approved_own_model_path(
                self.path_validator, storage_ref, scope, owner_id, project_id, ctx
            )

        model_id = generate_model_id()
        serving_profile = serving_profile or ServingProfile()
        capabilities = _initial_capabilities(
            name, storage_ref, capabilities, model_type
        )
        runtime_config = runtime_config or RuntimeConfig()

        model = ModelEntry(
            model_id=model_id,
            name=name,
            scope=scope,
            owner_id=owner_id,
            project_id=project_id,
            storage_ref=storage_ref,
            model_ref=model_ref,
            model_type=model_type,
            huggingface_id=huggingface_id,
            description=description,
            serving_profile=serving_profile,
            capabilities=capabilities,
            runtime_config=runtime_config,
            script=script,
            execution_authority_default=execution_authority_default,
            status=status,
        )

        try:
            with self.conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO model_catalog_entries (
                        model_id, name, scope, owner_id, project_id,
                        storage_ref, model_type, huggingface_id, description,
                        serving_profile, status, model_ref_json, execution_authority_default,
                        capabilities, runtime_config, script
                    ) VALUES (
                        %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
                    )
                    RETURNING created_at, updated_at
                    """,
                    (
                        model.model_id,
                        model.name,
                        model.scope.value,
                        model.owner_id,
                        model.project_id,
                        model.storage_ref,
                        model.model_type.value,
                        model.huggingface_id,
                        model.description,
                        json.dumps(model.serving_profile.to_dict()),
                        model.status.value,
                        json.dumps(model.model_ref.to_dict())
                        if model.model_ref
                        else None,
                        model.execution_authority_default.value,
                        json.dumps(model.capabilities.to_dict()),
                        json.dumps(model.runtime_config.to_dict()),
                        _script_json(model.script),
                    ),
                )
                row = cur.fetchone()
                model.created_at = row[0]
                model.updated_at = row[1]
                self.conn.commit()

        except psycopg2.errors.UniqueViolation:
            self.conn.rollback()
            raise DuplicateModelError(name, scope, project_id) from None

        logger.info(
            "Created model %s (%s) in %s scope",
            model.model_id,
            name,
            scope.value,
        )
        METRICS.model_event("registered")
        return model

    # -------------------------------------------------------------------------
    # Read
    # -------------------------------------------------------------------------

    def get_model(
        self,
        model_id: str,
        ctx: AccessContext | None = None,
    ) -> ModelEntry:
        """Get a model by ID."""
        with self.conn.cursor() as cur:
            cur.execute(
                """
                SELECT model_id, name, scope, owner_id, project_id,
                       storage_ref, model_type, huggingface_id, description,
                       serving_profile, status, model_ref_json, execution_authority_default,
                       created_at, updated_at, capabilities, runtime_config, script
                FROM model_catalog_entries
                WHERE model_id = %s
                """,
                (model_id,),
            )
            row = cur.fetchone()

        if row is None:
            raise ModelNotFoundError(model_id)

        model = ModelEntry.from_row(row)

        if ctx:
            self.acl.enforce_read(model, ctx)

        return model

    def get_model_by_name(
        self,
        name: str,
        scope: ModelScope,
        project_id: str | None = None,
        owner_id: str | None = None,
        ctx: AccessContext | None = None,
    ) -> ModelEntry:
        """Get a model by name within a scope."""
        with self.conn.cursor() as cur:
            if scope == ModelScope.SYSTEM:
                cur.execute(
                    """
                    SELECT model_id, name, scope, owner_id, project_id,
                           storage_ref, model_type, huggingface_id, description,
                           serving_profile, status, model_ref_json, execution_authority_default,
                           created_at, updated_at, capabilities, runtime_config, script
                    FROM model_catalog_entries
                    WHERE name = %s AND scope = 'system'
                    """,
                    (name,),
                )
            elif scope == ModelScope.PROJECT:
                cur.execute(
                    """
                    SELECT model_id, name, scope, owner_id, project_id,
                           storage_ref, model_type, huggingface_id, description,
                           serving_profile, status, model_ref_json, execution_authority_default,
                           created_at, updated_at, capabilities, runtime_config, script
                    FROM model_catalog_entries
                    WHERE name = %s AND scope = 'project' AND project_id = %s
                    """,
                    (name, project_id),
                )
            else:
                cur.execute(
                    """
                    SELECT model_id, name, scope, owner_id, project_id,
                           storage_ref, model_type, huggingface_id, description,
                           serving_profile, status, model_ref_json, execution_authority_default,
                           created_at, updated_at, capabilities, runtime_config, script
                    FROM model_catalog_entries
                    WHERE name = %s AND scope = 'user' AND owner_id = %s
                    """,
                    (name, owner_id),
                )

            row = cur.fetchone()

        if row is None:
            raise ModelNotFoundError(f"{scope.value}:{name}")

        model = ModelEntry.from_row(row)

        if ctx:
            self.acl.enforce_read(model, ctx, lookup_key=f"{scope.value}:{name}")

        return model

    def list_models(
        self,
        ctx: AccessContext,
        scope: ModelScope | None = None,
        model_type: ModelType | None = None,
        status: ModelStatus | None = None,
        project_id: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[ModelEntry]:
        """List models visible to the user."""
        conditions = []
        params: list[Any] = []

        if not ctx.is_admin:
            visibility_sql, visibility_params = _visibility_condition(ctx)
            conditions.append(visibility_sql)
            params.extend(visibility_params)

        for column, enum_value in (
            ("scope", scope),
            ("model_type", model_type),
            ("status", status),
        ):
            if enum_value:
                conditions.append(f"{column} = %s")
                params.append(enum_value.value)

        if project_id:
            conditions.append("project_id = %s")
            params.append(project_id)

        where_clause = " AND ".join(conditions) if conditions else "1=1"
        query = f"""
            SELECT model_id, name, scope, owner_id, project_id,
                   storage_ref, model_type, huggingface_id, description,
                   serving_profile, status, model_ref_json, execution_authority_default,
                   created_at, updated_at, capabilities, runtime_config, script
            FROM model_catalog_entries
            WHERE {where_clause}
            ORDER BY scope, name, model_id
            LIMIT %s OFFSET %s
        """
        params.extend([limit, offset])

        with self.conn.cursor() as cur:
            cur.execute(query, params)
            rows = cur.fetchall()

        entries: list[ModelEntry] = []
        for row in rows:
            try:
                entries.append(ModelEntry.from_row(row))
            except (ValueError, KeyError, TypeError) as exc:
                name = row[1] if len(row) > 1 else "?"
                logger.warning(
                    "Skipping corrupt model_catalog_entries row %s: %s", name, exc
                )
        return entries

    # ------------------------------------------------------------------
    # P10-C3 (WP-06 r2 console badges): grant-aware listing with reason chip
    # ------------------------------------------------------------------

    def list_models_with_reasons(
        self,
        ctx: AccessContext,
        *,
        scope: ModelScope | None = None,
        model_type: ModelType | None = None,
        status: ModelStatus | None = None,
        project_id: str | None = None,
        limit: int = 500,
        offset: int = 0,
    ) -> list[tuple[ModelEntry, str]]:
        """List one filtered, deterministically ordered, grant-aware page.

        Base and grant-derived rows use the same filters. They are authorized,
        de-duplicated and merged before ``offset``/``limit`` is applied, so a
        grant cannot duplicate an ordinary row or push an out-of-page row into
        the response. A ``grant`` reason still comes only from the verified
        ADR-041 grant path.
        """
        page_end = offset + limit
        base = self.list_models(
            ctx,
            scope=scope,
            model_type=model_type,
            status=status,
            project_id=project_id,
            limit=page_end,
            offset=0,
        )
        grant_rows = (
            self._grant_model_candidates(ctx)
            if self.acl._grant_reader is not None
            else []
        )
        merged = self._merge_reasoned_models(
            base,
            grant_rows,
            ctx,
            scope=scope,
            model_type=model_type,
            status=status,
            project_id=project_id,
        )
        return merged[offset:page_end]

    def _grant_model_candidates(self, ctx: AccessContext) -> list[ModelEntry]:
        """Rows named by this caller's grants; live grants are rechecked on merge."""
        with self.conn.cursor() as cur:
            cur.execute(
                """
                SELECT DISTINCT m.model_id, m.name, m.scope, m.owner_id, m.project_id,
                       m.storage_ref, m.model_type, m.huggingface_id, m.description,
                       m.serving_profile, m.status, m.model_ref_json,
                       m.execution_authority_default, m.created_at, m.updated_at,
                       m.capabilities, m.runtime_config, m.script
                FROM model_catalog_entries m
                JOIN asset_grants g
                  ON g.asset_kind = 'model'
                 AND g.asset_id = m.model_id
                 AND g.tombstoned_at IS NULL
                WHERE (
                    (g.grantee_kind = 'user' AND g.grantee_id = %s)
                    OR
                    (g.grantee_kind = 'project' AND g.grantee_id = ANY(%s))
                )
                ORDER BY m.scope, m.name, m.model_id
                """,
                (
                    ctx.user_id,
                    sorted(ctx.project_memberships) if ctx.project_memberships else [],
                ),
            )
            return [ModelEntry.from_row(row) for row in cur.fetchall()]

    def _merge_reasoned_models(
        self,
        base: list[ModelEntry],
        grant_rows: list[ModelEntry],
        ctx: AccessContext,
        *,
        scope: ModelScope | None,
        model_type: ModelType | None,
        status: ModelStatus | None,
        project_id: str | None,
    ) -> list[tuple[ModelEntry, str]]:
        """Merge authorized rows before pagination; ordinary visibility wins."""
        out = [(model, self.acl.read_reason(model, ctx)) for model in base]
        seen = {model.model_id for model in base}
        for model in grant_rows:
            matches = _matches_model_filters(
                model,
                scope=scope,
                model_type=model_type,
                status=status,
                project_id=project_id,
            )
            if model.model_id in seen or not matches:
                continue
            reason = self.acl.read_reason(model, ctx)
            if reason != "none":
                out.append((model, reason))
                seen.add(model.model_id)
        out.sort(key=lambda item: _model_sort_key(item[0]))
        return out

    # -------------------------------------------------------------------------
    # Update
    # -------------------------------------------------------------------------

    def update_model(
        self,
        model_id: str,
        ctx: AccessContext,
        description: str | None = None,
        serving_profile_changes: dict[str, Any] | None = None,
        status: ModelStatus | None = None,
        capabilities: ModelCapabilities | None = None,
        script: ModelScript | None = None,
        model_ref: ModelRef | None = None,
    ) -> ModelEntry:
        """Update model metadata.

        A value that is None leaves the stored one alone; ``script`` replaces
        the whole script block of a science model, and ``model_ref`` (a bucket
        folder) replaces the place of its files, be it a folder or a path.
        ``serving_profile_changes`` holds only the serving fields to change;
        the stored value of every other field is kept.
        """
        model = self.get_model(model_id)
        self.acl.enforce_write(model, ctx)

        updates = []
        params: list[Any] = []

        if description is not None:
            updates.append("description = %s")
            params.append(description)

        if serving_profile_changes is not None:
            updates.append("serving_profile = %s")
            profile = ServingProfile.from_dict(
                {**model.serving_profile.to_dict(), **serving_profile_changes}
            )
            params.append(json.dumps(profile.to_dict()))

        if status is not None:
            updates.append("status = %s")
            params.append(status.value)

        if capabilities is not None:
            updates.append("capabilities = %s")
            params.append(json.dumps(capabilities.to_dict()))

        if script is not None:
            check_script_for_type(model.model_type, script)
            updates.append("script = %s")
            params.append(_script_json(script))

        if model_ref is not None:
            check_model_place(model.model_type, "", model_ref)
            updates.extend(("storage_ref = %s", "model_ref_json = %s"))
            params.extend(("", json.dumps(model_ref.to_dict())))

        if not updates:
            return model

        updates.append("updated_at = NOW()")
        params.append(model_id)

        with self.conn.cursor() as cur:
            cur.execute(
                f"""
                UPDATE model_catalog_entries
                SET {", ".join(updates)}
                WHERE model_id = %s
                RETURNING updated_at
                """,
                params,
            )
            cur.fetchone()
            self.conn.commit()

        return self.get_model(model_id)

    def update_status(
        self,
        model_id: str,
        status: ModelStatus,
        ctx: AccessContext | None = None,
    ) -> None:
        """Update model status (convenience method)."""
        if ctx:
            model = self.get_model(model_id)
            self.acl.enforce_write(model, ctx)

        with self.conn.cursor() as cur:
            cur.execute(
                """
                UPDATE model_catalog_entries
                SET status = %s, updated_at = NOW()
                WHERE model_id = %s
                """,
                (status.value, model_id),
            )
            if cur.rowcount == 0:
                raise ModelNotFoundError(model_id)
            self.conn.commit()

        logger.info("Updated model %s status to %s", model_id, status.value)
        METRICS.model_event("status_updated")

    def update_capabilities(
        self,
        model_id: str,
        capabilities: ModelCapabilities,
        ctx: AccessContext | None = None,
    ) -> None:
        """Update model capabilities."""
        if ctx:
            model = self.get_model(model_id)
            self.acl.enforce_write(model, ctx)

        with self.conn.cursor() as cur:
            cur.execute(
                """
                UPDATE model_catalog_entries
                SET capabilities = %s, updated_at = NOW()
                WHERE model_id = %s
                """,
                (json.dumps(capabilities.to_dict()), model_id),
            )
            if cur.rowcount == 0:
                raise ModelNotFoundError(model_id)
            self.conn.commit()

        logger.info("Updated model %s capabilities", model_id)

    # -------------------------------------------------------------------------
    # Delete
    # -------------------------------------------------------------------------

    def delete_model(
        self,
        model_id: str,
        ctx: AccessContext | None = None,
    ) -> ModelEntry:
        """Delete a model catalog entry and return the deleted entry."""
        model = self.get_model(model_id)
        if ctx:
            self.acl.enforce_delete(model, ctx)

        with self.conn.cursor() as cur:
            cur.execute(
                "DELETE FROM model_catalog_entries WHERE model_id = %s",
                (model_id,),
            )
            self.conn.commit()

        logger.info("Deleted model %s (%s)", model_id, model.name)
        METRICS.model_event("deleted")
        return model

    # -------------------------------------------------------------------------
    # Publish (U-815)
    # -------------------------------------------------------------------------

    def publish_model(
        self,
        model_id: str,
        target_project_id: str,
        ctx: AccessContext,
        new_name: str | None = None,
    ) -> ModelEntry:
        """Publish a user model to project scope (U-815)."""
        # A model the caller cannot read stays hidden (reads as not found).
        model = self.get_model(model_id, ctx)

        if model.owner_id != ctx.user_id:
            raise PermissionDeniedError(
                ctx.user_id,
                model_id,
                "publish",
                "Only the model owner can publish",
            )

        if model.scope != ModelScope.USER:
            raise PermissionDeniedError(
                ctx.user_id,
                model_id,
                "publish",
                f"Can only publish user models, not {model.scope.value}",
            )

        if not ctx.is_admin and target_project_id not in ctx.admin_project_ids:
            raise PermissionDeniedError(
                ctx.user_id,
                model_id,
                "publish",
                f"Must be admin of project {target_project_id} to publish",
            )

        publish_name = new_name if new_name else model.name

        existing = self._find_model_by_name(
            publish_name, ModelScope.PROJECT, target_project_id
        )
        if existing is not None:
            raise DuplicateModelError(
                publish_name, ModelScope.PROJECT, target_project_id
            )

        with self.conn.cursor() as cur:
            cur.execute(
                """
                UPDATE model_catalog_entries
                SET scope = %s,
                    project_id = %s,
                    name = %s,
                    owner_id = NULL,
                    updated_at = NOW()
                WHERE model_id = %s
                """,
                (ModelScope.PROJECT.value, target_project_id, publish_name, model_id),
            )
            self.conn.commit()

        logger.info(
            "Published model %s (%s) to project %s as %s",
            model_id,
            model.name,
            target_project_id,
            publish_name,
        )
        METRICS.model_event("published")

        return self.get_model(model_id)

    def _find_model_by_name(
        self,
        name: str,
        scope: ModelScope,
        project_id: str | None = None,
    ) -> ModelEntry | None:
        """Find a model by name in scope (helper for duplicate checking)."""
        with self.conn.cursor() as cur:
            if scope == ModelScope.PROJECT:
                cur.execute(
                    """
                    SELECT model_id, name, scope, owner_id, project_id,
                           storage_ref, model_type, huggingface_id, description,
                           serving_profile, status, model_ref_json, execution_authority_default,
                           created_at, updated_at, capabilities, runtime_config, script
                    FROM model_catalog_entries
                    WHERE name = %s AND scope = %s AND project_id = %s
                    """,
                    (name, scope.value, project_id),
                )
            elif scope == ModelScope.SYSTEM:
                cur.execute(
                    """
                    SELECT model_id, name, scope, owner_id, project_id,
                           storage_ref, model_type, huggingface_id, description,
                           serving_profile, status, model_ref_json, execution_authority_default,
                           created_at, updated_at, capabilities, runtime_config, script
                    FROM model_catalog_entries
                    WHERE name = %s AND scope = %s
                    """,
                    (name, scope.value),
                )
            else:
                return None

            row = cur.fetchone()
            if row:
                return ModelEntry.from_row(row)
        return None

    # -------------------------------------------------------------------------
    # Utility
    # -------------------------------------------------------------------------

    def resolve_model_path(
        self,
        model_id: str,
        ctx: AccessContext,
    ) -> str:
        """Resolve model ID to validated storage path."""
        model = self.get_model(model_id, ctx)

        if model.status != ModelStatus.AVAILABLE:
            raise PermissionDeniedError(
                ctx.user_id,
                model_id,
                "use",
                f"Model status is {model.status.value}, not available",
            )

        return model.storage_ref

    def model_exists(self, model_id: str) -> bool:
        """Check if a model exists."""
        with self.conn.cursor() as cur:
            cur.execute(
                "SELECT 1 FROM model_catalog_entries WHERE model_id = %s",
                (model_id,),
            )
            return cur.fetchone() is not None

    # -------------------------------------------------------------------------
    # Certification evidence
    # -------------------------------------------------------------------------

    def record_certification(self, result: CertificationResult) -> CertificationResult:
        """Persist certification evidence; no model launch is involved."""
        result.cert_id = result.cert_id or f"cert-{uuid.uuid4().hex[:12]}"
        result.certified_at = (
            result.certified_at or datetime.now(timezone.utc).isoformat()
        )
        smoke_result = {
            "passed": result.smoke_test_passed,
            "duration_ms": result.smoke_test_duration_ms,
            "output_hash": result.smoke_test_output_hash,
            "prompt": result.smoke_test_prompt,
            "messages": result.smoke_test_messages,
        }
        with self.conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO model_certifications (
                    cert_id, model_id, model_name, launcher_fingerprint,
                    sif_version, sif_sha256, certified_config, smoke_test_result,
                    certified_at, expires_at, tester, notes,
                    invalidated_at, invalidated_reason
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING certified_at
                """,
                (
                    result.cert_id,
                    result.model_id,
                    result.model_name,
                    result.launcher_fingerprint,
                    result.sif_version,
                    result.sif_sha256,
                    json.dumps(result.certified_config),
                    json.dumps(smoke_result),
                    result.certified_at,
                    result.expires_at,
                    result.tester,
                    result.notes,
                    result.invalidated_at,
                    result.invalidated_reason,
                ),
            )
            row = cur.fetchone()
            if row and row[0] is not None:
                value = row[0]
                result.certified_at = (
                    value.isoformat() if hasattr(value, "isoformat") else str(value)
                )
            self.conn.commit()
        return result

    def get_certification(
        self, model_id: str, cert_id: str
    ) -> CertificationResult | None:
        """Return one certification belonging to an already-authorized model."""
        with self.conn.cursor() as cur:
            cur.execute(
                """
                SELECT cert_id, model_id, model_name, launcher_fingerprint,
                       sif_version, sif_sha256, certified_config, smoke_test_result,
                       certified_at, expires_at, tester, notes,
                       invalidated_at, invalidated_reason
                FROM model_certifications
                WHERE model_id = %s AND cert_id = %s
                """,
                (model_id, cert_id),
            )
            row = cur.fetchone()
        return CertificationResult.from_row(row) if row is not None else None

    def list_certifications(
        self,
        model_id: str,
        limit: int = 100,
        offset: int = 0,
        active_only: bool = False,
        launcher_fingerprint: str | None = None,
    ) -> list[CertificationResult]:
        """Return one model's certification history, newest first."""
        predicate = ""
        params: list[Any] = [model_id]
        if launcher_fingerprint is not None:
            predicate += "\nAND launcher_fingerprint = %s"
            params.append(launcher_fingerprint)
        if active_only:
            predicate += """
                AND invalidated_at IS NULL
                AND certified_at IS NOT NULL
                AND certified_at <= CURRENT_TIMESTAMP
                AND (expires_at IS NULL OR expires_at > CURRENT_TIMESTAMP)
                AND smoke_test_result -> 'passed' = 'true'::jsonb
            """
        with self.conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT cert_id, model_id, model_name, launcher_fingerprint,
                       sif_version, sif_sha256, certified_config, smoke_test_result,
                       certified_at, expires_at, tester, notes,
                       invalidated_at, invalidated_reason
                FROM model_certifications
                WHERE model_id = %s
                {predicate}
                ORDER BY certified_at DESC, cert_id DESC
                LIMIT %s OFFSET %s
                """,
                (*params, limit, offset),
            )
            rows = cur.fetchall()
        return [CertificationResult.from_row(row) for row in rows]

    def invalidate_certification(
        self, model_id: str, cert_id: str, reason: str
    ) -> CertificationResult | None:
        """Invalidate one certification without changing its first invalidation."""
        if not reason.strip():
            raise ValueError("Certification invalidation reason must not be empty")

        with self.conn.cursor() as cur:
            cur.execute(
                """
                UPDATE model_certifications
                SET invalidated_at = COALESCE(invalidated_at, NOW()),
                    invalidated_reason = CASE
                        WHEN invalidated_at IS NULL THEN %s
                        ELSE invalidated_reason
                    END
                WHERE model_id = %s AND cert_id = %s
                RETURNING cert_id, model_id, model_name, launcher_fingerprint,
                          sif_version, sif_sha256, certified_config, smoke_test_result,
                          certified_at, expires_at, tester, notes,
                          invalidated_at, invalidated_reason
                """,
                (reason, model_id, cert_id),
            )
            row = cur.fetchone()
            self.conn.commit()
        return CertificationResult.from_row(row) if row is not None else None

    # -------------------------------------------------------------------------
    # Model Policies (U-805)
    # -------------------------------------------------------------------------

    def create_policy(
        self,
        model_name: str,
        allowed_projects: list[str] | None = None,
        denied_projects: list[str] | None = None,
        max_concurrent_endpoints: int | None = None,
        max_tokens_per_day: int | None = None,
        priority: int = 0,
        warm_pool_min: int = 0,
        warm_pool_max: int = 0,
        warm_pool_ttl_seconds: int = 3600,
        enable_warm_pool: bool = False,
        is_system_model: bool = False,
        default_serving_profile: ServingProfile | None = None,
        ctx: AccessContext | None = None,
    ) -> ModelPolicy:
        """Create a model policy (U-805)."""
        if ctx and not ctx.is_admin:
            raise PermissionDeniedError(ctx.user_id, "policy", "create", "Admin only")

        policy_id = generate_policy_id()
        default_serving_profile = default_serving_profile or ServingProfile()

        policy = ModelPolicy(
            policy_id=policy_id,
            model_name=model_name,
            allowed_projects=allowed_projects or [],
            denied_projects=denied_projects or [],
            max_concurrent_endpoints=max_concurrent_endpoints,
            max_tokens_per_day=max_tokens_per_day,
            priority=priority,
            warm_pool_min=warm_pool_min,
            warm_pool_max=warm_pool_max,
            warm_pool_ttl_seconds=warm_pool_ttl_seconds,
            enable_warm_pool=enable_warm_pool,
            is_system_model=is_system_model,
            default_serving_profile=default_serving_profile,
        )

        with self.conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO model_policies (
                    policy_id, model_name, allowed_projects, denied_projects,
                    max_concurrent_endpoints, max_tokens_per_day, priority,
                    warm_pool_min, warm_pool_max, warm_pool_ttl_seconds, enable_warm_pool,
                    is_system_model, default_serving_profile
                ) VALUES (
                    %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
                )
                RETURNING created_at, updated_at
                """,
                (
                    policy.policy_id,
                    policy.model_name,
                    policy.allowed_projects,
                    policy.denied_projects,
                    policy.max_concurrent_endpoints,
                    policy.max_tokens_per_day,
                    policy.priority,
                    policy.warm_pool_min,
                    policy.warm_pool_max,
                    policy.warm_pool_ttl_seconds,
                    policy.enable_warm_pool,
                    policy.is_system_model,
                    json.dumps(policy.default_serving_profile.to_dict()),
                ),
            )
            row = cur.fetchone()
            policy.created_at = row[0]
            policy.updated_at = row[1]
            self.conn.commit()

        logger.info("Created policy %s for model %s", policy_id, model_name)
        return policy

    def get_policy(self, policy_id: str) -> ModelPolicy:
        """Get a policy by ID."""
        with self.conn.cursor() as cur:
            cur.execute(
                """
                SELECT policy_id, model_name, allowed_projects, denied_projects,
                       max_concurrent_endpoints, max_tokens_per_day, priority,
                       warm_pool_min, warm_pool_max, warm_pool_ttl_seconds, enable_warm_pool,
                       is_system_model, default_serving_profile, created_at, updated_at
                FROM model_policies
                WHERE policy_id = %s
                """,
                (policy_id,),
            )
            row = cur.fetchone()

        if row is None:
            raise ModelNotFoundError(f"policy:{policy_id}")

        return ModelPolicy.from_row(row)

    def get_policy_by_model_name(self, model_name: str) -> ModelPolicy | None:
        """Get policy for a model by name."""
        with self.conn.cursor() as cur:
            cur.execute(
                """
                SELECT policy_id, model_name, allowed_projects, denied_projects,
                       max_concurrent_endpoints, max_tokens_per_day, priority,
                       warm_pool_min, warm_pool_max, warm_pool_ttl_seconds, enable_warm_pool,
                       is_system_model, default_serving_profile, created_at, updated_at
                FROM model_policies
                WHERE model_name = %s
                """,
                (model_name,),
            )
            row = cur.fetchone()

        if row is None:
            return None

        return ModelPolicy.from_row(row)

    def list_policies(
        self,
        is_system_model: bool | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[ModelPolicy]:
        """List model policies."""
        conditions = []
        params: list[Any] = []

        if is_system_model is not None:
            conditions.append("is_system_model = %s")
            params.append(is_system_model)

        where_clause = " AND ".join(conditions) if conditions else "1=1"
        query = f"""
            SELECT policy_id, model_name, allowed_projects, denied_projects,
                   max_concurrent_endpoints, max_tokens_per_day, priority,
                   warm_pool_min, warm_pool_max, warm_pool_ttl_seconds, enable_warm_pool,
                   is_system_model, default_serving_profile, created_at, updated_at
            FROM model_policies
            WHERE {where_clause}
            ORDER BY model_name
            LIMIT %s OFFSET %s
        """
        params.extend([limit, offset])

        with self.conn.cursor() as cur:
            cur.execute(query, params)
            rows = cur.fetchall()

        return [ModelPolicy.from_row(row) for row in rows]

    def update_policy(
        self,
        policy_id: str,
        allowed_projects: list[str] | None = None,
        denied_projects: list[str] | None = None,
        max_concurrent_endpoints: int | None = None,
        enable_warm_pool: bool | None = None,
        warm_pool_min: int | None = None,
        warm_pool_max: int | None = None,
        ctx: AccessContext | None = None,
    ) -> ModelPolicy:
        """Update a model policy."""
        _require_admin(ctx, policy_id, "update")

        self.get_policy(policy_id)

        updates = []
        params: list[Any] = []
        fields = (
            ("allowed_projects", allowed_projects),
            ("denied_projects", denied_projects),
            ("max_concurrent_endpoints", max_concurrent_endpoints),
            ("enable_warm_pool", enable_warm_pool),
            ("warm_pool_min", warm_pool_min),
            ("warm_pool_max", warm_pool_max),
        )
        for column, value in fields:
            if value is not None:
                updates.append(f"{column} = %s")
                params.append(value)

        if not updates:
            return self.get_policy(policy_id)

        updates.append("updated_at = NOW()")
        params.append(policy_id)

        with self.conn.cursor() as cur:
            cur.execute(
                f"""
                UPDATE model_policies
                SET {", ".join(updates)}
                WHERE policy_id = %s
                """,
                params,
            )
            self.conn.commit()

        return self.get_policy(policy_id)

    def delete_policy(self, policy_id: str, ctx: AccessContext | None = None) -> None:
        """Delete a model policy."""
        if ctx and not ctx.is_admin:
            raise PermissionDeniedError(ctx.user_id, policy_id, "delete", "Admin only")

        with self.conn.cursor() as cur:
            cur.execute(
                "DELETE FROM model_policies WHERE policy_id = %s",
                (policy_id,),
            )
            if cur.rowcount == 0:
                raise ModelNotFoundError(f"policy:{policy_id}")
            self.conn.commit()

        logger.info("Deleted policy %s", policy_id)

    def update_policy_by_model_name(
        self,
        model_name: str,
        allowed_projects: list[str] | None = None,
        denied_projects: list[str] | None = None,
        max_concurrent_endpoints: int | None = None,
        enable_warm_pool: bool | None = None,
        warm_pool_min: int | None = None,
        warm_pool_max: int | None = None,
        ctx: AccessContext | None = None,
    ) -> ModelPolicy:
        """Update a model policy by model name (U-820)."""
        if ctx and not ctx.is_admin:
            raise PermissionDeniedError(
                ctx.user_id, model_name, "update_policy", "Admin only"
            )

        policy = self.get_policy_by_model_name(model_name)
        if policy is None:
            raise ModelNotFoundError(f"policy for model: {model_name}")

        return self.update_policy(
            policy_id=policy.policy_id,
            allowed_projects=allowed_projects,
            denied_projects=denied_projects,
            max_concurrent_endpoints=max_concurrent_endpoints,
            enable_warm_pool=enable_warm_pool,
            warm_pool_min=warm_pool_min,
            warm_pool_max=warm_pool_max,
            ctx=ctx,
        )

    def create_system_model(
        self,
        name: str,
        storage_ref: str,
        model_type: ModelType = ModelType.LLM,
        huggingface_id: str | None = None,
        description: str | None = None,
        serving_profile: ServingProfile | None = None,
        capabilities: ModelCapabilities | None = None,
        execution_authority_default: ExecutionAuthority = ExecutionAuthority.COMPOSE,
        warm_pool_min: int = 0,
        warm_pool_max: int = 1,
        warm_pool_ttl_seconds: int = 3600,
        enable_warm_pool: bool = False,
        allowed_projects: list[str] | None = None,
        denied_projects: list[str] | None = None,
        max_concurrent_endpoints: int | None = None,
        priority: int = 0,
        script: ModelScript | None = None,
        ctx: AccessContext | None = None,
    ) -> tuple[ModelEntry, ModelPolicy]:
        """
        Register a system-level model with an associated policy (U-817).

        Atomic operation that creates both model entry and policy.
        """
        _require_admin(ctx, name, "create_system_model")
        check_model_name(name)
        check_script_for_type(model_type, script)

        self.path_validator.validate(storage_ref)

        if self._find_model_by_name(name, ModelScope.SYSTEM):
            raise DuplicateModelError(name, ModelScope.SYSTEM)

        model_id = generate_model_id()
        policy_id = generate_policy_id()

        profile = serving_profile or ServingProfile()
        caps = _initial_capabilities(name, storage_ref, capabilities, model_type)

        try:
            with self.conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO model_catalog_entries (
                        model_id, name, scope, storage_ref, model_type,
                        huggingface_id, description, serving_profile,
                        execution_authority_default, status, capabilities, script
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        model_id,
                        name,
                        ModelScope.SYSTEM.value,
                        storage_ref,
                        model_type.value,
                        huggingface_id,
                        description,
                        json.dumps(profile.to_dict()),
                        execution_authority_default.value,
                        ModelStatus.AVAILABLE.value,
                        json.dumps(caps.to_dict()),
                        _script_json(script),
                    ),
                )

                cur.execute(
                    """
                    INSERT INTO model_policies (
                        policy_id, model_name, allowed_projects, denied_projects,
                        max_concurrent_endpoints, priority,
                        warm_pool_min, warm_pool_max, warm_pool_ttl_seconds,
                        enable_warm_pool, is_system_model, default_serving_profile
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        policy_id,
                        name,
                        allowed_projects or [],
                        denied_projects or [],
                        max_concurrent_endpoints,
                        priority,
                        warm_pool_min,
                        warm_pool_max,
                        warm_pool_ttl_seconds,
                        enable_warm_pool,
                        True,
                        json.dumps(profile.to_dict()),
                    ),
                )

                self.conn.commit()

            logger.info(
                "Created system model %s (%s) with policy %s", model_id, name, policy_id
            )

            return (
                self.get_model(model_id, ctx),
                self.get_policy(policy_id),
            )

        except psycopg2.Error:
            self.conn.rollback()
            raise

    def check_policy_access(
        self,
        model_name: str,
        project_id: str,
    ) -> tuple[bool, str | None]:
        """Check if a project has access to a model based on policy."""
        policy = self.get_policy_by_model_name(model_name)

        if policy is None:
            return True, None

        if not policy.is_project_allowed(project_id):
            if project_id in policy.denied_projects:
                return (
                    False,
                    f"Project {project_id} is denied access to model {model_name}",
                )
            return (
                False,
                f"Project {project_id} is not in allowed list for model {model_name}",
            )

        return True, None

    # =========================================================================
    # Version Management (GitHub Issue #87, TASK-015-004)
    # =========================================================================

    def _model_for_version_write(
        self, model_id: str, ctx: AccessContext | None
    ) -> ModelEntry:
        """The model a version write targets; the caller must be able to write it.

        Version writes change what the model serves (``is_latest``), so they
        take the model's write rule, not its read rule (2026-10-21: any
        caller could add or flip another project's versions).
        """
        model = self.get_model(model_id, ctx)
        if ctx:
            self.acl.enforce_write(model, ctx)
        return model

    def create_version(
        self,
        model_id: str,
        version: str,
        storage_ref: str,
        ctx: AccessContext | None = None,
        changelog: str | None = None,
        source_type: str = "manual",
    ) -> ModelVersion:
        """Create a new model version.

        Raises:
            PermissionDeniedError: If the caller cannot write the model
            PathNotAllowedError: If ``storage_ref`` leaves the model's scope
        """
        model = self._model_for_version_write(model_id, ctx)
        # Same scope rule as create_model: a version cannot point the model
        # at another user's or project's files.
        storage_ref = _approved_own_model_path(
            self.path_validator,
            storage_ref,
            model.scope,
            model.owner_id,
            model.project_id,
            ctx,
        )

        version_id = ModelVersion.generate_version_id()
        now = datetime.now(timezone.utc).replace(tzinfo=None)

        ver_obj = ModelVersion(
            version_id=version_id,
            model_id=model_id,
            version=version,
            storage_ref=storage_ref,
            changelog=changelog,
            status=VersionStatus.RELEASED,
            created_at=now,
            released_at=now,
            source_type=source_type,
            is_latest=True,
            is_stable=False,
            metrics={},
        )

        try:
            with self.conn.cursor() as cur:
                cur.execute(
                    "UPDATE model_releases SET is_latest = FALSE WHERE model_id = %s",
                    (model_id,),
                )
                cur.execute(
                    """
                    INSERT INTO model_releases (
                        release_id, model_id, version, storage_ref,
                        changelog, is_latest, is_stable,
                        source_type, status, created_at, published_at
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        version_id,
                        model_id,
                        version,
                        storage_ref,
                        changelog,
                        True,
                        False,
                        source_type,
                        VersionStatus.RELEASED.value,
                        now,
                        now,
                    ),
                )
                self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise

        logger.info("Created version %s for model %s", version, model_id)
        return ver_obj

    def get_model_versions(
        self,
        model_id: str,
        ctx: AccessContext | None = None,
    ) -> VersionHistory:
        """Get all versions for a model."""
        self.get_model(model_id, ctx)  # Validate model exists

        with self.conn.cursor() as cur:
            cur.execute(
                """
                SELECT release_id, model_id, version, storage_ref,
                       changelog, is_latest, is_stable,
                      source_type, status, created_at, published_at, deprecated_at
                FROM model_releases
                WHERE model_id = %s
                ORDER BY version DESC
                """,
                (model_id,),
            )
            rows = cur.fetchall()

        versions = []
        for row in rows:
            ver = ModelVersion(
                version_id=row[0],
                model_id=row[1],
                version=row[2],
                storage_ref=row[3],
                changelog=row[4],
                is_latest=row[5] or False,
                is_stable=row[6] or False,
                source_type=row[7] or "manual",
                status=VersionStatus(row[8]),
                created_at=row[9],
                released_at=row[10],
                deprecated_at=row[11],
            )
            versions.append(ver)

        return VersionHistory(model_id=model_id, versions=versions)

    def deactivate_version(
        self,
        model_id: str,
        version_str: str,
        ctx: AccessContext | None = None,
    ) -> ModelVersion:
        """Mark a version as deprecated."""
        self._model_for_version_write(model_id, ctx)
        versions = self.get_model_versions(model_id, ctx)
        ver = versions.get_version(version_str)

        if ver is None:
            raise ModelNotFoundError(
                f"Version {version_str} not found for model {model_id}"
            )

        ver.status = VersionStatus.DEPRECATED
        ver.deprecated_at = datetime.now(timezone.utc).replace(tzinfo=None)
        ver.is_latest = False

        with self.conn.cursor() as cur:
            cur.execute(
                """
                UPDATE model_releases
                SET status = %s, deprecated_at = NOW(), is_latest = FALSE
                WHERE release_id = %s
                """,
                ("deprecated", ver.version_id),
            )
            self.conn.commit()

        return ver

    def activate_version(
        self,
        model_id: str,
        version_str: str,
        ctx: AccessContext | None = None,
    ) -> ModelVersion:
        """Promote a version to active/latest.

        This unsets is_latest on the current version and sets it on the target.
        """
        self._model_for_version_write(model_id, ctx)
        versions = self.get_model_versions(model_id, ctx)
        ver = versions.get_version(version_str)
        if ver is None:
            raise ModelNotFoundError(
                f"Version {version_str} not found for model {model_id}"
            )

        with self.conn.cursor() as cur:
            # Unset all latest
            cur.execute(
                "UPDATE model_releases SET is_latest = FALSE WHERE model_id = %s",
                (model_id,),
            )
            # Set new latest
            cur.execute(
                """UPDATE model_releases
                   SET is_latest = TRUE, status = %s, deprecated_at = NULL
                   WHERE model_id = %s AND version = %s""",
                (VersionStatus.RELEASED.value, model_id, version_str),
            )
            self.conn.commit()

        return self.get_model_versions(model_id, ctx).get_version(version_str)  # type: ignore[return-value]
