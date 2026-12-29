"""
Database schema for Model Registry.

Creates and manages the model_catalog_entries table.
See DEVELOPMENT_OBJECTIVES.md Section 1.9.1 for design details.
"""

from __future__ import annotations

import logging

import psycopg2

from umrs.shared.schema_ledger import current_ledger_version, schema_ddl_lock

logger = logging.getLogger(__name__)

# Schema version - increment when schema changes
MODEL_REGISTRY_SCHEMA_VERSION = 12

# SQL for creating the model_catalog_entries table (U-801)
CREATE_MODEL_CATALOG_TABLE = """
CREATE TABLE IF NOT EXISTS model_catalog_entries (
    model_id VARCHAR(64) PRIMARY KEY,
    name VARCHAR(256) NOT NULL,
    scope VARCHAR(32) NOT NULL CHECK (scope IN ('system', 'project', 'user')),
    owner_id VARCHAR(128),
    project_id VARCHAR(128),
    storage_ref TEXT NOT NULL,
    model_type VARCHAR(32) NOT NULL CHECK (model_type IN ('llm', 'embedding', 'vision', 'reranker', 'ocr', 'vlm', 'science')),
    huggingface_id VARCHAR(256),
    description TEXT,
    serving_profile JSONB DEFAULT '{}',
    status VARCHAR(32) DEFAULT 'available' CHECK (status IN ('staging', 'available', 'deprecated')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    -- Unique name per scope (system), per project, or per user
    CONSTRAINT unique_system_model UNIQUE (scope, name) WHERE scope = 'system',
    CONSTRAINT unique_project_model UNIQUE (scope, project_id, name) WHERE scope = 'project',
    CONSTRAINT unique_user_model UNIQUE (scope, owner_id, name) WHERE scope = 'user'
);

-- Comments for documentation
COMMENT ON TABLE model_catalog_entries IS 'Model registry - metadata + ACL for model weights';
COMMENT ON COLUMN model_catalog_entries.model_id IS 'Unique model identifier (mdl-xxxxxxxxxxxx)';
COMMENT ON COLUMN model_catalog_entries.name IS 'Human-readable model name (unique per scope)';
COMMENT ON COLUMN model_catalog_entries.scope IS 'Visibility scope: system (all users), project (members), user (owner)';
COMMENT ON COLUMN model_catalog_entries.owner_id IS 'Owner user ID (required for user scope, NULL for system/project)';
COMMENT ON COLUMN model_catalog_entries.project_id IS 'Project ID (required for project scope, NULL for system/user)';
COMMENT ON COLUMN model_catalog_entries.storage_ref IS 'Filesystem path to model weights';
COMMENT ON COLUMN model_catalog_entries.model_type IS 'Model type: llm, vlm, reranker or ocr (vLLM), embedding (vLLM pooling / SentenceTransformers), vision (BentoML vision), or science (one script run in a workflow step, not served)';
COMMENT ON COLUMN model_catalog_entries.huggingface_id IS 'Source HuggingFace model ID (e.g., Qwen/Qwen2.5-7B-Instruct)';
COMMENT ON COLUMN model_catalog_entries.serving_profile IS 'vLLM/LiteLLM configuration (JSON)';
COMMENT ON COLUMN model_catalog_entries.status IS 'Availability: staging (downloading), available (ready), deprecated (marked for removal)';
"""

COMMENT_ON_SCRIPT = (
    "COMMENT ON COLUMN model_catalog_entries.script IS "
    "'Script block of a science model: file, input, output, image, resources, "
    "parameters. NULL for every served model.'"
)

# Partial unique indexes for scope-specific uniqueness
# PostgreSQL requires separate CREATE INDEX statements for partial indexes
CREATE_INDEXES = """
-- Index for fast scope filtering
CREATE INDEX IF NOT EXISTS idx_models_scope
    ON model_catalog_entries(scope);

-- Index for project model lookup
CREATE INDEX IF NOT EXISTS idx_models_project
    ON model_catalog_entries(project_id)
    WHERE project_id IS NOT NULL;

-- Index for user model lookup
CREATE INDEX IF NOT EXISTS idx_models_owner
    ON model_catalog_entries(owner_id)
    WHERE owner_id IS NOT NULL;

-- Index for model type filtering
CREATE INDEX IF NOT EXISTS idx_models_type
    ON model_catalog_entries(model_type);

-- Index for status filtering
CREATE INDEX IF NOT EXISTS idx_models_status
    ON model_catalog_entries(status);

-- Unique index for system models (name must be unique)
CREATE UNIQUE INDEX IF NOT EXISTS idx_unique_system_model
    ON model_catalog_entries(name)
    WHERE scope = 'system';

-- Unique index for project models (name unique per project)
CREATE UNIQUE INDEX IF NOT EXISTS idx_unique_project_model
    ON model_catalog_entries(project_id, name)
    WHERE scope = 'project';

-- Unique index for user models (name unique per user)
CREATE UNIQUE INDEX IF NOT EXISTS idx_unique_user_model
    ON model_catalog_entries(owner_id, name)
    WHERE scope = 'user';

-- GIN index for JSONB capabilities queries (e.g. vision filtering).
-- Without this index, every model list call that filters by capabilities
-- (supports_vision, supports_tool_calling) performs a full table scan.
CREATE INDEX IF NOT EXISTS idx_models_capabilities_gin
    ON model_catalog_entries USING GIN (capabilities jsonb_path_ops);
"""

# SQL for creating the model_policies table (U-805)
CREATE_MODEL_POLICIES_TABLE = """
CREATE TABLE IF NOT EXISTS model_policies (
    policy_id VARCHAR(64) PRIMARY KEY,
    model_name VARCHAR(256) NOT NULL,

    -- Access control
    allowed_projects TEXT[] DEFAULT '{}',
    denied_projects TEXT[] DEFAULT '{}',

    -- Quota management
    max_concurrent_endpoints INTEGER DEFAULT NULL,
    max_tokens_per_day BIGINT DEFAULT NULL,
    priority INTEGER DEFAULT 0,

    -- Warm pool settings
    warm_pool_min INTEGER DEFAULT 0,
    warm_pool_max INTEGER DEFAULT 0,
    warm_pool_ttl_seconds INTEGER DEFAULT 3600,
    enable_warm_pool BOOLEAN DEFAULT FALSE,

    -- System model settings
    is_system_model BOOLEAN DEFAULT FALSE,
    default_serving_profile JSONB DEFAULT '{}',

    -- Timestamps
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Index for policy lookup by model name
CREATE INDEX IF NOT EXISTS idx_policies_model_name
    ON model_policies(model_name);

-- Index for system model policies
CREATE INDEX IF NOT EXISTS idx_policies_system
    ON model_policies(is_system_model)
    WHERE is_system_model = TRUE;

COMMENT ON TABLE model_policies IS 'Model access policies and quotas (U-805)';
COMMENT ON COLUMN model_policies.model_name IS 'Model name this policy applies to';
COMMENT ON COLUMN model_policies.allowed_projects IS 'Projects allowed to use this model (empty = all)';
COMMENT ON COLUMN model_policies.denied_projects IS 'Projects denied access (takes precedence over allowed)';
COMMENT ON COLUMN model_policies.max_concurrent_endpoints IS 'Maximum concurrent inference endpoints';
COMMENT ON COLUMN model_policies.warm_pool_min IS 'Minimum warm endpoints to keep ready';
COMMENT ON COLUMN model_policies.warm_pool_max IS 'Maximum warm endpoints to maintain';
COMMENT ON COLUMN model_policies.is_system_model IS 'True if this is a system-level shared model';
"""


# SQL for creating the model_releases table (U-802)
CREATE_MODEL_RELEASES_TABLE = """
CREATE TABLE IF NOT EXISTS model_releases (
    release_id VARCHAR(64) PRIMARY KEY,
    model_id VARCHAR(64) NOT NULL REFERENCES model_catalog_entries(model_id) ON DELETE CASCADE,
    version VARCHAR(64) NOT NULL,
    storage_ref TEXT NOT NULL,

    -- Versioning metadata
    changelog TEXT,
    is_latest BOOLEAN DEFAULT FALSE,
    is_stable BOOLEAN DEFAULT FALSE,
    status VARCHAR(32) NOT NULL DEFAULT 'released'
        CHECK (status IN ('draft', 'released', 'deprecated', 'archived')),

    -- Download/source info
    source_type VARCHAR(32) DEFAULT 'manual' CHECK (source_type IN ('manual', 'huggingface', 's3', 'pvc')),
    source_ref TEXT,
    checksum VARCHAR(128),
    size_bytes BIGINT,

    -- Timestamps
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    published_at TIMESTAMPTZ,
    deprecated_at TIMESTAMPTZ,

    -- Unique version per model
    UNIQUE(model_id, version)
);

-- Index for fast version lookup
CREATE INDEX IF NOT EXISTS idx_releases_model_version
    ON model_releases(model_id, version);

-- Index for finding latest stable version
CREATE UNIQUE INDEX IF NOT EXISTS idx_releases_latest
    ON model_releases(model_id)
    WHERE is_latest = TRUE;

COMMENT ON TABLE model_releases IS 'Model version tracking (U-802) - immutable releases of model weights';
COMMENT ON COLUMN model_releases.release_id IS 'Unique release identifier (rel-xxxxxxxxxxxx)';
COMMENT ON COLUMN model_releases.model_id IS 'Parent model in catalog';
COMMENT ON COLUMN model_releases.version IS 'Semantic version string (e.g., 1.0.0, v2-beta)';
COMMENT ON COLUMN model_releases.storage_ref IS 'Filesystem path to model weights for this version';
COMMENT ON COLUMN model_releases.is_latest IS 'True if this is the current latest version';
COMMENT ON COLUMN model_releases.is_stable IS 'True if this is a stable (non-beta) release';
COMMENT ON COLUMN model_releases.checksum IS 'SHA256 hash of model weights for verification';
"""


# SQL for creating the model_artifacts table (U-806)
CREATE_MODEL_ARTIFACTS_TABLE = """
CREATE TABLE IF NOT EXISTS model_artifacts (
    artifact_id VARCHAR(64) PRIMARY KEY,
    model_id VARCHAR(64) NOT NULL REFERENCES model_catalog_entries(model_id) ON DELETE CASCADE,
    release_id VARCHAR(64) REFERENCES model_releases(release_id) ON DELETE SET NULL,

    -- Artifact details
    artifact_type VARCHAR(32) NOT NULL CHECK (artifact_type IN (
        'weights', 'adapter', 'lora', 'tokenizer', 'config',
        'vocab', 'merges', 'gguf', 'safetensors', 'other'
    )),
    artifact_name VARCHAR(256) NOT NULL,
    artifact_path TEXT NOT NULL,

    -- Storage info
    storage_type VARCHAR(32) DEFAULT 'filesystem' CHECK (storage_type IN (
        'filesystem', 's3', 'pvc', 'http'
    )),
    size_bytes BIGINT,
    checksum VARCHAR(128),

    -- Metadata
    format VARCHAR(32),
    quantization VARCHAR(32),
    metadata JSONB DEFAULT '{}',

    -- Timestamps
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    -- Unique artifact name per model/release
    UNIQUE(model_id, release_id, artifact_type, artifact_name)
);

-- Index for artifact lookup by model
CREATE INDEX IF NOT EXISTS idx_artifacts_model
    ON model_artifacts(model_id);

-- Index for artifact lookup by release
CREATE INDEX IF NOT EXISTS idx_artifacts_release
    ON model_artifacts(release_id)
    WHERE release_id IS NOT NULL;

-- Index for artifact type filtering. Named idx_model_artifacts_type since
-- schema v10 (2026-12-04): the old name idx_artifacts_type is also the
-- artifact registry's index on artifacts(artifact_type) (migration 0068), and
-- whichever ran first took the name while the other was silently skipped.
CREATE INDEX IF NOT EXISTS idx_model_artifacts_type
    ON model_artifacts(artifact_type);

COMMENT ON TABLE model_artifacts IS 'Model artifact tracking (U-806) - individual files per model/release';
COMMENT ON COLUMN model_artifacts.artifact_type IS 'Type: weights, adapter, lora, tokenizer, config, etc.';
COMMENT ON COLUMN model_artifacts.artifact_path IS 'Path to artifact (relative to model storage_ref)';
COMMENT ON COLUMN model_artifacts.format IS 'File format (safetensors, bin, gguf)';
COMMENT ON COLUMN model_artifacts.quantization IS 'Quantization type if applicable (fp16, int8, int4)';
"""

# SQL for creating the model_certifications table (schema v7)
CREATE_MODEL_CERTIFICATIONS_TABLE = """
CREATE TABLE IF NOT EXISTS model_certifications (
    cert_id VARCHAR(64) PRIMARY KEY,
    model_id VARCHAR(64) NOT NULL REFERENCES model_catalog_entries(model_id) ON DELETE CASCADE,
    model_name VARCHAR(256) NOT NULL,

    -- Launcher stack binding
    launcher_fingerprint VARCHAR(64) NOT NULL,
    sif_version VARCHAR(32),
    sif_sha256 VARCHAR(128),

    -- Certified configuration (JSONB)
    certified_config JSONB DEFAULT '{}',

    -- Smoke test evidence (JSONB)
    smoke_test_result JSONB DEFAULT '{}',

    -- Metadata
    certified_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    expires_at TIMESTAMPTZ,
    tester VARCHAR(128),
    notes TEXT,

    -- Invalidation
    invalidated_at TIMESTAMPTZ,
    invalidated_reason TEXT,

    -- Index for active certifications per model
    UNIQUE(model_id, launcher_fingerprint, invalidated_at)
);

-- Index for finding active certifications
CREATE INDEX IF NOT EXISTS idx_certifications_active
    ON model_certifications(model_id, launcher_fingerprint)
    WHERE invalidated_at IS NULL;

-- Index for model name lookups
CREATE INDEX IF NOT EXISTS idx_certifications_model_name
    ON model_certifications(model_name);

COMMENT ON TABLE model_certifications IS 'Model certification results — tested on specific LauncherStack';
COMMENT ON COLUMN model_certifications.launcher_fingerprint IS 'LauncherStack.fingerprint that this cert is valid for';
COMMENT ON COLUMN model_certifications.certified_config IS 'Runtime config certified (parsers, kv-cache, eager, etc.)';
COMMENT ON COLUMN model_certifications.smoke_test_result IS 'Smoke test evidence (output hash, duration, messages)';
COMMENT ON COLUMN model_certifications.invalidated_at IS 'Set when superseded or SIF changes (NULL = active)';
"""

# Schema version tracking table
CREATE_SCHEMA_VERSION_TABLE = """
CREATE TABLE IF NOT EXISTS model_registry_schema_version (
    id INTEGER PRIMARY KEY DEFAULT 1 CHECK (id = 1),
    version INTEGER NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
"""


def ensure_schema(conn: psycopg2.extensions.connection) -> int:
    """
    Ensure model registry schema exists and is up to date.

    Args:
        conn: PostgreSQL connection

    Returns:
        Current schema version after any migrations

    2026-12-04: a database at (or past) this version with every table present
    returns after a read-only check, with no DDL and no table lock: the
    migration runner now calls this too, on the live shared database. The
    DDL path holds :func:`schema_ddl_lock`, so a booting server and the
    runner do not race ``CREATE TABLE IF NOT EXISTS`` on a fresh database.
    """
    with conn.cursor() as cur:
        stored = current_ledger_version(
            cur, "model_registry_schema_version", MODEL_REGISTRY_TABLES
        )
    if stored is not None and stored >= MODEL_REGISTRY_SCHEMA_VERSION:
        logger.debug("Model registry schema is up to date (version %d)", stored)
        return stored
    with schema_ddl_lock(conn):
        return _ensure_schema_locked(conn)


def _ensure_schema_locked(conn: psycopg2.extensions.connection) -> int:
    """Fresh install, forward steps, or a missing-table repair (slow path)."""
    with conn.cursor() as cur:
        # Create schema version table if not exists
        cur.execute(CREATE_SCHEMA_VERSION_TABLE)

        # Check current version
        cur.execute("SELECT version FROM model_registry_schema_version WHERE id = 1")
        row = cur.fetchone()

        if row is None:
            # Fresh install - create all tables
            logger.info(
                "Creating model registry schema (version %d)",
                MODEL_REGISTRY_SCHEMA_VERSION,
            )
            _create_tables(cur)
            cur.execute(
                """
                INSERT INTO model_registry_schema_version (id, version, updated_at)
                VALUES (1, %s, NOW())
                """,
                (MODEL_REGISTRY_SCHEMA_VERSION,),
            )
            conn.commit()
            return MODEL_REGISTRY_SCHEMA_VERSION

        current_version = row[0]
        if current_version < MODEL_REGISTRY_SCHEMA_VERSION:
            # Run migrations
            logger.info(
                "Migrating model registry schema from version %d to %d",
                current_version,
                MODEL_REGISTRY_SCHEMA_VERSION,
            )
            _migrate_schema(cur, current_version, MODEL_REGISTRY_SCHEMA_VERSION)
            cur.execute(
                """
                UPDATE model_registry_schema_version
                SET version = %s, updated_at = NOW()
                WHERE id = 1
                """,
                (MODEL_REGISTRY_SCHEMA_VERSION,),
            )
            conn.commit()
            return MODEL_REGISTRY_SCHEMA_VERSION

        logger.debug(
            "Model registry schema is up to date (version %d)", current_version
        )
        if current_version == MODEL_REGISTRY_SCHEMA_VERSION:
            _restore_missing_tables(conn, cur)
        return current_version


# Every table _create_tables makes (the version ledger is made above).
MODEL_REGISTRY_TABLES: tuple[str, ...] = (
    "model_catalog_entries",
    "model_policies",
    "model_releases",
    "model_artifacts",
    "model_certifications",
)


def _restore_missing_tables(
    conn: psycopg2.extensions.connection, cur: psycopg2.extensions.cursor
) -> None:
    """Create the tables a current-version ledger row claims but the DB lacks.

    2026-12-04: the version row said current while model_catalog_entries was
    missing (a dropped schema, or a ledger copied without its tables), and
    nothing recreated it. The check reads the catalog only, so a healthy
    database gets no DDL and no lock; a gap gets the current-version DDL,
    which is all CREATE ... IF NOT EXISTS / COMMENT and touches no rows.

    Limits: only tables are restored. Foreign keys that a ``DROP ... CASCADE``
    removed from the surviving child tables stay dropped (their CREATE TABLE
    IF NOT EXISTS is a no-op), and a ledger *behind* the code with tables
    missing still fails in the forward steps; both need a manual repair.
    """
    cur.execute(
        "SELECT name FROM unnest(%s::text[]) AS name WHERE to_regclass(name) IS NULL",
        (list(MODEL_REGISTRY_TABLES),),
    )
    missing = [row[0] for row in cur.fetchall()]
    if not missing:
        return
    logger.warning(
        "Model registry schema version is current but tables are missing (%s); "
        "creating them",
        ", ".join(missing),
    )
    _create_tables(cur)
    conn.commit()


def _create_tables(cur: psycopg2.extensions.cursor) -> None:
    """Create all model registry tables."""
    # Create main table (without inline partial unique constraints)
    # PostgreSQL doesn't support WHERE in table-level constraints
    create_table_sql = """
    CREATE TABLE IF NOT EXISTS model_catalog_entries (
        model_id VARCHAR(64) PRIMARY KEY,
        name VARCHAR(256) NOT NULL,
        scope VARCHAR(32) NOT NULL CHECK (scope IN ('system', 'project', 'user')),
        owner_id VARCHAR(128),
        project_id VARCHAR(128),
        storage_ref TEXT NOT NULL,
        model_type VARCHAR(32) NOT NULL CHECK (model_type IN ('llm', 'embedding', 'vision', 'reranker', 'ocr', 'vlm', 'science')),
        huggingface_id VARCHAR(256),
        description TEXT,
        serving_profile JSONB DEFAULT '{}',
        status VARCHAR(32) DEFAULT 'available' CHECK (status IN ('staging', 'available', 'deprecated')),

        -- Added in schema version 2 (U-806, U-807)
        model_ref_json JSONB DEFAULT NULL,
        execution_authority_default VARCHAR(32) DEFAULT 'compose'
            CHECK (execution_authority_default IN ('slurm', 'k8s', 'compose')),

        -- Added in schema version 4
        capabilities JSONB DEFAULT '{}',

        -- Added in schema version 6
        runtime_config JSONB DEFAULT '{}',

        -- Added in schema version 11
        script JSONB DEFAULT NULL,

        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    );
    """
    cur.execute(create_table_sql)

    # Add comments
    cur.execute(
        "COMMENT ON TABLE model_catalog_entries IS "
        "'Model registry - metadata + ACL for model weights'"
    )
    cur.execute(
        "COMMENT ON COLUMN model_catalog_entries.model_ref_json IS "
        "'ModelRef abstraction (U-806): filesystem_path, pvc_ref, s3_ref, hf_repo_ref'"
    )
    cur.execute(
        "COMMENT ON COLUMN model_catalog_entries.execution_authority_default IS "
        "'Default execution authority for this model (U-807)'"
    )
    cur.execute(
        "COMMENT ON COLUMN model_catalog_entries.runtime_config IS "
        "'Authoritative runtime configuration (parser, kv-cache, eager mode, etc.). "
        "Replaces serve.slurm bash derivations.'"
    )
    cur.execute(COMMENT_ON_SCRIPT)

    # Create indexes
    cur.execute(CREATE_INDEXES)

    # Create model_policies table (U-805)
    cur.execute(CREATE_MODEL_POLICIES_TABLE)

    # Create model_releases table (U-802)
    cur.execute(CREATE_MODEL_RELEASES_TABLE)

    # Create model_artifacts table (U-806)
    cur.execute(CREATE_MODEL_ARTIFACTS_TABLE)

    # Create model_certifications table (schema v7)
    cur.execute(CREATE_MODEL_CERTIFICATIONS_TABLE)


def _migrate_schema(
    cur: psycopg2.extensions.cursor,
    from_version: int,
    to_version: int,
) -> None:
    """
    Run schema migrations from one version to another.

    Migrations are cumulative - each version builds on the previous.
    """
    if from_version < 2:
        # Version 2: Add model_policies table, model_ref_json, execution_authority_default
        logger.info("Running migration to version 2")

        # Add model_ref_json column (U-806)
        cur.execute("""
            ALTER TABLE model_catalog_entries
            ADD COLUMN IF NOT EXISTS model_ref_json JSONB DEFAULT NULL
        """)
        cur.execute(
            "COMMENT ON COLUMN model_catalog_entries.model_ref_json IS "
            "'ModelRef abstraction (U-806): filesystem_path, pvc_ref, s3_ref, hf_repo_ref'"
        )

        # Add execution_authority_default column (U-807)
        cur.execute("""
            ALTER TABLE model_catalog_entries
            ADD COLUMN IF NOT EXISTS execution_authority_default VARCHAR(32) DEFAULT 'compose'
        """)
        cur.execute("""
            ALTER TABLE model_catalog_entries
            ADD CONSTRAINT check_exec_authority
            CHECK (execution_authority_default IN ('slurm', 'k8s', 'compose'))
        """)
        cur.execute(
            "COMMENT ON COLUMN model_catalog_entries.execution_authority_default IS "
            "'Default execution authority for this model (U-807)'"
        )

        # Create model_policies table (U-805)
        cur.execute(CREATE_MODEL_POLICIES_TABLE)

        logger.info("Migration to version 2 complete")

    if from_version < 3:
        # Version 3: Add model_releases table (U-802), model_artifacts table (U-806)
        logger.info("Running migration to version 3")

        # Create model_releases table (U-802)
        cur.execute(CREATE_MODEL_RELEASES_TABLE)

        # Create model_artifacts table (U-806)
        cur.execute(CREATE_MODEL_ARTIFACTS_TABLE)

        logger.info("Migration to version 3 complete")

    if from_version < 4:
        # Version 4: Add capabilities JSONB column for model feature metadata
        logger.info("Running migration to version 4")

        cur.execute("""
            ALTER TABLE model_catalog_entries
            ADD COLUMN IF NOT EXISTS capabilities JSONB DEFAULT '{}'
        """)
        cur.execute(
            "COMMENT ON COLUMN model_catalog_entries.capabilities IS "
            "'Model capability metadata (tool calling, vision, structured output, etc.)'"
        )

        logger.info("Migration to version 4 complete")

    if from_version < 5:
        # Version 5: Allow durable catalog entries for vision endpoints.
        logger.info("Running migration to version 5")

        cur.execute("""
            ALTER TABLE model_catalog_entries
            DROP CONSTRAINT IF EXISTS model_catalog_entries_model_type_check
        """)
        cur.execute("""
            ALTER TABLE model_catalog_entries
            ADD CONSTRAINT model_catalog_entries_model_type_check
            CHECK (model_type IN ('llm', 'embedding', 'vision'))
        """)
        cur.execute(
            "COMMENT ON COLUMN model_catalog_entries.model_type IS "
            "'Model type: llm (vLLM), embedding (SentenceTransformers), or vision (BentoML vision)'"
        )

        logger.info("Migration to version 5 complete")

    if from_version < 6:
        # Version 6: Add runtime_config JSONB for authoritative runtime config.
        # Moves serve.slurm bash derivations into the registry so
        # DeploymentSpec can be generated without model-name pattern matching.
        logger.info("Running migration to version 6")

        cur.execute("""
            ALTER TABLE model_catalog_entries
            ADD COLUMN IF NOT EXISTS runtime_config JSONB DEFAULT '{}'
        """)
        cur.execute(
            "COMMENT ON COLUMN model_catalog_entries.runtime_config IS "
            "'Authoritative runtime configuration (parser, kv-cache, eager mode, etc.). "
            "Replaces serve.slurm bash derivations.'"
        )

        logger.info("Migration to version 6 complete")

    if from_version < 7:
        # Version 7: Add model_certifications table for certification workflow.
        # Binds CertificationResults to specific LauncherStack versions.
        logger.info("Running migration to version 7")

        cur.execute(CREATE_MODEL_CERTIFICATIONS_TABLE)

        logger.info("Migration to version 7 complete")

    if from_version < 8:
        logger.info("Running migration to version 8")
        cur.execute("""
            ALTER TABLE model_releases
            ADD COLUMN IF NOT EXISTS status VARCHAR(32) NOT NULL DEFAULT 'released'
        """)
        cur.execute("DROP INDEX IF EXISTS idx_releases_latest")
        cur.execute("""
            WITH ranked AS (
                SELECT release_id,
                       ROW_NUMBER() OVER (
                           PARTITION BY model_id
                           ORDER BY published_at DESC NULLS LAST, created_at DESC
                       ) AS rank
                FROM model_releases
                WHERE is_latest = TRUE
            )
            UPDATE model_releases AS release
            SET is_latest = FALSE
            FROM ranked
            WHERE release.release_id = ranked.release_id AND ranked.rank > 1
        """)
        cur.execute("""
            CREATE UNIQUE INDEX idx_releases_latest
            ON model_releases(model_id) WHERE is_latest = TRUE
        """)
        logger.info("Migration to version 8 complete")

    _migrate_from_v8(cur, from_version)


def _migrate_from_v8(cur: psycopg2.extensions.cursor, from_version: int) -> None:
    """Forward steps after version 8 (kept apart for the McCabe gate)."""
    if from_version < 9:
        _migrate_to_v9(cur)
    if from_version < 10:
        _migrate_to_v10(cur)
    if from_version < 11:
        _migrate_to_v11(cur)
    if from_version < 12:
        logger.info("Running migration to version 12")
        cur.execute("""
            ALTER TABLE model_certifications
            ADD COLUMN IF NOT EXISTS expires_at TIMESTAMPTZ
        """)
        logger.info("Migration to version 12 complete")


def _migrate_to_v11(cur: psycopg2.extensions.cursor) -> None:
    """Version 11 (2026-12-18): the ``science`` type and its ``script`` block.

    Additive: one nullable column and one more allowed type. No row changes.
    """
    logger.info("Running migration to version 11")
    cur.execute("""
        ALTER TABLE model_catalog_entries
        DROP CONSTRAINT IF EXISTS model_catalog_entries_model_type_check
    """)
    cur.execute("""
        ALTER TABLE model_catalog_entries
        ADD CONSTRAINT model_catalog_entries_model_type_check
        CHECK (model_type IN ('llm', 'embedding', 'vision', 'reranker', 'ocr', 'vlm', 'science'))
    """)
    cur.execute("""
        ALTER TABLE model_catalog_entries
        ADD COLUMN IF NOT EXISTS script JSONB DEFAULT NULL
    """)
    cur.execute(COMMENT_ON_SCRIPT)
    logger.info("Migration to version 11 complete")


def _migrate_to_v10(cur: psycopg2.extensions.cursor) -> None:
    """Version 10 (2026-12-04): give model_artifacts' type index its own name.

    ``idx_artifacts_type`` named both this index and the artifact registry's
    ``artifacts(artifact_type)`` index. Where the model registry ran first
    (server boot before the numbered migrations) it holds the name and
    artifacts has no type index; move it back to artifacts in that case.
    """
    logger.info("Running migration to version 10")
    cur.execute(
        "SELECT tablename FROM pg_indexes "
        "WHERE schemaname = current_schema() AND indexname = 'idx_artifacts_type'"
    )
    row = cur.fetchone()
    if row is not None and row[0] == "model_artifacts":
        _return_artifacts_type_index(cur)
    cur.execute(
        "CREATE INDEX IF NOT EXISTS idx_model_artifacts_type "
        "ON model_artifacts(artifact_type)"
    )
    logger.info("Migration to version 10 complete")


def _return_artifacts_type_index(cur: psycopg2.extensions.cursor) -> None:
    """Drop the misplaced name and recreate it on artifacts, if that exists."""
    cur.execute("DROP INDEX IF EXISTS idx_artifacts_type")
    cur.execute("SELECT to_regclass('artifacts')")
    if cur.fetchone()[0] is not None:
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_artifacts_type ON artifacts (artifact_type)"
        )


def _migrate_to_v9(cur: psycopg2.extensions.cursor) -> None:
    """Version 9 (2026-11-02): model types ``reranker``, ``ocr`` and ``vlm``."""
    logger.info("Running migration to version 9")
    cur.execute("""
        ALTER TABLE model_catalog_entries
        DROP CONSTRAINT IF EXISTS model_catalog_entries_model_type_check
    """)
    cur.execute("""
        ALTER TABLE model_catalog_entries
        ADD CONSTRAINT model_catalog_entries_model_type_check
        CHECK (model_type IN ('llm', 'embedding', 'vision', 'reranker', 'ocr', 'vlm'))
    """)
    logger.info("Migration to version 9 complete")


def drop_schema(conn: psycopg2.extensions.connection) -> None:
    """
    Drop all model registry tables. USE WITH CAUTION.

    This is primarily for testing purposes.
    """
    with conn.cursor() as cur:
        cur.execute("DROP TABLE IF EXISTS model_artifacts CASCADE")
        cur.execute("DROP TABLE IF EXISTS model_releases CASCADE")
        cur.execute("DROP TABLE IF EXISTS model_policies CASCADE")
        cur.execute("DROP TABLE IF EXISTS model_catalog_entries CASCADE")
        cur.execute("DROP TABLE IF EXISTS model_registry_schema_version CASCADE")
        conn.commit()
    logger.warning("Model registry schema dropped")
