"""The migration runner alone builds a complete schema (2026-12-04).

CI builds its database with ``python -m umrs.migrations`` only, and so do
``umrs-server admin migrate`` and every standalone bootstrap. Tables that only
boot-time DDL created (model_registry, audit, governance) did not exist there:
model_catalog_entries was missing, and ADR-122's fail-closed model lookup
answered 403 in the r4-ext suite (UMRS-org/umrs run 47275012015).

Pinned here:

* every table a Python ``CREATE TABLE`` in ``src/`` names exists on a fresh
  database after :func:`apply_migrations`, apart from :data:`NOT_MIGRATED`
  (each entry with its reason; entries must still match the source, so the
  list only shrinks), and so do the core tables the secret broker and the
  research-loop store rely on;
* a model-registry version row that says current no longer hides missing
  tables, and repairing them leaves rows and existing tables untouched;
* no two migration files share a version prefix (the runner keys
  ``schema_migrations`` by the prefix, so the second file would never run).

Added after the 2026-12-04 review of the first cut:

* DDL whose table name is built at run time is listed by file in
  :data:`DYNAMIC_DDL` (with its reason) instead of slipping past the regex;
* no index name is created on two different tables (``idx_artifacts_type``
  was both the artifact registry's and the model registry's, and whichever
  ran first took it, so a fresh database differed from production);
* on a database already current, the runner takes no table lock (it used to
  queue behind an open audit_events writer and block every writer after
  it), leaves the store ledgers untouched, tolerates a store ledger newer
  than the code (a rollback), and does not race a booting server on a fresh
  database.
"""

from __future__ import annotations

import logging
import os
import re
import threading
import uuid
from collections import Counter
from collections.abc import Generator
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
MIGRATIONS_DIR = SRC / "umrs" / "migrations"

# DDL with a literal name followed by a column list, any case, optionally
# ``public.``-qualified: skips prose ("Create table if it doesn't exist") and
# comments ("CREATE TABLE IF NOT EXISTS above is a no-op"). Names built at
# run time are caught by DYNAMIC_CREATE_RE instead.
PY_CREATE_RE = re.compile(
    r"\bCREATE\s+(?:TEMP(?:ORARY)?\s+|UNLOGGED\s+)?TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?"
    r"(?:public\.)?([A-Za-z_][A-Za-z0-9_]*)\s*\(",
    re.IGNORECASE,
)
# A table name filled in at run time ("{schema_name}.chunks", "CREATE TABLE {}",
# "%s"): the runner cannot create these, so each file is a reviewed entry.
DYNAMIC_CREATE_RE = re.compile(
    r"\bCREATE\s+(?:TEMP\w*\s+|UNLOGGED\s+)?TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?[{%]",
    re.IGNORECASE,
)
INDEX_RE = re.compile(
    r"\bCREATE\s+(?:UNIQUE\s+)?INDEX\s+(?:CONCURRENTLY\s+)?(?:IF\s+NOT\s+EXISTS\s+)?"
    r"([A-Za-z_][A-Za-z0-9_]*)\s+ON\s+(?:ONLY\s+)?(?:public\.)?([A-Za-z_][A-Za-z0-9_]*)",
    re.IGNORECASE,
)

# Files whose CREATE TABLE names are built at run time (path under src/).
# MUST NOT grow silently: an entry is a reviewed decision.
DYNAMIC_DDL: dict[str, str] = {
    "umrs/tenants/__init__.py": (
        "per-tenant schema tables ({schema_name}.documents/chunks/entities/"
        "relations/connector_sync), created when a tenant is provisioned"
    ),
    "umrs/server/sql.py": (
        "config-named per-bucket vector table (sql.SQL('CREATE TABLE {}')), "
        "created by the server's create_table for the configured name"
    ),
    "scripts/benchmarks/bench_baremetal_ingest.py": (
        "benchmark scratch tables, never part of a server database"
    ),
}

# Tables created by Python DDL that the runner deliberately does not create.
# MUST NOT grow silently: an entry is a reviewed decision.
NOT_MIGRATED: dict[str, str] = {
    # SQLite, not Postgres: knowledge/run_store.py (research-run store file).
    "runs": "SQLite research-run store (knowledge/run_store.py)",
    "iterations": "SQLite research-run store (knowledge/run_store.py)",
    # Created lazily by the code that uses them, on first use.
    "tasks": "lazily created by core/UMRSTask.py on first task write",
    "plugin_audit_log": "lazily created by plugins/audit.py on first write",
    "plugin_embeddings": "lazily created by plugins/result_writer.py on first write",
    # Boot-time ledger only: mcp_servers / mcp_tools come from migrations
    # 0001/0105/0140, and the boot DDL in mcp/schema.py lags them (no
    # placement / trust_class), so running it ahead of the files is not safe.
    "mcp_schema_version": "ledger of the boot-time mcp/schema.py; its tables are migrated",
    # A session-local probe, gone when its connection closes.
    "umrs_probe": "TEMP table probe in shared/storage/project_storage.py",
}

# Core tables only numbered migrations create (no boot-time DDL backs them).
REQUIRED_CORE_TABLES = (
    "secret_leases",
    "secret_audit",
    "research_loops",
    "research_loop_iterations",
)


def _python_created_tables() -> dict[str, list[str]]:
    """``{table: [file, ...]}`` for every Python ``CREATE TABLE`` in src/."""
    found: dict[str, list[str]] = {}
    for path in sorted(SRC.rglob("*.py")):
        for name in PY_CREATE_RE.findall(path.read_text(encoding="utf-8")):
            found.setdefault(name.lower(), []).append(str(path.relative_to(SRC)))
    return found


def _index_tables() -> dict[str, dict[str, list[str]]]:
    """``{index: {table: [file, ...]}}`` over src/ Python and migration SQL."""
    found: dict[str, dict[str, list[str]]] = {}
    paths = [*sorted(SRC.rglob("*.py")), *sorted(MIGRATIONS_DIR.glob("*.sql"))]
    for path in paths:
        for index, table in INDEX_RE.findall(path.read_text(encoding="utf-8")):
            tables = found.setdefault(index.lower(), {})
            tables.setdefault(table.lower(), []).append(path.name)
    return found


# ── static ─────────────────────────────────────────────────────────────────


def test_no_two_migration_files_share_a_version_prefix() -> None:
    prefixes = Counter(p.name.split("_")[0] for p in MIGRATIONS_DIR.glob("*.sql"))
    duplicated = sorted(prefix for prefix, count in prefixes.items() if count > 1)
    assert not duplicated, f"migration version prefixes used twice: {duplicated}"


def test_every_runtime_named_create_table_is_a_reviewed_entry() -> None:
    dynamic = sorted(
        str(path.relative_to(SRC))
        for path in SRC.rglob("*.py")
        if DYNAMIC_CREATE_RE.search(path.read_text(encoding="utf-8"))
    )
    unlisted = sorted(set(dynamic) - set(DYNAMIC_DDL))
    stale = sorted(set(DYNAMIC_DDL) - set(dynamic))
    assert not unlisted, f"CREATE TABLE with a run-time name, not in DYNAMIC_DDL: {unlisted}"
    assert not stale, f"DYNAMIC_DDL entries with no run-time CREATE TABLE left: {stale}"


def _claim_migration_sql() -> tuple[str, str]:
    path = MIGRATIONS_DIR / "0184_knowledge_claims.sql"
    sql = "\n".join(
        line for line in path.read_text().splitlines() if not line.lstrip().startswith("--")
    )
    table = re.search(
        r"CREATE\s+TABLE\s+IF\s+NOT\s+EXISTS\s+knowledge_claims\s*"
        r"\((?P<body>.*?)^\);",
        sql,
        re.IGNORECASE | re.DOTALL | re.MULTILINE,
    )
    assert table is not None
    return sql, table.group("body")


def _assert_claim_columns(table_sql: str) -> None:
    required_columns = (
        "claim_id",
        "node_id",
        "project_id",
        "graph_id",
        "kind",
        "subject",
        "property",
        "qualifier",
        "value",
        "unit",
        "polarity",
        "statement",
        "stated_at",
        "source_section",
        "source_span",
        "method",
        "lifecycle",
        "superseded_by",
        "revision_of",
        "evidence_refs",
        "created_by",
        "created_at",
        "updated_at",
    )
    assert all(
        re.search(rf"^\s*{column}\s+", table_sql, re.IGNORECASE | re.MULTILINE)
        for column in required_columns
    )
    normalized = " ".join(table_sql.split())
    assert re.search(
        r"lifecycle\s+TEXT\s+NOT\s+NULL.*?CHECK\s*\(\s*lifecycle\s+IN",
        normalized,
        re.IGNORECASE,
    )
    assert all(
        f"'{state}'" in normalized
        for state in ("candidate", "current", "superseded", "retracted")
    )
    assert re.search(r"\bnode_id\s+TEXT\s+NOT\s+NULL\s+UNIQUE\b", table_sql, re.IGNORECASE)
    # Claim-subclass vocabulary belongs to the ontology, including hypothesis.
    assert not re.search(r"\bkind\s+TEXT\s+NOT\s+NULL\s+CHECK\b", table_sql, re.IGNORECASE)


def _assert_claim_indexes(sql: str) -> None:
    normalized = " ".join(sql.split())
    assert re.search(
        r"CREATE\s+UNIQUE\s+INDEX\s+IF\s+NOT\s+EXISTS\s+uq_knowledge_claims_current\s+"
        r"ON\s+knowledge_claims\s*\(\s*graph_id\s*,\s*subject\s*,\s*property\s*,\s*qualifier\s*\)"
        r"\s+WHERE\s+lifecycle\s*=\s*'current'",
        normalized,
        re.IGNORECASE,
    )
    assert (
        "CREATE INDEX IF NOT EXISTS idx_knowledge_claims_current "
        "ON knowledge_claims (graph_id, subject, property, qualifier, stated_at DESC) "
        "WHERE lifecycle = 'current';"
    ) in normalized
    assert (
        "CREATE INDEX IF NOT EXISTS idx_knowledge_claims_project_graph "
        "ON knowledge_claims (project_id, graph_id);"
    ) in normalized
    assert re.search(
        r"CREATE\s+INDEX\s+IF\s+NOT\s+EXISTS\s+idx_knowledge_claims_evidence_refs\s+"
        r"ON\s+knowledge_claims\s+USING\s+GIN\s*\(\s*evidence_refs\s*\)",
        normalized,
        re.IGNORECASE,
    )
    assert all(
        re.search(
            rf"CREATE\s+INDEX\s+IF\s+NOT\s+EXISTS\s+{index}\s+"
            rf"ON\s+knowledge_claims\s*\(\s*{column}\s*\)\s+WHERE\s+{column}\s+IS\s+NOT\s+NULL",
            normalized,
            re.IGNORECASE,
        )
        for index, column in (
            ("idx_knowledge_claims_superseded_by", "superseded_by"),
            ("idx_knowledge_claims_revision_of", "revision_of"),
        )
    )


def _assert_claim_foreign_keys(table_sql: str) -> None:
    normalized = " ".join(table_sql.split())
    foreign_keys = (
        "FOREIGN KEY (project_id) REFERENCES projects(project_id) ON DELETE RESTRICT",
        "FOREIGN KEY (graph_id) REFERENCES knowledge_graphs(graph_id) ON DELETE RESTRICT",
        "FOREIGN KEY (node_id) REFERENCES knowledge_nodes(node_id) ON DELETE RESTRICT",
        "FOREIGN KEY (superseded_by) REFERENCES knowledge_claims(claim_id) ON DELETE RESTRICT",
        "FOREIGN KEY (revision_of) REFERENCES knowledge_claims(claim_id) ON DELETE RESTRICT",
    )
    assert all(key in normalized for key in foreign_keys)
    assert not re.search(r"ON\s+DELETE\s+CASCADE", normalized, re.IGNORECASE)


def test_claim_schema_has_currency_and_evidence_indexes() -> None:
    """ADR-081 D-7 claims retain history and expose their read indexes."""
    sql, table_sql = _claim_migration_sql()
    _assert_claim_columns(table_sql)
    _assert_claim_indexes(sql)
    _assert_claim_foreign_keys(table_sql)


def test_no_index_name_is_created_on_two_tables() -> None:
    shared = {index: tables for index, tables in _index_tables().items() if len(tables) > 1}
    assert not shared, (
        "index names are unique per schema, so with IF NOT EXISTS the second "
        f"table silently gets no index: {shared}"
    )


def test_the_not_migrated_list_names_only_tables_the_source_still_creates() -> None:
    stale = sorted(set(NOT_MIGRATED) - set(_python_created_tables()))
    assert not stale, f"NOT_MIGRATED entries no source creates any more: {stale}"


# ── fresh database ─────────────────────────────────────────────────────────


def _server_url() -> str | None:
    """A DSN for the test server's maintenance database, or None."""
    url = os.environ.get("UMRS_TEST_DB_URL", "")
    if url:
        return urlunsplit(urlsplit(url)._replace(path="/postgres"))
    if not os.environ.get("POSTGRES_HOST"):
        return None
    user = os.environ.get("POSTGRES_USER", "postgres")
    password = os.environ.get("POSTGRES_PASSWORD", "")
    host = os.environ["POSTGRES_HOST"]
    port = os.environ.get("POSTGRES_PORT", "5432")
    return f"postgresql://{user}:{password}@{host}:{port}/postgres"


def _admin(server_url: str, statement: str) -> None:
    import psycopg2

    conn = psycopg2.connect(server_url, connect_timeout=5)
    conn.autocommit = True
    try:
        with conn.cursor() as cur:
            cur.execute(statement)
    finally:
        conn.close()


@pytest.fixture(scope="module")
def fresh_db() -> Generator[str]:
    """A brand-new database built by :func:`apply_migrations` alone."""
    psycopg2 = pytest.importorskip("psycopg2")
    server_url = _server_url()
    if server_url is None:
        pytest.skip("needs UMRS_TEST_DB_URL or a POSTGRES_HOST test server")
    name = f"umrs_completeness_{uuid.uuid4().hex[:12]}"
    _admin(server_url, f'CREATE DATABASE "{name}"')
    url = urlunsplit(urlsplit(server_url)._replace(path=f"/{name}"))
    try:
        from umrs.migrations import apply_migrations

        conn = psycopg2.connect(url)
        try:
            apply_migrations(conn)
        finally:
            conn.close()
        yield url
    finally:
        _admin(server_url, f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')


def _missing(url: str, tables: list[str]) -> list[str]:
    import psycopg2

    conn = psycopg2.connect(url)
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT name FROM unnest(%s::text[]) AS name "
                "WHERE to_regclass(name) IS NULL ORDER BY name",
                (tables,),
            )
            return [row[0] for row in cur.fetchall()]
    finally:
        conn.close()


def test_every_python_created_table_exists_after_the_runner(fresh_db: str) -> None:
    expected = sorted(set(_python_created_tables()) - set(NOT_MIGRATED))
    missing = _missing(fresh_db, expected)
    where = _python_created_tables()
    assert not missing, "the migration runner leaves out: " + ", ".join(
        f"{table} ({', '.join(where[table])})" for table in missing
    )


def test_secret_broker_and_research_loop_tables_exist_after_the_runner(fresh_db: str) -> None:
    assert _missing(fresh_db, list(REQUIRED_CORE_TABLES)) == []


def _query(url: str, statement: str) -> list[tuple]:
    import psycopg2

    conn = psycopg2.connect(url)
    try:
        with conn.cursor() as cur:
            cur.execute(statement)
            rows = cur.fetchall() if cur.description else []
        conn.commit()
        return rows
    finally:
        conn.close()


def _ensure_model_registry(url: str) -> None:
    import psycopg2
    from umrs.model_registry.schema import ensure_schema

    conn = psycopg2.connect(url)
    try:
        ensure_schema(conn)
        conn.commit()
    finally:
        conn.close()


def test_a_current_version_row_no_longer_hides_a_dropped_model_table(fresh_db: str) -> None:
    from umrs.model_registry.schema import MODEL_REGISTRY_SCHEMA_VERSION

    _ensure_model_registry(fresh_db)
    _query(fresh_db, "DROP TABLE model_catalog_entries CASCADE")
    version = _query(fresh_db, "SELECT version FROM model_registry_schema_version")
    assert version == [(MODEL_REGISTRY_SCHEMA_VERSION,)]

    _ensure_model_registry(fresh_db)
    assert _missing(fresh_db, ["model_catalog_entries"]) == []


def test_the_runner_restores_a_dropped_model_table(fresh_db: str) -> None:
    import psycopg2
    from umrs.migrations import apply_migrations

    _query(fresh_db, "DROP TABLE IF EXISTS model_catalog_entries CASCADE")
    conn = psycopg2.connect(fresh_db)
    try:
        assert apply_migrations(conn) == 0
    finally:
        conn.close()
    assert _missing(fresh_db, ["model_catalog_entries"]) == []


def test_rerunning_the_runner_keeps_model_rows_and_tables(fresh_db: str) -> None:
    _query(
        fresh_db,
        "INSERT INTO model_catalog_entries (model_id, name, scope, storage_ref, model_type) "
        "VALUES ('m-keep', 'keep', 'system', '/models/keep', 'llm')",
    )
    oid_sql = "SELECT 'model_catalog_entries'::regclass::oid"
    before = _query(fresh_db, oid_sql)

    import psycopg2
    from umrs.migrations import apply_migrations

    conn = psycopg2.connect(fresh_db)
    try:
        assert apply_migrations(conn) == 0
    finally:
        conn.close()
    assert _query(fresh_db, oid_sql) == before
    rows = _query(fresh_db, "SELECT model_id FROM model_catalog_entries")
    assert rows == [("m-keep",)]


def test_the_artifact_type_index_stays_on_artifacts(fresh_db: str) -> None:
    rows = _query(
        fresh_db,
        "SELECT indexname, tablename FROM pg_indexes WHERE indexname IN "
        "('idx_artifacts_type', 'idx_model_artifacts_type') ORDER BY indexname",
    )
    assert rows == [
        ("idx_artifacts_type", "artifacts"),
        ("idx_model_artifacts_type", "model_artifacts"),
    ]


def test_registry_v10_moves_a_misplaced_artifact_type_index_back(fresh_db: str) -> None:
    """A database whose server booted before the numbered migrations gave the
    shared name to model_artifacts; schema v10 hands it back to artifacts."""
    from umrs.model_registry.schema import MODEL_REGISTRY_SCHEMA_VERSION

    _query(fresh_db, "DROP INDEX idx_model_artifacts_type")
    _query(fresh_db, "DROP INDEX idx_artifacts_type")
    _query(fresh_db, "CREATE INDEX idx_artifacts_type ON model_artifacts(artifact_type)")
    _query(fresh_db, "UPDATE model_registry_schema_version SET version = 9")

    _ensure_model_registry(fresh_db)

    test_the_artifact_type_index_stays_on_artifacts(fresh_db)
    version = _query(fresh_db, "SELECT version FROM model_registry_schema_version")
    assert version == [(MODEL_REGISTRY_SCHEMA_VERSION,)]


def test_registry_v11_adds_the_science_type_and_its_script(fresh_db: str) -> None:
    """From the v10 shape: the old row stays as it is, and the new type and
    its script block are accepted."""
    insert = (
        "INSERT INTO model_catalog_entries (model_id, name, scope, storage_ref, model_type) "
        "VALUES ('{0}', '{0}', 'system', '/models/{0}', '{1}')"
    )
    _query(fresh_db, "ALTER TABLE model_catalog_entries DROP COLUMN script")
    _query(
        fresh_db,
        "ALTER TABLE model_catalog_entries "
        "DROP CONSTRAINT model_catalog_entries_model_type_check, "
        "ADD CONSTRAINT model_catalog_entries_model_type_check "
        "CHECK (model_type IN ('llm', 'embedding', 'vision', 'reranker', 'ocr', 'vlm'))",
    )
    _query(fresh_db, "UPDATE model_registry_schema_version SET version = 10")
    _query(fresh_db, insert.format("m-old", "llm"))

    _ensure_model_registry(fresh_db)

    _query(fresh_db, insert.format("m-new", "science"))
    _query(
        fresh_db,
        "UPDATE model_catalog_entries SET script = '{\"file\": \"run.py\"}' "
        "WHERE model_id = 'm-new'",
    )
    rows = _query(
        fresh_db,
        "SELECT model_id, model_type, script FROM model_catalog_entries "
        "WHERE model_id IN ('m-new', 'm-old') ORDER BY model_id",
    )
    assert rows == [("m-new", "science", {"file": "run.py"}), ("m-old", "llm", None)]


def _migrate(url: str, **connect_kwargs) -> int:
    import psycopg2
    from umrs.migrations import apply_migrations

    conn = psycopg2.connect(url, **connect_kwargs)
    try:
        return apply_migrations(conn)
    finally:
        conn.close()


_OPEN_WRITES = {
    "audit_events": "INSERT INTO audit_events (event_id, ts, event) VALUES (%s, 1, 'x')",
    "resource_ownership": (
        "INSERT INTO resource_ownership (resource_type, resource_id, owner_id) "
        "VALUES ('t', %s, 'o')"
    ),
}


@pytest.mark.parametrize("table", sorted(_OPEN_WRITES))
def test_the_runner_takes_no_lock_on_a_current_store_table(fresh_db: str, table: str) -> None:
    """A front holding an open write on a live table must not stall migrate
    (nor every writer queued behind migrate's SHARE lock)."""
    import psycopg2

    writer = psycopg2.connect(fresh_db)
    try:
        with writer.cursor() as cur:
            cur.execute(_OPEN_WRITES[table], (uuid.uuid4().hex,))
        assert _migrate(fresh_db, options="-c lock_timeout=2000") == 0
    finally:
        writer.rollback()
        writer.close()


def test_the_runner_skips_a_store_ledger_newer_than_the_code(fresh_db: str, caplog) -> None:
    from umrs.api.governance import GOVERNANCE_SCHEMA_VERSION

    bump = "UPDATE governance_schema_version SET version = {}"
    _query(fresh_db, bump.format(GOVERNANCE_SCHEMA_VERSION + 1))
    try:
        with caplog.at_level(logging.WARNING, logger="umrs.migrations"):
            assert _migrate(fresh_db) == 0
        assert any("newer than code" in r.getMessage() for r in caplog.records)
    finally:
        _query(fresh_db, bump.format(GOVERNANCE_SCHEMA_VERSION))


def test_a_current_database_keeps_its_store_ledgers_untouched(fresh_db: str) -> None:
    ledgers = ("audit_schema_version", "governance_schema_version", "model_registry_schema_version")
    sql = " UNION ALL ".join(f"SELECT '{t}', updated_at::text FROM {t}" for t in ledgers)
    before = _query(fresh_db, sql)
    assert _migrate(fresh_db) == 0
    assert _query(fresh_db, sql) == before


def _boot_ensures(url: str, errors: list[str]) -> None:
    import psycopg2
    from umrs.migrations import ensure_boot_time_schemas

    try:
        conn = psycopg2.connect(url)
        try:
            ensure_boot_time_schemas(conn)
        finally:
            conn.close()
    except Exception as exc:  # noqa: BLE001 — collected for the assertion
        errors.append(f"{type(exc).__name__}: {exc}")


@pytest.fixture
def empty_db() -> Generator[str]:
    """A brand-new database with nothing in it."""
    pytest.importorskip("psycopg2")
    server_url = _server_url()
    if server_url is None:
        pytest.skip("needs UMRS_TEST_DB_URL or a POSTGRES_HOST test server")
    name = f"umrs_race_{uuid.uuid4().hex[:12]}"
    _admin(server_url, f'CREATE DATABASE "{name}"')
    try:
        yield urlunsplit(urlsplit(server_url)._replace(path=f"/{name}"))
    finally:
        _admin(server_url, f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')


def test_concurrent_boot_ensures_do_not_race_on_a_fresh_database(empty_db: str) -> None:
    """A server booting while the runner bootstraps used to fail one side
    with UniqueViolation on pg_type (concurrent CREATE TABLE IF NOT EXISTS)."""
    errors: list[str] = []
    workers = [threading.Thread(target=_boot_ensures, args=(empty_db, errors)) for _ in range(4)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=120)
    assert errors == []
