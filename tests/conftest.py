"""
Pytest configuration and fixtures for UMRS tests.
"""

import atexit
import os
import re
import shutil
import sys
import tempfile
from collections.abc import Generator
from pathlib import Path

import pytest

# Hermetic HOME (hardening plan H-3.6, 2026-10-18). Several umrs defaults are
# home-relative and some resolve at import time: the SLURM job-info/output dir
# (~/.config/umrs/tmp), the model catalog (~/.config/umrs/model_catalog.json),
# AuthConfig's data_dir (~/.local/share/umrs). Every local run used to write
# the developer's real ~/.config/umrs (and failed under a read-only HOME). The
# session gets a scratch HOME and XDG base dirs before any umrs module is
# imported; tests that need a specific home still monkeypatch HOME themselves.
# XDG_RUNTIME_DIR is left alone (rootless podman sockets live there). The
# opt-in live podman lane (UMRS_STEP_PODMAN_TESTS=1) therefore sees an empty
# podman store: point CONTAINERS_STORAGE_CONF at your own storage.conf there.
TEST_HOME = tempfile.mkdtemp(prefix="umrs-tests-home-")
os.environ["HOME"] = TEST_HOME
for _xdg_var, _xdg_sub in (
    ("XDG_CONFIG_HOME", ".config"),
    ("XDG_DATA_HOME", ".local/share"),
    ("XDG_CACHE_HOME", ".cache"),
    ("XDG_STATE_HOME", ".local/state"),
):
    os.environ[_xdg_var] = os.path.join(TEST_HOME, _xdg_sub)
# Inherited overrides would route the same writes outside the scratch home.
for _path_var in ("UMRS_CONFIG", "RIVAULT_OUTPUT_DIR", "SLURM_JOB_INFO_DIR"):
    os.environ.pop(_path_var, None)
# ADR-112 B1: transport keys live under UMRS_TRANSPORT_KEY_DIR (default
# /var/lib/umrs/transport-keys). The account cascade's site-account leg
# removes key files, so the suite never points it at a real key directory.
os.environ["UMRS_TRANSPORT_KEY_DIR"] = os.path.join(TEST_HOME, "transport-keys")
atexit.register(shutil.rmtree, TEST_HOME, True)

# Belt-and-braces: the ADR-026 sat_kg import hook already detects pytest via
# sys.modules; keep the env flag for embedded/interpreter runners.
os.environ.setdefault("UMRS_SAT_KG_QUIET", "1")

# Auth mode (audit B12): the UMRS DEFAULT is strict — an unconfigured process
# must not run wide open. The test suite, however, was written against the
# historic mvp default (anonymous TestClient requests, unsigned verified
# headers), so tests run under an explicitly declared mvp baseline; strict-
# mode cases opt in per-test via monkeypatch.setenv("UMRS_AUTH_MODE", "strict").
os.environ.setdefault("UMRS_AUTH_MODE", "mvp")

# RS-0 S-2 (2026-10-22): the admin CLI mirrors account writes into the site
# database and runs the account cascade there, and the HTTP sidecar starts the
# account standing sweep. Under a CI-shaped Postgres env both would touch the
# shared test database from tests that never asked for it (a users row or a
# revoked lease leaking into later tests). Off by default here; the cascade
# tests opt in per test.
os.environ.setdefault("UMRS_ADMIN_CLI_DB", "off")
os.environ.setdefault("UMRS_ACCOUNT_SWEEP_ENABLED", "false")
os.environ.setdefault("UMRS_LEDGER_SWEEP_ENABLED", "false")

# Knowledge-export output root (2026-09-16 dust policy): the export backend's
# env fallback is Path(cwd)/.kb_exports — under pytest that is the checked-out
# umrs/ tree, so every full run re-dirtied a tracked fixture
# (.kb_exports/test-project/manifest.json, 14 mtime rewrites in two days).
# Tests get one per-process scratch dir instead; production keeps the
# operator-controlled default.
if "UMRS_KB_EXPORT_DIR" not in os.environ:
    os.environ["UMRS_KB_EXPORT_DIR"] = (
        f"{os.environ.get('TMPDIR', '/tmp')}/umrs-test-kb-exports/{os.getpid()}"
    )
    # Ours, so ours to remove (it used to stay behind, one per process).
    atexit.register(shutil.rmtree, os.environ["UMRS_KB_EXPORT_DIR"], True)

# Per-worker database under pytest-xdist (2026-11-03). About 30 test files
# TRUNCATE or DELETE in the CI test database, so parallel workers sharing it
# would race. Each xdist worker clones the migrated database once
# (CREATE DATABASE ... TEMPLATE) and points POSTGRES_DB at its clone: every
# DSN in src and tests derives from POSTGRES_DB. No-op without xdist, without
# a CI-shaped POSTGRES_* env, or when that server is unreachable.
_CLONE_RETRIES = 60


def _create_clone(cur, clone: str, template: str) -> None:
    """CREATE DATABASE clone TEMPLATE template, waiting out a busy template."""
    import time

    from psycopg2 import errors, sql

    statement = sql.SQL("CREATE DATABASE {} TEMPLATE {}").format(
        sql.Identifier(clone), sql.Identifier(template)
    )
    for attempt in range(_CLONE_RETRIES):
        try:
            cur.execute(statement)
            return
        except errors.ObjectInUse:  # another worker is cloning the same template
            if attempt == _CLONE_RETRIES - 1:
                raise
            time.sleep(0.5)


def _clone_database_for_xdist_worker() -> None:
    worker = os.environ.get("PYTEST_XDIST_WORKER", "")
    template = os.environ.get("POSTGRES_DB", "")
    if not worker or not template or not os.environ.get("POSTGRES_HOST"):
        return
    import psycopg2
    from psycopg2 import sql

    try:
        conn = psycopg2.connect(
            host=os.environ["POSTGRES_HOST"],
            port=os.environ.get("POSTGRES_PORT", "5432"),
            user=os.environ.get("POSTGRES_USER", "postgres"),
            password=os.environ.get("POSTGRES_PASSWORD", ""),
            dbname="postgres",
            connect_timeout=5,
        )
    except psycopg2.OperationalError:
        return  # no server: the DB tests skip or fail as in a serial run
    clone = f"{template}_{worker}"
    conn.autocommit = True
    try:
        with conn.cursor() as cur:
            drop = sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)")
            cur.execute(drop.format(sql.Identifier(clone)))
            _create_clone(cur, clone, template)
    finally:
        conn.close()
    os.environ["POSTGRES_DB"] = clone
    for name in ("UMRS_TEST_DB_URL", "UMRS_PROJECT_STORAGE_IT_PG_URI"):
        _point_url_at_clone(name, template, clone)


def _point_url_at_clone(name: str, template: str, clone: str) -> None:
    """Re-point a DSN env var that names the template database at the clone.

    The integration tests read these (U4: hosted CI sets them to the migrated
    template); otherwise they bypass the clone and hold the template open,
    which blocks the other workers' ``CREATE DATABASE ... TEMPLATE``.
    """
    from urllib.parse import urlsplit, urlunsplit

    url = os.environ.get(name, "")
    parts = urlsplit(url)
    if parts.path.lstrip("/") == template:
        os.environ[name] = urlunsplit(parts._replace(path=f"/{clone}"))


_clone_database_for_xdist_worker()

# Demo/onboarding files that wrap argparse at module scope: collecting them
# at test time makes pytest's argument parser abort with SystemExit — see the
# `usage: __main__.py [-h] [-c CONFIG]` INTERNALERROR in full-suite runs.


# U4 (ADR-117 §7.2): UMRS-org's CI jobs run without some R4-side modules:
# the core job without any of them, the extension job (U4-e) with umrs-r4 and
# r4-contracts but without the r4 client and r4-mcp. A test file that imports
# a module absent here is not collected (nor, transitively, the test files
# importing it); the header names the modules and the count. In r4 CI every
# one is importable (its pytest pythonpath adds r4/src and mcp-servers/src),
# so nothing is left out there. Coarse on purpose: a file that mixes core and
# extension cases drops its core cases until it is split (U4 follow-up).
_R4_SIDE_MODULES = ("umrs_r4", "r4_contracts", "r4_mcp", "r4")


_SIBLING_IMPORT = re.compile(r"^\s*from\s+(?:tests\.)?(test_\w+)\s+import\b", re.M)


def _absent_r4_side_modules() -> tuple[str, ...]:
    import importlib.util

    return tuple(m for m in _R4_SIDE_MODULES if importlib.util.find_spec(m) is None)


def _extension_importers(texts: dict[Path, str], absent: tuple[str, ...]) -> set[Path]:
    """Test files importing one of ``absent``, plus (transitively) the test
    files that import one of those sibling test modules."""
    pattern = re.compile(rf"^\s*(?:from|import)\s+(?:{'|'.join(absent)})\b", re.M)
    ignored = {path for path, text in texts.items() if pattern.search(text)}
    while True:
        names = {path.stem for path in ignored}
        more = {
            path
            for path, text in texts.items()
            if path not in ignored and names & set(_SIBLING_IMPORT.findall(text))
        }
        if not more:
            return ignored
        ignored |= more


def _core_only_ignores(absent: tuple[str, ...]) -> list[str]:
    if not absent:
        return []
    here = Path(__file__).resolve().parent
    texts = {
        path: path.read_text(encoding="utf-8", errors="replace") for path in here.rglob("test_*.py")
    }
    return sorted(str(path.relative_to(here)) for path in _extension_importers(texts, absent))


# U4: these read files of the r4 parent checkout (gateway sidecar, the
# hatch registry, the e2e compose, the parent's HPC runner); a standalone
# umrs checkout (UMRS-org CI) has none. r4 CI still runs them.
_PARENT_TREE_TESTS = (
    "test_h1r_memberships_sign_parity.py",
    "test_mcp_manifest.py",
    "test_mini_rivault_definition.py",
    "test_mini_rivault_egress.py",
    "test_otel_boot.py",
    "test_presigned_ttl_edges.py",
    "test_sidecar_sign_parity.py",
    "test_slurm_orchestration_authority.py",
    "test_ttl_clamp.py",
)


def _parent_tree_ignores() -> list[str]:
    parent = Path(__file__).resolve().parents[2]
    return [] if (parent / "gateway").is_dir() else list(_PARENT_TREE_TESTS)


_ABSENT = _absent_r4_side_modules()
_CORE_ONLY = _core_only_ignores(_ABSENT)
_PARENT_ONLY = _parent_tree_ignores()
collect_ignore = _CORE_ONLY + _PARENT_ONLY


def pytest_report_header(config):
    parts = []
    if _CORE_ONLY:
        absent = ", ".join(_ABSENT)
        parts.append(f"without {absent}: {len(_CORE_ONLY)} test files not collected")
    if _PARENT_ONLY:
        parts.append(f"standalone checkout: {len(_PARENT_ONLY)} r4-parent test files not collected")
    return "; ".join(parts) or None


def pytest_addoption(parser):
    """Add command-line options for integration tests."""
    parser.addoption(
        "--db-url",
        action="store",
        default=None,
        help="PostgreSQL URL for integration tests (e.g., postgresql://user:pass@host:5432/db)",
    )


def pytest_configure(config):
    """Register custom markers."""
    config.addinivalue_line(
        "markers",
        "integration: mark test as integration test (requires database)",
    )


def pytest_collection_modifyitems(config, items):
    """Skip integration tests if no database URL is provided."""
    db_url = config.getoption("--db-url") or os.environ.get("UMRS_TEST_DB_URL")

    if db_url:
        # Database URL provided, don't skip integration tests
        return

    skip_integration = pytest.mark.skip(
        reason="Need --db-url or UMRS_TEST_DB_URL env var for integration tests"
    )

    for item in items:
        if "integration" in item.keywords:
            item.add_marker(skip_integration)


@pytest.fixture(autouse=True)
def _restore_environ_between_tests() -> Generator:
    """Re-apply the pre-test environment after every test.

    Some production paths (e.g. site_config ``inject_env``) write straight
    into ``os.environ`` outside monkeypatch control. Left unrestored, a
    leaked ``DB_HOST``/``DATABASE_URL`` silently flips auto-mode store
    factories onto the PG backend for every later test in the worker
    (observed: dashboard + knowledge suites failing only when run after
    test_rag_service_llm_resolution). Snapshot/restore per test.
    """
    snapshot = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(snapshot)


@pytest.fixture(autouse=True)
def _scratch_tempdir_per_test(tmp_path_factory, monkeypatch) -> Generator:
    """Every ``tempfile.*`` dir a test creates lands in a per-test scratch dir
    that is removed after the test (2026-11-23).

    /tmp (tmpfs, ~1M inodes) ran out of inodes: ~25,000 dirs from this
    suite (venue-route-*, venue-rail-*, plan-venue-*, slurm-step-*, ...)
    because tests called ``tempfile.mkdtemp`` without cleanup, and the step
    executors under test keep their ``slurm-step-*`` workdir on
    ``keep_workdir=True`` or an unknown sbatch outcome (deliberate in
    production). The scratch dir is short (``/tmp/umrs-t-XXXX``) so unix
    socket paths under it stay within the 108-byte limit. pytest's own base
    temp is resolved first, so ``tmp_path`` never lands in the scratch dir.
    Child processes still see the real TMPDIR. A dir something recreated
    after teardown (a full run once left one, empty) goes at exit.
    """
    tmp_path_factory.getbasetemp()
    scratch = tempfile.mkdtemp(prefix="umrs-t-")
    atexit.register(shutil.rmtree, scratch, True)
    monkeypatch.setattr(tempfile, "tempdir", scratch)
    yield
    shutil.rmtree(scratch, ignore_errors=True)


# Tables the knowledge premise suites (adapters / blank_project_e2e /
# demo08_operational) read-after-write against. When a knowledge DSN
# resolves (CI self-hosted, or any host with deployment creds), leftover
# rows from previous runs break counts (rehearsal 2026-09-13: 100 != 21).
_KNOWLEDGE_PREMISE_TABLES = (
    "knowledge_node_embeddings",
    "knowledge_edges",
    "knowledge_nodes",
    "sat_knowledge_object_versions",
    "sat_knowledge_tombstones",
    "sat_knowledge_objects",
    "scientific_memory_entries",
    "hypothesis_history",
    "hypotheses",
    "evidence_items",
    "experiment_results",
    "experiments",
)


def truncate_knowledge_premise_tables() -> None:
    """TRUNCATE premise tables when — and only when — a knowledge DSN
    resolves. No-op on hosts without PG (tests then ride in-memory state)."""
    try:
        from umrs.jobs.knowledge_adapters import _resolve_knowledge_dsn

        dsn = _resolve_knowledge_dsn()
        if not dsn:
            return
        import psycopg2

        conn = psycopg2.connect(dsn)
        try:
            with conn.cursor() as cur:
                for table in _KNOWLEDGE_PREMISE_TABLES:
                    cur.execute(f"TRUNCATE TABLE {table} CASCADE")
        finally:
            conn.commit()
            conn.close()
    except Exception:
        pass


@pytest.fixture(autouse=True)
def _reset_skill_store_between_tests() -> Generator:
    """Since H-10.1 (2026-10-18) the sidecar boot wires the skill registry to
    the shared pool (``http_sidecar._init_skill_store``). A test that builds
    the real app with a database configured (the CI Postgres leg) left that
    adapter module-global, and later tests that install an in-memory
    registry with ``set_skill_registry`` read the database instead. Clear it
    after every test; no-op when the module was never imported."""
    yield
    module = sys.modules.get("umrs.api.skills")
    if module is not None:
        module._skill_store = None


@pytest.fixture(autouse=True)
def _in_memory_usage_ledger_per_test() -> Generator:
    """ADR-112 wave D: the HPC usage ledger (``usage_ledger._ledger``) is
    module-global and, unset, resolves to Postgres wherever a database is
    named in the environment. Every test starts with its own in-memory
    ledger (hermetic: no test writes the shared database's ledger by
    accident); the real-PG tests build a ``PgUsageLedger`` explicitly."""
    from umrs.hpc_accounts import usage_ledger

    usage_ledger.set_usage_ledger(usage_ledger.InMemoryUsageLedger())
    yield
    usage_ledger.set_usage_ledger(None)


@pytest.fixture(autouse=True)
def _reset_job_store_between_tests() -> Generator:
    """The jobs API store (``umrs.api.jobs._job_store``) is module-global: a
    test that boots the real app (e.g. test_github_issue_87_features) left it
    set, and a later test's workflow trigger became a durable job that no
    scheduler runs (test_workflow_gate_api timed out whenever xdist put it
    after such a test on the same worker, 2026-11-03). Clear it after every
    test; no-op when the module was never imported."""
    yield
    module = sys.modules.get("umrs.api.jobs")
    if module is not None:
        module._job_store = None


@pytest.fixture(autouse=True)
def _reset_model_store_between_tests() -> Generator:
    """The models API store (``umrs.api.models._model_store``) is
    module-global: a test that boots the real app with a database configured
    left a PooledModelStore set, and ADR-122's caller-aware model lookup in a
    later test read it and failed closed with a 403 when its tables were
    missing (r4-ext suite, 2026-12-04, test_provision_failure_cap). Clear it
    after every test; no-op when the module was never imported."""
    yield
    module = sys.modules.get("umrs.api.models")
    if module is not None:
        module._model_store = None


@pytest.fixture(autouse=True)
def _reset_user_store_pg_lane_between_tests() -> Generator:
    """The user-store PG lane (``user_store._PG_POOL``) is module-global: a
    test that builds the real app with a database configured (the CI Postgres
    leg; the sidecar boot calls ``configure_user_store_pg``) or wires a fake
    pool left it set, and later ``UserStore`` writes went to the shared test
    database. A ``set_disabled("root", True)`` there then made every later
    admin-``root`` test read a disabled account (2026-10-23, #553/#555 CI).
    Clear it after every test; no-op when the module was never imported."""
    yield
    module = sys.modules.get("umrs.admin.user_store")
    if module is not None:
        module._PG_POOL = None
        module._PG_VENUE = ""


@pytest.fixture(autouse=True)
def _reset_knowledge_pool_between_tests() -> Generator:
    """The global knowledge pool is loop-bound at build time; with a
    knowledge DSN configured (self-hosted CI) surviving it kills the next
    test with cross-loop asyncpg errors. Rebuild under each test's loop.
    No-op when no DSN resolves (local runs)."""
    yield
    try:
        from umrs.knowledge.store import reset_knowledge_pool

        reset_knowledge_pool()
    except Exception:
        pass


@pytest.fixture(scope="session")
def db_url(request) -> str:
    """Get database URL from command line or environment."""
    url = request.config.getoption("--db-url") or os.environ.get("UMRS_TEST_DB_URL")
    if not url:
        pytest.skip("No database URL provided")
    return url


@pytest.fixture(scope="function")
def db_connection(db_url) -> Generator:
    """
    Create a database connection for integration tests.

    Yields a psycopg2 connection and rolls back after each test.
    """
    import psycopg2

    conn = psycopg2.connect(db_url)
    conn.autocommit = False

    try:
        yield conn
    finally:
        conn.rollback()
        conn.close()
