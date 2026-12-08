"""Static contract for the hosted, parent-independent UMRS CI DAG."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"
R4_PIN = "48bdcb16f0f26a9c7228be027c6511ad5d15d487"
TEST_JOBS = ("test-protocol", "test-core", "test-r4-ext")
REQUIRED_JOBS = (
    "changes",
    "lint",
    "imports",
    "test-protocol",
    "source-install",
    "agent-mcp",
    "test-core",
    "test-r4-ext",
    "migrations",
    "image",
    "ci-success",
)


def _load() -> dict:
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def ci() -> dict:
    return _load()


def _steps(ci: dict, job: str) -> list[dict]:
    return list(ci["jobs"][job].get("steps", []))


def _run(ci: dict, job: str) -> str:
    return "\n".join(str(step.get("run") or "") for step in _steps(ci, job))


def _needs(ci: dict, job: str) -> set[str]:
    value = ci["jobs"][job].get("needs") or []
    return {value} if isinstance(value, str) else set(value)


def _junit_uploads(ci: dict, job: str) -> list[dict]:
    return [
        step
        for step in _steps(ci, job)
        if "actions/upload-artifact@" in str(step.get("uses") or "")
        and "junit" in str(step.get("with", {}).get("name", "")).lower()
    ]


def test_workflow_has_exact_jobs_and_coherent_acceptance_chain(ci) -> None:
    assert set(ci["jobs"]) == set(REQUIRED_JOBS)
    assert _needs(ci, "lint") == {"changes"}
    assert _needs(ci, "imports") == {"changes"}
    assert _needs(ci, "test-protocol") == {"lint", "imports"}
    assert (_needs(ci, "source-install"), _needs(ci, "agent-mcp")) == (
        {"lint", "imports", "test-protocol"},
        {"lint", "imports", "test-protocol"},
    )
    for job in ("test-core", "test-r4-ext", "migrations"):
        assert _needs(ci, job) == {"source-install"}
    assert _needs(ci, "image") == {"test-core", "test-r4-ext", "migrations"}


def test_workflow_is_hosted_read_only_without_soft_failures(ci) -> None:
    assert ci["permissions"] == {"contents": "read"}
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "secrets." not in text
    assert "self-hosted" not in re.sub(r"#.*", "", text)
    for name, job in ci["jobs"].items():
        assert job["runs-on"] == "ubuntu-latest", name
        assert not job.get("continue-on-error"), name
        for step in job.get("steps", []):
            assert not step.get("continue-on-error"), (name, step.get("name"))


def test_ci_success_requires_exact_success_from_every_previous_job(ci) -> None:
    assert _needs(ci, "ci-success") == set(REQUIRED_JOBS[:-1])
    assert ci["jobs"]["ci-success"]["if"] == "always()"
    script = _run(ci, "ci-success")
    for name in REQUIRED_JOBS[:-1]:
        assert f"needs.{name}.result" in script
        assert re.search(rf"needs\.{name}\.result.*= success", script)


def test_changes_records_a_real_checkout_diff(ci) -> None:
    checkout = next(
        step for step in _steps(ci, "changes") if "actions/checkout@" in str(step.get("uses"))
    )
    assert checkout["with"]["fetch-depth"] == 0
    assert "git diff" in _run(ci, "changes")
    assert set(ci["jobs"]["changes"]["outputs"]) == {"paths", "count"}


def test_lint_ratchets_cover_core_extension_and_remedial_tools(ci) -> None:
    lint = _run(ci, "lint")
    assert "ruff==0.16.6" in lint
    for tool in ("lint_baseline.py", "complexity_baseline.py"):
        assert f"ratchets/{tool} check" in lint
        assert "packages tools/check_r4_free_install.py" in lint
        assert "tools/tests docker" in lint
    assert "tools/tests" in lint


def test_protocol_job_installs_ruff_for_its_zero_skip_gate(ci) -> None:
    protocol = _run(ci, "test-protocol")
    assert "ruff==0.16.6" in protocol
    assert "junit-protocol.xml" in protocol


def test_import_linter_and_ast_fence_run_current_contracts(ci) -> None:
    imports = _run(ci, "imports")
    assert "import-linter==2.16" in imports
    assert "lint-imports --no-cache" in imports
    assert "source_tree_problems" in imports
    assert "protocol/src" in imports


@pytest.mark.parametrize(
    "command",
    [
        "python tools/check_r4_free_install.py client",
        "python tools/check_r4_free_install.py server",
        "bash scripts/check_source_install.sh",
    ],
)
def test_both_source_install_proofs_remain(ci, command) -> None:
    assert command in _run(ci, "source-install")


def test_full_server_test_dependencies_use_production_native_locks(ci) -> None:
    for job in ("test-core", "test-r4-ext"):
        script = _run(ci, job)
        assert "download.pytorch.org/whl/cpu" in script
        assert "docker/server-image/torch-cpu.lock.txt" in script
        assert "docker/server-image/requirements-cpu.lock.txt" in script
        assert "--no-deps -e protocol -e src" in script
        for package in ("pytest-xdist", "kubernetes", "shellcheck-py", "ruff"):
            assert package in script, (job, package)
        assert "pip check" in script


def test_core_and_extension_have_real_pg_and_seaweed_environment(ci) -> None:
    for job in ("test-core", "test-r4-ext"):
        body = ci["jobs"][job]
        assert body["services"]["postgres"]["image"] == "pgvector/pgvector:pg15"
        script = _run(ci, job)
        assert "chrislusf/seaweedfs:4.47" in script
        assert "-volume.max=1000" in script
        env = body["env"]
        for name in (
            "UMRS_TEST_DB_URL",
            "DATABASE_URL",
            "POSTGRES_HOST",
            "POSTGRES_PORT",
            "POSTGRES_USER",
            "POSTGRES_PASSWORD",
            "POSTGRES_DB",
            "S3_ENDPOINT_URL",
            "S3_IAM_ENDPOINT_URL",
            "S3_ACCESS_KEY",
            "S3_SECRET_KEY",
            "UMRS_S3_CONFORMANCE_ENDPOINT",
            "UMRS_S3_CONFORMANCE_IAM_ENDPOINT",
            "UMRS_S3_CONFORMANCE_ACCESS_KEY",
            "UMRS_S3_CONFORMANCE_SECRET_KEY",
            "UMRS_S3_CONFORMANCE_BUCKET",
            "UMRS_TEST_S3_ENDPOINT",
            "UMRS_TEST_S3_ACCESS_KEY",
            "UMRS_TEST_S3_SECRET_KEY",
            "UMRS_PROJECT_STORAGE_IT_S3_URL",
            "UMRS_PROJECT_STORAGE_IT_PG_URI",
            "TMPDIR",
        ):
            assert env.get(name), (job, name)
        for name in ("UMRS_TEST_DB_URL", "DATABASE_URL", "UMRS_PROJECT_STORAGE_IT_PG_URI"):
            assert env[name].endswith("/umrs_test")


def test_migrations_precede_each_suite_and_grow_from_the_current_inventory(ci) -> None:
    for job in ("test-core", "test-r4-ext", "migrations"):
        script = _run(ci, job)
        assert "python -m umrs.migrations" in script
        assert "Applied 0 migration(s)" in script
        assert "check_migration_inventory.py" in script
        assert '"$expected" -ge 125' in script
        assert "Applied 109" not in script
        if job != "migrations":
            assert script.index("python -m umrs.migrations") < script.index("python -m pytest")


def test_core_is_complete_parallel_and_never_installs_r4(ci) -> None:
    script = _run(ci, "test-core")
    assert "python -m pytest tests/" in script
    assert "-n 4" in script
    assert "--ignore" not in script
    assert "test_rag_pipeline" in str(ci["jobs"]["test-core"])
    assert "R-CCS-HPBD" not in script
    assert "r4-contracts @" not in script
    assert "r4-mcp @" not in script


def test_core_no_r4_evidence_checks_metadata_and_import_roots(ci) -> None:
    script = _run(ci, "test-core")
    assert "PackageNotFoundError" in script
    assert "find_spec" in script


@pytest.mark.parametrize("name", ["r4", "r4-contracts", "r4-mcp", "umrs-r4"])
def test_core_negative_distribution_evidence_names_every_r4_artifact(ci, name) -> None:
    # These names occur in the negative distribution/import-root assertion,
    # never in a core installation command.
    assert name in _run(ci, "test-core")


def test_extension_uses_current_local_package_and_only_pinned_public_packages(ci) -> None:
    assert ci["env"]["R4_PUBLIC_REF"] == R4_PIN
    script = _run(ci, "test-r4-ext")
    assert "R-CCS-HPBD/r4@${R4_PUBLIC_REF}#subdirectory=r4-contracts" in script
    assert "R-CCS-HPBD/r4@${R4_PUBLIC_REF}#subdirectory=mcp-servers" in script
    assert 'pip install --no-deps -e "packages/umrs-r4[mcp]"' in script
    assert "refs/tags/v0.3.0" in script
    assert "63607f1f" not in script
    assert "r4/src" not in script
    assert "git clone" not in script


def test_extension_suite_runs_local_tests_through_the_enabled_entry_point(ci) -> None:
    script = _run(ci, "test-r4-ext")
    assert "PYTHONPATH=tests:packages/umrs-r4/tests" in script
    assert "python -m pytest packages/umrs-r4/tests" in script
    assert "UMRS_EXTENSIONS=r4" in script


@pytest.mark.parametrize(
    "evidence",
    ["host_session_factories", "frontend_session", "traces", "r4_mcp", "direct_url.json"],
)
def test_extension_registration_evidence_is_explicit(ci, evidence) -> None:
    assert evidence in _run(ci, "test-r4-ext")


@pytest.mark.parametrize("job", TEST_JOBS)
def test_each_test_job_has_separate_junit_and_strict_skip_gate(ci, job) -> None:
    uploads = _junit_uploads(ci, job)
    assert len(uploads) == 1
    assert uploads[0].get("if") == "always()"
    assert uploads[0]["with"]["if-no-files-found"] == "error"
    artifact = str(uploads[0]["with"]["name"])
    assert "scripts/check-skip-gate.sh" in _run(ci, job)
    for other in TEST_JOBS:
        if other != job:
            assert artifact != str(_junit_uploads(ci, other)[0]["with"]["name"])


def test_archived_migration_upgrade_uses_the_real_archive_and_named_gaps(ci) -> None:
    script = _run(ci, "migrations")
    assert "archive/main-pre-merge-2026-11" in script
    assert "git archive" in script
    assert "scripts/migration_upgrade_check.py" in script
    for gap in ("0016", "0018", "0019"):
        assert gap in script
    assert 'wc -l)" -eq 22' in script


def test_image_is_umrs_root_cpu_no_models_and_no_network_core_smoke(ci) -> None:
    script = _run(ci, "image")
    assert "-f docker/Dockerfile.server" in script
    assert "-t umrs-server-ci:" in script
    assert "TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu" in script
    assert "UMRS_BUNDLE_TEXT_EMBEDDER=0" in script
    assert "UMRS_BUNDLE_INGEST_MODELS=0" in script
    assert "--network=none" in script
    assert "--core-only" in script


@pytest.mark.parametrize(
    "forbidden", ["R-CCS-HPBD", "r4-contracts", "Dockerfile.server-r4", "ctx/umrs"]
)
def test_core_image_has_no_r4_checkout_or_combined_context(ci, forbidden) -> None:
    assert forbidden not in _run(ci, "image")


def test_no_retired_minio_lane_or_soft_masked_commands(ci) -> None:
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "test-minio" not in text
    assert "MinIO" not in text
    for name in REQUIRED_JOBS:
        script = _run(ci, name)
        assert "|| true" not in script, name
        assert "placeholder" not in script.lower(), name


def test_pytest_management_contains_no_coarse_r4_import_ignores() -> None:
    for relative in ("tests/conftest.py", "packages/umrs-r4/tests/conftest.py"):
        text = (ROOT / relative).read_text(encoding="utf-8")
        assert "collect_ignore" not in text
        assert "sys.path" not in text
