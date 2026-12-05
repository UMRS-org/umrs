"""Run extension tests with current hooks, hermetic state and real registration.

The hosted command supplies ``PYTHONPATH=tests:packages/umrs-r4/tests`` for
shared test helpers; this file deliberately never mutates Python's import path.
"""

from __future__ import annotations

import atexit
import os
import shutil
import tempfile
from collections.abc import Generator

import pytest
from tools.worker_database import clone_database_for_xdist_worker
from umrs.extensions import reset_extension_context

from umrs_r4.knowledge import plan_iteration
from umrs_r4.trust.access import set_trust_store

# Match core's xdist isolation before any fixture opens a store connection.
clone_database_for_xdist_worker()

# Reuse core's HOME when both suites share one invocation; otherwise make one.
_INHERITED = os.path.basename(os.environ.get("HOME", "")).startswith("umrs-tests-home-")
TEST_HOME = os.environ["HOME"] if _INHERITED else tempfile.mkdtemp(prefix="umrs-r4-tests-home-")
os.environ["HOME"] = TEST_HOME
for _xdg_var, _xdg_sub in (
    ("XDG_CONFIG_HOME", ".config"),
    ("XDG_DATA_HOME", ".local/share"),
    ("XDG_CACHE_HOME", ".cache"),
    ("XDG_STATE_HOME", ".local/state"),
):
    os.environ[_xdg_var] = os.path.join(TEST_HOME, _xdg_sub)
for _path_var in ("UMRS_CONFIG", "RIVAULT_OUTPUT_DIR", "SLURM_JOB_INFO_DIR"):
    os.environ.pop(_path_var, None)
os.environ["UMRS_TRANSPORT_KEY_DIR"] = os.path.join(TEST_HOME, "transport-keys")
if not _INHERITED:
    atexit.register(shutil.rmtree, TEST_HOME, True)

os.environ.setdefault("UMRS_SAT_KG_QUIET", "1")
os.environ.setdefault("UMRS_AUTH_MODE", "mvp")
os.environ.setdefault("UMRS_ADMIN_CLI_DB", "off")
os.environ.setdefault("UMRS_ACCOUNT_SWEEP_ENABLED", "false")
os.environ.setdefault("UMRS_LEDGER_SWEEP_ENABLED", "false")


def pytest_configure(config) -> None:
    config.addinivalue_line("markers", "integration: test requires the migrated CI database")


@pytest.fixture(autouse=True)
def _enabled_r4(monkeypatch) -> Generator:
    """Use the installed entry point and reset every current stateful hook."""
    monkeypatch.setenv("UMRS_EXTENSIONS", "r4")
    reset_extension_context()
    plan_iteration.configure(None)
    set_trust_store(None)
    yield
    plan_iteration.configure(None)
    set_trust_store(None)
    reset_extension_context()


@pytest.fixture(autouse=True)
def _restore_environ_between_tests() -> Generator:
    snapshot = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(snapshot)
