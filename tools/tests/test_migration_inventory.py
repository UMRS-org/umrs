"""Dynamic migration-inventory evidence never hard-codes today's total."""

from pathlib import Path
from unittest.mock import patch

from scripts.check_migration_inventory import inventory_problems


class _Cursor:
    def __init__(self, recorded):
        self.recorded = recorded

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def execute(self, _sql):
        return None

    def fetchall(self):
        return [(version,) for version in self.recorded]


class _Connection:
    def __init__(self, recorded):
        self.recorded = recorded
        self.closed = False

    def cursor(self):
        return _Cursor(self.recorded)

    def close(self):
        self.closed = True


def _files(count):
    return [(f"{index:04d}", Path(f"{index:04d}.sql")) for index in range(1, count + 1)]


def test_current_files_and_recording_are_compared_dynamically():
    files = _files(126)
    connection = _Connection(sorted(version for version, _ in files))
    with (
        patch("scripts.check_migration_inventory.get_migration_files", return_value=files),
        patch("scripts.check_migration_inventory.psycopg2.connect", return_value=connection),
    ):
        assert inventory_problems("postgresql://unused") == []
    assert connection.closed


def test_missing_and_extra_rows_are_named():
    files = _files(125)
    recorded = [version for version, _ in files[:-1]] + ["9999"]
    with (
        patch("scripts.check_migration_inventory.get_migration_files", return_value=files),
        patch(
            "scripts.check_migration_inventory.psycopg2.connect",
            return_value=_Connection(recorded),
        ),
    ):
        problems = inventory_problems("postgresql://unused")
    assert "missing=['0125'], extra=['9999']" in problems[0]


def test_lower_bound_is_a_guard_not_a_frozen_inventory_total():
    files = _files(124)
    with (
        patch("scripts.check_migration_inventory.get_migration_files", return_value=files),
        patch(
            "scripts.check_migration_inventory.psycopg2.connect",
            return_value=_Connection([version for version, _ in files]),
        ),
    ):
        problems = inventory_problems("postgresql://unused")
    assert any("124 files" in problem for problem in problems)
