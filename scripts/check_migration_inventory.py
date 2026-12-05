#!/usr/bin/env python3
"""Verify PostgreSQL records exactly the current core migration inventory.

Usage: python scripts/check_migration_inventory.py DB_URL [MINIMUM_COUNT]

The count deliberately grows with the checkout (125 is only the lower bound).
No extension migration track exists or is inferred here.
"""

from __future__ import annotations

import sys

import psycopg2

from umrs.migrations import get_migration_files


def inventory_problems(db_url: str, minimum_count: int = 125) -> list[str]:
    """Return missing/new/duplicate migration recording problems."""
    files = get_migration_files()
    versions = [version for version, _path in files]
    problems = []
    if len(files) < minimum_count:
        problems.append(
            f"current inventory has {len(files)} files, expected at least {minimum_count}"
        )
    if len(set(versions)) != len(versions):
        problems.append("current migration versions are not unique")
    conn = psycopg2.connect(db_url)
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT version FROM schema_migrations ORDER BY version")
            recorded = [row[0] for row in cur.fetchall()]
    finally:
        conn.close()
    if recorded != sorted(versions):
        missing = sorted(set(versions) - set(recorded))
        extra = sorted(set(recorded) - set(versions))
        problems.append(f"schema_migrations mismatch: missing={missing}, extra={extra}")
    if len(recorded) != len(set(recorded)):
        problems.append("schema_migrations contains duplicate versions")
    return problems


def main(argv: list[str]) -> int:
    if len(argv) not in (2, 3):
        print(__doc__, file=sys.stderr)
        return 2
    minimum = int(argv[2]) if len(argv) == 3 else 125
    problems = inventory_problems(argv[1], minimum)
    for problem in problems:
        print(f"::error::migration inventory: {problem}")
    if not problems:
        print(f"current migration inventory recorded exactly: {len(get_migration_files())} files")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
