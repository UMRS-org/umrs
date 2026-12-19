"""Inspect and reassign jobs in the legacy empty-venue lane (D-47).

These offline commands use the same database as the other admin helpers::

    umrs-server admin empty-venue count [--json]
    umrs-server admin empty-venue assign VENUE

``count`` groups only rows whose venue is exactly ``''`` by status. ``assign``
changes those rows to one named venue in a single transaction; it never
changes rows already assigned to a site.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from collections.abc import Iterator
from typing import Any


@contextlib.contextmanager
def _connection() -> Iterator[Any]:
    """Yield a site-database connection and commit one admin operation."""
    from .cascade import cli_db_pool

    pool = cli_db_pool()
    if pool is None:
        raise RuntimeError("no site database is configured")
    conn = pool.getconn()
    try:
        yield conn
        conn.commit()
    except BaseException:
        conn.rollback()
        raise
    finally:
        pool.putconn(conn)


def count_empty_venue_jobs(conn: Any) -> dict[str, int]:
    """Return ``{status: count}`` for jobs whose venue is exactly empty."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT status, COUNT(*)
            FROM jobs
            WHERE venue = ''
            GROUP BY status
            ORDER BY status
            """
        )
        return {str(status): int(count) for status, count in cur.fetchall()}


def assign_empty_venue_jobs(conn: Any, venue: str) -> int:
    """Assign every empty-venue job to *venue* and return the row count."""
    venue = venue.strip()
    if not venue:
        raise ValueError("target venue must not be empty")
    with conn.cursor() as cur:
        cur.execute("UPDATE jobs SET venue = %s WHERE venue = ''", (venue,))
        return int(cur.rowcount)


def cmd_count(args: argparse.Namespace, _store: Any = None) -> int:
    try:
        with _connection() as conn:
            counts = count_empty_venue_jobs(conn)
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(counts, sort_keys=True))
    elif counts:
        for status, count in counts.items():
            print(f"{status}: {count}")
    else:
        print("no empty-venue jobs")
    return 0


def cmd_assign(args: argparse.Namespace, _store: Any = None) -> int:
    try:
        with _connection() as conn:
            assigned = assign_empty_venue_jobs(conn, args.venue)
    except (RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    venue = args.venue.strip()
    if args.json:
        print(json.dumps({"assigned": assigned, "venue": venue}, sort_keys=True))
    else:
        print(f"assigned {assigned} empty-venue jobs to {venue}")
    return 0


def add_empty_venue_parser(sub: argparse._SubParsersAction) -> None:
    """Register the offline empty-venue inspection and assignment commands."""
    group = sub.add_parser(
        "empty-venue",
        help="Count or assign jobs in the legacy empty-venue lane",
        description=__doc__,
    )
    actions = group.add_subparsers(dest="action", required=True)
    count = actions.add_parser(
        "count", aliases=["counts"], help="Count empty-venue jobs by status"
    )
    count.add_argument("--json", action="store_true", help="Print a JSON object")
    count.set_defaults(func=cmd_count)
    assign = actions.add_parser(
        "assign", help="Assign all empty-venue jobs to a named venue"
    )
    assign.add_argument("venue", help="Target site name (must not be empty)")
    assign.add_argument("--json", action="store_true", help="Print a JSON object")
    assign.set_defaults(func=cmd_assign)


__all__ = [
    "add_empty_venue_parser",
    "assign_empty_venue_jobs",
    "count_empty_venue_jobs",
]
