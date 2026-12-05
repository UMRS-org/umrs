"""Per-xdist-worker Postgres clones shared by core and extension tests.

The migrated database named by ``POSTGRES_DB`` is the template. Every worker
clones it once, then rewrites every CI DSN that directly names that template;
``POSTGRES_DB`` alone is insufficient because integration fixtures also read
explicit URLs. No test files are excluded to make this isolation work.
"""

from __future__ import annotations

import os

CLONE_RETRIES = 60
CLONED_URL_VARIABLES = (
    "UMRS_TEST_DB_URL",
    "UMRS_PROJECT_STORAGE_IT_PG_URI",
    "DATABASE_URL",
)


def create_clone(cur, clone: str, template: str) -> None:
    """CREATE DATABASE clone TEMPLATE template, waiting out busy templates."""
    import time

    from psycopg2 import errors, sql

    statement = sql.SQL("CREATE DATABASE {} TEMPLATE {}").format(
        sql.Identifier(clone), sql.Identifier(template)
    )
    for attempt in range(CLONE_RETRIES):
        try:
            cur.execute(statement)
            return
        except errors.ObjectInUse:
            if attempt == CLONE_RETRIES - 1:
                raise
            time.sleep(0.5)


def point_url_at_clone(name: str, template: str, clone: str) -> None:
    """Repoint one DSN env var only when its database is the template.

    Direct DSN readers otherwise keep using (and holding open) the template,
    which both shares state across workers and blocks other ``CREATE DATABASE
    ... TEMPLATE`` statements. Query parameters and credentials stay intact.
    """
    from urllib.parse import urlsplit, urlunsplit

    url = os.environ.get(name, "")
    parts = urlsplit(url)
    if parts.path.lstrip("/") == template:
        os.environ[name] = urlunsplit(parts._replace(path=f"/{clone}"))


def clone_database_for_xdist_worker() -> None:
    """Clone the migrated template and isolate every relevant test DSN.

    Outside xdist, or without the CI-shaped Postgres environment, this is a
    no-op. An unreachable developer-local server keeps the historical behavior
    (database tests report their own unavailable-service result); CI provides a
    healthy service before collection, so all workers get distinct clones.
    """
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
        return

    clone = f"{template}_{worker}"
    conn.autocommit = True
    try:
        with conn.cursor() as cur:
            drop = sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)")
            cur.execute(drop.format(sql.Identifier(clone)))
            create_clone(cur, clone, template)
    finally:
        conn.close()

    os.environ["POSTGRES_DB"] = clone
    for name in CLONED_URL_VARIABLES:
        point_url_at_clone(name, template, clone)
