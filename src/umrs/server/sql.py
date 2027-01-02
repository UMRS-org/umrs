#!/usr/bin/python3
import contextlib
import json
import logging
import threading
import time
from datetime import datetime

import psycopg2

logger = logging.getLogger(__name__)
from psycopg2 import pool as pg_pool
from psycopg2 import sql

from umrs.core.TaskCmdStatus import TaskStatus
from umrs.server.config import (
    database_service_roles,
    get_db_config,
    get_umrs_server_db_name,
    get_umrs_server_db_user,
)
from umrs.shared.buckets import BucketsCfg
from umrs.shared.config_identity import (
    SERVICE_ROLES,
    ConfigRefused,
    metadata_columns,
    too_long,
    unreadable_services,
)
from umrs.shared.pg import BlockingThreadedConnectionPool
from umrs.shared.pg_settings import pg_connect_kwargs
from umrs.shared.sql_helpers import create_db_name, metadata_dict

# Per-process cache of per-experience DataBase/connection-pool objects, keyed
# by db_name. create_db() is called on every server start AND on every
# configuration reload (once per experience per user). Without this cache,
# each call built a brand-new psycopg2 SimpleConnectionPool(minconn=1, ...)
# that eagerly opens a connection which is never closed when the previous
# pool object is superseded (buckets_cfg.store() simply overwrites the old
# bucket_entry). Over repeated reloads this silently leaked one Postgres
# connection per experience per reload until max_connections was exhausted.
_db_pool_cache: dict[str, "DataBase"] = {}
_db_pool_cache_lock = threading.Lock()


class DataBase:
    def __init__(self, db_pool, db_name, username):
        self.db_pool = db_pool
        self.db_name = db_name
        self.username = username
        self.tables = {}

    def put_conn(self, conn, close=False):
        """
        Return a connection to the pool. Optionally close it.

        Args:
            conn: The connection object to return.
            close (bool): If True, the connection will be closed instead of returned to the pool.
        """
        try:
            self.db_pool.putconn(conn, close=close)
        except Exception as e:
            logger.warning("Error returning connection to pool: %s", e)

    def get_conn(self):
        """
        Retrieve a live connection from the pool.
        Raises RuntimeError if it is not possible to obtain a valid connection.
        """
        try:
            conn = self.db_pool.getconn()
            if conn.closed:
                # connexion dead → close and get a new one
                self.db_pool.putconn(conn, close=True)
                conn = self.db_pool.getconn()
                if conn.closed:
                    raise RuntimeError("Unable to get a live connection from the pool")
            return conn
        except Exception as e:
            raise RuntimeError(f"Failed to get connection: {e}") from e

    def add_table(self, table_name, columns):
        """
        Adds a table with its columns and types.

        Args:
            table_name (str): The name of the table.
            columns (dict): A dictionary {column_name: data_type}.
        """
        self.tables[table_name] = columns

    def has_column(self, table_name, column_name):
        """
        Checks if a specific column exists in a table.

        Returns:
            bool: True if column exists, False otherwise.
        """
        if table_name not in self.tables:
            logger.info(
                "Table '%s' not found in the database '%s'.", table_name, self.db_name
            )
            return False
        return column_name in self.tables[table_name]

    def get_column_type(self, table_name, column_name):
        """
        Returns the data type of a given column.

        Returns:
            str or None: The data type if column exists, else None.
        """
        if self.has_column(table_name, column_name):
            return self.tables[table_name][column_name]
        else:
            logger.info("Column '%s' not found in table '%s'.", column_name, table_name)
            return None

    def table_exists(self, conn, table_name: str) -> bool:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT EXISTS (
                    SELECT 1
                    FROM information_schema.tables
                    WHERE table_schema = 'public'
                    AND table_name = %s
                );
            """,
                (table_name,),
            )
            return cur.fetchone()[0]

    def wait_for_table_update(self, table_name, timeout=None):
        import select

        """
        Blocks until the given table is updated (via NOTIFY).

        Args:
            table_name (str): Table to listen to
            timeout (float or None): Seconds before returning None

        Returns:
            str or None: Notification payload
        """
        conn = self.get_conn()
        try:
            conn.set_isolation_level(psycopg2.extensions.ISOLATION_LEVEL_AUTOCOMMIT)

            # 1️⃣ Check the table exist
            if not self.table_exists(conn, table_name):
                raise ValueError(
                    f"Table '{table_name}' does not exist in database '{self.db_name}'"
                )

            channel = f"{table_name}_update"

            with conn.cursor() as cur:
                cur.execute(sql.SQL("LISTEN {};").format(sql.Identifier(channel)))

            # 2️⃣ Block until notification

            if select.select([conn.fileno()], [], [], timeout) == ([], [], []):
                return None  # timeout

            conn.poll()
            if not conn.notifies:
                return None  # spurious wakeup
            notify = conn.notifies.pop(0)
            conn.notifies.clear()

            return notify.payload

        finally:
            self.db_pool.putconn(conn)

    def count_s3_objects(self, table_name: str) -> int:
        """
        Count the number of unique S3 objects stored in the given table.

        Assumes the table contains a TEXT column named 's3_object'.

        Args:
            table_name (str): Name of the table to query.

        Returns:
            int: Number of distinct s3_object values.
        """
        # 1️⃣ Vérifications de cohérence côté méta-modèle
        if not self.has_column(table_name, "s3_object"):
            raise ValueError(f"Table '{table_name}' has no 's3_object' column.")

        conn = self.db_pool.getconn()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    sql.SQL("""
                    SELECT COUNT(DISTINCT s3_object)
                    FROM {}
                    WHERE s3_object IS NOT NULL;
                    """).format(sql.Identifier(table_name))
                )
                return cur.fetchone()[0]

        finally:
            self.db_pool.putconn(conn)



def _exportable_entry(buckets_cfg, path_to_bucket: str, user: str):
    """The bucket's config when *user* may export it — their own bucket or
    one whose ADR-080 access list admits them; another user's bucket reads
    exactly like a missing one (review 2026-10-04: any session could export
    any bucket's embeddings and object keys). The rule lives in
    ``step_staging.accessible_bucket_entry``, which KNN shares."""
    from umrs.server.step_staging import accessible_bucket_entry

    return accessible_bucket_entry(buckets_cfg, path_to_bucket, user)

def export_embeddings(
    active_threads,
    user,
    export_args,
    buckets_cfg,
    control_mq,
    zmq_sender_id,
    key,
    update_status_callback=None,
):
    """Query the DB for embeddings and return a JSON-serialised response.

    ``export_args`` is ``"path_to_bucket;format;profile"`` where *format* is
    ``csv`` or ``jsonl`` and *profile* controls which columns are exported.
    The response is a JSON string with columns + rows so the client can write
    them to a local file without ever touching the DB.
    """

    status = TaskStatus.RUNNING
    if update_status_callback:
        update_status_callback(status)

    parts = export_args.split(";")
    path_to_bucket = parts[0]
    export_format = parts[1] if len(parts) > 1 else "csv"
    export_profile = parts[2] if len(parts) > 2 else "minimal"

    def _select_export_columns(columns):
        if export_profile == "embedding-only":
            return ["embedding"] if "embedding" in columns else columns
        if export_profile != "minimal":
            return columns
        preferred = [name for name in ("s3_object", "embedding") if name in columns]
        if preferred:
            return preferred
        if "embedding" in columns:
            return ["embedding"]
        return columns

    entry = _exportable_entry(buckets_cfg, path_to_bucket, user)
    if entry is None:
        results = json.dumps(
            {
                "status": "error",
                "message": f"No bucket entry found for path: {path_to_bucket}",
            },
            ensure_ascii=False,
        )
        status = TaskStatus.ERROR
    else:
        data_base = entry.data_base
        table_name = entry.table_name
        db_name = entry.db_name
        rows = []
        selected_columns = []

        conn = data_base.get_conn()
        try:
            with conn.cursor() as cur:
                # Discover columns
                cur.execute(
                    "SELECT column_name FROM information_schema.columns "
                    "WHERE table_schema='public' AND table_name=%s ORDER BY ordinal_position",
                    (table_name,),
                )
                columns = [row[0] for row in cur.fetchall()]
                if not columns:
                    results = json.dumps(
                        {
                            "status": "error",
                            "message": f"Table {table_name} not found in database {db_name}",
                        },
                        ensure_ascii=False,
                    )
                    status = TaskStatus.ERROR
                elif "embedding" not in columns:
                    results = json.dumps(
                        {
                            "status": "error",
                            "message": f"Table {table_name} has no embedding column",
                        },
                        ensure_ascii=False,
                    )
                    status = TaskStatus.ERROR
                else:
                    selected_columns = _select_export_columns(columns)
                    # Fetch all rows
                    cur.execute(
                        sql.SQL("SELECT {} FROM {}").format(
                            sql.SQL(", ").join(
                                sql.Identifier(c) for c in selected_columns
                            ),
                            sql.Identifier(table_name),
                        )
                    )
                    rows = cur.fetchall()
        except Exception as e:
            results = json.dumps(
                {"status": "error", "message": str(e)}, ensure_ascii=False
            )
            status = TaskStatus.ERROR
        finally:
            data_base.put_conn(conn)

        if status != TaskStatus.ERROR:
            # Serialise rows — convert non-JSON-serialisable types to strings
            serialised_rows = []
            for row in rows:
                serialised_rows.append(
                    [
                        v
                        if v is None or isinstance(v, (int, float, bool, str))
                        else str(v)
                        for v in row
                    ]
                )

            results = json.dumps(
                {
                    "status": "ok",
                    "database": db_name,
                    "table": table_name,
                    "columns": selected_columns,
                    "rows": serialised_rows,
                    "rows_exported": len(serialised_rows),
                    "format": export_format,
                    "profile": export_profile,
                },
                ensure_ascii=False,
            )

            status = TaskStatus.COMPLETED

    with contextlib.suppress(RuntimeError):
        control_mq.send_string(results, zmq_sender_id)

    active_threads.update_status_to_done()
    active_threads.record_status_for_users_by_key([user], key)
    active_threads.remove_from_running_list()

    if update_status_callback:
        update_status_callback(status)


def wait_table_modification_on_db(
    active_threads,
    user,
    key,
    data_base,
    table_name,
    timeout,
    control_mq,
    zmq_sender_id,
    update_status_callback=None,
):
    from umrs.server.config import ENABLE_PRETTY_PRINT
    from umrs.shared.pretty_print import pretty_print_thread_status

    if update_status_callback:
        update_status_callback(TaskStatus.RUNNING)

    try:
        res = data_base.wait_for_table_update(table_name, timeout=timeout)
    except Exception as e:
        raise RuntimeError(
            f"Error while waiting for table '{table_name}' update: {e}"
        ) from e

    msg = "TIMEOUT" if res is None else res

    control_mq.send_string(msg, zmq_sender_id)

    active_threads.update_status_to_done()
    # print(f"wait is done for {user=}")
    active_threads.record_status_for_users_by_key([user], key)
    active_threads.remove_from_running_list()

    # execute callback to update task status to completed
    if update_status_callback:
        update_status_callback(TaskStatus.COMPLETED)

    with active_threads.lock:
        pretty_print_thread_status(
            active_threads.thread_dict,
            running_only=False,
            print_output=ENABLE_PRETTY_PRINT,
        )
    logger.info(
        "####### Waiting for new objects in the S3 bucket (Press CTRL+C to exit)... #######"
    )


@contextlib.contextmanager
def admin_connection(dbname="postgres"):
    """An autocommit connection as the superuser the server is configured with."""
    cfg = get_db_config()
    conn = psycopg2.connect(
        dbname=dbname,
        user=cfg["superuser"],
        password=cfg["superuser_password"],
        host=cfg["host"],
        port=cfg["port"],
        **pg_connect_kwargs("admin"),
    )
    conn.autocommit = True
    try:
        yield conn
    finally:
        conn.close()


def db_user_exists(conn, username):
    with conn.cursor() as cur:
        # Check if the username exists
        cur.execute("SELECT 1 FROM pg_roles where rolname = %s;", (username,))
        exists = cur.fetchone()
        return exists


#: What a role holds that no role of an experience needs, as one text. The
#: parameter is the roles of the server and the platform, in lower case.
_ROLE_RIGHTS = """
    SELECT concat_ws(', ',
        CASE WHEN r.rolsuper THEN 'SUPERUSER' END,
        CASE WHEN r.rolcreaterole THEN 'CREATEROLE' END,
        CASE WHEN r.rolcreatedb THEN 'CREATEDB' END,
        CASE WHEN r.rolreplication THEN 'REPLICATION' END,
        CASE WHEN r.rolbypassrls THEN 'BYPASSRLS' END,
        CASE WHEN r.rolname IN (current_user, session_user)
               OR lower(r.rolname) = ANY(%(service)s::text[])
             THEN 'it is a role of the server' END,
        CASE WHEN NOT r.rolsuper AND EXISTS (
            SELECT 1 FROM pg_roles g
            WHERE g.oid <> r.oid AND pg_has_role(r.oid, g.oid, 'MEMBER')
              AND (g.rolsuper OR g.rolcreaterole OR g.rolcreatedb
                   OR g.rolreplication OR g.rolbypassrls OR g.rolname ~ '^pg_'
                   OR lower(g.rolname) = ANY(%(service)s::text[]))
        ) THEN 'it is a member of a role with more rights' END)
    FROM pg_roles r WHERE r.rolname = %(role)s;
"""


def _service_roles() -> frozenset[str]:
    return SERVICE_ROLES | database_service_roles() | {get_umrs_server_db_user()}


def _require_plain_role(conn, username) -> None:
    """:class:`ConfigRefused` when *username* exists and can do more than own the
    databases of experiences, or may be the role of a service. Nothing is
    changed."""
    roles = _service_roles()
    service = sorted({role.casefold() for role in roles})
    with conn.cursor() as cur:
        cur.execute(_ROLE_RIGHTS, {"service": service, "role": username})
        row = cur.fetchone()
    unreadable = ", ".join(unreadable_services(roles))
    if row and unreadable:
        raise ConfigRefused(
            f"the database role {username!r} may be the one of a service: the"
            f" server reads no user in the connection string of {unreadable}"
        )
    if row and row[0]:
        raise ConfigRefused(
            f"the database role {username!r} is not used for experiences: {row[0]}."
            " Use another sql_username; for a role made for experiences an"
            " administrator takes these rights away"
        )


_ROLE_DDL = {
    True: sql.SQL("ALTER USER {} WITH PASSWORD %s;"),
    False: sql.SQL("CREATE USER {} WITH PASSWORD %s;"),
}


def create_db_user(username):
    """Create or re-password a per-experience SQL role (idempotent).

    Every umrs-server-<front> runs this for each configured experience at
    start and on reload, and the fronts share one Postgres and the demo
    roles, so it takes the servers' bootstrap lock (ops-watch #559,
    2026-10-23: concurrent ALTER USER on one role failed "tuple concurrently
    updated" and umrs-server-octopus crashed at start).

    A role with more rights than an experience needs is left as it is
    (:class:`ConfigRefused`).
    """
    cfg = get_db_config()
    with admin_connection() as conn:
        with _server_bootstrap_lock(conn):
            exists = bool(db_user_exists(conn, username))
            if exists:
                _require_plain_role(conn, username)
            with conn.cursor() as cur:
                cur.execute(
                    _ROLE_DDL[exists].format(sql.Identifier(username)),
                    (cfg["user_password"],),
                )
        logger.info(f"==> User '{username}' {'exist' if exists else 'created'} in DB")


def drop_db_user(username):
    """Drop a per-experience SQL role (`admin user delete --deprovision`)."""
    with admin_connection() as conn:
        if not db_user_exists(conn, username):
            logger.info(f"==> User '{username}' absent in DB (drop no-op)")
            return
        _require_plain_role(conn, username)
        with conn.cursor() as cur:
            cur.execute(sql.SQL("DROP USER {};").format(sql.Identifier(username)))
        logger.info(f"==> User '{username}' dropped from DB")


def drop_db(db_name):
    """Drop a per-experience database (`admin user delete --deprovision`).

    Evicts the cached pool for this database first (else the process would
    keep serving a dropped DB), terminates live sessions to it, then drops.
    Never under a name longer than PostgreSQL keeps: the database it names is
    not certain. An administrator drops such a database by its stored name.
    """
    if too_long(db_name):
        raise ConfigRefused(f"{db_name!r} is too long to be dropped by its name")
    cfg = get_db_config()
    with _db_pool_cache_lock:
        cached = _db_pool_cache.pop(db_name, None)
    if cached is not None:
        with contextlib.suppress(Exception):
            cached.close()

    conn = psycopg2.connect(
        dbname="postgres",
        user=cfg["superuser"],
        password=cfg["superuser_password"],
        host=cfg["host"],
        port=cfg["port"],
        **pg_connect_kwargs("admin"),
    )
    conn.autocommit = True
    try:
        cur = conn.cursor()
        cur.execute("SELECT 1 FROM pg_database WHERE datname = %s;", (db_name,))
        if not cur.fetchone():
            logger.info(f"\t\t-->  Database '{db_name}' absent (drop no-op)")
            cur.close()
            return
        cur.execute(
            "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
            "WHERE datname = %s AND pid <> pg_backend_pid();",
            (db_name,),
        )
        cur.execute(sql.SQL("DROP DATABASE {};").format(sql.Identifier(db_name)))
        logger.info(f"\t\t-->  Database '{db_name}' dropped.")
        cur.close()
    finally:
        conn.close()


def _create_database_if_missing(cur, db_name: str, db_user: str, exists) -> None:
    """CREATE DATABASE unless it exists; a concurrent creator counts as success."""
    if exists:
        logger.info(f"\t\t-->  Database '{db_name}' already exists.")
        return
    # In concurrent startup/reload flows another process can create it
    # between the existence SELECT and CREATE DATABASE.
    try:
        cur.execute(
            sql.SQL("CREATE DATABASE {} OWNER {};").format(
                sql.Identifier(db_name), sql.Identifier(db_user)
            )
        )
        logger.info(f"\t\t-->  Database '{db_name}' created successfully.")
    except (psycopg2.errors.DuplicateDatabase, psycopg2.errors.UniqueViolation):
        logger.info(f"\t\t-->  Database '{db_name}' already exists (race detected).")


def _enable_pgvector(cfg: dict, db_name: str) -> None:
    """Always ensure the pgvector extension exists in the target DB."""
    conn_new = psycopg2.connect(
        dbname=db_name,
        user=cfg["superuser"],
        password=cfg["superuser_password"],
        host=cfg["host"],
        port=cfg["port"],
        **pg_connect_kwargs("admin"),
    )
    conn_new.autocommit = True
    cur_new = conn_new.cursor()
    try:
        cur_new.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        logger.info(f"\t\t-->  pgvector extension enabled in '{db_name}'.")
    except Exception as e:
        logger.info(f"\t\t-->  Error enabling pgvector extension in '{db_name}': {e}")
    finally:
        cur_new.close()
        conn_new.close()


#: The comment of every database a server uses for an experience of a user. Such
#: a database is never an old one (``server/old_databases.py``), also for the
#: other servers that share the PostgreSQL.
CURRENT_DATABASE_MARK = "umrs: database of an experience in use"


def mark_current_database(cur, db_name: str) -> None:
    """Comment *db_name* with ``CURRENT_DATABASE_MARK``."""
    try:
        cur.execute(
            sql.SQL("COMMENT ON DATABASE {} IS %s;").format(sql.Identifier(db_name)),
            (CURRENT_DATABASE_MARK,),
        )
    except psycopg2.errors.InsufficientPrivilege as exc:
        logger.warning("Database '%s' is not marked as in use: %s", db_name, exc)


def _prepare_database(
    cfg: dict, db_name: str, sql_username: str, current: bool
) -> None:
    """Make the database of an experience unless it is there, and mark it when it
    is a *current* one (named with its username). A name that PostgreSQL cuts
    (``NAME_BYTES``) is used for a database that exists, and never for a new
    one."""
    with admin_connection() as conn, conn.cursor() as cur:
        _require_plain_role(conn, sql_username)
        cur.execute("SELECT 1 FROM pg_database WHERE datname = %s;", (db_name,))
        exists = cur.fetchone()
        if not exists and too_long(db_name):
            raise ConfigRefused(
                f"the name of the new database {db_name!r} is too long;"
                " use a shorter xp_name or sql_username"
            )
        _create_database_if_missing(cur, db_name, sql_username, exists)
        if current:
            mark_current_database(cur, db_name)
    _enable_pgvector(cfg, db_name)


def create_db(sql_username, xp_name, username=None):
    """The pool of an experience's database, made when it is missing. A database
    with the older name, without *username*, is never touched here: see
    ``server/old_databases.py``."""
    db_name = create_db_name(sql_username, xp_name, username)

    # Reuse an already-open pool for this database within this process
    # instead of opening a brand-new SimpleConnectionPool on every call.
    # configure_user() calls create_db() once per experience on EVERY server
    # start AND every configuration reload; without this cache each reload
    # leaked at least one idle Postgres connection per experience (the old
    # pool object was simply discarded when buckets_cfg overwrote the bucket
    # entry, never calling closeall()), eventually exhausting max_connections.
    with _db_pool_cache_lock:
        cached = _db_pool_cache.get(db_name)
    if cached is not None:
        logger.info(f"\t\t-->  Reusing existing connection pool for '{db_name}'.")
        return cached, db_name

    logger.info(f"\t\t-->  Configuring database '{db_name}'...")
    cfg = get_db_config()
    _prepare_database(cfg, db_name, sql_username, current=bool(username))

    DB_USER_PASSWORD = cfg["user_password"]
    db_pool = pg_pool.ThreadedConnectionPool(  # thread-safe (ejeannot exhaustion fix)
        minconn=1,
        maxconn=5,
        dbname=db_name,
        user=sql_username,
        password=DB_USER_PASSWORD,
        host=cfg["host"],
        port=cfg["port"],
        **pg_connect_kwargs("experience-pool"),
    )
    data_base = DataBase(db_pool, db_name, sql_username)
    with _db_pool_cache_lock:
        # Another thread may have created and cached a pool for this
        # db_name while we were doing the setup above; prefer that one and
        # close ours to avoid leaking the connection(s) we just opened.
        winner = _db_pool_cache.setdefault(db_name, data_base)
        if winner is not data_base:
            db_pool.closeall()
    return winner, db_name


# One cluster-wide advisory-lock key ("umrsboot") for the servers' startup
# bootstrap. Every umrs-server-<front> on a host shares one Postgres and one
# umrs_server_db_user role; started together (a full converge), concurrent
# ALTER USER on that role failed "tuple concurrently updated" and the loser
# crashed in create_umrs_server_db_user (ops-watch #469/#472, 2026-10-16).
SERVER_BOOTSTRAP_LOCK_KEY = 0x756D7273626F6F74


@contextlib.contextmanager
def _server_bootstrap_lock(superuser_conn):
    """Hold the bootstrap lock on *superuser_conn* (a session-level lock;
    closing the connection would also release it)."""
    with superuser_conn.cursor() as cur:
        cur.execute("SELECT pg_advisory_lock(%s);", (SERVER_BOOTSTRAP_LOCK_KEY,))
    try:
        yield
    finally:
        with superuser_conn.cursor() as cur:
            cur.execute("SELECT pg_advisory_unlock(%s);", (SERVER_BOOTSTRAP_LOCK_KEY,))


def _ensure_umrs_db(superuser_conn, db_name: str) -> None:
    """Create the umrs database if it does not already exist.

    Must be called with a superuser connection in autocommit mode.
    CREATE DATABASE cannot run inside a transaction block.
    """
    with superuser_conn.cursor() as cur:
        cur.execute("SELECT 1 FROM pg_database WHERE datname = %s;", (db_name,))
        if cur.fetchone():
            logger.info(f"==> Database '{db_name}' already exists.")
            return
    try:
        with superuser_conn.cursor() as cur:
            cur.execute(sql.SQL("CREATE DATABASE {};").format(sql.Identifier(db_name)))
        logger.info(f"==> Database '{db_name}' created.")
    except psycopg2.errors.DuplicateDatabase:
        logger.info(f"==> Database '{db_name}' already exists (race detected).")


def create_umrs_server_db_user():
    """Create the umrs_server_db_user PostgreSQL role (idempotent).

    Reads credentials from env vars:
      DB_HOST, DB_PORT
      DB_SUPERUSER / POSTGRES_USER   (superuser to run CREATE USER)
      DB_SUPERUSER_PASSWORD / POSTGRES_PASSWORD
      DB_UMRS_SERVER_PASSWORD        (password for umrs_server_db_user)
    """
    cfg = get_db_config()
    DB_HOST = cfg["host"]
    DB_PORT = cfg["port"]
    DB_SUPERUSER = cfg["superuser"]
    DB_SUPERUSER_PASSWORD = cfg["superuser_password"]
    DB_UMRS_SERVER_PASSWORD = cfg["umrs_server_password"]

    DB_NAME = get_umrs_server_db_name()
    DB_USER = get_umrs_server_db_user()

    conn = psycopg2.connect(
        dbname="postgres",
        user=DB_SUPERUSER,
        password=DB_SUPERUSER_PASSWORD,
        host=DB_HOST,
        port=DB_PORT,
        **pg_connect_kwargs("admin"),
    )
    conn.autocommit = True
    try:
        with _server_bootstrap_lock(conn):
            # Create the umrs database before any GRANT (connection to it would fail otherwise)
            _ensure_umrs_db(conn, DB_NAME)

            if db_user_exists(conn, DB_USER):
                logger.info(
                    f"==> DB user '{DB_USER}' already exists — updating password."
                )
                with conn.cursor() as cur:
                    cur.execute(
                        sql.SQL("ALTER USER {} WITH PASSWORD %s;").format(
                            sql.Identifier(DB_USER)
                        ),
                        (DB_UMRS_SERVER_PASSWORD,),
                    )
            else:
                with conn.cursor() as cur:
                    cur.execute(
                        sql.SQL("CREATE USER {} WITH PASSWORD %s;").format(
                            sql.Identifier(DB_USER)
                        ),
                        (DB_UMRS_SERVER_PASSWORD,),
                    )
                logger.info(f"==> DB user '{DB_USER}' created.")

            # Grant permission to create tables in the umrs database
            with psycopg2.connect(
                dbname=DB_NAME,
                user=DB_SUPERUSER,
                password=DB_SUPERUSER_PASSWORD,
                host=DB_HOST,
                port=DB_PORT,
                **pg_connect_kwargs("admin"),
            ) as conn_umrs:
                conn_umrs.autocommit = True
                with conn_umrs.cursor() as cur:
                    cur.execute(
                        sql.SQL("GRANT CREATE ON SCHEMA public TO {};").format(
                            sql.Identifier(DB_USER)
                        )
                    )
                logger.info(
                    f"==> GRANT CREATE ON SCHEMA public → '{DB_USER}' in '{DB_NAME}'."
                )
    finally:
        conn.close()


def create_server_db_pool(pool_size: int = 10) -> pg_pool.ThreadedConnectionPool:
    """Create a connection pool for umrs_server_db_user on the umrs database.

    The pool is used for server-level tables (e.g. tasks).
    Reads credentials from env vars:
      DB_HOST, DB_PORT
      DB_UMRS_NAME              (default: "umrs")
      DB_UMRS_SERVER_PASSWORD   (password for umrs_server_db_user)
    """
    cfg = get_db_config()
    DB_HOST = cfg["host"]
    DB_PORT = cfg["port"]
    DB_NAME = get_umrs_server_db_name()
    DB_USER = get_umrs_server_db_user()
    DB_UMRS_SERVER_PASSWORD = cfg["umrs_server_password"]

    # ThreadedConnectionPool (not SimpleConnectionPool): SimpleConnectionPool
    # is NOT thread-safe — concurrent getconn()/putconn() calls from different
    # threads can corrupt its internal free-list. ThreadedConnectionPool wraps
    # the same logic with a threading.Lock(), making it safe for multi-threaded
    # servers where UMRSTask is called from multiple futures/threads in parallel.
    # R-14 session hygiene (application_name + idle-in-transaction reaper)
    # comes from umrs.shared.pg_settings — one place for every pool.
    # minconn == maxconn: psycopg2 closes a returned connection as soon as
    # minconn idle ones are already in the pool, and opens new ones while
    # holding the pool lock. With minconn=1 the server reconnected all the
    # time under load; with a slow PostgreSQL one connect took seconds and
    # every thread, the ZMQ control loop included, waited on that lock.
    # Opening all connections at startup (before any client is served) and
    # never closing them removes these reconnects.
    # BlockingThreadedConnectionPool: when all connections are in use,
    # getconn() waits for one instead of raising "connection pool exhausted"
    # (task creation in parallel batch threads dropped whole batches).
    return BlockingThreadedConnectionPool(
        minconn=pool_size,
        maxconn=pool_size,
        dbname=DB_NAME,
        user=DB_USER,
        password=DB_UMRS_SERVER_PASSWORD,
        host=DB_HOST,
        port=DB_PORT,
        **pg_connect_kwargs("server-pool"),
    )


def get_table_columns_and_types(conn, table_name, schema="public"):
    """
    Get column names and their data types from a PostgreSQL table.

    Args:
        conn: psycopg2 connection object.
        table_name (str): The name of the table.
        schema (str): The schema where the table exists (default is 'public').

    Returns:
        dict: A dictionary with column names as keys and data types as values.
    """
    column_info = {}
    try:
        with conn.cursor() as cur:
            query = """
                SELECT column_name, data_type
                FROM information_schema.columns
                WHERE table_schema = %s AND table_name = %s;
            """
            cur.execute(query, (schema, table_name))
            rows = cur.fetchall()

            # Populate dictionary with column names and types
            column_info = dict(rows)

    except Exception as e:
        logger.info(f"Error fetching column info: {e}")

    return column_info


from umrs.shared.pgvector_index import (  # noqa: F401 — phase-4 transition re-export (ADR-053)
    ensure_pgvector_enabled,
    maintain_pgvector_index,
)


def get_vector_size(cursor, table_name):
    """
    Get the size (dimension) of the 'embedding' vector column in a PostgreSQL table.

    Args:
        cursor: psycopg2 cursor object
        table_name: Name of the table to check

    Returns:
        int: Vector size (dimension) if found, else None
    """
    query = """
    SELECT atttypmod AS vector_size
    FROM pg_attribute
    WHERE attrelid = %s::regclass AND attname = 'embedding';
    """

    cursor.execute(query, (table_name,))
    result = cursor.fetchone()

    return result[0] if result else None  # Return vector size or None


def enable_table_notifications(conn, table_name: str):
    """
    Enable PostgreSQL NOTIFY on INSERT/UPDATE/DELETE for a given table.
    Creates a trigger and trigger function if they do not exist.

    Uses a PostgreSQL advisory lock to prevent concurrent DDL from
    multiple processes (e.g. RAG service + main server starting together).
    """
    func_name = f"notify_{table_name}_update"
    trigger_name = f"{table_name}_notify_trigger"
    channel = f"{table_name}_update"

    # Derive a stable advisory lock key from the table name
    lock_key = hash(table_name) & 0x7FFFFFFF  # positive 32-bit int

    max_retries = 3
    for attempt in range(1, max_retries + 1):
        try:
            with conn.cursor() as cur:
                # Acquire session-level advisory lock to serialize DDL
                cur.execute("SELECT pg_advisory_lock(%s);", (lock_key,))

                try:
                    # 1️⃣ Create trigger function
                    cur.execute(
                        sql.SQL("""
                        CREATE OR REPLACE FUNCTION {}()
                        RETURNS trigger AS $$
                        BEGIN
                            PERFORM pg_notify({}, TG_OP);
                            RETURN NEW;
                        END;
                        $$ LANGUAGE plpgsql;
                        """).format(sql.Identifier(func_name), sql.Literal(channel))
                    )

                    # 2️⃣ Drop trigger if exists (idempotent)
                    cur.execute(
                        sql.SQL("DROP TRIGGER IF EXISTS {} ON {};").format(
                            sql.Identifier(trigger_name), sql.Identifier(table_name)
                        )
                    )

                    # 3️⃣ Create trigger
                    cur.execute(
                        sql.SQL("""
                        CREATE TRIGGER {}
                        AFTER INSERT OR UPDATE OR DELETE ON {}
                        FOR EACH STATEMENT
                        EXECUTE FUNCTION {}();
                        """).format(
                            sql.Identifier(trigger_name),
                            sql.Identifier(table_name),
                            sql.Identifier(func_name),
                        )
                    )
                finally:
                    cur.execute("SELECT pg_advisory_unlock(%s);", (lock_key,))

            conn.commit()
            return  # success
        except psycopg2.errors.InternalError_ as exc:
            conn.rollback()
            if "tuple concurrently updated" in str(exc) and attempt < max_retries:
                logger.info(
                    f"\t\t\t--> Concurrent DDL detected on '{table_name}', retrying ({attempt}/{max_retries})..."
                )
                time.sleep(0.5 * attempt)
            else:
                raise


_TEXT_COLUMNS = (
    {"name": "_content", "type": "TEXT"},
    {"name": "chunk_start", "type": "BIGINT"},
    {"name": "chunk_end", "type": "BIGINT"},
    {"name": "chunk_md5", "type": "TEXT"},
)


def _wanted_columns(sql_cfg, model, is_text: bool) -> list[dict]:
    """The columns of an embedding table, without its UNIQUE constraint."""
    columns = [
        {"name": "id", "type": "SERIAL PRIMARY KEY"},
        {"name": "s3_object", "type": "TEXT"},
        {"name": "checksum", "type": "TEXT"},
        {"name": "date", "type": "DATE"},
        {"name": "time", "type": "TIME"},
    ]
    if sql_cfg["store_embeddings"] == "yes":
        columns.append(
            {"name": "embedding", "type": f"VECTOR({int(model.embedding_vector_size)})"}
        )
        columns.append({"name": "model", "type": "TEXT"})
    if model.return_type == "file":
        columns.append({"name": "saved_s3_object", "type": "TEXT"})
    elif model.return_type not in (None, "embedding", "raw"):
        logger.info(
            f"WARNING: Unknown return type '{model.return_type}' — no extra columns or notifications added"
        )
    columns.extend(metadata_columns(sql_cfg))
    if is_text:
        columns.extend(_TEXT_COLUMNS)
    return columns


def _create_hnsw_index(cur, table_name) -> None:
    cur.execute(
        sql.SQL(
            "CREATE INDEX IF NOT EXISTS {} ON {} USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);"
        ).format(
            sql.Identifier(f"idx_{table_name}_embedding_hnsw"),
            sql.Identifier(table_name),
        )
    )


def _create_indexes(conn, cur, table_name, store_embeddings) -> None:
    """Helpful indexes (IF NOT EXISTS is idempotent; safe after a race too)."""
    try:
        for column in ("s3_object", "checksum"):
            cur.execute(
                sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} ({});").format(
                    sql.Identifier(f"idx_{table_name}_{column}"),
                    sql.Identifier(table_name),
                    sql.Identifier(column),
                )
            )
        if store_embeddings:
            _create_hnsw_index(cur, table_name)
        conn.commit()
    except Exception as e:
        conn.rollback()
        logger.info(
            f"\t\t\t--> Warning: failed creating indexes on '{table_name}': {e}"
        )


def _create_table_if_missing(conn, cur, table_name, columns, unique, store_embeddings):
    cur.execute(
        "SELECT EXISTS (SELECT 1 FROM information_schema.tables WHERE table_name = %s);",
        (table_name,),
    )
    if cur.fetchone()[0]:
        return
    # The types are constants of this module, or of METADATA_TYPES.
    column_defs = [
        sql.SQL("{} {}").format(sql.Identifier(column["name"]), sql.SQL(column["type"]))
        for column in columns
    ] + [sql.SQL(f"UNIQUE({unique})")]
    try:
        cur.execute(
            sql.SQL("CREATE TABLE {} ({});").format(
                sql.Identifier(table_name), sql.SQL(", ").join(column_defs)
            )
        )
        conn.commit()
        logger.info(f"\t\t\t--> Table '{table_name}' created successfully.")
    except (psycopg2.errors.UniqueViolation, psycopg2.errors.DuplicateTable):
        # Sequence or table already exists (leftover from partial creation or race)
        conn.rollback()
        logger.info(
            f"\t\t\t--> Table '{table_name}' already exists (concurrent creation)."
        )
    _create_indexes(conn, cur, table_name, store_embeddings)


def _ensure_hnsw_index(conn, cur, table_name) -> None:
    """The HNSW index of a table made before the index existed (upgrades)."""
    hnsw_idx_name = f"idx_{table_name}_embedding_hnsw"
    cur.execute(
        "SELECT 1 FROM pg_indexes WHERE tablename = %s AND indexname = %s;",
        (table_name, hnsw_idx_name),
    )
    if cur.fetchone() is not None:
        return
    try:
        _create_hnsw_index(cur, table_name)
        conn.commit()
        logger.info(
            f"\t\t\t--> Created HNSW index '{hnsw_idx_name}' on '{table_name}'."
        )
    except Exception as e:
        conn.rollback()
        logger.info(
            f"\t\t\t--> Warning: failed creating HNSW index on '{table_name}': {e}"
        )


def _check_table(conn, cur, table_name, columns, sql_cfg, model) -> None:
    """:class:`ConfigRefused` unless the table has every wanted column (metadata
    columns too) and vectors of the model's size."""
    cur.execute(
        "SELECT column_name, data_type FROM information_schema.columns WHERE table_name = %s;",
        (table_name,),
    )
    existing_columns = {row[0]: row[1] for row in cur.fetchall()}
    for column in columns:
        if column["name"] not in existing_columns:
            raise ConfigRefused(
                f"Missing column: {column['name']} ({column['type']}) in '{table_name}'.\nExisting columns: {list(existing_columns.keys())}"
            )

    described = f"\t\t\t--> Table '{table_name}' already exists with {len(existing_columns)} columns."
    if sql_cfg["store_embeddings"] != "yes":
        logger.info(f"{described} Embeddings not stored.")
        return
    table_vector_size = get_vector_size(cur, table_name)
    expected_size = getattr(model, "embedding_vector_size", None)
    if expected_size not in (None, table_vector_size):
        raise ConfigRefused(
            f"Error: SQL configuration mismatch!\nExpected vector size {expected_size} per model, found {table_vector_size} in database for table '{table_name}'."
        )
    logger.info(f"{described} Embedding vector size: {table_vector_size}")
    _ensure_hnsw_index(conn, cur, table_name)


def _set_up_table(conn, data_base, table_name, sql_cfg, modality_name, model) -> None:
    is_text = modality_name in ("text", "text_file", "text file")
    columns = _wanted_columns(sql_cfg, model, is_text)
    ensure_pgvector_enabled(conn)
    with conn.cursor() as cur:
        _create_table_if_missing(
            conn,
            cur,
            table_name,
            columns,
            unique="s3_object, chunk_start" if is_text else "s3_object",
            store_embeddings=sql_cfg["store_embeddings"] == "yes",
        )
        if model.return_type is None:
            _check_table(conn, cur, table_name, columns, sql_cfg, model)
        elif model.return_type == "file":
            # the server listens to the table the model's results go to
            enable_table_notifications(conn, table_name)
    data_base.add_table(table_name, get_table_columns_and_types(conn, table_name))


def configure_table(data_base, sql_cfg, modality_name, model):
    """Create the embedding table of a bucket, or check the one that exists;
    ``(table name, whether it stores embeddings, metadata)``.
    :class:`ConfigRefused` when the existing table does not fit. Whatever
    happens, the pool gets its connection back: a server that goes on after a
    failure still needs it."""
    table_name = sql_cfg["table_name"].lower()
    conn = data_base.get_conn()
    ready = False
    try:
        _set_up_table(conn, data_base, table_name, sql_cfg, modality_name, model)
        ready = True
    finally:
        data_base.put_conn(conn, close=not ready)
    return table_name, sql_cfg["store_embeddings"] == "yes", metadata_dict(sql_cfg)


def is_string_type(sql_type):
    """Check if the given SQL column type is a string or equivalent."""
    string_types = {"CHAR", "VARCHAR", "TEXT", "CLOB", "NVARCHAR", "NCHAR"}
    return sql_type.upper() in string_types


def store_one_embedding_in_db(
    data_base,
    embedding,
    table_name,
    bucket_name,
    s3_key,
    saved_s3_object=None,
    checksum=None,
    content=None,
    start=None,
    end=None,
    md5=None,
    model_name=None,
    metadata=None,
    silent=False,
):
    """
    Stores embeddings into the PostgreSQL table safely. Updates if `s3_object` exists.

    Args:
        data_base: data base object
        embedding: Vector embedding (list of floats)
        table_name: Name of the table to store embeddings
        bucket_name: Name of the S3 bucket
        s3_key: S3 object key

    Returns:
        True once the row is committed; False when the write failed (the
        error is logged and rolled back here, not raised).
    """
    date = datetime.today().strftime("%Y-%m-%d")
    time = datetime.now().strftime("%H:%M:%S")

    conn = data_base.get_conn()
    cur = None
    stored = False
    try:
        cur = conn.cursor()

        # Ensure embedding is a list before inserting
        embedding = embedding.tolist() if hasattr(embedding, "tolist") else embedding

        s3_object = f"{bucket_name}/{s3_key}"  # Full S3 path

        # INSERT and UPDATE if s3_object already exists
        # Start building the INSERT query dynamically for the given table
        safe_table = sql.Identifier(table_name).as_string(conn)
        has_embedding_col = data_base.has_column(table_name, "embedding")

        if has_embedding_col:
            query = f"""
        INSERT INTO {safe_table} (
            s3_object, embedding, date, time, checksum, model
        """
            # Initialize the list of values corresponding to the columns
            values = [s3_object, embedding, date, time, checksum, model_name]
        else:
            query = f"""
        INSERT INTO {safe_table} (
            s3_object, date, time, checksum
        """
            values = [s3_object, date, time, checksum]

        # If the table has the "_content" column, add related columns to the query
        if data_base.has_column(table_name, "_content"):
            query += ", _content, chunk_start, chunk_end, chunk_md5"
            # Add the corresponding values for these columns
            values.extend([content, start, end, md5])

        # If a saved S3 object key is provided, add the column and its value
        if saved_s3_object is not None:
            query += ", saved_s3_object"
            values.append(saved_s3_object)

        # Close the column list and create the VALUES placeholders dynamically
        query += ") VALUES ({})".format(", ".join(["%s"] * len(values)))

        # Determine the ON CONFLICT clause depending on whether the "_content" column exists
        if data_base.has_column(table_name, "_content"):
            # Use a compound unique key for conflicts when storing chunked content
            query += " ON CONFLICT (s3_object, chunk_start) DO UPDATE SET"
        else:
            # Use only the s3_object key for conflicts in simpler tables
            query += " ON CONFLICT (s3_object) DO UPDATE SET"

        # Specify the columns to update in case of conflict (always update these)
        if has_embedding_col:
            query += """
            embedding = EXCLUDED.embedding,
            date = EXCLUDED.date,
            time = EXCLUDED.time,
            checksum = EXCLUDED.checksum,
            model = EXCLUDED.model
        """
        else:
            query += """
            date = EXCLUDED.date,
            time = EXCLUDED.time,
            checksum = EXCLUDED.checksum
        """

        # If the "_content" column exists, also update all content-related fields
        if data_base.has_column(table_name, "_content"):
            query += """,
            _content = EXCLUDED._content,
            chunk_start = EXCLUDED.chunk_start,
            chunk_end = EXCLUDED.chunk_end,
            chunk_md5 = EXCLUDED.chunk_md5
            """

        # If a saved S3 object key is provided, update it as well
        if saved_s3_object is not None:
            query += ", saved_s3_object = EXCLUDED.saved_s3_object"

        # Finish the query by returning the ID of the inserted or updated row
        query += " RETURNING id;"

        # Execute the query with the prepared values
        cur.execute(query, values)

        # Fetch the inserted/updated ID
        inserted_id = cur.fetchone()[0]  # Fetch the first column of the result

        # Now manage metadata if any
        if metadata:
            unknown_keys = []
            for key, value in metadata.items():
                sql_type = data_base.get_column_type(table_name, key)
                if sql_type is None:
                    unknown_keys.append(key)
                    continue

                if sql_type.upper() in ["INT", "INTEGER"]:
                    try:
                        value = int(value)
                    except (ValueError, TypeError):
                        raise ValueError(
                            f"Metadata '{key}' must be INT but value '{value}' is not."
                        ) from None
                elif not is_string_type(sql_type):
                    # For non-string/non-int types, rely on DB to validate
                    pass

                # Execute the UPDATE query to store metadata in the row with the matching ID
                upd = sql.SQL("UPDATE {} SET {} = %s WHERE id = %s;").format(
                    sql.Identifier(table_name), sql.Identifier(key)
                )
                cur.execute(upd, (value, inserted_id))

            if unknown_keys:
                raise ValueError(
                    f"Unknown metadata key(s) for table '{table_name}': {', '.join(unknown_keys)}"
                )

        conn.commit()
        stored = True

        if not silent:
            logger.debug(
                f"\t--> Stored/Updated embedding in '{table_name}' for '{s3_object}'"
            )
            if metadata:
                logger.debug("\t--> metadata have been added/updated'")
            if saved_s3_object:
                logger.debug(f"\t--> Output saved in {saved_s3_object}'")

    except Exception as e:
        try:
            if conn:
                conn.rollback()
        except Exception as rollback_exc:
            logger.info(f"\t--> Error during rollback: {rollback_exc}")
        logger.info(f"\t--> Error storing embedding for query: {e}")

    finally:
        if cur is not None:
            try:
                cur.close()
            except Exception as close_err:
                logger.info(f"Warning: Failed to close cursor: {close_err}")
        data_base.put_conn(conn)
    return stored


def set_file_checksum(data_base, table_name, s3_object, checksum):
    """Give the chunks just written ("pending:<checksum>") the file's checksum."""
    update = "UPDATE {} SET checksum = %s WHERE s3_object = %s AND checksum = %s"
    table = sql.Identifier(table_name)
    conn = data_base.get_conn()
    try:
        with conn.cursor() as cur:
            params = (checksum, s3_object, f"pending:{checksum}")
            cur.execute(sql.SQL(update).format(table), params)
        conn.commit()
    finally:
        data_base.put_conn(conn)


def _store_text_object(
    data_base, chunks, table_name, bucket_name, s3_key, saved_s3_object, metadata,
    model_name, checksum,
) -> bool:
    """Write the chunks of one text file, then mark the file complete.

    The chunks are written with checksum ``pending:<checksum>`` and get the
    file's checksum only once every one of them is stored. A file cut in the
    middle, by a stop of the server or by a chunk whose write failed (False,
    the chunks stay pending), reads as a mismatch and is written again by
    the next UPDATE.
    """
    stored = [
        store_one_embedding_in_db(
            data_base,
            embedding=chunk["embedding"],
            table_name=table_name,
            bucket_name=bucket_name,
            s3_key=s3_key,
            saved_s3_object=saved_s3_object,
            content=chunk["text"],
            start=chunk["start"],
            end=chunk["end"],
            md5=chunk["md5"],
            metadata=metadata,
            model_name=model_name,
            checksum=f"pending:{checksum}",
        )
        for chunk in sorted(chunks, key=lambda chunk: chunk["start"])
    ]
    s3_object = f"{bucket_name}/{s3_key}"
    if not all(stored):
        logger.warning(
            "%d of %d chunks of '%s' were not stored in '%s': the file stays "
            "pending and is written again by the next UPDATE",
            stored.count(False), len(stored), s3_object, table_name,
        )
        return False
    set_file_checksum(data_base, table_name, s3_object, checksum)
    return True


#: Metadata the server itself writes on the objects it stores: the upload route
#: (``filename``, ``project_id``) and the upload record of an intake
#: (``upload_manifest_id``). No user named them as columns.
_SERVER_OBJECT_METADATA = frozenset({"filename", "project_id", "upload_manifest_id"})


def _column_metadata(data_base, table_name, metadata):
    """The object's metadata without the server's own keys, unless the table
    has a column of that name. Any other key without a column stays an error:
    the user set it."""
    return {
        key: value
        for key, value in metadata.items()
        if key not in _SERVER_OBJECT_METADATA or data_base.has_column(table_name, key)
    }


def store_embeddings_in_db(
    data_base,
    embeddings,
    table_name,
    bucket_name,
    s3_keys,
    saved_s3_objects,
    modality_name,
    checksums,
    model_name,
    metadata_list=None,
):
    """
    Store embeddings in the database depending on the data modality.

    Parameters:
    - data_base: Database manager object
    - embeddings: List of embeddings (or list of list of chunk embeddings for text)
    - table_name: Name of the SQL table
    - bucket_name: Name of the S3 bucket
    - s3_keys: List of S3 object keys corresponding to the data
    - modality_name: Either 'image', 'text', or 'text_file'
    - metadata_list: Optional list of metadata dictionaries, one per S3 object
    """
    if metadata_list is None:
        metadata_list = [{} for _ in s3_keys]
    metadata_list = [
        _column_metadata(data_base, table_name, metadata) for metadata in metadata_list
    ]

    if modality_name in ("image", "tomography", "volume"):
        # One embedding per image file
        for embedding, s3_key, saved_s3_object, metadata, checksum in zip(
            embeddings,
            s3_keys,
            saved_s3_objects,
            metadata_list,
            checksums,
            strict=False,
        ):
            # print(f"storing embedding for {s3_key}... ")
            store_one_embedding_in_db(
                data_base,
                embedding=embedding,
                table_name=table_name,
                bucket_name=bucket_name,
                s3_key=s3_key,
                saved_s3_object=saved_s3_object,
                content=None,
                metadata=metadata,
                model_name=model_name,
                checksum=checksum,
                silent=False,
            )

    elif modality_name in ("text", "text_file", "text file"):
        # Multiple embeddings per file (one per text chunk)
        for chunked_embeddings, s3_key, saved_s3_object, metadata, checksum in zip(
            embeddings,
            s3_keys,
            saved_s3_objects,
            metadata_list,
            checksums,
            strict=False,
        ):
            _store_text_object(
                data_base, chunked_embeddings, table_name, bucket_name, s3_key,
                saved_s3_object, metadata, model_name, checksum,
            )

    else:
        raise ValueError(
            f"Unsupported modality '{modality_name}' for embedding storage."
        )


def check_status_db(bucket_name, s3_key, checksum, data_base, table_name):
    conn = data_base.get_conn()
    cur = None
    try:
        cur = conn.cursor()
        s3_object = f"{bucket_name}/{s3_key}"  # Full S3 path

        # Query to get the existing checksum for this S3 object
        query = sql.SQL("SELECT checksum FROM {} WHERE s3_object = %s;").format(
            sql.Identifier(table_name)
        )
        cur.execute(query, (s3_object,))
        results = cur.fetchall()

        # If no rows exist yet for this object, report as not_found (not mismatch)
        if not results:
            return {
                "status": "not_found",
                "message": f"No entry found in table '{table_name}' for key: {s3_object}",
            }

        # Extract checksums into a list (flatten from rows)
        db_checksums = [row[0] for row in results]

        # print(f"{checksum=} <=> {db_checksums=}")

        if checksum in db_checksums:
            return {"status": "match", "message": f"Checksum match for '{s3_object}'."}
        else:
            return {
                "status": "mismatch",
                "message": f"Checksum mismatch for '{s3_object}': expected '{checksum}', found {db_checksums}",
            }

    except Exception as e:
        return {
            "status": "error",
            "message": f"Exception occurred during DB check: {e}",
        }
    finally:
        if cur is not None:
            try:
                cur.close()
            except Exception as close_err:
                logger.info(f"Warning: failed to close cursor: {close_err}")
        data_base.put_conn(conn)


def check_S3_object_status_in_db(
    path_to_bucket, s3_objects, checksums, buckets_cfg: BucketsCfg
):

    selected_fields = ["data_base", "table_name"]
    data_base, table_name = buckets_cfg.get(path_to_bucket, fields=selected_fields)
    status = []
    for i, s3_object in enumerate(s3_objects):
        _, s3_key = s3_object.replace("s3://", "").split("/", 1)
        status.append(
            check_status_db(path_to_bucket, s3_key, checksums[i], data_base, table_name)
        )
    return status
