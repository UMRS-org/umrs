"""Databases from before the username was part of the database name.

An experience once used ``<xp_name>_<sql_username>``; now it uses
``<xp_name>_<sql_username>_<username>``. Nothing in an old database says whose
it is, so the server never takes one over by itself. It reports the old
databases that its config files would have used, and an administrator gives each
one to its owner: ``umrs-server admin database assign NAME --user USERNAME``.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

import psycopg2
from psycopg2 import sql

from umrs.server.config import get_umrs_server_db_name
from umrs.server.sql import _server_bootstrap_lock, admin_connection, drop_db
from umrs.shared.config_identity import (
    NAME_BYTES,
    database_names,
    stored_name,
    too_long,
)
from umrs.shared.sql_helpers import create_db_name, is_api_buckets_db

logger = logging.getLogger(__name__)

_SYSTEM_DATABASES = frozenset({"postgres", "template0", "template1"})


class AssignError(RuntimeError):
    """The old database was not assigned; nothing was changed."""


@dataclass
class OldDatabase:
    name: str
    #: ``(username, xp_name)`` of every experience that spells this name.
    used_by: list[tuple[str, str]] = field(default_factory=list)


def present_databases(users: list[dict[str, Any]]) -> frozenset[str]:
    """The databases the config files of *users* name now. None of them is an
    old one, also when the name looks like it. Take them before
    ``check_duplicated_database`` drops experiences."""
    return frozenset(
        stored_name(name) for user in users for name in database_names(user)
    )


def _spelled_by(
    users: list[dict[str, Any]], present: frozenset[str]
) -> dict[str, OldDatabase]:
    """The old names the config files of *users* spell."""
    spelled: dict[str, OldDatabase] = {}
    for user in users:
        for xp in user["experiences"]:
            name = stored_name(create_db_name(xp["sql_username"], xp["xp_name"]))
            if name in present or name in _SYSTEM_DATABASES or is_api_buckets_db(name):
                continue
            entry = spelled.setdefault(name, OldDatabase(name))
            entry.used_by.append((user["username"], xp["xp_name"]))
    return spelled


def find_old_databases(
    users: list[dict[str, Any]], present: frozenset[str]
) -> list[OldDatabase]:
    """The old databases that exist, of the ones *users* spell. *present* is
    the answer of :func:`present_databases`."""
    spelled = _spelled_by(users, present)
    if not spelled:
        return []
    with admin_connection() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT datname FROM pg_database WHERE datname = ANY(%s::name[]);",
            (list(spelled),),
        )
        there = {row[0] for row in cur.fetchall()}
    there.discard(get_umrs_server_db_name())
    return [entry for name, entry in sorted(spelled.items()) if name in there]


def old_database_notices(
    users: list[dict[str, Any]], present: frozenset[str]
) -> list[dict[str, Any]]:
    """One entry for each experience that an old database may belong to, in the
    form of ``configure_user``'s modality errors. The experience works, but its
    rows may be in the old database."""
    try:
        found = find_old_databases(users, present)
    except (psycopg2.Error, ValueError) as exc:
        logger.warning("Old databases not looked up: %s", exc)
        return []
    notices = []
    for old in found:
        logger.warning(
            "Old database '%s' has no username in its name and is not used."
            " Experiences with that name: %s. Assign it to its owner:"
            " umrs-server admin database assign %s --user USERNAME",
            old.name,
            ", ".join(f"{user}/{xp}" for user, xp in old.used_by),
            old.name,
        )
        notices += [_notice(old.name, user, xp) for user, xp in old.used_by]
    return notices


def _notice(name: str, username: str, xp_name: str) -> dict[str, Any]:
    return {
        "username": username,
        "xp_name": xp_name,
        "modality": "database",
        "notice": True,
        "error": (
            f"NOT USED: the older database '{name}' exists. Objects indexed into it"
            " do not show in this experience. If they are yours, ask an administrator"
            f" to run: umrs-server admin database assign {name} --user {username}"
        ),
    }


# -- assign --------------------------------------------------------------------


def assigned_name(old: str, username: str) -> str:
    """The name under which the server looks for *old* once *username* owns it."""
    return f"{old}_{username}".replace(" ", "_").lower()


def _databases(cur: Any, *names: str) -> set[str]:
    cur.execute(
        "SELECT datname FROM pg_database WHERE datname = ANY(%s::name[]);",
        (list(names),),
    )
    return {row[0] for row in cur.fetchall()}


def _has_rows(db_name: str) -> bool:
    with admin_connection(db_name) as conn, conn.cursor() as cur:
        cur.execute("SELECT tablename FROM pg_tables WHERE schemaname = 'public';")
        for (table,) in cur.fetchall():
            cur.execute(
                sql.SQL("SELECT EXISTS (SELECT 1 FROM public.{});").format(
                    sql.Identifier(table)
                )
            )
            if cur.fetchone()[0]:
                return True
    return False


def _aside_name(target: str) -> str:
    suffix = time.strftime("_aside_%Y%m%d%H%M%S")
    return target[: NAME_BYTES - len(suffix)] + suffix


def _checked_aside(conn: Any, old: str, target: str, set_aside: bool) -> str | None:
    """The other name for the database that is at *target* now, None without
    one. :class:`AssignError` when the rename must not go on."""
    with conn.cursor() as cur:
        there = _databases(cur, old, target)
    if old not in there:
        raise AssignError(f"There is no database '{old}'")
    if target not in there:
        return None
    if not set_aside and _has_rows(target):
        raise AssignError(
            f"'{target}' exists and holds rows. Add --set-aside to keep it"
            f" under another name and use '{old}' in its place"
        )
    return _aside_name(target)


def _rename(conn: Any, pairs: list[tuple[str, str]]) -> None:
    """All renames, or none."""
    conn.autocommit = False
    try:
        with conn, conn.cursor() as cur:
            for before, after in pairs:
                cur.execute(
                    sql.SQL("ALTER DATABASE {} RENAME TO {};").format(
                        sql.Identifier(before), sql.Identifier(after)
                    )
                )
    except psycopg2.errors.ObjectInUse as exc:
        raise AssignError(
            f"{str(exc).strip()}\nStop the UMRS servers and the RAG service that use"
            " this PostgreSQL first, or add --disconnect and restart them afterwards."
            " An old database that is in use belongs to a user of another server"
        ) from exc
    finally:
        conn.autocommit = True


def _disconnect(conn: Any, db_name: str) -> None:
    with conn.cursor() as cur:
        cur.execute(
            "SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname = %s;",
            (db_name,),
        )


def _refuse_other_than_old(old: str, target: str, present: frozenset[str]) -> None:
    other = _SYSTEM_DATABASES | {get_umrs_server_db_name()} | present
    if old in other or is_api_buckets_db(old):
        raise AssignError(f"'{old}' is in use; it is not an old database")
    if too_long(target):
        raise AssignError(f"The new name '{target}' is longer than {NAME_BYTES} bytes")


def assign_old_database(
    old: str,
    username: str,
    present: frozenset[str] = frozenset(),
    set_aside: bool = False,
    disconnect: bool = False,
) -> str:
    """Rename *old* to the database of *username*; the new name. *present*: the
    answer of :func:`present_databases`.

    A database that has the new name already was made by a server that started
    without the old one. It is dropped when it holds no rows; *set_aside* keeps it
    under another name, and is needed when it holds some. *disconnect* ends the
    connections to it; those to *old* always refuse the command."""
    target = assigned_name(old, username)
    _refuse_other_than_old(old, target, present)
    with admin_connection() as conn, _server_bootstrap_lock(conn):
        aside = _checked_aside(conn, old, target, set_aside)
        if aside is None:
            _rename(conn, [(old, target)])
            return target
        if disconnect:
            _disconnect(conn, target)
        _rename(conn, [(target, aside), (old, target)])
    if set_aside:
        logger.warning("The database '%s' used before is now '%s'", target, aside)
    else:
        drop_db(aside)
    return target


__all__ = [
    "AssignError",
    "OldDatabase",
    "assign_old_database",
    "assigned_name",
    "find_old_databases",
    "old_database_notices",
    "present_databases",
]
