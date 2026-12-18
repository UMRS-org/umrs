"""Databases from before the username was part of the database name.

An experience once used ``<xp_name>_<sql_username>``; now it uses
``<xp_name>_<sql_username>_<username>``. Nothing in an old database says whose
it is, so the server never takes one over by itself and tells only the
administrator about it. An old database is one that the role of an experience
owns and that the experience spells the old way. An administrator gives each one
to its owner: ``umrs-server admin database assign NAME --user USERNAME``.

Several servers may share one PostgreSQL, and a server does not know the config
files of the others. So a database that may be in use by any of them is never an
old one: a database a server marked as in use (``CURRENT_DATABASE_MARK``), one
whose name may be the current name of a database of its owner role
(``<xp_name>_<role>_<username>``, or a name PostgreSQL may have cut), and, in
the list, one that has a connection now.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any

import psycopg2
from psycopg2 import sql

from umrs.server.config import database_service_names
from umrs.server.sql import (
    CURRENT_DATABASE_MARK,
    _server_bootstrap_lock,
    admin_connection,
    drop_db,
    mark_current_database,
)
from umrs.shared.config_identity import (
    NAME_BYTES,
    database_names,
    long_names_in_use,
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
    #: The role that owns it.
    owner: str = ""
    #: ``(username, xp_name)`` of every experience of that role that spells it.
    used_by: list[tuple[str, str]] = field(default_factory=list)


def present_databases(users: list[dict[str, Any]]) -> frozenset[str]:
    """The databases the config files of *users* name now. None of them is an
    old one, also when the name looks like it. Take them before
    ``check_duplicated_database`` drops experiences."""
    return frozenset(
        stored_name(name) for user in users for name in database_names(user)
    )


def _not_old(present: frozenset[str]) -> frozenset[str]:
    """Databases that are never old ones: the ones of the database server, of
    this deployment and of the config files now."""
    return _SYSTEM_DATABASES | database_service_names() | present


def _spelled_by(
    users: list[dict[str, Any]], present: frozenset[str]
) -> dict[str, list[tuple[str, str, str]]]:
    """The old names the config files of *users* spell, each with the
    ``(username, xp_name, sql_username)`` that spell it."""
    spelled: dict[str, list[tuple[str, str, str]]] = {}
    not_old = _not_old(present)
    for user in users:
        for xp in user["experiences"]:
            role = xp["sql_username"]
            name = stored_name(create_db_name(role, xp["xp_name"]))
            if name in not_old or is_api_buckets_db(name):
                continue
            spelled.setdefault(name, []).append((user["username"], xp["xp_name"], role))
    return spelled


@dataclass(frozen=True)
class _Facts:
    owner: str
    #: Marked as in use by a server (``CURRENT_DATABASE_MARK``).
    marked: bool
    #: Somebody is connected to it now.
    connected: bool


_FACTS = """
    SELECT d.datname, pg_get_userbyid(d.datdba),
           shobj_description(d.oid, 'pg_database') IS NOT DISTINCT FROM %(mark)s,
           EXISTS (SELECT 1 FROM pg_stat_activity a
                   WHERE a.datid = d.oid AND a.pid <> pg_backend_pid())
    FROM pg_database d WHERE d.datname = ANY(%(names)s::name[]);
"""


def _facts(cur: Any, names: list[str]) -> dict[str, _Facts]:
    """What decides whether each database of *names* that exists is an old one."""
    cur.execute(_FACTS, {"mark": CURRENT_DATABASE_MARK, "names": names})
    return {name: _Facts(*facts) for name, *facts in cur.fetchall()}


def _may_be_current_name(name: str, owner: str) -> bool:
    """True when *name* may be the name a server uses now for a database of
    *owner*: ``<xp_name>_<owner>_<username>``, or a name PostgreSQL may have cut
    (a cut keeps whole characters, so it is at most 3 bytes short)."""
    if len(name.encode("utf-8")) > NAME_BYTES - 4:
        return True
    role = re.escape(owner.lower().replace(" ", "_"))
    return re.fullmatch(f".+_{role}_.+", name.lower(), re.DOTALL) is not None


def _in_use_reason(name: str, facts: _Facts) -> str | None:
    """Why the database *name* may be in use by a server; None when it is not."""
    if facts.marked:
        return "a server marked it as the database of an experience in use"
    if _may_be_current_name(name, facts.owner):
        return (
            f"its name may be the one of a database in use of the role"
            f" '{facts.owner}' (<xp_name>_<role>_<username>, or cut by PostgreSQL)"
        )
    return None


def find_old_databases(
    users: list[dict[str, Any]], present: frozenset[str]
) -> list[OldDatabase]:
    """The old databases that exist, of the ones *users* spell: each with the
    experiences whose role owns it. *present* is the answer of
    :func:`present_databases`."""
    spelled = _spelled_by(users, present)
    if not spelled:
        return []
    with admin_connection() as conn, conn.cursor() as cur:
        facts = _facts(cur, list(spelled))
    found = []
    for name, fact in sorted(facts.items()):
        if fact.connected or _in_use_reason(name, fact):
            continue
        used_by = [(user, xp) for user, xp, role in spelled[name] if role == fact.owner]
        if used_by:
            found.append(OldDatabase(name, fact.owner, used_by))
    return found


def log_old_databases(users: list[dict[str, Any]], present: frozenset[str]) -> None:
    """Tell the administrator about each old database: the experiences it may
    belong to show no rows of it until it is assigned."""
    try:
        found = find_old_databases(users, present)
    except (psycopg2.Error, ValueError) as exc:
        logger.warning("Old databases not looked up: %s", exc)
        return
    for old in found:
        logger.warning(
            "Old database '%s' has no username in its name and is not used."
            " Experiences of its role: %s. Assign it to its owner:"
            " umrs-server admin database assign %s --user USERNAME",
            old.name,
            ", ".join(f"{user}/{xp}" for user, xp in old.used_by),
            old.name,
        )


# -- assign --------------------------------------------------------------------


def assign_targets(
    old: str, username: str, users: list[dict[str, Any]]
) -> dict[str, str]:
    """For each role of an experience of *username* that spells *old*, the
    name under which the server looks for *old* once *username* owns it: the
    name PostgreSQL keeps. :class:`AssignError` for a name over ``NAME_BYTES``
    that another user's config file shares once cut."""
    targets = {}
    for user in users:
        if user["username"] != username:
            continue
        for xp in user["experiences"]:
            role, xp_name = xp["sql_username"], xp["xp_name"]
            if stored_name(create_db_name(role, xp_name)) == old:
                targets[role] = _target(create_db_name(role, xp_name, username), users)
    return targets


def _target(name: str, users: list[dict[str, Any]]) -> str:
    if too_long(name) and name not in long_names_in_use(users):
        raise AssignError(
            f"The new name '{name}' is longer than {NAME_BYTES} bytes and another"
            " config file names the same database once it is cut"
        )
    return stored_name(name)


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


def _checked_target(conn: Any, old: str, targets: dict[str, str]) -> str:
    """The target of the role that owns *old*. :class:`AssignError` when no
    experience of that role spells it, or when a server may use it now."""
    with conn.cursor() as cur:
        facts = _facts(cur, [old]).get(old)
    if facts is None:
        raise AssignError(f"There is no database '{old}'")
    if facts.owner not in targets:
        raise AssignError(
            f"'{old}' is owned by the role '{facts.owner}'; no experience of the user"
            " with that role spells it, so it is not an old database of the user"
        )
    reason = _in_use_reason(old, facts)
    if reason:
        raise AssignError(
            f"'{old}' may be in use by a server, so it is not an old database:"
            f" {reason}. An administrator who knows whose it is renames it by hand"
        )
    return targets[facts.owner]


def _checked_aside(conn: Any, old: str, target: str, set_aside: bool) -> str | None:
    """The other name for the database that is at *target* now, None without
    one. :class:`AssignError` when the rename must not go on."""
    with conn.cursor() as cur:
        there = _databases(cur, target)
    if target not in there:
        return None
    if not set_aside and _has_rows(target):
        raise AssignError(
            f"'{target}' exists and holds rows. Add --set-aside to keep it"
            f" under another name and use '{old}' in its place"
        )
    return _aside_name(target)


def _rename(conn: Any, pairs: list[tuple[str, str]]) -> None:
    """All renames, or none. The last new name is marked as in use."""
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
    with conn.cursor() as cur:
        mark_current_database(cur, pairs[-1][1])


def _disconnect(conn: Any, db_name: str) -> None:
    with conn.cursor() as cur:
        cur.execute(
            "SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname = %s;",
            (db_name,),
        )


def _refuse_other_than_old(old: str, present: frozenset[str]) -> None:
    if old in _not_old(present) or is_api_buckets_db(old):
        raise AssignError(f"'{old}' is in use; it is not an old database")


def assign_old_database(
    old: str,
    username: str,
    users: list[dict[str, Any]],
    set_aside: bool = False,
    disconnect: bool = False,
) -> str:
    """Rename *old* to the database of *username*; the new name. *users*: the
    config files of the server. *old* must be owned by the role of an experience
    of *username* that spells it (:func:`assign_targets`).

    A database that has the new name already was made by a server that started
    without the old one. It is dropped when it holds no rows; *set_aside* keeps it
    under another name, and is needed when it holds some. *disconnect* ends the
    connections to it; those to *old* always refuse the command."""
    _refuse_other_than_old(old, present_databases(users))
    targets = assign_targets(old, username, users)
    if not targets:
        raise AssignError(f"No experience of {username!r} spells '{old}'")
    with admin_connection() as conn, _server_bootstrap_lock(conn):
        target = _checked_target(conn, old, targets)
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
    "assign_targets",
    "find_old_databases",
    "log_old_databases",
    "present_databases",
]
