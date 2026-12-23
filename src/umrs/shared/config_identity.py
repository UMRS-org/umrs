"""What an experience of a user config file may name in the database: its SQL
role, its database and the metadata columns of its tables.

``experience_problems`` is the one check. The upload of a config file, the
start of the server, a reload and the RAG service all use it.
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Container, Iterable
from typing import Any

from umrs.shared.sql_helpers import create_db_name, reserved_for_api_buckets

#: PostgreSQL keeps this many bytes of a name and drops the rest silently.
NAME_BYTES = 63

#: Roles of the database server and of the platform (``migrations/``,
#: ``deploy/``, ``server/config.py``). The server adds the ones it was
#: configured with, see ``umrs.server.config.database_service_roles``.
SERVICE_ROLES = frozenset(
    {
        "litellm",
        "none",
        "postgres",
        "public",
        "umrs",
        "umrs_api",
        "umrs_audit_reader",
        "umrs_infer",
        "umrs_server_db_user",
    }
)

#: Put before the variable of a service connection string whose user the server
#: cannot read (``umrs.server.config.database_service_roles``). No role has this
#: name. While one is there, no experience is used: its role may be that user.
UNREADABLE_ROLE = "?unreadable:"

#: Types a metadata column may have: the ones of the demos and documents, and
#: the plain types PostgreSQL reports for a table (a client that recovers a lost
#: experience writes these).
METADATA_TYPES = (
    "BIGINT",
    "BOOL",
    "BOOLEAN",
    "CHAR",
    "CHARACTER",
    "CHARACTER VARYING",
    "DATE",
    "DECIMAL",
    "DOUBLE PRECISION",
    "FLOAT",
    "INT",
    "INTEGER",
    "JSON",
    "JSONB",
    "NUMERIC",
    "REAL",
    "SMALLINT",
    "TEXT",
    "TIME",
    "TIME WITHOUT TIME ZONE",
    "TIMESTAMP",
    "TIMESTAMP WITH TIME ZONE",
    "TIMESTAMP WITHOUT TIME ZONE",
    "TIMESTAMPTZ",
    "UUID",
    "VARCHAR",
)
_SIZED_TYPES = frozenset(
    {"CHAR", "CHARACTER", "CHARACTER VARYING", "DECIMAL", "NUMERIC", "VARCHAR"}
)
_SIZED = re.compile(r"([A-Z ]+?) ?\( ?([0-9]{1,5})(?: ?, ?([0-9]{1,4}))? ?\)")

#: Columns every embedding table has.
_TABLE_COLUMNS = frozenset({"id", "s3_object", "checksum", "date", "time"})

_SQL_USERNAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*")
_XP_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_. -]*")
_COLUMN_NAME = re.compile(r"[^\W\d][\w$]*")
_UPPER_ASCII = re.compile(r"[A-Z]+")


class ConfigRefused(ValueError):
    """The server does not use this experience of a config file. The others, and
    the other users, are not concerned."""


def too_long(name: str) -> bool:
    return len(name.encode("utf-8")) > NAME_BYTES


def stored_name(name: str) -> str:
    """*name* as PostgreSQL keeps it."""
    return name.encode("utf-8")[:NAME_BYTES].decode("utf-8", errors="ignore")


def _is_service_role(role: str, service_roles: Iterable[str]) -> bool:
    name = role.casefold()
    known = SERVICE_ROLES | {service.casefold() for service in service_roles}
    return name in known or name.startswith("pg_")


def unreadable_services(service_roles: Iterable[str]) -> list[str]:
    """The variables of the service connection strings with no user to read."""
    return sorted(
        role.removeprefix(UNREADABLE_ROLE)
        for role in service_roles
        if role.startswith(UNREADABLE_ROLE)
    )


def _role_problem(role: str, service_roles: Iterable[str]) -> str | None:
    unreadable = unreadable_services(service_roles)
    if unreadable:
        return (
            f"the server reads no user in the connection string of {', '.join(unreadable)};"
            " it uses no experience until an administrator names the user there"
        )
    if not _SQL_USERNAME.fullmatch(role) or too_long(role):
        return (
            f"sql_username {role!r} is not a plain name (letters, digits, '_',"
            f" '-' and '.', at most {NAME_BYTES})"
        )
    if _is_service_role(role, service_roles):
        return f"sql_username {role!r} is a role of the database server or the platform"
    return None


def _database_problem(
    role: str, xp_name: str, username: str, long_names_in_use: Container[str]
) -> str | None:
    if not _XP_NAME.fullmatch(xp_name):
        return (
            f"xp_name {xp_name!r} is not a plain name"
            " (letters, digits, spaces, '_', '-' and '.')"
        )
    if reserved_for_api_buckets(role, xp_name, username):
        return f"sql_username {role!r} or the database name is reserved for API buckets"
    db_name = create_db_name(role, xp_name, username)
    if too_long(db_name) and db_name not in long_names_in_use:
        return (
            f"the database name {db_name!r} (xp_name, sql_username and username)"
            f" is longer than {NAME_BYTES} bytes; use a shorter xp_name or sql_username"
        )
    return None


def _checked_type(raw: str) -> str | None:
    """*raw* in one spelling, None for a type that is not allowed."""
    spelled = " ".join(raw.upper().split())
    if spelled in METADATA_TYPES:
        return spelled
    sized = _SIZED.fullmatch(spelled)
    if sized is None or sized[1] not in _SIZED_TYPES:
        return None
    sizes = ", ".join(size for size in sized.groups()[1:] if size)
    return f"{sized[1]}({sizes})"


def metadata_columns(sql_cfg: dict[str, Any]) -> list[dict[str, str]]:
    """The ``meta_data`` columns as the table gets them: the name as PostgreSQL
    folds it, the type in one spelling. :class:`ConfigRefused` for another name
    or type."""
    columns: list[dict[str, str]] = []
    taken = set(_TABLE_COLUMNS)
    for column in sql_cfg.get("meta_data") or []:
        raw_name, raw_type = str(column.get("name")), str(column.get("type"))
        name = _UPPER_ASCII.sub(lambda part: part[0].lower(), raw_name)
        if not _COLUMN_NAME.fullmatch(name) or too_long(name):
            raise ConfigRefused(f"metadata column {raw_name!r} is not a plain name")
        if name in taken:
            raise ConfigRefused(f"metadata column {raw_name!r} exists already")
        kind = _checked_type(raw_type)
        if kind is None:
            raise ConfigRefused(
                f"type {raw_type!r} of metadata column {raw_name!r} is not allowed."
                f" Allowed: {', '.join(METADATA_TYPES)}"
            )
        taken.add(name)
        columns.append({"name": name, "type": kind})
    return columns


def _metadata_problems(xp: dict[str, Any]) -> list[str]:
    found = []
    for modality in xp.get("modalities") or []:
        try:
            metadata_columns(modality.get("sql") or {})
        except ConfigRefused as exc:
            found.append(str(exc))
    return found


def experience_problems(
    xp: dict[str, Any],
    username: str,
    service_roles: Iterable[str] = (),
    long_names_in_use: Container[str] = (),
) -> list[str]:
    """Why the server must not use the experience *xp* of *username*; empty when
    it may. *service_roles*: more roles that are not for experiences.
    *long_names_in_use*: names of databases over ``NAME_BYTES`` to accept,
    because they worked before this check."""
    role, xp_name = str(xp.get("sql_username", "")), str(xp.get("xp_name", ""))
    found = [
        _role_problem(role, service_roles),
        _database_problem(role, xp_name, username, long_names_in_use),
        *_metadata_problems(xp),
    ]
    return [problem for problem in found if problem]


def config_problems(
    config: dict[str, Any],
    service_roles: Iterable[str] = (),
    long_names_in_use: Container[str] = (),
) -> list[str]:
    """``experience_problems`` of every experience, with its name in front."""
    roles = tuple(service_roles)
    username = str(config.get("username", ""))
    return [
        f"experience {str(xp.get('xp_name'))!r}: {problem}"
        for xp in config.get("experiences") or []
        for problem in experience_problems(xp, username, roles, long_names_in_use)
    ]


def database_names(config: dict[str, Any]) -> set[str]:
    """The databases the experiences of a config file use."""
    username = str(config.get("username", ""))
    return {
        create_db_name(str(xp["sql_username"]), str(xp["xp_name"]), username)
        for xp in config.get("experiences") or []
        if "sql_username" in xp and "xp_name" in xp
    }


def long_names_in_use(users: Iterable[dict[str, Any]]) -> set[str]:
    """Database names over ``NAME_BYTES`` that no second user of *users* shares
    once PostgreSQL cuts them. They worked before ``experience_problems``
    refused them, so a config file keeps one that is its own after the cut."""
    names = [
        (name, user["username"]) for user in users for name in database_names(user)
    ]
    owners: dict[str, set[str]] = {}
    for name, username in names:
        owners.setdefault(stored_name(name), set()).add(username)
    return {name for name, _ in names if len(owners[stored_name(name)]) == 1}


#: The longest username that still gets a database: ``d_u_<username>``.
MAX_USERNAME_BYTES = NAME_BYTES - len("d_u_")


def default_experience(username: str) -> tuple[str, str]:
    """``(xp_name, sql_username)`` of the experience a new config file gets.
    The username is the role when the database name fits in ``NAME_BYTES``.
    A longer username gets a short role made from it, then the xp_name ``d``
    and a role as short as it must be. :class:`ConfigRefused` for a username
    over ``MAX_USERNAME_BYTES``: no database name fits it."""
    if not too_long(create_db_name(username, "default", username)):
        return "default", username
    # A name made from the username, not a secret.
    role = "u" + uuid.uuid5(uuid.NAMESPACE_OID, username).hex[:8]
    if not too_long(create_db_name(role, "default", username)):
        return "default", role
    for size in range(len(role), 0, -1):
        if not too_long(create_db_name(role[:size], "d", username)):
            return "d", role[:size]
    raise ConfigRefused(
        f"the username {username!r} is too long: a database name fits a username"
        f" of at most {MAX_USERNAME_BYTES} bytes"
    )


__all__ = [
    "MAX_USERNAME_BYTES",
    "METADATA_TYPES",
    "NAME_BYTES",
    "SERVICE_ROLES",
    "UNREADABLE_ROLE",
    "ConfigRefused",
    "config_problems",
    "database_names",
    "default_experience",
    "experience_problems",
    "long_names_in_use",
    "metadata_columns",
    "stored_name",
    "too_long",
    "unreadable_services",
]
