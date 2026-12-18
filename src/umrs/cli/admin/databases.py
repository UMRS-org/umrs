"""``umrs-server admin database`` and ``admin config check``: what the user
config files name in the database.

    umrs-server admin config check
    umrs-server admin database list-old
    umrs-server admin database assign NAME --user USERNAME
        [--set-aside] [--disconnect] [--yes]
"""

from __future__ import annotations

import argparse
import sys
from typing import Any

from umrs.admin.user_store import UserStore

EXIT_OK = 0
EXIT_PROBLEMS = 1
EXIT_USAGE = 2


def _config_users(args: argparse.Namespace) -> list[dict[str, Any]]:
    from umrs.shared.json_config import load_server_cfg_file

    if not args.server_config:
        sys.exit("error: no server configuration found; give it with --config")
    try:
        return load_server_cfg_file(args.server_config)[1]
    except (OSError, ValueError) as exc:
        sys.exit(f"error: {exc}")


def cmd_config_check(args: argparse.Namespace, _store: UserStore) -> int:
    """The check the server makes at its start, without a change or a database."""
    from umrs.server.maintenance import (
        check_duplicated_database,
        format_modality_errors,
    )

    users = _config_users(args)
    errors: list[dict[str, Any]] = []
    check_duplicated_database(users, errors)
    if errors:
        print(format_modality_errors(errors))
        return EXIT_PROBLEMS
    print(f"ok: {len(users)} user config file(s), every experience can be used")
    return EXIT_OK


def cmd_list_old(args: argparse.Namespace, _store: UserStore) -> int:
    from umrs.server.old_databases import find_old_databases, present_databases

    users = _config_users(args)
    found = find_old_databases(users, present_databases(users))
    for old in found:
        print(old.name)
        for username, xp_name in old.used_by:
            print(f"    named by the experience {xp_name!r} of {username}")
    if not found:
        print("No old database is left that the user config files name.")
    return EXIT_OK


def _confirmed(
    args: argparse.Namespace, target: str, users: list[dict[str, Any]]
) -> bool:
    from umrs.cli.admin.main import _confirm
    from umrs.shared.config_identity import database_names

    named = any(
        user["username"] == args.user and target in database_names(user)
        for user in users
    )
    if not named:
        print(
            f"warning: no experience in the config file of {args.user} opens {target}",
            file=sys.stderr,
        )
    return _confirm(
        f"Give all rows of {args.name!r} to {args.user!r}, as {target!r}?", args.yes
    )


def cmd_assign(args: argparse.Namespace, _store: UserStore) -> int:
    from umrs.server.old_databases import (
        AssignError,
        assign_old_database,
        assigned_name,
        present_databases,
    )

    users = _config_users(args)
    if args.user not in {user["username"] for user in users}:
        print(f"error: no config file for user {args.user!r}", file=sys.stderr)
        return EXIT_USAGE
    if not _confirmed(args, assigned_name(args.name, args.user), users):
        print("aborted", file=sys.stderr)
        return EXIT_PROBLEMS
    try:
        target = assign_old_database(
            args.name,
            args.user,
            present_databases(users),
            set_aside=args.set_aside,
            disconnect=args.disconnect,
        )
    except AssignError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_PROBLEMS
    print(f"ok: {args.name} is now {target}. Restart the UMRS servers.")
    return EXIT_OK


def add_database_parsers(database_sub: argparse._SubParsersAction) -> None:
    list_p = database_sub.add_parser(
        "list-old",
        help="Old databases without a username in their name, and who names them",
    )
    list_p.set_defaults(func=cmd_list_old)

    assign_p = database_sub.add_parser(
        "assign",
        help="Give one old database to one user",
    )
    assign_p.add_argument(
        "name", help="Name of the old database, as list-old prints it"
    )
    assign_p.add_argument("--user", required=True, help="The user it belongs to")
    assign_p.add_argument(
        "--set-aside",
        action="store_true",
        help="When the user has newer rows already: keep them in a database with "
        "another name. Without this nothing is changed then",
    )
    assign_p.add_argument(
        "--disconnect",
        action="store_true",
        help="End the connections of running servers to the database the user has "
        "now. Restart the servers afterwards",
    )
    assign_p.add_argument("--yes", "-y", action="store_true", help="Do not ask")
    assign_p.set_defaults(func=cmd_assign)


def add_config_check_parser(config_sub: argparse._SubParsersAction) -> None:
    check_p = config_sub.add_parser(
        "check",
        help="Check the database names in every user config file, as the server does",
    )
    check_p.set_defaults(func=cmd_config_check)


__all__ = ["add_config_check_parser", "add_database_parsers"]
