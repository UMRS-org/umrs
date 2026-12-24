"""``umrs-server admin user diff`` and ``user export --to-json`` (U-2).

``diff`` compares the user files with the ``users`` rows of one venue and
ends with 1 when they differ. It prints user ids and field names only.
``export --to-json`` writes the rows as the user files, which is the way
back from ``UMRS_USER_STORE_AUTHORITY=pg`` to ``json``.
"""

from __future__ import annotations

import argparse
import json
import sys

from umrs.admin.user_authority import (
    AUTHORITY_ENV,
    UserStoreUnavailable,
    pg_is_authority,
)
from umrs.admin.user_store import UserStore

EXIT_DRIFT = 1
EXIT_REFUSED = 2
EXIT_UNAVAILABLE = 3


def _scoped(args: argparse.Namespace, store: UserStore) -> UserStore:
    """The store for ``--venue``, else the site's own venue."""
    venue = getattr(args, "venue", None)
    return store if venue is None else UserStore(store.dir, venue=venue)


def _unavailable(exc: Exception) -> int:
    print(f"error: {exc}", file=sys.stderr)
    return EXIT_UNAVAILABLE


def _drift_json(drift) -> dict:
    return {
        "venue": drift.venue,
        "drift": drift.drifted,
        "missing_in_pg": list(drift.missing_in_pg),
        "missing_in_json": list(drift.missing_in_json),
        "differing": [
            {"username": name, "fields": list(fields)}
            for name, fields in drift.differing
        ],
        "closed_in_pg": list(drift.closed_in_pg),
    }


def _print_drift(drift) -> None:
    for line in drift.lines():
        print(line)
    for name in drift.closed_in_pg:
        print(f"{name}: closed record in PostgreSQL, no file (no drift)")
    verdict = "DRIFT" if drift.drifted else "no drift"
    print(f"venue {drift.venue!r}: {verdict}")


def cmd_user_diff(args: argparse.Namespace, store: UserStore) -> int:
    from umrs.admin.user_drift import read_drift

    try:
        drift = read_drift(_scoped(args, store))
    except UserStoreUnavailable as exc:
        return _unavailable(exc)
    if args.json:
        print(json.dumps(_drift_json(drift), indent=2))
    else:
        _print_drift(drift)
    return EXIT_DRIFT if drift.drifted else 0


def _export_refusal(args: argparse.Namespace) -> str:
    """Why this export does not run; "" when it may."""
    if args.force or pg_is_authority():
        return ""
    return (
        f"the user files are the authority here ({AUTHORITY_ENV} is json) and the "
        "export would overwrite them from the database. Run it with "
        f"{AUTHORITY_ENV}=pg, or pass --force"
    )


def _file_failure(exc: OSError) -> int:
    print(
        f"error: a user file cannot be written ({exc}). The export stopped; "
        "files before it may be replaced already: see `user diff`",
        file=sys.stderr,
    )
    return EXIT_REFUSED


def _print_export(result, before: set[str], where) -> None:
    """``before``: the file names that existed when the export started."""
    for name in result.written:
        if f"{name}.json" in before:
            print(f"{name}: its file differed and is overwritten")
    for name in result.set_aside:
        print(f"{name}: no database record; its file is set aside")
    print(
        f"venue {result.venue!r}: {len(result.written)} file(s) written, "
        f"{len(result.unchanged)} unchanged, {len(result.set_aside)} set aside "
        f"in {where}"
    )


def cmd_user_export(args: argparse.Namespace, store: UserStore) -> int:
    from umrs.admin.user_drift import export_to_json

    try:
        refusal = _export_refusal(args)
        if refusal:
            print(f"error: {refusal}", file=sys.stderr)
            return EXIT_REFUSED
        before = {path.name for path in store.dir.glob("*.json")}
        result = export_to_json(_scoped(args, store))
    except UserStoreUnavailable as exc:
        return _unavailable(exc)
    except OSError as exc:
        return _file_failure(exc)
    _print_export(result, before, store.dir)
    return 0


def add_user_authority_parsers(user_sub: argparse._SubParsersAction) -> None:
    diff_p = user_sub.add_parser(
        "diff",
        help="Compare the user files with the database records of one venue",
        description=(
            "Compare the user files with the users rows of one venue. Prints "
            "user ids and the names of differing fields, never a value. Ends "
            "with 1 when they differ, 3 when the database cannot be read."
        ),
    )
    diff_p.add_argument("--venue", help="Venue to compare (default: this site)")
    diff_p.add_argument("--json", action="store_true")
    diff_p.set_defaults(func=cmd_user_diff)

    export_p = user_sub.add_parser(
        "export",
        help="Write the database records of one venue as the user files",
        description=(
            "Write every users row of one venue as its user file (each file "
            "replaced atomically) and set aside each file without a row. "
            f"Run it before changing {AUTHORITY_ENV} from pg back to json."
        ),
    )
    export_p.add_argument("--to-json", action="store_true", required=True)
    export_p.add_argument("--venue", help="Venue to export (default: this site)")
    export_p.add_argument(
        "--force",
        action="store_true",
        help=f"Also when {AUTHORITY_ENV} is json (overwrites the authority)",
    )
    export_p.set_defaults(func=cmd_user_export)
