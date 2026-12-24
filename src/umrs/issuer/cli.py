"""``umrs-issuer``: run the login issuer, or work on its keys and logins.

Whoever can run this as the issuer's user can read the signing keys, so the
commands ask for no further proof. Service tokens and the revocation of
somebody's logins exist only here, not over HTTP.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import psycopg2

from .config import ConfigError, IssuerConfig, Site
from .keys import new_key, public_key_file, write_private_key
from .refusal import Refusal

logger = logging.getLogger(__name__)

#: EX_CONFIG (sysexits.h), as the site server when it refuses to start.
EXIT_CONFIG = 78


def _issuer(config: IssuerConfig) -> Any:
    """The service with its database and its audit rows."""
    from umrs.api.audit_events import set_audit_store
    from umrs.api.audit_store import AuditStore
    from umrs.shared.pg import build_sync_pool_from_env, pg_configured_from_env

    from .service import Issuer
    from .store import IssuerStore

    if not pg_configured_from_env():
        raise ConfigError("the database is not configured: set DB_HOST or DATABASE_URL")
    pool = build_sync_pool_from_env()
    store = IssuerStore(pool, list(config.sites))
    store.check(security_keys=config.security_keys, consoles=config.consoles)
    set_audit_store(AuditStore(pool=pool))
    return Issuer(config, store)


def _port() -> int:
    raw = os.environ.get("UMRS_ISSUER_PORT", "").strip() or "8020"
    if not (raw.isascii() and raw.isdigit() and len(raw) <= 5 and 0 < int(raw) < 65536):
        raise ConfigError("UMRS_ISSUER_PORT must be a port number")
    return int(raw)


def _serve(_args: argparse.Namespace) -> int:
    import uvicorn

    from .app import create_app

    port, config = _port(), IssuerConfig.from_env()
    app = create_app(_issuer(config))
    for warning in config.warnings():
        logger.warning(warning)
    uvicorn.run(
        app,
        host=os.environ.get("UMRS_ISSUER_HOST", "").strip() or "127.0.0.1",
        port=port,
        access_log=False,  # a callback URL holds the provider's code
        proxy_headers=False,  # create_app believes the configured proxies only
        server_header=False,
        limit_concurrency=200,
    )
    return 0


def _check(_args: argparse.Namespace) -> int:
    config = IssuerConfig.from_env()
    factor = config.second_factor
    print(f"issuer: {config.issuer}")
    for site in config.sites.values():
        print(
            f"site {site.name}: keys {', '.join(key.kid for key in site.published_keys())}"
        )
    print(f"provider: {config.provider.issuer if config.provider else 'none'}")
    print(
        f"second factor: administrators {factor.mode(True)}, everyone {factor.everyone}"
    )
    print(f"older platform tokens: {'accept' if config.old_token_secret else 'off'}")
    print(f"security keys: {'accept' if config.security_keys else 'off'}")
    for site in config.sites.values():
        if site.console_callback:
            print(f"web console of {site.name}: {site.console_callback}")
    for warning in config.warnings():
        print(f"warning: {warning}")
    return 0


def _new_key(args: argparse.Namespace) -> int:
    key = new_key(args.site)
    write_private_key(args.out, key)
    print(f"created {args.out} with key {key.kid}")
    return 0


def _site(config: IssuerConfig, name: str) -> Site:
    if name not in config.sites:
        raise ConfigError(f"there is no site {name!r} in the configuration")
    return config.sites[name]


def _write(path: str, text: str, mode: int) -> None:
    """``-`` is standard output. A file appears whole and with its mode set."""
    if path == "-":
        sys.stdout.write(text)
        return
    target = Path(path)
    descriptor, temporary = tempfile.mkstemp(
        dir=target.parent, prefix=f".{target.name}."
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            os.fchmod(handle.fileno(), mode)
            handle.write(text)
        os.replace(temporary, target)
    except BaseException:
        os.unlink(temporary)
        raise


def _public_keys(args: argparse.Namespace) -> int:
    site = _site(IssuerConfig.from_env(), args.site)
    _write(args.out, public_key_file(site.published_keys()), 0o644)
    return 0


def _service_token(args: argparse.Namespace) -> int:
    issuer = _issuer(IssuerConfig.from_env())
    issued = issuer.service_token(args.user, args.site, args.days, admin=args.admin)
    _write(args.out, issued.token + "\n", 0o600)
    print(
        f"service token for {issued.username} at {issued.site}, {args.days} days",
        file=sys.stderr,
    )
    return 0


def _revoke(args: argparse.Namespace) -> int:
    count = _issuer(IssuerConfig.from_env()).revoke_user(args.user)
    print(f"ended {count} login(s) of {args.user}")
    return 0


def _add_key(args: argparse.Namespace) -> int:
    line = args.public_key.read_text(encoding="utf-8", errors="replace")
    issuer = _issuer(IssuerConfig.from_env())
    fingerprint = issuer.add_key_of(args.user, line)
    print(f"{args.user} can log in with {fingerprint}")
    sites = ", ".join(issuer.enabled_sites(args.user))
    print(f"it opens the account {args.user} at: {sites}")
    return 0


def _keys(args: argparse.Namespace) -> int:
    def day(when: float | None) -> str:
        return time.strftime("%Y-%m-%d", time.gmtime(when)) if when else "never"

    for key in _issuer(IssuerConfig.from_env()).keys_of(args.user):
        used = day(key.last_used_at)
        print(
            f"{key.fingerprint}  added {day(key.added_at)} by {key.added_by}, last used {used}"
        )
    return 0


def _remove_key(args: argparse.Namespace) -> int:
    issuer = _issuer(IssuerConfig.from_env())
    count = issuer.remove_keys_of(args.user, None if args.all else args.fingerprint)
    print(f"removed {count} security key(s) of {args.user}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="umrs-issuer", description="The UMRS login issuer."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    def add(name: str, run: Any, text: str) -> argparse.ArgumentParser:
        command = commands.add_parser(name, help=text, description=text)
        command.set_defaults(run=run)
        return command

    add("serve", _serve, "Run the issuer (UMRS_ISSUER_HOST, UMRS_ISSUER_PORT).")
    add(
        "check",
        _check,
        "Read the configuration and the key files, and say what they mean.",
    )

    key = add(
        "new-key", _new_key, "Create a signing key for one site. Never replaces a file."
    )
    key.add_argument("--site", required=True)
    key.add_argument("--out", required=True, type=Path)

    public = add("public-keys", _public_keys, "Write a site's public key file.")
    public.add_argument("--site", required=True)
    public.add_argument(
        "--out", default="-", help="a file, or - for standard output (default)"
    )

    service = add(
        "service-token", _service_token, "Issue a token for a program at one site."
    )
    service.add_argument("--site", required=True)
    service.add_argument(
        "--user", required=True, help="an enabled account at that site"
    )
    service.add_argument("--days", required=True, type=int)
    service.add_argument(
        "--admin", action="store_true", help="keep the record's admin role"
    )
    service.add_argument(
        "--out", required=True, help="a file (mode 0600), or - for standard output"
    )

    revoke = add("revoke", _revoke, "End every login of one user.")
    revoke.add_argument("--user", required=True)

    keys = "Security keys that prove a login"
    added = add("add-key", _add_key, f"{keys}: add one to an account.")
    added.add_argument("--user", required=True)
    added.add_argument(
        "--public-key", required=True, type=Path, help="the key's .pub file"
    )
    listed = add("keys", _keys, f"{keys}: list those of an account.")
    listed.add_argument("--user", required=True)
    removed = add(
        "remove-key",
        _remove_key,
        f"{keys}: remove one or all, and end the logins made with them.",
    )
    removed.add_argument("--user", required=True)
    which = removed.add_mutually_exclusive_group(required=True)
    which.add_argument("--fingerprint", help="SHA256:..., as listed")
    which.add_argument("--all", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s"
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        return int(args.run(args))
    except ConfigError as exc:
        print(f"umrs-issuer: {exc}", file=sys.stderr)
        return EXIT_CONFIG
    except Refusal as exc:
        print(f"umrs-issuer: {exc}", file=sys.stderr)
    except OSError as exc:
        print(f"umrs-issuer: {exc.filename}: {exc.strerror}", file=sys.stderr)
    except psycopg2.Error as exc:
        print(
            f"umrs-issuer: the database refused: {type(exc).__name__}", file=sys.stderr
        )
    return 1
