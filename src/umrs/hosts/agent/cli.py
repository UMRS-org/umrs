"""``umrs-hostd``: enroll an agent host once, then run its agent.

    umrs-hostd enroll --config FILE --token-file FILE|-
    umrs-hostd run    --config FILE [--log-level LEVEL]

The enrollment token is read from a file or from standard input (``-``),
never from the command line, where every user of the host could read it.
``enroll`` creates the key file (mode 0600) when there is none. ``run``
refuses to start, by name, unless the key file is mode 0600 and owned by the
user running it.

Exit codes: 0 ended as told, 1 the server could not be reached (enroll),
2 refused (configuration, key file, enrollment), 3 the server does not know
this host any more.
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from umrs.hosts.agent.client import AgentError, HostApi, HttpTransport
from umrs.hosts.agent.config import (
    AgentConfig,
    ConfigError,
    ca_bundle,
    create_private_key,
    load_config,
    load_private_key,
)
from umrs.hosts.agent.loop import Agent
from umrs.hosts.agent.relay import RelayToken
from umrs.hosts.agent.sandbox import Sandboxes
from umrs.hosts.enroll import ENROLL_TOKEN_PREFIX

logger = logging.getLogger("umrs.hosts.agent")

PROG = "umrs-hostd"
EXIT_UNREACHABLE = 1
EXIT_REFUSED = 2
MAX_TOKEN_BYTES = 1024


def read_enrollment_token(source: str, stdin: Any = None) -> str:
    """The one-time token from ``source`` (a path, or ``-`` for stdin)."""
    try:
        if source == "-":
            text = (stdin or sys.stdin).read(MAX_TOKEN_BYTES)
        else:
            with Path(source).open(encoding="utf-8") as handle:
                text = handle.read(MAX_TOKEN_BYTES)
    except (OSError, UnicodeDecodeError):
        raise ConfigError(
            "enroll_token_unreadable", "the token file cannot be read"
        ) from None
    token = text.strip()
    if not token.startswith(ENROLL_TOKEN_PREFIX) or len(token.split()) != 1:
        raise ConfigError("enroll_token_invalid", "not an enrollment token")
    return token


def _api(config: AgentConfig, key: Any, transport: Any = None) -> HostApi:
    return HostApi(
        site=config.site,
        host_id=config.host_id,
        private_key=key,
        transport=transport or HttpTransport(config.server_url, ca_file=config.ca_file),
        api_prefix=config.api_prefix,
    )


def enroll(config: AgentConfig, token_source: str, *, transport: Any = None) -> str:
    """Enroll this host's key; the line to show the operator."""
    token = read_enrollment_token(token_source)
    if config.key_file.exists():
        key = load_private_key(config.key_file)
    else:
        key = create_private_key(config.key_file)
    answer = _api(config, key, transport).enroll(token)
    named = (answer.get("host_id"), answer.get("venue"))
    if named != (config.host_id, config.site):
        raise ConfigError(
            "enrolled_as_another_host",
            "the token was issued for another host id or site than this "
            "configuration names; ask for a new token",
        )
    return f"enrolled host {config.host_id} at site {config.site}"


def build_agent(
    config: AgentConfig, *, transport: Any = None, podman: Any = None
) -> Agent:
    key = load_private_key(config.key_file)
    api = _api(config, key, transport)
    uplink = config.uplink
    more = {"podman": podman} if podman is not None else {}
    sandboxes = Sandboxes(
        config.host_id,
        session_root=config.session_dir,
        relay=RelayToken(
            api.relay_token, ca_bundle(config.ca_file) if uplink else None
        ),
        uplink=uplink,
        **more,
    )
    return Agent(config, api, sandboxes)


def _on_signals(stop: threading.Event) -> None:
    def handle(signum: int, _frame: Any) -> None:
        logger.info("signal %d: ending", signum)
        stop.set()

    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, handle)


def run(config: AgentConfig, stop: threading.Event | None = None) -> int:
    agent = build_agent(config)
    stop = stop or threading.Event()
    _on_signals(stop)
    logger.info("agent of host %s at site %s", config.host_id, config.site)
    return agent.run(stop)


def _parser() -> argparse.ArgumentParser:
    # No abbreviations: ``--token <value>`` must not pass for ``--token-file``.
    parser = argparse.ArgumentParser(
        prog=PROG, description="The UMRS host agent.", allow_abbrev=False
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        type=str.upper,
    )
    verbs = parser.add_subparsers(dest="verb", required=True)
    one = verbs.add_parser(
        "enroll", help="enroll this host with a one-time token", allow_abbrev=False
    )
    one.add_argument("--config", required=True)
    one.add_argument(
        "--token-file", required=True, help="file holding the token, or - for stdin"
    )
    loop = verbs.add_parser("run", help="run the agent", allow_abbrev=False)
    loop.add_argument("--config", required=True)
    return parser


def _dispatch(args: argparse.Namespace, out: Callable[[str], Any]) -> int:
    config = load_config(args.config)
    if args.verb == "enroll":
        out(enroll(config, args.token_file))
        return 0
    return run(config)


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    logging.basicConfig(
        level=args.log_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        return _dispatch(args, print)
    except ConfigError as exc:
        print(f"{PROG}: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    except AgentError as exc:
        print(f"{PROG}: {type(exc).__name__}: {exc.name}", file=sys.stderr)
        return EXIT_REFUSED if exc.name.startswith("enroll.") else EXIT_UNREACHABLE


__all__ = ["build_agent", "enroll", "main", "read_enrollment_token", "run"]
