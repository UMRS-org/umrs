"""Console entry point for ``umrs-mcp``."""

from __future__ import annotations

import argparse
import sys

from .config import MCPConfig, resolve_config
from .server import UMRSAgentMCPServer
from .skills import SKILL_TOPICS, read_skill


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="umrs-mcp",
        description="Expose UMRS to any AI agent over Model Context Protocol stdio.",
    )
    parser.add_argument(
        "--gateway-url", help="UMRS edge base URL (or UMRS_GATEWAY_URL)"
    )
    parser.add_argument("--profile", help="UMRS connection profile (or UMRS_PROFILE)")
    parser.add_argument("--timeout", type=float, help="HTTP timeout in seconds")
    parser.add_argument(
        "--list-tools", action="store_true", help="List tool names and exit"
    )
    parser.add_argument(
        "--list-skills", action="store_true", help="List packaged skills and exit"
    )
    parser.add_argument(
        "--show-skill", choices=SKILL_TOPICS, help="Print one SKILL.md and exit"
    )
    return parser


def _inventory() -> list[str]:
    # Inventory/docs modes deliberately require neither credentials nor a server.
    config = MCPConfig(gateway_url="http://127.0.0.1", api_key=None)
    return [operation.name for operation in UMRSAgentMCPServer(config).operations]


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.list_tools:
            print("\n".join(_inventory()))
            return 0
        if args.list_skills:
            print("\n".join(SKILL_TOPICS))
            return 0
        if args.show_skill:
            print(read_skill(args.show_skill), end="")
            return 0
        config = resolve_config(
            gateway_url=args.gateway_url,
            profile_name=args.profile,
            timeout=args.timeout,
        )
        UMRSAgentMCPServer(config).run_stdio()
        return 0
    except (OSError, ValueError) as exc:
        print(f"umrs-mcp: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
