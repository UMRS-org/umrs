"""Console entry point for ``umrs-mcp`` and its human-only utilities."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

from .config import MCPConfig, resolve_config
from .server import UMRSAgentMCPServer
from .skills import SKILL_TOPICS, export_skills, read_skill, skill_names
from .workflow_commit import commit_saved_plan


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
        "--allow-elevated",
        action="store_true",
        help="also expose elevated operations; UMRS authorization still applies",
    )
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


def _inventory(max_risk: str = "safe") -> list[str]:
    # Inventory/docs modes deliberately require neither credentials nor a server.
    config = MCPConfig(gateway_url="http://127.0.0.1", api_key=None, max_risk=max_risk)
    return [operation.name for operation in UMRSAgentMCPServer(config).operations]


def _skills_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="umrs-mcp skills")
    subcommands = parser.add_subparsers(dest="command", required=True)
    subcommands.add_parser("list", help="list packaged skill names")
    export = subcommands.add_parser(
        "export", help="export curated skills without overwriting"
    )
    export.add_argument("destination", type=Path)
    return parser


def _run_skills(arguments: list[str]) -> int:
    args = _skills_parser().parse_args(arguments)
    if args.command == "list":
        print("\n".join(skill_names()))
        return 0
    exported = export_skills(args.destination)
    for path in exported:
        print(path)
    return 0


def _run_workflow(arguments: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="umrs-mcp workflow")
    subcommands = parser.add_subparsers(dest="command", required=True)
    commit = subcommands.add_parser(
        "commit", help="interactively review and commit one saved workflow plan"
    )
    commit.add_argument("plan_file", type=Path)
    args = parser.parse_args(arguments)
    try:
        return commit_saved_plan(args.plan_file)
    except KeyboardInterrupt:
        return 130


def _run_server(args: argparse.Namespace) -> int:
    if args.list_tools:
        risk = "elevated" if args.allow_elevated else "safe"
        print("\n".join(_inventory(risk)))
        return 0
    if args.list_skills:
        print("\n".join(SKILL_TOPICS))
        return 0
    if args.show_skill:
        print(read_skill(args.show_skill), end="")
        return 0
    config = resolve_config(
        gateway_url=args.gateway_url, profile_name=args.profile, timeout=args.timeout
    )
    if args.allow_elevated:
        config = replace(config, max_risk="elevated")
    UMRSAgentMCPServer(config).run_stdio()
    return 0


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    try:
        if arguments and arguments[0] == "skills":
            return _run_skills(arguments[1:])
        if arguments and arguments[0] == "workflow":
            return _run_workflow(arguments[1:])
        return _run_server(_parser().parse_args(arguments))
    except (FileExistsError, OSError, ValueError) as exc:
        print(f"umrs-mcp: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
