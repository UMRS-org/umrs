"""Command-line entry point for the standalone MCP server and skills."""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from dataclasses import replace
from pathlib import Path

from . import __version__
from .config import MCPConfig
from .server import run_stdio
from .skills import export_skills, skill_names
from .workflow_commit import commit_saved_plan


def _skills_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="umrs-mcp skills")
    subcommands = parser.add_subparsers(dest="command", required=True)
    subcommands.add_parser("list", help="list packaged skill names")
    export = subcommands.add_parser("export", help="export curated skills without overwriting")
    export.add_argument("destination", type=Path)
    return parser


def _run_skills(arguments: list[str]) -> int:
    args = _skills_parser().parse_args(arguments)
    if args.command == "list":
        print("\n".join(skill_names()))
        return 0
    try:
        exported = export_skills(args.destination)
    except FileExistsError as exc:
        print(f"umrs-mcp: {exc}", file=sys.stderr)
        return 2
    for path in exported:
        print(path)
    return 0


def _workflow_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="umrs-mcp workflow")
    subcommands = parser.add_subparsers(dest="command", required=True)
    commit = subcommands.add_parser(
        "commit", help="interactively review and commit one saved workflow plan"
    )
    commit.add_argument("plan_file", type=Path)
    return parser


def _run_workflow(arguments: list[str]) -> int:
    args = _workflow_parser().parse_args(arguments)
    try:
        return asyncio.run(commit_saved_plan(args.plan_file))
    except KeyboardInterrupt:
        return 130


def _server_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="umrs-mcp", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument(
        "--allow-elevated",
        action="store_true",
        help="also expose elevated manifest operations; UMRS authorization still applies",
    )
    return parser


def _run_server(arguments: list[str]) -> int:
    parser = _server_parser()
    args = parser.parse_args(arguments)
    try:
        config = MCPConfig.from_env()
    except ValueError as exc:
        parser.error(str(exc))
    if args.allow_elevated:
        config = replace(config, max_risk="elevated")
    logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        asyncio.run(run_stdio(config))
    except KeyboardInterrupt:
        return 130
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run stdio by default, or an explicit skills/workflow utility command."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments and arguments[0] == "skills":
        return _run_skills(arguments[1:])
    if arguments and arguments[0] == "workflow":
        return _run_workflow(arguments[1:])
    return _run_server(arguments)
