"""Module and console-script entry point for UMRS's native MCP server."""

from .cli import main

if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
