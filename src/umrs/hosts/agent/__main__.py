"""``python -m umrs.hosts.agent`` is ``umrs-hostd``."""

from umrs.hosts.agent.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
