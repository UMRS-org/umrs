"""R4-specific server-image acceptance, kept out of the core image smoke.

The R4 Dockerfile runs the dependency and spaCy checks from the core smoke,
then executes this module. Core image Python therefore has no R4 imports while
this variant still proves its gate alias, entry point and complete registration
surface, including the current host-session hook.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import os
from pathlib import Path


def check_protocol_alias() -> str:
    """R4 has one gate: ``r4_contracts.hpc_gate`` IS the protocol module."""
    import r4_contracts.hpc_gate as alias
    import umrs_protocol.hpc_gate as gate

    assert alias is gate, f"r4_contracts.hpc_gate is {alias.__name__}, not umrs_protocol's"
    digest = hashlib.sha256(Path(gate.__file__).read_bytes()).hexdigest()
    assert gate.gate_sha256() == digest, "gate_sha256() does not hash umrs_protocol/hpc_gate.py"
    return digest


def _check_entry_point() -> None:
    from importlib import metadata

    assert os.environ.get("UMRS_EXTENSIONS") == "r4", "R4 smoke requires UMRS_EXTENSIONS=r4"
    points = [ep for ep in metadata.entry_points(group="umrs.extensions") if ep.name == "r4"]
    assert len(points) == 1, f"expected one r4 entry point, got {points}"
    assert points[0].value == "umrs_r4:register", points[0].value


def check_registrations(context) -> None:
    assert context.active == ["r4"], context.active
    assert list(context.loop_iteration_kinds) == ["plan"], list(context.loop_iteration_kinds)
    traces = {reg.router.prefix for reg in context.routers if reg.family == "traces"}
    assert {"/umrs/traces", "/umrs/traces/plan-runs"} <= traces, traces
    factories = [fn.__name__ for fn in context.host_session_factories]
    assert factories == ["build_host_sessions"], factories


def check_r4_extension() -> None:
    """Explicit enablement discovers and registers the complete R4 runtime."""
    from umrs.extensions.loader import load_extensions

    _check_entry_point()
    context = load_extensions()
    check_registrations(context)
    if os.environ.get("UMRS_R4_MCP") == "1":
        importlib.import_module("r4_mcp")


def _arguments(argv: list[str] | None) -> argparse.Namespace:
    return argparse.ArgumentParser(description=__doc__).parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    _arguments(argv)
    digest = check_protocol_alias()
    check_r4_extension()
    print(f"ok  protocol gate alias (sha256 {digest})", flush=True)
    print("ok  R4 entry point, plan kind, traces routers and host sessions", flush=True)
    print("R4 server image smoke: PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
