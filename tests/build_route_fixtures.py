"""Shared fixtures of the build tests (ADR-141 slice 4, gate v6): an invented
site that offers builds on one partition, and its capability record."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

PARTITION = "buildq"
MODULE = "toolset/1.2"
RECORD_DIGEST = "c" * 64
BUILD_OFFER: dict[str, Any] = {
    "enabled": True,
    "isolation": ["bwrap"],
    "module_init": "/opt/site/modules/init/bash",
    "ro_trees": ["/opt/site/apps"],
    "partitions": {
        PARTITION: {
            "arch": "x86_64",
            "max_cpus": 16,
            "max_time": 7200,
            "mem": False,
            "exclusive": False,
        }
    },
}
BUILD: dict[str, Any] = {
    "system": "make",
    "modules": [MODULE],
    "compilers": {"c": "gcc"},
    "flags": {"c": ["-O2"]},
    "targets": ["all"],
}


def record(**over: Any) -> dict[str, Any]:
    """A capability record whose build partition measured bubblewrap working."""
    base: dict[str, Any] = {
        "format": 2,
        "site": "site-x",
        "measured_at": "2026-12-30T00:00:00Z",
        "digest": "sha256:" + RECORD_DIGEST,
        "login": {
            "modules": {"system": "lmod", "names": [MODULE, "other/3"], "dropped": 0},
            "tools": [{"name": "gcc", "kind": "compiler", "version": "13"}],
        },
        "flags": {},
        "compute": {PARTITION: entry()},
    }
    base.update(over)
    return base


def entry(state: str = "measured", **facts: Any) -> dict[str, Any]:
    """A compute entry; *facts* replace keys of the measured facts."""
    held = {"errors": [], "isolation": {"bwrap": True, "unshare": False}, **facts}
    return {
        "state": state,
        "reason": "",
        "measured_at": "2026-12-30T00:00:00Z",
        "collector": "slurm-node/2",
        "facts": held if state == "measured" else None,
        "node_groups": 1,
        "last_attempt": None,
    }


def offer(**over: Any) -> dict[str, Any]:
    return {**copy.deepcopy(BUILD_OFFER), **over}


def install(monkeypatch: Any, gate_dir: Path, records: dict[str, Any]) -> Any:
    """Make the gated test app's site offer builds: the profile's ``build``
    block, the gate double's ``hello`` for the new profile digest, and an
    in-memory capability store over *records*. Returns the site."""
    from umrs.hpc_accounts.site_profile import published
    from umrs.server import site_capability_store as stores
    from umrs.shared import hpc_user_work_access as access

    from umrs_protocol import hpc_gate

    site = access.current_site()
    site.scheduler.hpc_access.user_account.profile["build"] = offer()
    hello = {"gate_sha256": hpc_gate.gate_sha256(), "site_profile_sha256": published(site)[2]}
    (gate_dir / "plan.json").write_text(json.dumps({"hello": hello}))
    monkeypatch.setattr(
        stores,
        "_store_factory",
        lambda _venue: stores.InMemorySiteCapabilityStore("site-x", records),
    )
    return site
