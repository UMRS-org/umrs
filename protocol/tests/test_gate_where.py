"""A failure message names a node by its index, never by its host name.

Gate version 6: the job scripts print ``on node <index>`` (Slurm's
``SLURM_NODEID``) where they printed the node's host name.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import gate_build_kit as kit
import pytest

from umrs_protocol import hpc_gate as g

WD = "/scratch/work/0123456789abcdef-a-01234567"
BASH_ENV = {"PATH": "/usr/bin:/bin", "SLURM_JOB_ID": "17"}


def _step_script() -> str:
    step = kit.intent_step()
    step["gpus"], step["endpoint"] = 1, {"host": "llm.example.org", "port": 443, "kind": "vllm"}
    intent = kit.intent_body()
    intent["steps"] = [step]
    profile = kit.site_profile()
    profile["gpu"]["form"] = "nvidia-devices"
    return g.render_job_script(intent, "a", profile, WD, "alice", "/home/alice")


def _build_script() -> str:
    return g.render_build_script(kit.build_body(), kit.site_profile(), WD, "alice", "/home/alice")


def _where(tmp_path: Path, node: str | None) -> str:
    """What ``_step_where`` holds after the clean re-exec of a job script."""
    job = g._job_spec(kit.intent_body(), "a", kit.site_profile(), WD, "alice", "/home/alice")
    lines = [
        *g._clean_env_lines(job),
        *g._where_lines(),
        "printf 'where=[%s]\\n' \"${_step_where}\"",
    ]
    script = tmp_path / "where.sh"
    script.write_text("\n".join(["#!/bin/bash -p", *lines, ""]))
    env = dict(BASH_ENV) if node is None else {**BASH_ENV, "SLURM_NODEID": node}
    proc = subprocess.run(["/bin/bash", "-p", str(script)], env=env, capture_output=True, text=True)
    return proc.stdout.strip()


def test_the_step_script_never_asks_for_the_host_name() -> None:
    script = _step_script()
    messages = re.findall(r'_step_fatal 78 "([^"]*)"', script)
    named = [text for text in messages if "_step_where" in text]
    assert "hostname" not in script
    assert len(named) == 6 and all(text.endswith("${_step_where:-}") for text in named)
    assert "no podman init binary%s; the step runs without --init" in script


def test_the_build_script_only_sets_the_namespace_name() -> None:
    script = _build_script()
    uses = re.findall(r"hostname[^\n]{0,12}", script)
    assert "$(hostname)" not in script
    assert uses and all(use.startswith("hostname umrs-build") for use in uses)
    messages = re.findall(r'_step_fatal 78 "([^"]*)"', script)
    assert len(messages) > 8 and all("${_step_where}" in text for text in messages)


CASES = [
    ("3", "where=[ on node 3]"),
    (None, "where=[]"),
    ("3;id", "where=[]"),
    ("1234567", "where=[]"),
]


@pytest.mark.parametrize(("node", "want"), CASES, ids=["index", "unset", "hostile", "long"])
def test_the_node_index_survives_the_clean_environment(
    tmp_path: Path, node: str | None, want: str
) -> None:
    assert _where(tmp_path, node) == want


def test_slurm_nodeid_is_a_carried_name() -> None:
    assert ("SLURM_NODEID", "^[0-9]{1,6}$") in g._PASS_ENV
    assert os.path.exists("/bin/bash")
