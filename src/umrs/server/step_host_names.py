"""A step's error text without host names (ADR-139 D-6).

A failed step's error is the tail of its job log and, for a transport
failure, the text of a subprocess exception. Slurm writes its own lines to
that log and they name compute nodes; the exception text holds the ssh
command line, which names the login node. :func:`text_without_host_names`
is the one function that takes both out before the text is stored for a
client, in the way :func:`umrs.jobs.manifest.without_host_name` takes the
server's host name out of a manifest.

Only known shapes are rewritten: the line forms Slurm itself prints, and
the host names the site configured. There is no general "looks like a host"
rule, so a path or an ordinary word that happens to equal part of a host
name stays as it is. Exit codes, task numbers and job ids stay as well.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

#: What a compute node's name becomes.
NODE = "node"
#: What the configured login host (and ``user@host``) becomes.
LOGIN_NODE = "the login node"

#: Slurm's own line forms that name a node, each with its replacement.
_SLURM_FORMS: tuple[tuple[re.Pattern[str], str], ...] = (
    # slurmstepd-node01: error: ...
    (re.compile(r"\b(slurmstepd|slurmd)-[^\s:]+:"), r"\1:"),
    # srun: error: node01: task 3: Exited with exit code 1
    # srun: error: node[01-02]: tasks 0-3: Killed
    (
        re.compile(
            r"\b((?:srun|slurmstepd|slurmd): error: )[^\s:]+(: tasks? [\d,\-]+:)"
        ),
        rf"\1{NODE}\2",
    ),
    # slurmstepd: error: *** JOB 123 ON node01 CANCELLED AT ... ***
    # slurmstepd: error: *** STEP 123.0 ON node01 CANCELLED AT ... ***
    # slurmstepd: error: *** JOB 123 STEPD TERMINATED ON node01 AT ... ***
    (re.compile(r"(\*\*\* (?:JOB|STEP)\b[^*\n]*?\bON )\S+"), rf"\1{NODE}"),
    # srun: error: Node failure on node01
    (re.compile(r"\b(Node failure on )\S+"), rf"\1{NODE}"),
    # srun: error: Task launch for StepId=123.0 failed on node node01: ...
    (re.compile(r"\b(failed on node )[^\s:]+"), rf"\1{NODE}"),
    # srun: launch/slurm: _task_start: Node node01, 4 tasks started
    (
        re.compile(r"\b(srun: (?:launch/slurm: \w+: )?Node )[^\s,]+(,)"),
        rf"\1{NODE}\2",
    ),
    # srun: error: slurm_receive_msgs: [[node01.cluster]:6818] failed: ...
    (re.compile(r"\[\[[^\]\s]+\](:\d+\])"), rf"[[{NODE}]\1"),
    # slurmstepd: error:  node01 [0] pmixp_utils.c:457 [...] mpi/pmix: ERROR: ...
    (
        re.compile(r"\b((?:slurmstepd|srun): error:\s+)\S+( \[\d+\] pmixp_)"),
        rf"\1{NODE}\2",
    ),
)

#: The words ssh puts before the host it talks about: only after one of them
#: (or as a quoted command-line argument) is a host name that reads like an
#: ordinary word (an ssh alias such as ``login``) taken for the host.
_SSH_BEFORE_HOST = (
    r"(?:host|hostname|Connection to|closed by|reset by|disconnect from) "
)


def _host_of(target: Any) -> str:
    """The host of an ssh target: ``user@host:port`` without user and port."""
    return str(target or "").strip().rpartition("@")[2].partition(":")[0]


def login_host_names(ssh_config: Any) -> tuple[str, ...]:
    """The login host names a site configured for its ssh transport (the
    target and every jump host), longest first so that a name containing
    another is replaced whole."""
    jumps = str(getattr(ssh_config, "proxy_jump", "") or "").split(",")
    targets = [getattr(ssh_config, "ssh_target", ""), *jumps]
    hosts = {_host_of(target) for target in targets}
    return tuple(sorted(hosts - {""}, key=lambda host: (-len(host), host)))


def _host_pattern(host: str) -> re.Pattern[str]:
    """Where *host* stands for the login node. ``user@host`` always does. A
    bare name with a dot or a digit does wherever it is a whole name (not a
    path segment, not part of a longer name). A bare name that reads like a
    word does only as a quoted argument or after ssh's own words; the group
    ``kept`` holds those words, which stay."""
    name = re.escape(host)
    end = r"(?![\w/-]|\.\w)"
    with_user = rf"(?<![\w./@-])[\w.-]+@{name}{end}"
    if re.search(r"[.\d]", host):
        return re.compile(rf"{with_user}|(?<![\w./@-]){name}{end}")
    quoted = rf"(?<=['\"]){name}(?=['\"])"
    after = rf"(?P<kept>\b{_SSH_BEFORE_HOST}){name}{end}"
    return re.compile(f"{with_user}|{quoted}|{after}")


def _as_login_node(match: re.Match[str]) -> str:
    kept = match.groupdict().get("kept")
    return (kept or "") + LOGIN_NODE


def text_without_host_names(text: Any, login_hosts: Iterable[str] = ()) -> Any:
    """*text* with the node name of each Slurm line form replaced by
    ``node`` and each of *login_hosts* (bare or as ``user@host``) replaced
    by ``the login node``. A value that is not text comes back as it is."""
    if not isinstance(text, str) or not text:
        return text
    clean = text
    for pattern, replacement in _SLURM_FORMS:
        clean = pattern.sub(replacement, clean)
    for host in login_hosts:
        clean = _host_pattern(host).sub(_as_login_node, clean)
    return clean


__all__ = ["LOGIN_NODE", "NODE", "login_host_names", "text_without_host_names"]
