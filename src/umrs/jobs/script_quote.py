"""What an ``hpc_script`` job may use, read from its ``sbatch`` arguments.

The quote of a job plan (ADR-105 D-4). It uses the usage ledger's own
estimate (:mod:`.hpc_ledger`), so a plan and the budget count alike.

UMRS never reads the script: an ``#SBATCH`` line in it can ask for more than
the arguments say. ``estimate_complete`` is therefore true only when the
arguments name the time and one kind of GPU request with its count, and
nothing this module does not know (an array, a second GPU option).
"""

from __future__ import annotations

from typing import Any

from .hpc_ledger import (
    _multiplicity,
    _value,
    script_estimate,
    script_estimate_complete,
)
from .hpc_script import sbatch_account

#: Each GPU option, and the option that says how often its count applies.
_GPU_OPTIONS = {
    "--gpus": None,
    "--gpus-per-node": "--nodes",
    "--gpus-per-task": "--ntasks",
    "--gres": "--nodes",
}
_SHORT_OPTIONS = {
    "-t": "--time",
    "-G": "--gpus",
    "-N": "--nodes",
    "-n": "--ntasks",
    "-c": "--cpus-per-task",
    "-p": "--partition",
    "-A": "--account",
    "-J": "--job-name",
    "-o": "--output",
    "-e": "--error",
    "-D": "--chdir",
    "-q": "--qos",
    "-C": "--constraint",
}
_KNOWN_OPTIONS = {*_SHORT_OPTIONS.values(), *_GPU_OPTIONS, "--mem"}


def _split_option(token: str) -> tuple[str, str | None]:
    """``(long name, value or None)``; an unknown short option is ``""``."""
    if token.startswith("--"):
        name, equals, value = token.partition("=")
        return name, value if equals else None
    return _SHORT_OPTIONS.get(token[:2], ""), token[2:] or None


def _named_options(args: list[str]) -> dict[str, str] | None:
    """The options by long name; None when one is unknown or named twice, or
    when a value looks like an option (``sbatch`` and we could read it
    differently)."""
    found: dict[str, str] = {}
    tokens = iter(args)
    for token in tokens:
        name, value = _split_option(token)
        if name not in _KNOWN_OPTIONS or name in found:
            return None
        found[name] = next(tokens, "") if value is None else value
        if found[name].startswith("-"):
            return None
    return found


def _counts_gpus(named: dict[str, str]) -> bool:
    """Whether *named* holds one GPU option with everything its total needs."""
    gpu = [option for option in _GPU_OPTIONS if option in named]
    if len(gpu) != 1:
        return False
    multiplier = _GPU_OPTIONS[gpu[0]]
    # The ledger counts --gres once, and Slurm gives it to every node.
    if gpu[0] == "--gres":
        return _multiplicity(named.get("--nodes", "0")) == 1
    return multiplier is None or multiplier in named


def estimate_bounds_job(args: list[str]) -> bool:
    """Whether the estimate of *args* is an upper bound, as far as the
    arguments tell."""
    return (
        _counts_gpus(_named_options(args) or {})
        and script_estimate(args).time_s > 0
        and script_estimate_complete(args)
    )


def quote_script(args: list[str], attempts: int) -> dict[str, Any]:
    """The scheduler target and the resources of all *attempts* together."""
    asked = script_estimate(args)
    wall = asked.time_s * attempts
    return {
        "partition": _value(args, ("--partition", "-p")),
        "account": sbatch_account(args),
        "cpus": asked.cpus,
        "gpus": asked.gpus,
        "attempt_seconds": asked.time_s,
        "max_wall_seconds": wall,
        "max_gpu_hours": round(asked.gpus * wall / 3600.0, 4),
        "estimate_complete": estimate_bounds_job(args),
    }


__all__ = ["estimate_bounds_job", "quote_script"]
