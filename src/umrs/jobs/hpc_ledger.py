"""The usage ledger's write points for durable user-work jobs on the
platform login: ``hpc_script`` and cluster loops (ADR-112 wave D; plan §6
C/D.0 D2).

Pending before ``sbatch`` (binding: a budget or ledger refusal raises
before any SSH), submitted after the Slurm job id, settled from the
lifecycle's ``sacct`` row at the terminal state (source ``sacct``). The
estimate of an ``hpc_script`` comes from its own ``sbatch`` arguments
(``--time``, ``--cpus-per-task``, ``--gpus`` / ``--gres=gpu:N``); a value
the arguments do not name counts as one CPU, no GPU, no time. On an exclusive
partition a GPU job counts every GPU of every node it may get. A job array
counts the resources of one task for the time of all its tasks, in the
estimate and in the settlement.
"""

from __future__ import annotations

import hashlib
import os
import re
from typing import Any

#: One GPU entry of ``--gres``: ``gpu[:type][:count]``, count 1 when not named.
_GRES_GPU = re.compile(r"gpu(?::(?!\d+$)[A-Za-z0-9_.-]+)?(?::(\d+))?")
_GPUS = re.compile(r"(?:gpu:)?(?:[A-Za-z0-9_.-]+:)?(\d+)")
#: One entry of ``--array``: ``n``, ``first-last`` or ``first-last:step``.
_ARRAY_ENTRY = re.compile(r"(\d{1,9})(?:-(\d{1,9})(?::([1-9]\d{0,8}))?)?")
#: The most tasks, and the highest task number, Slurm allows in an array
#: (its largest ``MaxArraySize`` is 4000001).
_MAX_ARRAY = 4_000_000
SACCT_FIELDS = "JobID,State,Elapsed,AllocTRES,AllocCPUS,Start,End,Partition"
_SACCT_KEYS = (
    "job_id",
    "state",
    "elapsed",
    "alloc_tres",
    "alloc_cpus",
    "start",
    "end",
    "partition",
)


def _value(args: list[str], flags: tuple[str, ...]) -> str | None:
    from .hpc_script import option_value

    return option_value(args, flags)


def _number_parts(text: str) -> list[int] | None:
    parts = str(text or "").strip().split(":")
    if not 1 <= len(parts) <= 3 or any(not part.isdigit() for part in parts):
        return None
    return [int(part) for part in parts]


def _hms_seconds(parts: list[int] | None) -> int | None:
    if parts is None:
        return None
    hours, minutes, seconds = (parts + [0, 0, 0])[:3]
    if minutes >= 60 or seconds >= 60:
        return None
    return hours * 3600 + minutes * 60 + seconds


def _day_time_seconds(days: str, clock: str) -> int:
    seconds = _hms_seconds(_number_parts(clock))
    if not days.isdigit() or seconds is None:
        return 0
    return int(days) * 86400 + seconds


def _time_seconds(text: str | None) -> int:
    """The full Slurm time grammar: M, M:S, H:M:S and D-H[:M[:S]]."""
    raw = str(text or "").strip()
    if raw.isdigit():
        return int(raw) * 60
    days, separator, clock = raw.partition("-")
    if separator:
        return _day_time_seconds(days, clock)
    parts = _number_parts(raw)
    if parts is None:
        return 0
    if len(parts) == 2:  # M:S (not H:M, which is ambiguous with day syntax)
        minutes, seconds = parts
        return minutes * 60 + seconds if seconds < 60 else 0
    return int(_hms_seconds(parts) or 0)


def _multiplicity(text: str) -> int | None:
    raw = str(text or "1").strip()
    if raw.isdigit():
        return int(raw) if int(raw) > 0 else None
    bounds = raw.split("-", 1)
    if len(bounds) == 2 and all(bound.isdigit() for bound in bounds):
        low, high = (int(bound) for bound in bounds)
        return high if 0 < low <= high else None
    return None


def _once(_args: list[str]) -> int:
    return 1


def _job_nodes(args: list[str]) -> int | None:
    """The most nodes the job may get; None when Slurm decides (several tasks
    and no ``--nodes``)."""
    nodes = _value(args, ("--nodes", "-N"))
    if nodes is None and _multiplicity(_value(args, ("--ntasks", "-n")) or "1") != 1:
        return None
    return _node_bound(args)


def _job_tasks(args: list[str]) -> int | None:
    """``--ntasks``, else the tasks of every node (Slurm starts one on each)."""
    tasks = _value(args, ("--ntasks", "-n"))
    if tasks is not None:
        return _multiplicity(tasks)
    nodes = _node_bound(args)
    per_node = _multiplicity(_value(args, ("--ntasks-per-node",)) or "1")
    return None if nodes is None or per_node is None else nodes * per_node


#: Each GPU option, the form of its entries, and how often its count applies.
_GPU_REQUESTS = (
    (("--gpus", "-G"), _GPUS, _once),
    (("--gpus-per-node",), _GPUS, _job_nodes),
    (("--gpus-per-task",), _GPUS, _job_tasks),
    (("--gres",), _GRES_GPU, _job_nodes),
)


def _listed_gpus(value: str, entry: re.Pattern[str]) -> tuple[int, bool]:
    """The GPUs a comma-separated list names, and whether all of it was read."""
    found = [entry.fullmatch(part.strip()) for part in value.split(",")]
    return sum(int(match.group(1) or 1) for match in found if match), all(found)


def _gpu_resources(args: list[str]) -> tuple[int, bool]:
    """Requested GPU count (of one array task) and whether its total is
    bounded. When it is not, the count is only what could be read."""
    for flags, entry, times_of in _GPU_REQUESTS:
        value = _value(args, flags)
        if value is not None:
            count, read = _listed_gpus(value, entry)
            times = times_of(args)
            return count * (times or 1), read and (count == 0 or times is not None)
    return 0, True


def _entry_tasks(entry: str) -> range:
    """The tasks one entry of ``--array`` names; none when it is not valid."""
    match = _ARRAY_ENTRY.fullmatch(entry.strip())
    if match is None:
        return range(0)
    first, last, step = match.groups()
    return range(int(first), int(last or first) + 1, int(step or 1))


def _array_entries(value: str) -> list[range]:
    """The entries of an ``--array`` value, without its ``%limit``."""
    return [_entry_tasks(entry) for entry in re.sub(r"%\d+$", "", value).split(",")]


def _possible_entries(value: str) -> list[range]:
    """The entries of an ``--array`` value; none when one is unreadable or
    they name more than Slurm allows, so that they are safe to expand."""
    entries = _array_entries(value)
    if not all(entries) or sum(map(len, entries)) > _MAX_ARRAY + 1:
        return []
    return entries if max(entry[-1] for entry in entries) <= _MAX_ARRAY else []


def array_numbers(value: str) -> set[int]:
    """The task numbers an ``--array`` value names; none when unreadable."""
    return set().union(*_possible_entries(value))


def named_array(sbatch_args: list[str]) -> bytearray:
    """One byte per task number, 1 for each the arguments name (4 MB at most);
    empty without a readable ``--array``."""
    entries = _possible_entries(_value(sbatch_args, ("--array", "-a")) or "")
    named = bytearray(max((entry[-1] + 1 for entry in entries), default=0))
    for entry in entries:
        named[entry.start : entry.stop : entry.step] = b"\1" * len(entry)
    return named


def _array_tasks(args: list[str]) -> int | None:
    """How many tasks ``--array`` starts: 1 without it, None when unreadable.
    Its ``%limit`` spreads them in time and changes no total."""
    value = _value(args, ("--array", "-a"))
    if value is None:
        return 1
    counts = [len(entry) for entry in _array_entries(value)]
    return sum(counts) if all(counts) else None


def _configured_partition(site: Any) -> str:
    """The first partition the site configures for a job's step, or ""."""
    from umrs.orchestrator.partition_choice import split_partitions

    for part in ("step_executor", "scheduler"):
        value = getattr(getattr(site, part, None), "partition", "")
        if value:
            return (split_partitions(str(value)) or [str(value)])[0]
    return ""


def _script_partitions(args: list[str]) -> list[Any]:
    """The profile of each partition the job may start on (None = no profile):
    every one the arguments name, else the first the site configures."""
    from umrs.orchestrator.partition_choice import split_partitions
    from umrs.shared.hpc_user_work_access import current_site

    site = current_site()
    if site is None:
        return [None]
    named = split_partitions(_value(args, ("--partition", "-p")))
    return _partition_profiles(site, named or [_configured_partition(site)])


def _partition_profiles(site: Any, names: list[str]) -> list[Any]:
    getter = getattr(site, "get_partition_profile", None)
    if not callable(getter):
        getter = (getattr(site, "partition_profiles", {}) or {}).get
    return [getter(name) for name in names]


def shares_nodes(partition: str) -> bool:
    """Whether every partition of ``sacct``'s *partition* is known to be shared.
    One without a profile is not known."""
    from umrs.hpc_accounts.usage_ledger import requested_partition
    from umrs.orchestrator.partition_choice import split_partitions
    from umrs.shared.hpc_user_work_access import current_site

    site, names = current_site(), split_partitions(partition)
    if site is None or not names:
        return False
    return all(
        profile is not None
        and not requested_partition(profile, cpus=1, gpus=1)["exclusive"]
        for profile in _partition_profiles(site, names)
    )


def _node_bound(args: list[str]) -> int | None:
    """The most nodes ``--nodes`` allows (1 when not named). ``sbatch`` lowers
    it to ``--ntasks`` when both are named."""
    nodes = _multiplicity(_value(args, ("--nodes", "-N")) or "1")
    named = _value(args, ("--ntasks", "-n"))
    tasks = _multiplicity(named) if named else None
    return nodes and min(nodes, tasks or nodes)


def _whole_nodes(price: dict[str, Any], nodes: int, gpus: int) -> dict[str, Any]:
    """The K4 price of one node as the price of the job's *nodes*, and of no
    fewer nodes than its *gpus* need. A shared partition has none."""
    if not price["exclusive"]:
        return price
    per_node = price["max_gpus"]
    if per_node > 0:
        nodes = max(nodes, -(-gpus // per_node))
    return {
        "exclusive": True,
        "max_cpus": price["max_cpus"] * nodes,
        "max_gpus": per_node * nodes,
    }


def _script_pricings(args: list[str], cpus: int, gpus: int) -> list[dict[str, Any]]:
    """The K4 price of the whole job on each partition it may start on."""
    from umrs.hpc_accounts.usage_ledger import requested_partition

    nodes = _node_bound(args) or 1
    share = {"cpus": -(-cpus // nodes), "gpus": -(-gpus // nodes)}
    return [
        _whole_nodes(requested_partition(profile, **share), nodes, gpus)
        for profile in _script_partitions(args)
    ]


def partition_is_known(args: list[str]) -> bool:
    """Whether the arguments name the partition, and the site has a profile of
    each: without one, or with the site's first as a guess, a job may land on
    a partition that costs more than it was priced for."""
    named = _value(args, ("--partition", "-p"))
    return bool(named) and all(p is not None for p in _script_partitions(args))


def may_take_whole_nodes(args: list[str]) -> bool:
    """Whether a partition the job may start on allocates whole nodes."""
    return any(price["exclusive"] for price in _script_pricings(args, 1, 0))


def _whole_nodes_counted(args: list[str], gpus: int) -> bool:
    """Whether the GPUs of every node are known where whole ones are given."""
    whole = [
        price
        for price in _script_pricings(args, 1, gpus)
        if price["exclusive"] or "--exclusive" in args
    ]
    return not whole or (
        _node_bound(args) is not None
        and all(price.get("max_gpus", 0) > 0 for price in whole)
    )


def script_estimate_complete(sbatch_args: list[str]) -> bool:
    """Whether ``sbatch_args`` bound the GPU-seconds the job may consume."""
    args = [str(a) for a in sbatch_args]
    gpus, complete = _gpu_resources(args)
    if not complete or gpus == 0:
        return complete
    seconds = _time_seconds(_value(args, ("--time", "-t")))
    return (
        seconds > 0
        and _array_tasks(args) is not None
        and _whole_nodes_counted(args, gpus)
    )


def _script_cpus(args: list[str]) -> int:
    """``--cpus-per-task`` for every task, at least one task per node."""
    per_task = _value(args, ("--cpus-per-task", "-c")) or "1"
    tasks = _multiplicity(_value(args, ("--ntasks", "-n")) or "1") or 1
    count = int(per_task) if per_task.isdigit() else 1
    return count * max(tasks, _node_bound(args) or 1)


def script_estimate(sbatch_args: list[str]) -> Any:
    """Resources an ``hpc_script`` asks for, from its arguments and K4 profile;
    the largest when it may start on more than one partition. The time is that
    of every array task together."""
    from umrs.hpc_accounts.usage_ledger import estimate

    args = [str(a) for a in sbatch_args]
    cpus = _script_cpus(args)
    gpus = _gpu_resources(args)[0]
    seconds = _time_seconds(_value(args, ("--time", "-t")))
    prices = _script_pricings(args, cpus, gpus)
    task = max(
        (estimate(cpus, gpus, seconds, price) for price in prices),
        key=lambda asked: (asked.gpus, asked.cpus),
    )
    return task._replace(time_s=task.time_s * (_array_tasks(args) or 1))


def recovery_tag(prefix: str, *identity: Any) -> str:
    """A bounded Slurm name unique across jobs, attempts, users and projects."""
    material = "\0".join(str(part) for part in identity).encode("utf-8")
    digest = hashlib.sha256(material).hexdigest()[:24]
    safe = re.sub(r"[^A-Za-z0-9_-]+", "-", prefix).strip("-") or "umrs-job"
    return f"{safe}-{digest}"


def job_unit(job: Any, attempt: Any, identity: Any, *, lane: str, tag: str) -> Any:
    """The ledger unit of one durable job attempt on the platform login."""
    from umrs.hpc_accounts.usage_ledger import unit_for

    return unit_for(
        identity,
        attempt_id=str(attempt.attempt_id),
        person=str(job.user_id or ""),
        lane=lane,
        tag=tag[:200],
        job_id=str(job.job_id),
        project_id=str(job.project_id or ""),
    )


def script_tag(spec: dict[str, Any]) -> str:
    """The Slurm job name of an ``hpc_script`` (``--job-name``, else the
    script's file name, as ``sbatch`` names it)."""
    args = [str(a) for a in spec.get("sbatch_args") or []]
    return (
        _value(args, ("--job-name", "-J"))
        or os.path.basename(str(spec.get("script_path") or ""))
        or "hpc_script"
    )


def sacct_command(slurm_id: str) -> str:
    import shlex

    return f"sacct -n -X -P -j {shlex.quote(slurm_id)} -o {SACCT_FIELDS} 2>/dev/null"


def sacct_row(text: str) -> dict[str, str]:
    """One ``sacct -P`` line as the gate's ``usage`` row shape."""
    fields = (text.strip().splitlines() or [""])[0].split("|")
    return dict(zip(_SACCT_KEYS, fields)) if len(fields) == len(_SACCT_KEYS) else {}


def _started(tasks: list[dict[str, str]]) -> list[dict[str, str]]:
    return [task for task in tasks if task["start"][:1].isdigit()]


def _array_row(tasks: list[dict[str, str]]) -> dict[str, str]:
    """The rows of an array's tasks as one: the time of all of them together
    on the largest task's resources. Not terminal while a task is not, and
    without a time (so never settled) when one task's cannot be read."""
    from umrs.hpc_accounts.usage_ledger import usage_from_sacct
    from umrs.shared.slurm_accounting import parse_alloc_tres_gpus

    seconds = 0
    for task in tasks:
        usage = usage_from_sacct(task)
        if usage is None:
            return {**task, "elapsed": ""}
        seconds += usage["elapsed_s"]
    ran = _started(tasks)
    return {
        **tasks[0],
        "elapsed": f"{seconds // 3600}:{seconds % 3600 // 60:02}:{seconds % 60:02}",
        "alloc_tres": max(
            (task["alloc_tres"] for task in tasks), key=parse_alloc_tres_gpus
        ),
        "alloc_cpus": str(max(_count(task["alloc_cpus"]) for task in tasks)),
        "start": min((task["start"] for task in ran), default=""),
        "end": max(task["end"] for task in tasks),
        "partition": ",".join(sorted({task["partition"] for task in ran})),
    }


def _count(text: str) -> int:
    return int(text) if text.strip().isdigit() else 0


def job_rows(text: str) -> dict[str, list[dict[str, str]]]:
    """``sacct -P`` output by job id: every row of a job, one per array task."""
    tasks: dict[str, list[dict[str, str]]] = {}
    for row in filter(None, map(sacct_row, text.splitlines())):
        tasks.setdefault(row["job_id"].split("_")[0], []).append(row)
    return tasks


def sacct_rows(text: str) -> dict[str, dict[str, str]]:
    """``sacct -P`` output by job id; the tasks of an array as one row."""
    return {
        job: _array_row(rows) if "_" in rows[0]["job_id"] else rows[0]
        for job, rows in job_rows(text).items()
    }


def _job_usage(text: str) -> dict[str, Any] | None:
    """The settlement of the one job *text* is about (its first)."""
    from umrs.hpc_accounts.usage_ledger import usage_from_sacct

    return usage_from_sacct(next(iter(sacct_rows(text).values()), {}))


def settle_from_sacct(unit: Any, text: str) -> None:
    """Settle *unit* from its ``sacct`` output when it is terminal and measured."""
    from umrs.hpc_accounts.usage_ledger import write_after

    usage = _job_usage(text)
    if usage is not None:
        write_after("settled", unit, usage, "sacct")


def settle_job_from_sacct(unit: Any, slurm_id: str, text: str) -> None:
    """Settle through the original scheduler owner, including adopted jobs."""
    from umrs.hpc_accounts.usage_ledger import write_job_after

    usage = _job_usage(text)
    if usage is not None:
        write_job_after("settled", unit, slurm_id, usage, "sacct")


__all__ = [
    "SACCT_FIELDS",
    "array_numbers",
    "job_rows",
    "job_unit",
    "may_take_whole_nodes",
    "named_array",
    "partition_is_known",
    "recovery_tag",
    "sacct_command",
    "sacct_row",
    "sacct_rows",
    "script_estimate",
    "script_estimate_complete",
    "script_tag",
    "settle_from_sacct",
    "settle_job_from_sacct",
    "shares_nodes",
]
