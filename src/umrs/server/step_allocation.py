"""Allocation evidence of one step job (ADR-139 D-6): what the step asked the
scheduler for beside what the scheduler says it gave.

The record sits beside the job's other facts in the step's execution record
(``steps[].extra.slurm_jobs[<workdir>].allocation``), so the execution
status serves it with them::

    {
        "allocation_id": "<scheduler job id>" or None,
        "requested": StepTopology.resolved(),
        "allocated": {"node_count": int or None, "total_gpus": int or None}
                     or None,
        "matches": True, False or None,
    }

``requested`` is the resolved typed topology the plan signed, copied as
:meth:`~umrs.pipeline_sdk.topology.StepTopology.resolved` gives it: no count
is calculated a second time here. ``allocated`` holds counts only. The node
list is never read, so no host name can reach the record.

A mismatch is evidence, not an error: nothing here fails a step. A count the
scheduler has not reported stays None and so does ``matches``: neither is
ever guessed from the request.
"""

from __future__ import annotations

from typing import Any

#: The key of the record among a step job's facts.
ALLOCATION_KEY = "allocation"
#: The key ``measure_slurm_accounting`` reports sacct's ``AllocNodes`` under.
#: It is evidence for this record only and is not stamped on a step result.
ALLOC_NODES_KEY = "alloc_nodes"
#: The counts compared: the request's key and the same key of ``allocated``.
_COUNTS = ("node_count", "total_gpus")


def opened(topology: Any) -> dict[str, Any] | None:
    """The record of a job not yet reported on: the request alone. None for
    a step without a typed topology, which asks for no counted allocation."""
    if topology is None:
        return None
    return {"requested": topology.resolved(), "allocated": None, "matches": None}


def alloc_nodes(field: str) -> int | None:
    """sacct's ``AllocNodes`` as a count; None when it is not a number."""
    text = str(field or "").strip()
    return int(text) if text.isdigit() else None


def _reported_gpus(requested: dict[str, Any], accounting: dict[str, Any]) -> int | None:
    """The GPU count accounting reported. Accounting that names no GPU for a
    job that asked for some has not reported one (a site that does not track
    the GPU resource prints none): that is None, not zero GPUs."""
    gpus = accounting.get("gpus")
    if isinstance(gpus, bool) or not isinstance(gpus, int):
        return None
    if gpus == 0 and requested.get("total_gpus"):
        return None
    return gpus


def _allocated(
    requested: dict[str, Any], accounting: dict[str, Any]
) -> dict[str, Any] | None:
    nodes = accounting.get(ALLOC_NODES_KEY)
    gpus = _reported_gpus(requested, accounting)
    if nodes is None and gpus is None:
        return None
    return {"node_count": nodes, "total_gpus": gpus}


def _matches(
    requested: dict[str, Any], allocated: dict[str, Any] | None
) -> bool | None:
    """False as soon as one reported count differs, None while a count is
    not reported, True only when every count is reported and equal."""
    if allocated is None:
        return None
    pairs = [(requested.get(key), allocated.get(key)) for key in _COUNTS]
    if any(got is not None and got != asked for asked, got in pairs):
        return False
    if any(got is None for _asked, got in pairs):
        return None
    return True


def observed(
    record: dict[str, Any] | None, accounting: dict[str, Any] | None
) -> dict[str, Any] | None:
    """*record* with what the scheduler's accounting reported for the job.
    An empty *accounting* (sacct refused, unavailable or unparseable) leaves
    ``allocated`` and ``matches`` None. The input is never changed."""
    if record is None:
        return None
    requested = dict(record.get("requested") or {})
    allocated = _allocated(requested, dict(accounting or {}))
    return {**record, "allocated": allocated, "matches": _matches(requested, allocated)}


def served(record: dict[str, Any], job_id: str) -> dict[str, Any]:
    """*record* as a job's facts carry it: with the scheduler's job id as
    the allocation id (None before a job id is known)."""
    return {"allocation_id": str(job_id) or None, **record}


__all__ = [
    "ALLOCATION_KEY",
    "ALLOC_NODES_KEY",
    "alloc_nodes",
    "observed",
    "opened",
    "served",
]
