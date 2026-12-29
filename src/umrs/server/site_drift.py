"""The drift report: the site's declared profile beside its measured record
(ADR-141 slice 6).

``drift_report`` is pure: it reads the loaded site declaration and the stored
capability record and answers typed values only. Nothing is stored and
nothing is granted: the declared profile stays the site's policy, and a
measured value is never the allowed limit.

For each declared partition every kind of ``KINDS`` lands in exactly one of
three lists: ``findings`` (declared and measured disagree), ``agreed`` (both
were read and agree) or ``unknown`` (not compared, with a reason of ``WHY``).
Absence is never shown as a fact.

A reason is chosen in this order: the record's state (no record, an
incomplete listing, a partition that is not listed or lists no node group,
a compute entry without usable facts), then the declaration (the kind does
not apply, no profile entry, a declared value that cannot be read), then the
measured value itself.

The body holds whole numbers, closed-set words and charset-checked names:
no path, login, host, account or sentence. The reader writes its own text.
A whole number above ``_MAX_COUNT`` (``_MAX_SECONDS`` for a time), on either
side, is a value that cannot be read: the kind is unknown with ``no_value``.

A profile key names a partition of the surveyed cluster by the report's
rule. A site whose profiles describe another cluster's partitions (those of
its serving cluster, say) gets a ``partition_not_listed`` finding for each:
true of the listing, and not a fault of the site.

Not compared in this slice: CPUs and memory per node (the listing gives a
minimum: ``sinfo`` runs without ``-e``), GPU memory, a refused survey job
(the capability record already shows it), the gate's override block
(``hpc_access.user_account.profile``) and ``step_executor.gpu_form``.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

FORMAT = 1
MAX_PARTITIONS = 64

KINDS = (
    "partition_not_listed",
    "time_above_max",
    "gpu_not_listed",
    "gpus_above_node",
    "gpu_type_not_listed",
    "nodes_above_partition",
    "arch_differs",
    "gpu_vendor_differs",
)
WHY = (
    "no_record",
    "incomplete_listing",
    "not_listed",
    "no_value",
    "no_profile",
    "not_surveyed",
    "pending",
    "not_measured",
    "part_error",
    "no_compute_part",
    "not_applicable",
)
LANES = ("step", "serving", "profile")
SOURCES = ("profile", "no_profile", "site")

#: Record formats this module reads; any other makes every kind unknown.
_RECORD_FORMATS = (1, 2)
#: The scheduler kind whose ``scheduler.partition`` names Slurm partitions of
#: the cluster the survey listed (elsewhere it can be a namespace, or the
#: partition of another cluster).
_REMOTE_SCHEDULER = "slurm-remote"
_GPU_TYPE = re.compile(r"[A-Za-z0-9_.-]{1,64}")
_ARCH = re.compile(r"[a-z0-9_]{1,16}")
_SITE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
_WHEN = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", re.ASCII)
_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
#: A count above this, declared or listed, is not read as a count.
_MAX_COUNT = 10**6
#: A listed gres count longer than this is not read as a count.
_MAX_COUNT_DIGITS = 6
#: A time above this many seconds (about 31 years) is not read as a time.
_MAX_SECONDS = 10**9
#: A GPU gres token of the listing whose shape or count cannot be read.
_UNREADABLE = ("", -1)

_Outcome = tuple[str, Any]
_AGREED: _Outcome = ("agreed", None)


@dataclass(frozen=True)
class _Ctx:
    """One declared partition beside what the record holds of it.

    ``listing`` is "" when the partition is in a complete listing, else the
    reason no listing kind is compared. ``compute`` is the record's compute
    part, None for a record without one.
    """

    name: str
    lanes: tuple[str, ...]
    step: Any
    profile: Any
    listing: str
    row: dict[str, Any]
    groups: tuple[dict[str, Any], ...]
    at: str
    compute: dict[str, Any] | None


# ── small readers ────────────────────────────────────────────────────────


def _unknown(why: str) -> _Outcome:
    return ("unknown", why)


def _whole(value: Any) -> int:
    """*value* when it is a whole number of 0 or more, else 0."""
    if isinstance(value, bool) or not isinstance(value, int):
        return 0
    return max(value, 0)


def _word(value: Any) -> str:
    return value if isinstance(value, str) else ""


def _fits(value: Any, pattern: re.Pattern[str]) -> str:
    """*value* when it is text the whole of which fits *pattern*, else ""."""
    return value if isinstance(value, str) and pattern.fullmatch(value) else ""


def _digits(text: str) -> bool:
    """Whether *text* is ASCII digits only (``str.isdigit`` takes more)."""
    return text.isascii() and text.isdigit()


def _bounded(count: int) -> int:
    """*count*, or -1 (a value that cannot be read) above ``_MAX_COUNT``."""
    return count if count <= _MAX_COUNT else -1


def _seconds(text: Any) -> int:
    """A Slurm duration in whole seconds; 0 when it cannot be read."""
    from .slurm_step_executor import slurm_duration_seconds

    try:
        seconds = int(slurm_duration_seconds(_word(text)) or 0)
    except (TypeError, ValueError, OverflowError):
        return 0
    return seconds if 0 < seconds <= _MAX_SECONDS else 0


def _max_nodes(profile: Any) -> int:
    """The nodes one step may span there; below 0 when the value cannot be
    read."""
    from .step_topology_lane import rank_policy

    try:
        return _bounded(rank_policy(profile).max_nodes)
    except (TypeError, ValueError, OverflowError):
        return -1


def _gres_gpus(gres: Any) -> int:
    """The GPUs a declared gres string asks, as the gate counts them; 0 for
    no GPU gres, -1 when the count cannot be read."""
    from umrs.orchestrator import partition_choice as pc

    try:
        return _bounded(pc.gres_gpu_count(_word(gres)))
    except (TypeError, ValueError):
        return -1


def _gres_type(gres: Any) -> str:
    """The case-folded type of a declared ``gpu:TYPE[:N]`` gres; "" when it
    names none (``gpu:4`` names a count)."""
    parts = _word(gres).strip().split(":")
    if len(parts) < 2 or parts[0] != "gpu" or parts[1].isdigit():
        return ""
    return parts[1].casefold()


def _listing_finding(ctx: _Ctx, declared: Any, measured: Any, source: str) -> _Outcome:
    return (
        "finding",
        {
            "declared": declared,
            "measured": measured,
            "source": source,
            "at": ctx.at,
            "node_groups": len(ctx.groups),
        },
    )


def _above(ctx: _Ctx, declared: int, measured: int, source: str) -> _Outcome:
    if declared > measured:
        return _listing_finding(ctx, declared, measured, source)
    return _AGREED


def _listing_why(ctx: _Ctx, *, groups: bool = False) -> str:
    """Why the listing gives nothing to compare; "" when it does."""
    if ctx.listing:
        return ctx.listing
    if groups and not ctx.groups:
        return "no_value"
    return ""


# ── the listing's GPUs ───────────────────────────────────────────────────


def _token_count(tail: list[str]) -> int:
    """The count a GPU token ends with, taken off *tail*: 1 without one, -1
    for digits that are not a count this module reads."""
    if not tail or not _digits(tail[-1]):
        return 1
    digits = tail.pop()
    return int(digits) if len(digits) <= _MAX_COUNT_DIGITS else -1


def _gpu_token(token: Any) -> tuple[str, int] | None:
    """``(type, count)`` of a GPU gres token, None for another gres.

    ``gpu`` and ``gpu:4`` have no type (""); ``gpu:x100:4`` and ``gpu:x100``
    name one. A token without a count is 1. The type is case-folded. A token
    of another shape, a count of too many digits or a type of digits only is
    ``_UNREADABLE``: digits are never read as a type.
    """
    parts = _word(token).split(":")
    if parts[0] != "gpu":
        return None
    tail = parts[1:]
    count = _token_count(tail)
    if count < 0 or len(tail) > 1:
        return _UNREADABLE
    if not tail:
        return "", count
    kind = tail[0]
    if _digits(kind) or not _GPU_TYPE.fullmatch(kind):
        return _UNREADABLE
    return kind.casefold(), count


def _raw_tokens(group: dict[str, Any]) -> list[tuple[str, int]]:
    gres = group.get("gres")
    tokens = gres if isinstance(gres, list) else []
    return [found for found in map(_gpu_token, tokens) if found is not None]


def _group_tokens(group: dict[str, Any]) -> list[tuple[str, int]]:
    """The GPU tokens of one node group that were read."""
    return [found for found in _raw_tokens(group) if found != _UNREADABLE]


def _unreadable_gpus(groups: tuple[dict[str, Any], ...]) -> bool:
    """Whether a node group lists a GPU token that cannot be read: then no
    count and no type of the partition's GPUs is compared."""
    return any(_UNREADABLE in _raw_tokens(group) for group in groups)


def _group_gpus(group: dict[str, Any]) -> int:
    """GPUs per node of one node group: its typed tokens summed. An untyped
    token beside them names the same GPUs again, so the larger of the two is
    taken, never their sum."""
    read = _group_tokens(group)
    untyped = max((count for kind, count in read if not kind), default=0)
    return max(untyped, sum(count for kind, count in read if kind))


def _group_typed(group: dict[str, Any], wanted: str) -> int:
    """GPUs of type *wanted* per node of one node group. A group that names
    no type at all may hold them: its untyped count is taken."""
    read = _group_tokens(group)
    if not any(kind for kind, _count in read):
        return max((count for _kind, count in read), default=0)
    return sum(count for kind, count in read if kind == wanted)


def _largest_gpus(groups: tuple[dict[str, Any], ...], wanted: str = "") -> int:
    """The largest GPU count one node lists; of type *wanted* (case-folded)
    only when one is given, so like is compared with like."""
    if wanted:
        return max((_group_typed(group, wanted) for group in groups), default=0)
    return max(map(_group_gpus, groups), default=0)


def _gpu_types(groups: tuple[dict[str, Any], ...]) -> set[str]:
    return {kind for group in groups for kind, _count in _group_tokens(group) if kind}


# ── the declaration ──────────────────────────────────────────────────────


def _asked_gpus(ctx: _Ctx) -> int:
    """GPUs the step lane asks on the partition for a step that needs one
    (the survey job's own rule); 0 when it asks none there, -1 when it asks
    a count that cannot be read."""
    from .site_checkup import _gpu_ask

    if "step" not in ctx.lanes:
        return 0
    ask = _gpu_ask(ctx.step, ctx.profile)
    if ask is None:
        return 0
    gres, gpus = ask
    return _bounded(_whole(gpus)) or _gres_gpus(gres)


def _ask_source(profile: Any) -> str:
    return "profile" if _word(getattr(profile, "gpu_request", "")) == "gres" else "site"


def _declared_job_gpus(ctx: _Ctx) -> tuple[int, str, str]:
    """``(count, source, type)`` of the GPUs declared for one job, as the
    gate reads them, when the count is per node: it comes from the profile's
    gres string (*type* is the type that string names, "" for none), or a
    step there spans one node. A count of 0 is none declared per node; one
    below 0 is a declared value that cannot be read."""
    if "step" not in ctx.lanes or not getattr(ctx.step, "gpu", False):
        return 0, "", ""
    gres = getattr(ctx.profile, "gres", "")
    per_node = _gres_gpus(gres)
    if per_node:
        return per_node, "profile", _gres_type(gres)
    nodes = _max_nodes(ctx.profile)
    if nodes != 1:
        return min(nodes, 0), "", ""
    own = _bounded(_whole(getattr(ctx.profile, "gpus", 0)))
    if own:
        return own, "profile", ""
    return _bounded(_whole(getattr(ctx.step, "gpus", 0))), "site", ""


def _declared_gpu_type(profile: Any) -> str:
    """The type of a ``gpu_request: gres`` profile's ``gpu:TYPE[:N]`` gres;
    "" when there is none (``gpu:4`` names a count, not a type)."""
    if _word(getattr(profile, "gpu_request", "")) != "gres":
        return ""
    parts = _word(getattr(profile, "gres", "")).strip().split(":")
    if len(parts) < 2 or parts[0] != "gpu" or parts[1].isdigit():
        return ""
    return parts[1] if _GPU_TYPE.fullmatch(parts[1]) else ""


def _effective_arch(profile: Any) -> str:
    """The profile's arch, or the gate's fallback; always of the gate's set."""
    from umrs.hpc_accounts.site_profile import _ARCHES

    arch = _word(getattr(profile, "arch", "")) or "x86_64"
    return arch if arch in _ARCHES else "x86_64"


# ── listing kinds ────────────────────────────────────────────────────────


def _partition_not_listed(ctx: _Ctx) -> _Outcome:
    if ctx.listing == "not_listed":
        return _listing_finding(ctx, ctx.name, 0, "site")
    if ctx.listing:
        return _unknown(ctx.listing)
    return _AGREED


def _time_above_max(ctx: _Ctx) -> _Outcome:
    why = _listing_why(ctx)
    if why:
        return _unknown(why)
    if "step" not in ctx.lanes:
        return _unknown("not_applicable")
    declared = _seconds(getattr(ctx.step, "time_limit", ""))
    if not declared:
        return _unknown("no_value")
    text = ctx.row.get("max_time")
    if text == "infinite":
        return _AGREED
    measured = _seconds(text)
    if not measured:
        return _unknown("no_value")
    return _above(ctx, declared, measured, "site")


def _gpu_not_listed(ctx: _Ctx) -> _Outcome:
    why = _listing_why(ctx, groups=True)
    if why:
        return _unknown(why)
    asked = _asked_gpus(ctx)
    if not asked:
        return _unknown("not_applicable")
    if asked < 0:
        return _unknown("no_value")
    if _largest_gpus(ctx.groups) > 0:
        return _AGREED
    if _unreadable_gpus(ctx.groups):  # a GPU token is there, its count unread
        return _unknown("no_value")
    return _listing_finding(ctx, asked, 0, _ask_source(ctx.profile))


def _gpus_above_node(ctx: _Ctx) -> _Outcome:
    why = _listing_why(ctx, groups=True)
    if why:
        return _unknown(why)
    declared, source, wanted = _declared_job_gpus(ctx)
    if not declared:
        return _unknown("not_applicable")
    if declared < 0 or _unreadable_gpus(ctx.groups):
        return _unknown("no_value")
    # A typed count is measured against that type only. A listing without a
    # GPU is gpu_not_listed's, one without the type gpu_type_not_listed's.
    measured = _largest_gpus(ctx.groups, wanted)
    if measured < 1:
        return _unknown("no_value")
    return _above(ctx, declared, measured, source)


def _gpu_type_not_listed(ctx: _Ctx) -> _Outcome:
    why = _listing_why(ctx, groups=True)
    if why:
        return _unknown(why)
    wanted = _declared_gpu_type(ctx.profile)
    if not wanted:
        return _unknown("not_applicable")
    if _unreadable_gpus(ctx.groups) or _largest_gpus(ctx.groups) < 1:
        return _unknown("no_value")
    types = _gpu_types(ctx.groups)
    if wanted.casefold() in types:
        return _AGREED
    return _listing_finding(ctx, wanted, len(types), "profile")


def _nodes_above_partition(ctx: _Ctx) -> _Outcome:
    why = _listing_why(ctx, groups=True)
    if why:
        return _unknown(why)
    declared = _max_nodes(ctx.profile)
    if declared < 0:
        return _unknown("no_value")
    if declared <= 1:
        return _unknown("not_applicable")
    measured = sum(_whole(group.get("nodes")) for group in ctx.groups)
    return _above(ctx, declared, measured, "profile")


# ── compute-node kinds ───────────────────────────────────────────────────


def _part_read(facts: dict[str, Any], part: str) -> bool:
    """Whether the survey read *part* whole: no dropped row, no error on it."""
    errors = facts.get("errors")
    if facts.get("dropped_rows") != 0 or not isinstance(errors, list):
        return False
    return part not in errors


def _measured_entry(ctx: _Ctx, part: str) -> tuple[dict[str, Any], str]:
    """The partition's compute entry with usable facts and "", or ``({},
    why)``."""
    if ctx.compute is None:
        return {}, "no_compute_part"
    entry = ctx.compute.get(ctx.name)
    if not isinstance(entry, dict):
        return {}, "not_surveyed"
    state, facts = entry.get("state"), entry.get("facts")
    if state in ("pending", "not_measured"):
        return {}, state
    if state != "measured" or not isinstance(facts, dict):
        return {}, "no_value"
    if not _part_read(facts, part):
        return {}, "part_error"
    return entry, ""


def _node_finding(
    entry: dict[str, Any], declared: str, measured: str, source: str
) -> _Outcome:
    return (
        "finding",
        {
            "declared": declared,
            "measured": measured,
            "source": source,
            "at": _fits(entry.get("measured_at"), _WHEN),
            "node_groups": _whole(entry.get("node_groups")),
        },
    )


def _measured_arch(facts: dict[str, Any]) -> str:
    cpu = facts.get("cpu")
    arch = _word(cpu.get("arch")) if isinstance(cpu, dict) else ""
    return arch if _ARCH.fullmatch(arch) else ""


def _measured_vendors(facts: dict[str, Any]) -> list[str]:
    """The GPU vendors the survey job saw, sorted; only of the closed pair."""
    from .site_checkup import GPU_VENDORS

    rows = facts.get("gpus")
    rows = rows if isinstance(rows, list) else []
    named = [row.get("vendor") for row in rows if isinstance(row, dict)]
    seen = {vendor for vendor in named if isinstance(vendor, str)}
    return sorted(vendor for vendor in seen if vendor in GPU_VENDORS)


def _arch_differs(ctx: _Ctx) -> _Outcome:
    entry, why = _measured_entry(ctx, "cpu")
    if why:
        return _unknown(why)
    measured = _measured_arch(entry["facts"])
    if not measured:
        return _unknown("no_value")
    declared = _effective_arch(ctx.profile)
    if declared == measured:
        return _AGREED
    source = "no_profile" if ctx.profile is None else "profile"
    return _node_finding(entry, declared, measured, source)


def _gpu_vendor_differs(ctx: _Ctx) -> _Outcome:
    from .site_checkup import GPU_VENDORS

    entry, why = _measured_entry(ctx, "gpus")
    if why:
        return _unknown(why)
    if ctx.profile is None:
        return _unknown("no_profile")
    declared = _word(getattr(ctx.profile, "gpu_vendor", ""))
    if declared == "none":
        return _unknown("not_applicable")
    seen = _measured_vendors(entry["facts"])
    # An empty list is never a finding: the job may have been given no GPU.
    if declared not in GPU_VENDORS or not seen:
        return _unknown("no_value")
    if declared in seen:
        return _AGREED
    return _node_finding(entry, declared, seen[0], "profile")


_RULES: tuple[tuple[str, Callable[[_Ctx], _Outcome]], ...] = (
    ("partition_not_listed", _partition_not_listed),
    ("time_above_max", _time_above_max),
    ("gpu_not_listed", _gpu_not_listed),
    ("gpus_above_node", _gpus_above_node),
    ("gpu_type_not_listed", _gpu_type_not_listed),
    ("nodes_above_partition", _nodes_above_partition),
    ("arch_differs", _arch_differs),
    ("gpu_vendor_differs", _gpu_vendor_differs),
)


# ── the declared names ───────────────────────────────────────────────────


def _lane_names(site: Any) -> Iterator[tuple[str, Any]]:
    """``(lane, raw name)`` of every declared partition, in declared order:
    the step lane's, the serving lane's where its scheduler is the surveyed
    cluster's, then the profile keys."""
    from umrs.orchestrator import partition_choice as pc

    step = getattr(site, "step_executor", None)
    for name in pc.split_partitions(_word(getattr(step, "partition", ""))):
        yield "step", name
    scheduler = getattr(site, "scheduler", None)
    if _word(getattr(scheduler, "kind", "")).strip().lower() == _REMOTE_SCHEDULER:
        for name in pc.split_partitions(_word(getattr(scheduler, "partition", ""))):
            yield "serving", name
    profiles = getattr(site, "partition_profiles", None)
    for key in profiles if isinstance(profiles, dict) else ():
        yield "profile", key


def _declared_names(site: Any) -> tuple[dict[str, list[str]], int]:
    """Each declared partition name with its lanes, and how many names were
    left out: a name outside the partition charset (or a key that is not
    text) is never served."""
    from .site_checkup import _PARTITION_NAME, _text

    lanes: dict[str, list[str]] = {}
    dropped = 0
    for lane, raw in _lane_names(site):
        name = _text(raw, _PARTITION_NAME)
        if name is None:
            dropped += 1
        elif lane not in lanes.setdefault(name, []):
            lanes[name].append(lane)
    return lanes, dropped


# ── the record ───────────────────────────────────────────────────────────


def _usable(record: Any, status: str) -> dict[str, Any] | None:
    """The record when it is one this module reads, else None."""
    if status == "never" or not isinstance(record, dict):
        return None
    if record.get("format") not in _RECORD_FORMATS:
        return None
    return record if isinstance(record.get("login"), dict) else None


def _rows(login: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The listed partitions by name; the first row of a name is kept."""
    listed = login.get("partitions")
    rows: dict[str, dict[str, Any]] = {}
    for row in listed if isinstance(listed, list) else ():
        if isinstance(row, dict) and isinstance(row.get("name"), str):
            rows.setdefault(row["name"], row)
    return rows


def _complete(login: dict[str, Any]) -> bool:
    """Whether the listing is whole: nothing dropped, the partitions read."""
    errors = login.get("errors")
    if login.get("dropped_rows") != 0 or not isinstance(login.get("partitions"), list):
        return False
    return isinstance(errors, list) and "partitions" not in errors


def _compute_part(record: dict[str, Any]) -> dict[str, Any] | None:
    compute = record.get("compute")
    return compute if isinstance(compute, dict) else None


def _groups(row: dict[str, Any]) -> tuple[dict[str, Any], ...]:
    groups = row.get("node_groups")
    groups = groups if isinstance(groups, list) else []
    return tuple(group for group in groups if isinstance(group, dict))


@dataclass(frozen=True)
class _Measured:
    """What the usable record gives every partition."""

    complete: bool
    rows: dict[str, dict[str, Any]]
    at: str
    compute: dict[str, Any] | None


def _measured(record: dict[str, Any]) -> _Measured:
    login = record["login"]
    return _Measured(
        complete=_complete(login),
        rows=_rows(login),
        at=_fits(record.get("measured_at"), _WHEN),
        compute=_compute_part(record),
    )


def _listing_state(measured: _Measured, name: str) -> str:
    if not measured.complete:
        return "incomplete_listing"
    return "" if name in measured.rows else "not_listed"


def _ctx(site: Any, measured: _Measured, name: str, lanes: list[str]) -> _Ctx:
    profiles = getattr(site, "partition_profiles", None)
    row = measured.rows.get(name, {})
    return _Ctx(
        name=name,
        lanes=tuple(lanes),
        step=getattr(site, "step_executor", None),
        profile=profiles.get(name) if isinstance(profiles, dict) else None,
        listing=_listing_state(measured, name),
        row=row,
        groups=_groups(row),
        at=measured.at,
        compute=measured.compute,
    )


# ── the report ───────────────────────────────────────────────────────────


def _partition_report(
    site: Any, measured: _Measured | None, name: str, lanes: list[str]
) -> dict[str, Any]:
    """One partition's three lists; every kind is in exactly one."""
    report: dict[str, Any] = {
        "name": name,
        "lanes": [lane for lane in LANES if lane in lanes],
        "findings": [],
        "agreed": [],
        "unknown": [],
    }
    if measured is None:
        report["unknown"] = [{"kind": kind, "why": "no_record"} for kind in KINDS]
        return report
    ctx = _ctx(site, measured, name, lanes)
    for kind, rule in _RULES:
        verdict, payload = rule(ctx)
        if verdict == "finding":
            report["findings"].append({"kind": kind, **payload})
        elif verdict == "agreed":
            report["agreed"].append(kind)
        else:
            report["unknown"].append({"kind": kind, "why": payload})
    return report


def _flags_changed(site: Any, record: dict[str, Any]) -> bool:
    """Whether the flags stored at check-up time differ from today's."""
    from .site_checkup import execution_flags

    return record.get("flags") != execution_flags(site)


def _targets_changed(site: Any, record: dict[str, Any], measured: _Measured) -> bool:
    """Whether the partitions the record's compute part holds differ from the
    ones a check-up would measure today. A record without a compute part
    compared nothing: it shows no change (``no_compute_part`` says why)."""
    from .site_checkup import compute_targets

    if measured.compute is None:
        return False
    listed = [
        {"name": name, "available": row.get("available")}
        for name, row in measured.rows.items()
    ]
    today = {
        target.partition for target in compute_targets(site, {"partitions": listed})
    }
    return set(measured.compute) != today


def _changes(
    site: Any, record: dict[str, Any] | None, measured: _Measured | None
) -> dict:
    compared = site is not None and record is not None and measured is not None
    return {
        "flags_changed": compared and _flags_changed(site, record),
        "targets_changed": compared and _targets_changed(site, record, measured),
    }


def _record_head(usable: dict[str, Any] | None, measured: _Measured | None) -> dict:
    """The record's own date, digest and listing state; nulls without one."""
    if usable is None or measured is None:
        return {"measured_at": None, "digest": None, "complete_listing": False}
    return {
        "measured_at": measured.at or None,
        "digest": _fits(usable.get("digest"), _DIGEST) or None,
        "complete_listing": measured.complete,
    }


def _names(site: Any) -> tuple[dict[str, list[str]], int]:
    return _declared_names(site) if site is not None else ({}, 0)


def drift_report(site: Any, record: Any, *, status: str) -> dict[str, Any]:
    """The drift report of *site* (the loaded declaration, None when it could
    not be read) against *record* (the stored capability record, or None).

    *status* is the record's served status: ``never``, ``measured`` or
    ``stale``. A record of another format than this module reads, or status
    ``never``, makes every kind unknown with ``no_record``.
    """
    usable = _usable(record, status)
    measured = _measured(usable) if usable is not None else None
    names, names_dropped = _names(site)
    kept = list(names.items())[:MAX_PARTITIONS]
    return {
        "format": FORMAT,
        "site": _fits(getattr(site, "name", ""), _SITE_NAME) or None,
        "status": status,
        **_record_head(usable, measured),
        "declaration": "read" if site is not None else "unreadable",
        **_changes(site, usable, measured),
        "partitions": [
            _partition_report(site, measured, name, lanes) for name, lanes in kept
        ],
        "partitions_dropped": len(names) - len(kept),
        "names_dropped": names_dropped,
    }
