"""The site check-up on the server side (ADR-141 D-2, D-3; ADR-139 D-7).

The login-node survey is one fixed helper verb. Its answer comes from the
cluster, so the server trusts none of it: :func:`checked_survey` rebuilds the
answer field by field from the charsets and caps below, and what does not fit
is dropped and counted. Nothing in the result is text the cluster chose
freely: names, versions and counts only. Every list is put in a fixed order,
so the order the cluster printed its rows in changes neither the result nor
the record's digest.

:func:`execution_flags` are the server's own statement of what the step lane
does at this site. They come from the site's declaration and the code, never
from the survey: a measured fact grants nothing (ADR-141 D-1).

A compute node of each partition the operator declared for the step lane
answers a second survey (:func:`compute_targets` names the jobs,
:func:`checked_compute_survey` re-checks each reply by the same rule). One
entry per partition holds what one node of it answered, or why it was not
measured.

A ``slurm-node/2`` answer adds the part ``isolation``: two booleans that say
whether bubblewrap and ``unshare`` each made a new user and mount namespace
with the home directory covered (ADR-141, amendment of 2026-12-30). The
facts hold the part only when the node sent exactly that; a
``slurm-node/1`` answer has none, and no ``isolation`` key means unknown,
never "no". It is an added optional key of the facts: the record format
stays 2, and the part is kept, cleared and digested with the other facts.
Like every measured fact it grants nothing.

:func:`build_record` joins all of it into the one dated record a site keeps.
:func:`with_measured` and :func:`with_not_measured` give the record with one
partition's entry set.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import product
from typing import Any

from umrs.workflow_plans import canonical_json

logger = logging.getLogger(__name__)

SURVEY_FORMAT = 1
COMPUTE_FORMAT = 1
RECORD_FORMAT = 2

MAX_PARTITIONS = 256
MAX_NODE_GROUPS = 64
MAX_GRES = 32
MAX_FEATURES = 64
MAX_MODULE_NAMES = 4000
MAX_TOOLS = 64
MAX_FILESYSTEMS = 16
#: A survey answer larger than this is refused whole. The caps above fit in
#: well under one megabyte.
MAX_SURVEY_BYTES = 4 * 1024 * 1024
#: Bound on a count or a byte size (a signed 64-bit integer).
_MAX_COUNT = 2**63 - 1

#: A compute-node answer larger than this is refused whole.
MAX_COMPUTE_BYTES = 65536
#: Partitions one check-up measures: the first declared candidates.
MAX_COMPUTE_TARGETS = 16
MAX_GPU_ROWS = 16
MAX_INTERCONNECT_ROWS = 16
#: The compute survey reports one scratch place.
MAX_SCRATCH_ROWS = 1

SURVEY_PARTS = ("scheduler", "partitions", "modules", "tools", "filesystems")
COMPUTE_PARTS = ("cpu", "memory", "gpus", "interconnect", "scratch", "isolation")
#: The tools the ``isolation`` part of a compute answer names, each with a
#: boolean.
ISOLATION_TOOLS = ("bwrap", "unshare")
_ISOLATION = "isolation"
#: Why a partition has no fresh measurement. After a soft reason the facts
#: measured earlier are kept; a hard reason clears the entry.
SOFT_REASONS = ("queue", "timeout", "unreachable", "interrupted", "unavailable")
HARD_REASONS = ("refused", "failed", "unreadable", "no_python", "identity")
NOT_MEASURED_REASONS = SOFT_REASONS + HARD_REASONS
#: Instruction-set names a compute answer may hold.
ISA_FLAGS = (
    "sse4_2",
    "avx",
    "avx2",
    "fma",
    "avx512f",
    "avx512dq",
    "avx512bw",
    "avx512vl",
    "avx512_vnni",
    "avx512_bf16",
    "avx512_fp16",
    "avx_vnni",
    "amx_tile",
    "amx_bf16",
    "amx_int8",
    "asimd",
    "sve",
    "sve2",
    "sme",
)
GPU_VENDORS = ("nvidia", "amd")
INTERCONNECT_KINDS = ("infiniband", "rdma_ethernet", "ethernet")
#: Driver names an interconnect row may hold; "" is a row without one.
INTERCONNECT_DRIVERS = (
    "mlx4",
    "mlx5",
    "hfi1",
    "qib",
    "bnxt_re",
    "irdma",
    "i40iw",
    "efa",
    "rxe",
    "siw",
    "other",
    "",
)
SCRATCH_ROLES = ("tmp",)
MODULE_SYSTEMS = ("lmod", "tcl", "none", "unknown")
TOOL_KINDS = ("compiler", "mpi", "runtime", "build")
FLAG_KEYS = (
    "single_node",
    "arrays",
    "multi_node",
    "mpi",
    "cancel_verification",
    "queue_estimate",
    "accounting_receipt",
)

_COLLECTOR = re.compile(r"[A-Za-z0-9_.-]{1,48}/[0-9]{1,6}")
_SCHEDULER_KIND = re.compile(r"[a-z0-9_-]{1,32}")
_SCHEDULER_VERSION = re.compile(r"[A-Za-z0-9_.-]{0,32}")
_PARTITION_NAME = re.compile(r"[A-Za-z0-9_.+-]{1,64}")
_TIME = re.compile(r"[0-9:-]{1,20}")
_TOKEN = re.compile(r"[A-Za-z0-9_.:+-]{1,64}")
_MODULE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9+_.@/-]{0,119}")
_TOOL_NAME = re.compile(r"[A-Za-z0-9_.+-]{1,64}")
# Printable ASCII without "<", ">" and "`".
_TOOL_VERSION = re.compile(r"[\x20-\x3b\x3d\x3f-\x5f\x61-\x7e]{0,120}")
_FS_ROLE = re.compile(r"[a-z0-9_]{1,32}")
_FS_TYPE = re.compile(r"[a-z0-9_.-]{1,32}")
_CPU_ARCH = re.compile(r"[a-z0-9_]{1,16}")
_CPU_MODEL = re.compile(r"[A-Za-z0-9 ()@.,_+-]{0,96}")
_GPU_MODEL = re.compile(r"[A-Za-z0-9 ()._+-]{1,64}")
_GPU_DRIVER = re.compile(r"[A-Za-z0-9._-]{0,32}")
# What the helper's ``survey-job`` verb accepts for the same arguments.
_TARGET_PARTITION = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.+-]{0,63}")
_TARGET_ACCOUNT = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:@+-]{0,127}")
_TARGET_GRES = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}")
_MAX_TARGET_CPUS = 1024

#: ``step_executor`` paths the connected-HPC lane needs, each absolute on the
#: cluster (``RemoteSlurmStepExecutor._check_lane``).
_LANE_PATHS = ("workdir_root", "helper_path", "venue_script", "image_archive_dir")
_REMOTE_LANE = "slurm-remote"
#: ``step_executor.cgroups`` values the lane runs with
#: (``RemoteSlurmStepExecutor._check_posture``).
_CGROUPS = ("enabled", "disabled")
#: The access mode whose runs the lane renders typed resources for.
_SERVICE_ACCOUNT = "service_account"
_NO_ANSWER = "the login node did not answer the survey"
_LOGIN_ANSWER = "the survey answer"
_COMPUTE_ANSWER = "the compute survey answer"
#: The error name of the job script's own reply: the node has no Python the
#: collector runs under.
_NO_PYTHON = "python"
_SURVEY_TIMEOUT = 180


class CheckupError(ValueError):
    """The survey could not be run, or its answer is not a survey."""


class NoUsablePython(CheckupError):
    """The compute node has no Python the collector runs under."""


class _Tally:
    """Counts what :func:`checked_survey` drops."""

    def __init__(self) -> None:
        self.dropped = 0

    def drop(self, count: int = 1) -> None:
        self.dropped += count


# ── field checks ──────────────────────────────────────────────────────────


def _text(value: Any, pattern: re.Pattern[str]) -> str | None:
    """*value* when it is a string the whole of which fits *pattern*."""
    if isinstance(value, str) and pattern.fullmatch(value):
        return value
    return None


def _count(value: Any) -> int | None:
    """*value* when it is a whole number from 0 up (a bool is not one)."""
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if 0 <= value <= _MAX_COUNT else None


def _field(
    raw: dict[str, Any], key: str, pattern: re.Pattern[str], tally: _Tally
) -> str:
    """``raw[key]`` checked against *pattern*; "" when absent, and "" with a
    counted drop when it does not fit."""
    value = raw.get(key)
    if value is None:
        return ""
    text = _text(value, pattern)
    if text is None:
        tally.drop()
        return ""
    return text


def _reported(raw: dict[str, Any], key: str, tally: _Tally) -> int:
    """The count at ``raw[key]``; 0 when absent, and 0 with a counted drop
    when it is not a count."""
    value = raw.get(key)
    if value is None:
        return 0
    count = _count(value)
    if count is None:
        tally.drop()
        return 0
    return count


def _listed(value: Any, cap: int, tally: _Tally) -> list[Any]:
    """The first *cap* items of a list; the rest are counted as dropped, and
    so is a value that is not a list."""
    if value is None:
        return []
    if not isinstance(value, list):
        tally.drop()
        return []
    if len(value) > cap:
        tally.drop(len(value) - cap)
    return value[:cap]


def _rows(
    value: Any, cap: int, parse: Callable[[Any, _Tally], Any], tally: _Tally
) -> list[Any]:
    """Each item of a capped list as *parse* reads it; an item it cannot read
    is dropped and counted."""
    rows = []
    for item in _listed(value, cap, tally):
        row = parse(item, tally)
        if row is None:
            tally.drop()
        else:
            rows.append(row)
    return rows


def _tokens(value: Any, pattern: re.Pattern[str], cap: int, tally: _Tally) -> list[str]:
    """The tokens of a capped list that fit *pattern*, in lexical order."""
    return sorted(_rows(value, cap, lambda item, _tally: _text(item, pattern), tally))


def _ordered(rows: list[dict[str, Any]], *keys: str) -> list[dict[str, Any]]:
    """*rows* ordered by the values of *keys*: an order that does not depend
    on the order the cluster listed them in."""
    return sorted(rows, key=lambda row: tuple(row[key] for key in keys))


# ── the parts of a survey ─────────────────────────────────────────────────


def _scheduler(value: Any, tally: _Tally) -> dict[str, str]:
    if not isinstance(value, dict):
        if value is not None:
            tally.drop()
        value = {}
    return {
        "kind": _field(value, "kind", _SCHEDULER_KIND, tally),
        "version": _field(value, "version", _SCHEDULER_VERSION, tally),
    }


def _time(value: Any) -> str | None:
    """Slurm time text, "infinite" or "" (also for an absent value); None
    when it is anything else."""
    if value is None:
        return ""
    if isinstance(value, str) and value in ("", "infinite"):
        return value
    return _text(value, _TIME)


_NODE_GROUP_ORDER = ("nodes", "cpus", "memory_mb", "gres", "features")
_TOOL_ORDER = ("name", "kind", "version")
_FILESYSTEM_ORDER = ("role", "type", "total_bytes", "free_bytes")


def _node_group(raw: Any, tally: _Tally) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    numbers = {key: _count(raw.get(key)) for key in ("nodes", "cpus", "memory_mb")}
    if None in numbers.values():
        return None
    return {
        **numbers,
        "gres": _tokens(raw.get("gres"), _TOKEN, MAX_GRES, tally),
        "features": _tokens(raw.get("features"), _TOKEN, MAX_FEATURES, tally),
    }


def _partition(raw: Any, tally: _Tally) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    name = _text(raw.get("name"), _PARTITION_NAME)
    available = raw.get("available")
    max_time, default_time = _time(raw.get("max_time")), _time(raw.get("default_time"))
    if name is None or not isinstance(available, bool):
        return None
    if max_time is None or default_time is None:
        return None
    return {
        "name": name,
        "available": available,
        "max_time": max_time,
        "default_time": default_time,
        "node_groups": _ordered(
            _rows(raw.get("node_groups"), MAX_NODE_GROUPS, _node_group, tally),
            *_NODE_GROUP_ORDER,
        ),
    }


def _partitions(value: Any, tally: _Tally) -> list[dict[str, Any]]:
    """The partitions by name, one row per name. Of several rows of one name
    the one whose canonical JSON sorts first is kept and the others are
    dropped, whatever order they came in."""
    rows = _rows(value, MAX_PARTITIONS, _partition, tally)
    by_name: dict[str, dict[str, Any]] = {}
    for row in sorted(rows, key=lambda row: (row["name"], canonical_json(row))):
        if row["name"] in by_name:
            tally.drop()
        else:
            by_name[row["name"]] = row
    return list(by_name.values())


def _module_system(raw: dict[str, Any], tally: _Tally) -> str:
    system = raw.get("system")
    if isinstance(system, str) and system in MODULE_SYSTEMS:
        return system
    if system is not None:
        tally.drop()
    return "unknown"


def _modules(value: Any, tally: _Tally) -> dict[str, Any]:
    """The module names in lexical order. Names beyond the cap are counted in
    the part's own ``dropped`` (the cluster counts its cut there too); a name
    that does not fit the charset is counted with the dropped rows."""
    if not isinstance(value, dict):
        if value is not None:
            tally.drop()
        value = {}
    raw_names = value.get("names")
    if not isinstance(raw_names, list):
        if raw_names is not None:
            tally.drop()
        raw_names = []
    names = sorted(name for name in raw_names if _text(name, _MODULE_NAME) is not None)
    tally.drop(len(raw_names) - len(names))
    cut = max(0, len(names) - MAX_MODULE_NAMES)
    return {
        "system": _module_system(value, tally),
        "names": names[:MAX_MODULE_NAMES],
        "dropped": min(_MAX_COUNT, _reported(value, "dropped", tally) + cut),
    }


def _tool(raw: Any, _tally: _Tally) -> dict[str, str] | None:
    if not isinstance(raw, dict):
        return None
    name = _text(raw.get("name"), _TOOL_NAME)
    kind = raw.get("kind")
    version = _text(raw.get("version", ""), _TOOL_VERSION)
    if name is None or version is None:
        return None
    if not isinstance(kind, str) or kind not in TOOL_KINDS:
        return None
    return {"name": name, "kind": kind, "version": version}


def _filesystem(raw: Any, _tally: _Tally) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    row = {
        "role": _text(raw.get("role"), _FS_ROLE),
        "type": _text(raw.get("type"), _FS_TYPE),
        "total_bytes": _count(raw.get("total_bytes")),
        "free_bytes": _count(raw.get("free_bytes")),
    }
    return None if None in row.values() else row


def _errors(
    value: Any, tally: _Tally, parts: tuple[str, ...] = SURVEY_PARTS
) -> list[str]:
    """The parts the survey could not measure: names of the fixed set
    *parts*, each once, in the set's order. Anything else is dropped and
    counted."""
    named = _listed(value, len(parts), tally)
    known = [item for item in named if isinstance(item, str) and item in parts]
    tally.drop(len(named) - len(known))
    return [part for part in parts if part in known]


def _byte_size(raw: bytes | str) -> int:
    """The size of *raw* as the bytes the cluster sent: a text counts as
    its UTF-8 encoding, not as characters."""
    if isinstance(raw, bytes):
        return len(raw)
    return len(raw.encode("utf-8", "surrogatepass"))


def _decoded(raw: bytes | str, what: str, cap: int) -> Any:
    if _byte_size(raw) > cap:
        raise CheckupError(f"{what} exceeds {cap} bytes")
    try:
        text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
        return json.loads(text)
    except (ValueError, RecursionError) as exc:
        raise CheckupError(f"{what} is not JSON") from exc


def _answer_object(raw: Any, what: str, cap: int, fmt: int) -> dict[str, Any]:
    """*raw* as the JSON object of format *fmt*. Every refusal is a fixed
    text made of *what* (the server's own name for the answer) and the
    server's own numbers: nothing of *raw* is quoted. The size cap *cap*
    applies to bytes and text; a dict is an answer its caller has already
    read and bounded, and the row caps bound what is kept of it."""
    data = _decoded(raw, what, cap) if isinstance(raw, (bytes, str)) else raw
    if not isinstance(data, dict):
        raise CheckupError(f"{what} is not a JSON object")
    version = data.get("format")
    if isinstance(version, bool) or not isinstance(version, int):
        raise CheckupError(f"{what} names no format")
    if version != fmt:
        raise CheckupError(f"{what} is not of the format this server reads ({fmt})")
    return data


def checked_survey(raw: bytes | str | dict) -> dict:
    """The survey answer rebuilt from checked fields only.

    Unknown keys are left out. A value of the wrong type, outside its
    charset or beyond its cap is dropped and added to ``dropped_rows``
    (module names beyond their cap go to ``modules.dropped``). Every list is
    ordered by its own values: partitions by name, node groups by their
    numbers, gres and features, tools by name and kind, file systems by role,
    tokens and module names lexically. Raises :class:`CheckupError` when
    *raw* is not a JSON object of format 1; its text is fixed and quotes
    nothing of *raw*.
    """
    data = _answer_object(raw, _LOGIN_ANSWER, MAX_SURVEY_BYTES, SURVEY_FORMAT)
    tally = _Tally()
    survey = {
        "format": SURVEY_FORMAT,
        "collector": _field(data, "collector", _COLLECTOR, tally),
        "scheduler": _scheduler(data.get("scheduler"), tally),
        "partitions": _partitions(data.get("partitions"), tally),
        "modules": _modules(data.get("modules"), tally),
        "tools": _ordered(
            _rows(data.get("tools"), MAX_TOOLS, _tool, tally), *_TOOL_ORDER
        ),
        "filesystems": _ordered(
            _rows(data.get("filesystems"), MAX_FILESYSTEMS, _filesystem, tally),
            *_FILESYSTEM_ORDER,
        ),
        "dropped_rows": _reported(data, "dropped_rows", tally),
        "errors": _errors(data.get("errors"), tally),
    }
    survey["dropped_rows"] = min(_MAX_COUNT, survey["dropped_rows"] + tally.dropped)
    return survey


# ── the parts of a compute-node survey ────────────────────────────────────

_GPU_ORDER = ("vendor", "model", "memory_bytes", "driver", "count")
_INTERCONNECT_ORDER = ("kind", "driver", "rate_gbps", "ports")


def _part(value: Any, tally: _Tally) -> dict[str, Any]:
    """*value* when it is an object; otherwise an empty one, counted as a
    drop unless the part is absent."""
    if isinstance(value, dict):
        return value
    if value is not None:
        tally.drop()
    return {}


def _isa(value: Any, tally: _Tally) -> list[str]:
    """The instruction-set names of the fixed list, each once, in lexical
    order. Anything else is dropped and counted."""
    named = _listed(value, len(ISA_FLAGS), tally)
    known = {item for item in named if _named(item, ISA_FLAGS)}
    tally.drop(sum(1 for item in named if not _named(item, ISA_FLAGS)))
    return sorted(known)


def _cpu(value: Any, tally: _Tally) -> dict[str, Any]:
    raw = _part(value, tally)
    return {
        "arch": _field(raw, "arch", _CPU_ARCH, tally),
        "model": _field(raw, "model", _CPU_MODEL, tally),
        "sockets": _reported(raw, "sockets", tally),
        "cores": _reported(raw, "cores", tally),
        "threads": _reported(raw, "threads", tally),
        "isa": _isa(raw.get("isa"), tally),
    }


def _memory(value: Any, tally: _Tally) -> dict[str, int]:
    return {"total_bytes": _reported(_part(value, tally), "total_bytes", tally)}


def _gpu(raw: Any, tally: _Tally) -> dict[str, Any] | None:
    """One GPU row. A vendor outside the fixed pair, a model outside its
    charset or a count that is not 1 or more drops the row. A memory size
    that is not a count becomes 0 and a driver outside its charset "": the
    row is kept and the blanking is counted."""
    if not isinstance(raw, dict):
        return None
    model = _text(raw.get("model"), _GPU_MODEL)
    count = _count(raw.get("count"))
    if not _named(raw.get("vendor"), GPU_VENDORS) or model is None or not count:
        return None
    return {
        "vendor": raw["vendor"],
        "model": model,
        "memory_bytes": _reported(raw, "memory_bytes", tally),
        "driver": _field(raw, "driver", _GPU_DRIVER, tally),
        "count": count,
    }


def _link_driver(value: Any, tally: _Tally) -> str:
    """A driver name of the fixed list; "" when absent. Any other value is
    cluster text the record never holds: it becomes "other" and is counted."""
    if value is None:
        return ""
    if _named(value, INTERCONNECT_DRIVERS):
        return value
    tally.drop()
    return "other"


def _link(raw: Any, tally: _Tally) -> dict[str, Any] | None:
    """One interconnect row. A kind outside the fixed three, a rate that is
    not a count or a port count that is not 1 or more drops the row."""
    if not isinstance(raw, dict):
        return None
    rate, ports = _count(raw.get("rate_gbps")), _count(raw.get("ports"))
    if not _named(raw.get("kind"), INTERCONNECT_KINDS) or rate is None or not ports:
        return None
    return {
        "kind": raw["kind"],
        "driver": _link_driver(raw.get("driver"), tally),
        "rate_gbps": rate,
        "ports": ports,
    }


def _scratch(raw: Any, _tally: _Tally) -> dict[str, Any] | None:
    """One scratch row: a file-system row whose role is of the fixed set."""
    row = _filesystem(raw, _tally)
    if row is None or row["role"] not in SCRATCH_ROLES:
        return None
    return row


def _isolation(value: Any) -> dict[str, bool] | None:
    """The isolation part when *value* is exactly one boolean under each
    name of ``ISOLATION_TOOLS``; None for anything else."""
    if not isinstance(value, dict) or set(value) != set(ISOLATION_TOOLS):
        return None
    if not all(isinstance(value[name], bool) for name in ISOLATION_TOOLS):
        return None
    return {name: value[name] for name in ISOLATION_TOOLS}


def _add_isolation(answer: dict[str, Any], data: dict[str, Any], tally: _Tally) -> None:
    """Put the isolation part of *data* into *answer*. Without the key (a
    ``slurm-node/1`` answer) nothing is added: the facts then say nothing
    about isolation. A value that is not the part is left out, counted, and
    named in the answer's errors."""
    if _ISOLATION not in data:
        return
    part = _isolation(data[_ISOLATION])
    if part is not None:
        answer[_ISOLATION] = part
        return
    tally.drop()
    named = {*answer["errors"], _ISOLATION}
    answer["errors"] = [name for name in COMPUTE_PARTS if name in named]


def _names_no_python(errors: Any) -> bool:
    return isinstance(errors, list) and any(
        isinstance(item, str) and item == _NO_PYTHON for item in errors
    )


def checked_compute_survey(raw: bytes | str | dict) -> dict:
    """A compute node's survey answer rebuilt from checked fields only, by
    the rule of :func:`checked_survey` and with this server's own copy of
    every charset, cap and fixed list.

    A value of the wrong type, outside its charset or list, or beyond its
    cap is dropped or blanked and added to ``dropped_rows``. GPU rows and
    interconnect rows are ordered by their own values. The answer has an
    ``isolation`` key only when the node sent exactly two booleans under
    ``bwrap`` and ``unshare``; anything else under that key is dropped,
    counted and named in ``errors``. Raises
    :class:`CheckupError` when *raw* is not a JSON object of format 1 or is
    larger than ``MAX_COMPUTE_BYTES`` (bytes, or a text's UTF-8 bytes; a
    dict is taken as bounded by its caller), and :class:`NoUsablePython`, before
    any part is read, when the answer's errors name ``python``. Each text is
    fixed and quotes nothing of *raw*.
    """
    data = _answer_object(raw, _COMPUTE_ANSWER, MAX_COMPUTE_BYTES, COMPUTE_FORMAT)
    if _names_no_python(data.get("errors")):
        raise NoUsablePython("the compute node has no Python the survey runs under")
    tally = _Tally()
    answer = {
        "format": COMPUTE_FORMAT,
        "collector": _field(data, "collector", _COLLECTOR, tally),
        "cpu": _cpu(data.get("cpu"), tally),
        "memory": _memory(data.get("memory"), tally),
        "gpus": _ordered(
            _rows(data.get("gpus"), MAX_GPU_ROWS, _gpu, tally), *_GPU_ORDER
        ),
        "gpu_devices": _reported(data, "gpu_devices", tally),
        "interconnect": _ordered(
            _rows(data.get("interconnect"), MAX_INTERCONNECT_ROWS, _link, tally),
            *_INTERCONNECT_ORDER,
        ),
        "scratch": _rows(data.get("scratch"), MAX_SCRATCH_ROWS, _scratch, tally),
        "dropped_rows": _reported(data, "dropped_rows", tally),
        "errors": _errors(data.get("errors"), tally, COMPUTE_PARTS),
    }
    _add_isolation(answer, data, tally)
    answer["dropped_rows"] = min(_MAX_COUNT, answer["dropped_rows"] + tally.dropped)
    return answer


# ── execution flags (ADR-139 D-7) ─────────────────────────────────────────


def _absolute(value: Any) -> bool:
    return isinstance(value, str) and value.startswith("/")


def _named(value: Any, allowed: Any) -> bool:
    return isinstance(value, str) and value in allowed


def _lane_kind(site: Any, step: Any) -> bool:
    """The SSH-submitting executor: ``step_executor.kind: slurm-remote``, or
    ``slurm`` on a site whose ``scheduler.kind`` is ``slurm-remote`` (the
    choice of ``build_step_executor``)."""
    kind = str(getattr(step, "kind", "") or "").strip().lower()
    scheduler = str(getattr(getattr(site, "scheduler", None), "kind", "") or "")
    return kind == _REMOTE_LANE or (kind == "slurm" and scheduler == _REMOTE_LANE)


def _lane_image(step: Any) -> bool:
    """A platform step image with an archive name a node loads it from
    (``RemoteSlurmStepExecutor._lane_image`` refuses every step without)."""
    from .slurm_step_executor import image_archive_stem
    from .step_executor import StepExecutionError

    image = getattr(step, "image", "")
    if not isinstance(image, str) or not image:
        return False
    try:
        image_archive_stem(image)
    except StepExecutionError:
        return False
    return True


def _lane_login(site: Any) -> bool:
    """The login node the lane connects to (``extra.ssh_target``; the
    executor is not built without it)."""
    extra = getattr(site, "extra", None)
    target = extra.get("ssh_target") if isinstance(extra, dict) else None
    return isinstance(target, str) and bool(target.strip())


def _lane_posture(step: Any) -> bool:
    """The container posture the executor accepts
    (``RemoteSlurmStepExecutor._check_posture``): a GPU form and a GPU flag
    the job script renders, a known cgroups mode, and no pids limit on a
    container without a cgroup of its own."""
    from .slurm_step_executor import STAGED_GPU_DEVICES, STAGED_GPU_FLAGS

    cgroups = getattr(step, "cgroups", None)
    pids_limit = getattr(step, "pids_limit", None)
    if isinstance(pids_limit, bool) or not isinstance(pids_limit, int):
        return False
    return (
        _named(getattr(step, "gpu_form", None), STAGED_GPU_DEVICES)
        and _named(getattr(step, "gpu_flag", None), STAGED_GPU_FLAGS)
        and _named(cgroups, _CGROUPS)
        and not (cgroups == "disabled" and pids_limit > 0)
    )


def _remote_lane(site: Any) -> bool:
    """Whether the site declares everything the connected-HPC step lane
    refuses to run a step without: ``step_executor.remote_enabled`` (the
    value True itself), the SSH-submitting executor, the four cluster paths,
    a platform step image, the login node and a posture the executor
    accepts. A lane chosen only by a process environment variable is not a
    site declaration and does not count."""
    step = getattr(site, "step_executor", None)
    if step is None or getattr(step, "remote_enabled", False) is not True:
        return False
    return (
        _lane_kind(site, step)
        and all(_absolute(getattr(step, key, "")) for key in _LANE_PATHS)
        and _lane_image(step)
        and _lane_login(site)
        and _lane_posture(step)
    )


def _service_account_runs(site: Any) -> bool:
    """Whether the site allows runs under its service account
    (``scheduler.hpc_access.modes_allowed``). A site that declares no access
    mode allows none."""
    hpc = getattr(getattr(site, "scheduler", None), "hpc_access", None)
    return _SERVICE_ACCOUNT in list(getattr(hpc, "modes_allowed", None) or [])


def _rank_modes(site: Any) -> set[tuple[str, str]]:
    """The (launcher, parallelism) pairs a step of several nodes can start
    with at this site: a partition of the lane (``step_executor.partition``)
    whose profile gives ``step_max_nodes`` above 1 and ``step_rank_network:
    host`` offers the pair, and the staged rank script renders it
    (``RANK_LAUNCH_MODES``)."""
    from umrs.orchestrator import partition_choice as pc

    from .staged_rank_script import RANK_LAUNCH_MODES
    from .step_topology_lane import rank_policy

    profiles = getattr(site, "partition_profiles", None) or {}
    modes: set[tuple[str, str]] = set()
    for name in pc.split_partitions(getattr(site.step_executor, "partition", "")):
        policy = rank_policy(profiles.get(name))
        if policy.max_nodes > 1 and policy.network == "host":
            modes |= set(product(policy.launchers, policy.parallelism))
    return modes & RANK_LAUNCH_MODES


def execution_flags(site: Any) -> dict[str, bool]:
    """What the step lane does at *site* today (ADR-139 D-7). A flag is True
    only when the code path exists and the site declares it; no site, or a
    site without the connected-HPC lane, has every flag False."""
    from .step_trust import TOPOLOGY_LANES

    lane = site is not None and _remote_lane(site)
    # Typed resources run only on a lane that renders them as one allocation,
    # and only under the service account: a step that goes through a person's
    # own account is refused when it has typed resources
    # (step_topology_lane.refuse_gated).
    typed = lane and _REMOTE_LANE in TOPOLOGY_LANES and _service_account_runs(site)
    modes = _rank_modes(site) if typed else set()
    return {
        # RemoteSlurmStepExecutor runs a step as one Slurm job on one node;
        # the site declares the lane (_remote_lane).
        "single_node": lane,
        # No step lane submits a job array (no --array in any step script).
        "arrays": False,
        # staged_rank_script renders one allocation over several nodes; a
        # lane partition's profile declares the nodes, a launcher and
        # parallelism the script starts, and the "host" rank network. The
        # flag covers service-account runs only: it is False at a site whose
        # hpc_access does not allow "service_account", and at a site that
        # allows both modes a run under a person's own account is still one
        # node.
        "multi_node": bool(modes),
        # An MPI world: a startable pair whose parallelism is "mpi", under
        # the service account as for multi_node. The rank
        # script starts ("srun", "tasks") only, so this is False until
        # RANK_LAUNCH_MODES names an MPI pair and a profile offers it.
        "mpi": any(parallelism == "mpi" for _launcher, parallelism in modes),
        # RemoteSlurmStepExecutor._finish and _settle: a cancelled job is
        # polled until Slurm reports a terminal state, and only then is its
        # workdir removed. Part of the lane; the site declares nothing more.
        "cancel_verification": lane,
        # sbatch --test-only exists (_test_only_start), but only to choose
        # among candidate partitions inside the executor: no caller receives
        # a start estimate.
        "queue_estimate": False,
        # sacct accounting is read over a raw SSH command (_run_cmd), which a
        # forced-command key refuses; the step is then unmeasured. No site
        # key declares that sacct answers, so a receipt is not promised.
        "accounting_receipt": False,
    }


# ── compute targets (ADR-141 D-1, D-2) ────────────────────────────────────


@dataclass(frozen=True)
class ComputeTarget:
    """One partition a check-up asks a compute node of, and the checked
    scalars of its job. ``refusal`` is "" (a job is submitted) or one of
    ``NOT_MEASURED_REASONS`` (that reason is stored and nothing is
    submitted). ``gres`` and ``gpus`` are never both set."""

    partition: str
    index: int
    cpus: int
    account: str
    gres: str
    gpus: int
    exclusive: bool
    refusal: str


def _declared_partitions(step: Any) -> list[str]:
    """The step lane's candidates in declared order (the list
    ``RemoteSlurmStepExecutor._lane_partitions`` reads), each once, the
    first ``MAX_COMPUTE_TARGETS``. A name outside the helper's partition
    charset is left out: it can become neither an argument nor a record
    key."""
    from umrs.orchestrator import partition_choice as pc

    names: list[str] = []
    for name in pc.split_partitions(str(getattr(step, "partition", "") or "")):
        if _text(name, _TARGET_PARTITION) is None:
            logger.warning(
                "site check-up: the declared step partition %r is outside the"
                " partition charset and is not measured",
                name[:80],
            )
        elif name not in names:
            names.append(name)
    return names[:MAX_COMPUTE_TARGETS]


def _lane_gpu_count(step: Any) -> int:
    """``step_executor.gpus``, the count the lane passes to its renderer;
    0 when it is not a whole number above 0."""
    gpus = getattr(step, "gpus", 0)
    if isinstance(gpus, bool) or not isinstance(gpus, int):
        return 0
    return max(gpus, 0)


def _site_wide_gpu(step: Any) -> tuple[str, int]:
    """The lane's site-wide GPU request with its count at 1: a line only
    where ``step_executor.gpus`` is above 0, in the ``gpu_flag`` form."""
    if _lane_gpu_count(step) == 0:
        return "", 0
    return ("", 1) if getattr(step, "gpu_flag", "") == "gpus" else ("gpu:1", 0)


def _profile_gres(step: Any, profile: Any) -> tuple[str, int] | None:
    """The request of a ``gpu_request: gres`` profile: its gres as it is
    (the only request that partition takes), else one GPU where the lane's
    own count (``step_executor.gpus``, not the profile's ``gpus``) is above
    0, as the lane renders ``gpu:<count>`` there. None when the gres cannot
    be a helper argument."""
    gres = str(getattr(profile, "gres", "") or "").strip()
    if not gres:
        return ("gpu:1", 0) if _lane_gpu_count(step) > 0 else ("", 0)
    return (gres, 0) if _TARGET_GRES.fullmatch(gres) else None


def _gpu_ask(step: Any, profile: Any) -> tuple[str, int] | None:
    """``(gres, gpus)`` the survey job asks on a partition: what the lane
    renders there for a step that needs a GPU (``_staged_gpu_request``),
    with the count at 1 where the lane's count is free. ("", 0) is no GPU
    line; None is a profile the lane itself refuses.

    The lane gives a step a GPU only where the site turns GPUs on
    (``step_executor.gpu``, the lane's ``UMRS_STEP_GPU``), in every request
    style: with the switch off the survey job asks for none either."""
    from umrs.orchestrator import partition_choice as pc

    try:
        style = pc.gpu_request_style(profile)
    except ValueError:
        return None
    if style == pc.GPU_REQUEST_NONE or getattr(profile, "gpu_vendor", "") == "none":
        return "", 0
    if not getattr(step, "gpu", False):
        return "", 0
    if style == pc.GPU_REQUEST_GRES:
        return _profile_gres(step, profile)
    return _site_wide_gpu(step)


def _target_cpus(step: Any) -> int:
    cpus = getattr(step, "cpus", 1)
    if isinstance(cpus, bool) or not isinstance(cpus, int):
        return 1
    return cpus if 1 <= cpus <= _MAX_TARGET_CPUS else 1


def _refusal(allowed: bool, available: Any, ask: tuple[str, int] | None) -> str:
    if not allowed:
        return "identity"
    if available is not True:
        return "unavailable"
    return "" if ask is not None else "refused"


def compute_targets(site: Any, survey: dict) -> list[ComputeTarget]:
    """The partitions a check-up measures at *site*: the ones the operator
    declared for the step lane (``step_executor.partition``), never one the
    login survey only listed.

    Every target is refused with ``identity`` when the site does not declare
    the lane or does not allow service-account runs, with ``unavailable``
    when the checked login *survey* does not list the partition as
    available, and with ``refused`` when its profile gives a GPU request
    the lane itself refuses. Otherwise the job asks for the lane's own GPU
    request on that partition, one GPU where the count is free, and for no
    GPU where the site's GPU switch (``step_executor.gpu``) is off."""
    step = getattr(site, "step_executor", None)
    profiles = getattr(site, "partition_profiles", None) or {}
    allowed = site is not None and _remote_lane(site) and _service_account_runs(site)
    listed = {row["name"]: row["available"] for row in survey.get("partitions", [])}
    account = _text(getattr(step, "account", ""), _TARGET_ACCOUNT) or ""
    targets = []
    for index, name in enumerate(_declared_partitions(step)):
        profile = profiles.get(name)
        ask = _gpu_ask(step, profile)
        gres, gpus = ask or ("", 0)
        targets.append(
            ComputeTarget(
                partition=name,
                index=index,
                cpus=_target_cpus(step),
                account=account,
                gres=gres,
                gpus=gpus,
                exclusive=bool(getattr(profile, "exclusive", False)),
                refusal=_refusal(allowed, listed.get(name), ask),
            )
        )
    return targets


# ── the record ────────────────────────────────────────────────────────────

#: What an entry holds of a measurement, beside its state.
_DATED_KEYS = ("measured_at", "collector", "facts", "node_groups")
_DIGEST_KEYS = ("state", "reason", "facts")


def utc_text(epoch: float) -> str:
    """*epoch* seconds as ``YYYY-MM-DDTHH:MM:SSZ``."""
    moment = datetime.fromtimestamp(epoch, timezone.utc)
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def _entry(
    state: str,
    reason: str = "",
    *,
    dated: dict[str, Any] | None = None,
    last_attempt: dict[str, str] | None = None,
) -> dict[str, Any]:
    """A compute entry with all seven keys; *dated* is the measurement it
    holds (``_DATED_KEYS``), None for an entry without one."""
    dated = dated or {}
    return {
        "state": state,
        "reason": reason,
        "measured_at": dated.get("measured_at"),
        "collector": dated.get("collector"),
        "facts": dated.get("facts"),
        "node_groups": dated.get("node_groups") or 0,
        "last_attempt": last_attempt,
    }


def _dated(entry: Any) -> dict[str, Any] | None:
    """A copy of the measurement *entry* holds (its facts with their time,
    collector and node-group count); None when it holds no facts."""
    if not isinstance(entry, dict) or not isinstance(entry.get("facts"), dict):
        return None
    return {key: copy.deepcopy(entry.get(key)) for key in _DATED_KEYS}


def not_measured_from(entry: dict | None, reason: str, at: str) -> dict:
    """The entry after an attempt at *at* that measured nothing, *entry*
    being the one before it (None: none). After a soft reason an entry that
    holds measured facts keeps them, dated as they were, in state
    ``measured``; otherwise the entry is ``not_measured`` with the reason
    and no facts. Either way ``last_attempt`` names the reason and the time.
    Raises ValueError for a reason outside ``NOT_MEASURED_REASONS``."""
    if reason not in NOT_MEASURED_REASONS:
        raise ValueError("the reason is not one a compute entry may hold")
    attempt = {"reason": reason, "at": at}
    dated = _dated(entry) if reason in SOFT_REASONS else None
    if dated is None:
        return _entry("not_measured", reason, last_attempt=attempt)
    return _entry("measured", dated=dated, last_attempt=attempt)


def initial_compute(
    targets: list[ComputeTarget], earlier: dict | None, *, at: str | None = None
) -> dict[str, dict]:
    """The compute part a check-up starts with: one entry per target.
    *earlier* is the record stored before this check-up (any format, or
    None); *at* is the time of this attempt (default: now).

    A target without a refusal is ``pending``; the facts the earlier record
    holds for its partition stay in the entry with their own date while the
    job runs. A refused target gets :func:`not_measured_from` its earlier
    entry."""
    at = utc_text(time.time()) if at is None else at
    stored = earlier.get("compute") if isinstance(earlier, dict) else None
    stored = stored if isinstance(stored, dict) else {}
    compute = {}
    for target in targets:
        entry = stored.get(target.partition)
        if target.refusal:
            compute[target.partition] = not_measured_from(entry, target.refusal, at)
        else:
            compute[target.partition] = _entry("pending", dated=_dated(entry))
    return compute


def record_digest(record: dict) -> str:
    """The digest of *record*: the login part, the flags and each compute
    entry's state, reason and facts. The site name, every time, the
    collectors, ``node_groups`` and ``last_attempt`` are left out: two
    check-ups that find the same have the same digest."""
    compute = record.get("compute") or {}
    body = canonical_json(
        {
            "login": record["login"],
            "flags": record["flags"],
            "compute": {
                name: {key: entry[key] for key in _DIGEST_KEYS}
                for name, entry in compute.items()
            },
        }
    )
    return "sha256:" + hashlib.sha256(body.encode("utf-8")).hexdigest()


def build_record(
    site_name: str,
    survey: dict,
    flags: dict[str, bool],
    *,
    measured_at: str,
    compute: dict[str, dict] | None = None,
) -> dict:
    """The site's capability record (ADR-141 D-3). ``measured_at`` and
    ``collector`` at the top are the login part's; each compute entry has
    its own."""
    login = {
        key: value
        for key, value in survey.items()
        if key not in ("format", "collector")
    }
    record = {
        "format": RECORD_FORMAT,
        "site": site_name,
        "measured_at": measured_at,
        "collector": survey["collector"],
        "digest": "",
        "login": login,
        "flags": flags,
        "compute": {} if compute is None else compute,
    }
    record["digest"] = record_digest(record)
    return record


def _with_entry(record: dict, partition: str, entry: dict) -> dict:
    """A copy of *record* with *partition*'s entry replaced and the digest
    of the result."""
    changed = copy.deepcopy(record)
    changed["compute"][partition] = entry
    changed["digest"] = record_digest(changed)
    return changed


def _stored_entry(record: dict, partition: str) -> dict:
    """*partition*'s compute entry; KeyError when the record has none."""
    compute = record.get("compute")
    if not isinstance(compute, dict) or partition not in compute:
        raise KeyError(partition)
    return compute[partition]


def _node_groups(record: dict, partition: str) -> int:
    """How many node groups the record's login part lists for *partition*
    (0 when it does not list it): the entry describes one node of them."""
    for row in record["login"].get("partitions", []):
        if row.get("name") == partition:
            return len(row.get("node_groups", []))
    return 0


def with_measured(
    record: dict, partition: str, answer: dict, *, measured_at: str
) -> dict:
    """A new record in which *partition*'s entry holds the checked compute
    *answer* as measured at *measured_at*. KeyError when the record has no
    entry for the partition."""
    _stored_entry(record, partition)
    facts = {
        key: copy.deepcopy(value)
        for key, value in answer.items()
        if key not in ("format", "collector")
    }
    dated = {
        "measured_at": measured_at,
        "collector": answer["collector"],
        "facts": facts,
        "node_groups": _node_groups(record, partition),
    }
    return _with_entry(record, partition, _entry("measured", dated=dated))


def with_not_measured(record: dict, partition: str, reason: str, *, at: str) -> dict:
    """A new record in which *partition*'s entry is
    :func:`not_measured_from` its present one. KeyError when the record has
    no entry for the partition; ValueError for an unknown reason."""
    entry = not_measured_from(_stored_entry(record, partition), reason, at)
    return _with_entry(record, partition, entry)


def run_login_survey(executor: Any) -> dict:
    """Run the helper's ``survey`` verb on the login node through *executor*
    (a ``RemoteSlurmStepExecutor``) and return the checked answer.

    A failure of the call raises :class:`CheckupError` with one fixed text.
    The executor's own message can name the SSH command line (key path,
    login, host), so it goes to this server's log and never into the error.
    """
    from .step_executor import StepExecutionError

    try:
        answer = executor._checked(
            "survey", executor.workdir_root, timeout=_SURVEY_TIMEOUT
        )
    except StepExecutionError as exc:
        logger.warning("the login survey failed: %s", exc.message)
        raise CheckupError(_NO_ANSWER) from exc
    return checked_survey(answer)


def survey_is_usable(survey: dict) -> bool:
    """Whether a checked survey may become the site's record. One that could
    not measure the partitions cannot say which partitions exist, so it does
    not replace an earlier record."""
    return "partitions" not in survey["errors"]


def _measured_epoch(record: dict) -> float | None:
    """``measured_at`` as epoch seconds; None unless it is ISO-8601 text
    with a UTC offset or "Z"."""
    text = record.get("measured_at") if isinstance(record, dict) else None
    if not isinstance(text, str):
        return None
    try:
        moment = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if moment.tzinfo is None:
        return None
    return moment.astimezone(timezone.utc).timestamp()


def is_stale(record: dict, *, now: float, max_age_days: float) -> bool:
    """Whether *record* is older than *max_age_days* at *now* (epoch
    seconds). No age limit (0 or less) makes nothing stale; a record whose
    ``measured_at`` cannot be read is stale."""
    if max_age_days <= 0:
        return False
    measured = _measured_epoch(record)
    if measured is None:
        return True
    return now - measured > max_age_days * 86400.0


__all__ = [
    "COMPUTE_FORMAT",
    "COMPUTE_PARTS",
    "FLAG_KEYS",
    "HARD_REASONS",
    "ISOLATION_TOOLS",
    "MAX_COMPUTE_BYTES",
    "MAX_COMPUTE_TARGETS",
    "NOT_MEASURED_REASONS",
    "RECORD_FORMAT",
    "SOFT_REASONS",
    "SURVEY_FORMAT",
    "SURVEY_PARTS",
    "CheckupError",
    "ComputeTarget",
    "NoUsablePython",
    "build_record",
    "checked_compute_survey",
    "checked_survey",
    "compute_targets",
    "execution_flags",
    "initial_compute",
    "is_stale",
    "not_measured_from",
    "record_digest",
    "run_login_survey",
    "survey_is_usable",
    "utc_text",
    "with_measured",
    "with_not_measured",
]
