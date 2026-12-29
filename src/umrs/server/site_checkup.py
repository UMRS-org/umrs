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

:func:`build_record` joins both into the one dated record a site keeps.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections.abc import Callable
from datetime import datetime, timezone
from itertools import product
from typing import Any

from umrs.workflow_plans import canonical_json

logger = logging.getLogger(__name__)

SURVEY_FORMAT = 1
RECORD_FORMAT = 1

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

SURVEY_PARTS = ("scheduler", "partitions", "modules", "tools", "filesystems")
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
_SURVEY_TIMEOUT = 180


class CheckupError(ValueError):
    """The survey could not be run, or its answer is not a survey."""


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
    """A drop count the cluster reported; 0 when absent or not a count."""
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


def _errors(value: Any, tally: _Tally) -> list[str]:
    """The parts the survey could not measure: names of the fixed set, each
    once, in the set's order. Anything else is dropped and counted."""
    named = _listed(value, len(SURVEY_PARTS), tally)
    known = [item for item in named if isinstance(item, str) and item in SURVEY_PARTS]
    tally.drop(len(named) - len(known))
    return [part for part in SURVEY_PARTS if part in known]


def _decoded(raw: bytes | str) -> Any:
    if len(raw) > MAX_SURVEY_BYTES:
        raise CheckupError(f"the survey answer exceeds {MAX_SURVEY_BYTES} bytes")
    try:
        text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
        return json.loads(text)
    except (ValueError, RecursionError) as exc:
        raise CheckupError("the survey answer is not JSON") from exc


def _survey_object(raw: Any) -> dict[str, Any]:
    data = _decoded(raw) if isinstance(raw, (bytes, str)) else raw
    if not isinstance(data, dict):
        raise CheckupError("the survey answer is not a JSON object")
    version = data.get("format")
    if isinstance(version, bool) or not isinstance(version, int):
        raise CheckupError("the survey answer names no format")
    if version != SURVEY_FORMAT:
        raise CheckupError(
            "the survey answer is not of the format this server reads "
            f"({SURVEY_FORMAT})"
        )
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
    data = _survey_object(raw)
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


# ── the record ────────────────────────────────────────────────────────────


def build_record(
    site_name: str, survey: dict, flags: dict[str, bool], *, measured_at: str
) -> dict:
    """The site's capability record (ADR-141 D-3). The digest covers what was
    measured and the flags, not the site name or the time: two check-ups that
    find the same have the same digest."""
    login = {
        key: value
        for key, value in survey.items()
        if key not in ("format", "collector")
    }
    body = canonical_json({"login": login, "flags": flags})
    return {
        "format": RECORD_FORMAT,
        "site": site_name,
        "measured_at": measured_at,
        "collector": survey["collector"],
        "digest": "sha256:" + hashlib.sha256(body.encode("utf-8")).hexdigest(),
        "login": login,
        "flags": flags,
    }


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
    "FLAG_KEYS",
    "RECORD_FORMAT",
    "SURVEY_FORMAT",
    "SURVEY_PARTS",
    "CheckupError",
    "build_record",
    "checked_survey",
    "execution_flags",
    "is_stale",
    "run_login_survey",
    "survey_is_usable",
]
