"""HPC_SCRIPT durable job kind — the companion's sbatch path (ROADMAP 3.3, D-37).

The design: the client never talks to a scheduler. The companion's
``hpc_submit`` hands the script to UMRS as a durable job; the server
submits it on the login node via the SSH ControlMaster and owns the
lifecycle mapping (squeue/sacct → attempt states). A job array gets one
status from all its tasks (:mod:`.hpc_array`).

Ref grammar: ``hpc_script|script=<path>|slurm=<job-id>[|cluster=<name>]``
(slurm is the scheduler-side id; the durable job id remains the caller's
handle; cluster is there when ``sbatch`` named one, ``--clusters``: job ids
are per cluster).

ADR-112 wave D (plan §6 C/D.0 D2): each submit writes the usage ledger
(pending before ``sbatch``, binding; submitted after the job id), and the
lifecycle's terminal ``sacct`` query gains ``Elapsed``, ``AllocTRES`` and
``AllocCPUS`` to settle it (:mod:`.hpc_ledger`).
"""

from __future__ import annotations

import re
import shlex
from collections.abc import Mapping
from typing import Any

from .hpc_array import MISSING_SINCE, array_result, is_terminal
from .models import Job, JobAttempt, JobType
from .monitor import AttemptCheckResult, BackendStatusChecker

_SLURM_SUBMIT_RE = re.compile(r"Submitted batch job (\d+)(?: on cluster (\S+))?")


def _valid_sbatch_args(args: object) -> bool:
    return isinstance(args, list) and all(
        isinstance(a, str) and a.strip() for a in args
    )


def validate_hpc_script_spec(spec: dict) -> dict:
    """spec: {script_path: str (required), sbatch_args: [str] (optional)}."""
    if not isinstance(spec, dict):
        raise TypeError("hpc_script spec must be an object")
    script_path = str(spec.get("script_path") or "").strip()
    if not script_path:
        raise ValueError("hpc_script spec requires script_path")
    args = spec.get("sbatch_args") or []
    if not _valid_sbatch_args(args):
        raise ValueError("hpc_script sbatch_args must be a list of non-empty strings")
    return {"script_path": script_path, "sbatch_args": [str(a) for a in args]}


def _sbatch_command(script_path: str, sbatch_args: list[str]) -> str:
    """Quoted sbatch command — never shell-interpolate raw user text."""
    return " ".join(
        ["sbatch", *[shlex.quote(a) for a in sbatch_args], shlex.quote(script_path)]
    )


def _flag_value(args: list[str], index: int, flags: tuple[str, ...]) -> str | None:
    """The value of ``args[index]`` when it is one of *flags* (``-A x``,
    ``-Ax``, ``--account x``, ``--account=x``), else None."""
    arg = args[index]
    for flag in flags:
        if arg == flag:
            return args[index + 1] if index + 1 < len(args) else None
        if arg.startswith(flag + "=") or (len(flag) == 2 and arg.startswith(flag)):
            return arg[len(flag) :].lstrip("=")
    return None


#: The ``sbatch`` options that take the next argument as their value. Those
#: with an optional value (``--exclusive[=user]``) do not.
_TAKES_VALUE = re.compile(
    r"""
    -[ABCDFGJLMNSabcdeimnopqtwx] | --(?:
        account | acctg-freq | array | batch | bb | bbf | begin | chdir |
        cluster-constraint | clusters | comment | constraint | container |
        container-id | core-spec | cores-per-socket | cpu-freq | cpus-per-gpu |
        cpus-per-task | deadline | delay-boot | dependency | distribution | error |
        exclude | export | export-file | extra | extra-node-info | gid | gpu-bind |
        gpu-freq | gpus | gpus-per-node | gpus-per-socket | gpus-per-task | gres |
        gres-flags | hint | input | job-name | kill-on-invalid-dep | licenses |
        mail-type | mail-user | mcs-label | mem | mem-bind | mem-per-cpu |
        mem-per-gpu | mincpus | network | nodefile | nodelist | nodes | ntasks |
        ntasks-per-core | ntasks-per-gpu | ntasks-per-node | ntasks-per-socket |
        open-mode | output | partition | power | prefer | priority | profile | qos |
        reservation | segment | signal | sockets-per-node | switches | thread-spec |
        threads-per-core | time | time-min | tmp | tres-bind | tres-per-task | uid |
        wait-all-nodes | wckey | wrap
    )
    """,
    re.VERBOSE,
)


def option_value(args: list[str], flags: tuple[str, ...]) -> str | None:
    """The last value *args* give one of *flags*. The value of another option
    (``--comment -a0-9``) is not read as an option."""
    found = None
    index = 0
    while index < len(args):
        found = _flag_value(args, index, flags) or found
        index += 2 if _TAKES_VALUE.fullmatch(args[index]) else 1
    return found


def sbatch_account(sbatch_args: list[str]) -> str | None:
    """The Slurm account the user's ``sbatch_args`` charge, or None (the
    login's default account, which the server does not know)."""
    return option_value(sbatch_args, ("--account", "-A"))


def job_hpc_identity(job: Job) -> Any:
    """The USER_WORK identity of *job* here, or ``HpcAccessRefused``.

    The attempt record names the account the script's own ``sbatch_args``
    charge (I-10); without one it is the login's default (None)."""
    from umrs.shared.hpc_user_work_access import resolve_job_user_work

    args = (job.spec or {}).get("sbatch_args") or []
    account = sbatch_account([str(a) for a in args]) if isinstance(args, list) else None
    return resolve_job_user_work(job, slurm_account=account)


class HpcScriptBackend:
    """Submit a user sbatch script via the SSH ControlMaster.

    The script runs under the site's login, so each submit first resolves
    the job's USER_WORK identity (ADR-112): a refusal raises before any SSH
    and is never retried under another identity; an allowed identity is
    recorded in ``attempt.metrics["hpc_identity"]``.
    """

    def __init__(self, ssh=None, identity=None) -> None:
        # ssh is an awaitable factory returning a connected SSHControlManager
        # (injected by the adapters registry; None → named degraded ref).
        self._ssh_factory = ssh
        # identity(job) -> HpcIdentity, or raises HpcAccessRefused (tests inject).
        self._identity = identity or job_hpc_identity

    @property
    def backend_name(self) -> str:
        return "hpc_script"

    async def submit_job(self, job: Job, attempt: JobAttempt) -> str:
        spec = validate_hpc_script_spec(dict(job.spec or {}))
        identity = self._identity(job)
        attempt.metrics["hpc_identity"] = identity.to_metrics()
        script_path = spec["script_path"]
        if self._ssh_factory is None or not callable(self._ssh_factory):
            return f"hpc_script|script={script_path}|degraded=no_ssh"
        unit = _ledger_pending(job, attempt, identity, spec)
        ssh = await self._ssh_factory()
        result = await ssh.run_remote(
            _sbatch_command(script_path, spec["sbatch_args"]), timeout=60
        )
        slurm_id, cluster = _submitted(result, unit)
        attempt.metrics["slurm_job_id"] = slurm_id
        _ledger_after("submitted", unit, slurm_id, None)
        ref = f"hpc_script|script={script_path}|slurm={slurm_id}"
        return f"{ref}|cluster={cluster}" if cluster else ref

    async def withdraw_job(self, backend_ref: str) -> None:
        """Cancel the Slurm job just submitted: its durable job was cancelled
        while ``sbatch`` ran. Raises when Slurm does not take the cancel."""
        from .hpc_script_cancel import scancel, slurm_job_of

        job = slurm_job_of(backend_ref)
        if job is None or self._ssh_factory is None:
            return
        refused = await scancel(await self._ssh_factory(), [job.id], job.cluster)
        if refused:
            raise RuntimeError(f"{job} may still run: {refused}")


def _ledger_pending(job: Job, attempt: JobAttempt, identity: Any, spec: dict) -> Any:
    """The binding pending write (raises before any SSH when refused)."""
    from umrs.hpc_accounts.usage_ledger import write_pending

    from .hpc_ledger import (
        job_unit,
        script_estimate,
        script_estimate_complete,
        script_tag,
    )

    args = spec["sbatch_args"]
    unit = job_unit(job, attempt, identity, lane="hpc_script", tag=script_tag(spec))
    write_pending(
        unit,
        script_estimate(args),
        estimate_complete=script_estimate_complete(args),
    )
    return unit


def _ledger_after(op: str, unit: Any, *args: Any) -> None:
    from umrs.hpc_accounts.usage_ledger import write_after

    write_after(op, unit, *args)


def _submitted(result: Any, unit: Any) -> tuple[str, str]:
    """The Slurm job id ``sbatch`` printed and the cluster it named ('' for
    the login's own); a refusal is ``not_submitted``."""
    m = _SLURM_SUBMIT_RE.search(result.stdout) if result.ok else None
    if m is not None:
        return m.group(1), m.group(2) or ""
    _ledger_after("not_submitted", unit, "sacct")
    if not result.ok:
        raise RuntimeError(
            f"sbatch failed (rc={result.returncode}): {result.stderr.strip()[:500]}"
        )
    raise RuntimeError(f"sbatch produced no job id: {result.stdout.strip()[:300]}")


def _parse_ref(ref: str) -> tuple[str, str]:
    """'hpc_script|script=…|slurm=NNN' → (script, slurm_id)."""
    script, slurm = "", ""
    for part in ref.split("|")[1:]:
        if part.startswith("script="):
            script = part[len("script=") :]
        elif part.startswith("slurm="):
            slurm = part[len("slurm=") :]
    return script, slurm


def _id_and_state(line: str) -> tuple[bool, str]:
    """Whether a ``<job id> <state>`` line is of an array (``77_3``), and its state.

    ``sacct`` adds the person to a cancelled job: ``CANCELLED by 1000``."""
    fields = line.split()
    return len(fields) > 1 and "_" in fields[0], fields[min(1, len(fields) - 1)]


async def _slurm_state(ssh, slurm_id: str) -> tuple[str, bool]:
    """squeue → sacct state for one slurm job id; '' when unknown everywhere.

    True with it: an array none of whose tasks is in the queue any more, so
    this state of one task is not the array's."""
    job = shlex.quote(slurm_id)
    q = await ssh.run_remote(f"squeue -h -j {job} -o '%i %T' 2>/dev/null", timeout=30)
    rows = [_id_and_state(line) for line in q.stdout.splitlines() if line.strip()]
    for _, state in rows:
        if not is_terminal(state):
            return state, False
    if not rows:
        a = await ssh.run_remote(
            f"sacct -n -j {job} -o JobID%30,State%30 2>/dev/null | head -1", timeout=30
        )
        rows = [_id_and_state(line) for line in a.stdout.splitlines() if line.strip()]
    array, state = rows[0] if rows else (False, "")
    return state, array


class HpcScriptStatusChecker(BackendStatusChecker):
    """squeue/sacct → attempt states (the scheduler owns the truth)."""

    def __init__(self, ssh_factory=None) -> None:
        self._ssh_factory = ssh_factory

    @property
    def job_type(self) -> JobType:
        return JobType.HPC_SCRIPT

    async def check_status(self, attempt: JobAttempt, job: Job) -> AttemptCheckResult:
        ref = attempt.backend_ref or ""
        if not ref.startswith("hpc_script|"):
            return AttemptCheckResult.failed("Unexpected backend reference")
        if "degraded=" in ref or self._ssh_factory is None:
            return AttemptCheckResult.failed(
                "hpc_script submitted without an SSH path — unknown scheduler state"
            )
        _, slurm_id = _parse_ref(ref)
        if not slurm_id:
            return AttemptCheckResult.failed("No slurm job id in the backend ref")
        ssh = await self._ssh_factory()
        state, ended_array = await _slurm_state(ssh, slurm_id)
        if ended_array:
            return await _check_array(ssh, slurm_id, attempt, job)
        if state in ("", "UNKNOWN"):
            return AttemptCheckResult.failed(
                f"Slurm job {slurm_id} not found in squeue/sacct (state unknown)"
            )
        if not is_terminal(state):
            return AttemptCheckResult.running(detail=f"slurm state {state}")
        await _settle_ledger(ssh, slurm_id, attempt, job)
        return _terminal_result(state, slurm_id)


async def _left_the_queue(ssh: Any, slurm_id: str) -> bool:
    """Whether ``squeue`` answered that no task is queued or runs. It fails
    with "Invalid job id" once Slurm has forgotten an ended job; any other
    failure says nothing."""
    command = f"squeue -h -j {shlex.quote(slurm_id)} -o '%i %T' 2>&1"
    q = await ssh.run_remote(command, timeout=30)
    if q.returncode != 0:
        return "invalid job id" in q.stdout.lower()
    lines = filter(str.strip, q.stdout.splitlines())
    return all(is_terminal(_id_and_state(line)[1]) for line in lines)


async def _check_array(
    ssh: Any, slurm_id: str, attempt: JobAttempt, job: Job
) -> AttemptCheckResult:
    """The status of an array from all its tasks; its end settles the ledger."""
    from .hpc_ledger import sacct_command

    text = (await ssh.run_remote(sacct_command(slurm_id), timeout=30)).stdout
    args = [str(a) for a in (job.spec or {}).get("sbatch_args") or []]
    since = attempt.metrics.get(MISSING_SINCE)
    result = array_result(slurm_id, text, args, since)
    if since is None and MISSING_SINCE in result.metrics:
        if not await _left_the_queue(ssh, slurm_id):
            result.metrics = {}  # the wait for the missing tasks starts later
    if result.status != "running":
        await _settle_ledger(ssh, slurm_id, attempt, job, text)
    return result


def _terminal_result(state: str, slurm_id: str) -> AttemptCheckResult:
    """The attempt's result at a terminal ``sacct`` state."""
    metrics = {"slurm_state": state, "slurm_job_id": slurm_id}
    if state == "COMPLETED":
        return AttemptCheckResult.succeeded(metrics=metrics)
    failure = AttemptCheckResult.failed(f"slurm state {state}")
    failure.metrics = metrics
    return failure


async def _settle_ledger(
    ssh: Any, slurm_id: str, attempt: JobAttempt, job: Job, text: str | None = None
) -> None:
    """The terminal ``sacct`` row (Elapsed, AllocTRES, AllocCPUS) settles
    the attempt's ledger row; best-effort (the sweep recovers a miss).
    *text* is that output when it was read already."""
    import logging

    from .hpc_ledger import job_unit, sacct_command, script_tag, settle_from_sacct

    try:
        identity = dict(attempt.metrics.get("hpc_identity") or {})
        unit = job_unit(
            job,
            attempt,
            identity,
            lane="hpc_script",
            tag=script_tag(dict(job.spec or {})),
        )
        if text is None:
            text = (await ssh.run_remote(sacct_command(slurm_id), timeout=30)).stdout
        settle_from_sacct(unit, text)
    except Exception:
        logging.getLogger(__name__).warning(
            "hpc_script: ledger of %s not settled", slurm_id, exc_info=True
        )


async def _default_ssh_factory():
    """Connected SSHControlManager from site config (the login node)."""
    from umrs.orchestrator.base import OrchestratorConfig
    from umrs.orchestrator.remote_slurm_backend import RemoteSlurmBackend

    backend = RemoteSlurmBackend(OrchestratorConfig())
    return await backend._get_ssh()


def build_hpc_script_services(ssh_factory: Any = None) -> Mapping[str, Any]:
    """Adapter-registry entry: backend + checker sharing one ssh factory."""
    factory = ssh_factory or _default_ssh_factory
    return {
        "backend": HpcScriptBackend(ssh=factory),
        "checker": HpcScriptStatusChecker(ssh_factory=factory),
    }
