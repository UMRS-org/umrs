"""Reaper for the connected-HPC step lane (ADR-074; build spec §8).

A step's Slurm job is otherwise reconciled only when the same step of the
same run is submitted again. A run that ends or is refused first — cancelled
or failed upstream after a restart, the lane switched off or its image
failing verification, a settle thread that died with the process, a server
that died between ``mkwd`` and ``submit`` — would leave uploaded code
running to ``--time`` and its workdir on a filesystem without quota. The
reaper ends those independently of re-submission, and of the lane being
enabled (a kill switch must still kill):

- when a run ends or is refused, each step whose record carries a job not
  yet cleaned up (:func:`reap_run_jobs`);
- at boot, the runs from before this process that nothing will reconcile
  (:func:`orphaned_runs`);
- every hour, the workdirs no queued or running job uses that sat idle past
  the lane's longest queue wait + run + transfers (helper ``sweep``).

Each server reaps only its own lane's jobs, those whose workdir lies under
its ``workdir_root``: the execution registry is shared by every umrs-front
server (2026-09-27).

**Gated jobs (ADR-112 B2; plan §5 B2.0 §10.6).** A job a run under the
person's own account left carries ``transport: gated:<venue>:<username>``.
This server reaps those of its own venue through that person's gate
(``status``, ``cancel``, ``rmwd``: unsigned verbs on the person's own
records; no identity is resolved and no user work runs). Once a day the
loop also asks each active site account with a gated step in the last
7 days to ``sweep`` its idle workdirs. The daily sweep rides this loop, not
``orchestrator/janitor.py``: the orchestrator may not import the server's
step lane (``tools/import_boundary_validator.py``).
"""

from __future__ import annotations

import contextlib
import logging
import os
import threading
import time
from collections.abc import Callable, Iterable
from typing import Any

logger = logging.getLogger(__name__)

SWEEP_INTERVAL_SECONDS = 3600.0
#: The gated sweep (once a day) and how far back a gated step counts.
GATED_SWEEP_INTERVAL_SECONDS = 86400.0
GATED_RECENT_SECONDS = 7 * 86400.0
#: ``sweep --older-than``: a gated workdir idle this long with no live job
#: goes (the gate keeps at least 3600 s; queue + run + transfers fit).
GATED_SWEEP_AGE_SECONDS = 2 * 86400

_lock = threading.Lock()
_reaper: Any = None
_built = False


def step_lane_reaper() -> Any:
    """The process-wide reaper (a :class:`RemoteSlurmStepExecutor` that is
    never asked to run a step), or None when this server has no remote step
    lane (no SSH target, workdir root or helper)."""
    global _reaper, _built
    with _lock:
        if not _built:
            _reaper, _built = _build_reaper(), True
        return _reaper


def set_step_lane_reaper(reaper: Any) -> None:
    """Install a reaper (tests) or forget it (None: rebuilt on next use)."""
    global _reaper, _built
    with _lock:
        _reaper, _built = reaper, reaper is not None


def _site_step_executor() -> Any:
    try:
        from umrs.orchestrator.site_config import get_site_config

        site = get_site_config()
        site.inject_env(overwrite=False)  # the lane's clocks and caps (UMRS_SLURM_*)
        return site.step_executor
    except Exception:
        logger.debug("site config unavailable for the step lane reaper", exc_info=True)
        return None


def _lane_path(env_name: str, site_field: str, site: Any) -> str:
    """The env value, else site.yaml's: the converge drops the env lines of a
    lane whose image did not verify, and the reaper must still find the
    helper then."""
    value = os.environ.get(env_name, "").strip()
    value = value or str(getattr(site, site_field, "") or "").strip()
    return value if value.startswith("/") else ""


def _allows_gated_runs() -> bool:
    """Whether this site lets runs use the person's own account (B2)."""
    from umrs.orchestrator.hpc_identity import USER_ACCOUNT
    from umrs.shared.hpc_user_work_access import current_site

    hpc = getattr(getattr(current_site(), "scheduler", None), "hpc_access", None)
    return USER_ACCOUNT in list(getattr(hpc, "modes_allowed", None) or [])


def _gated_lane_open(site: Any) -> bool:
    """A site with no helper lane gets a gated-only reaper once it allows
    the person's own account and its step lane is switched on (a site not
    yet onboarded gets none: nothing gated ever ran there)."""
    return bool(getattr(site, "remote_enabled", False)) and _allows_gated_runs()


def _build_reaper() -> Any:
    from umrs.server.remote_slurm_step_executor import RemoteSlurmStepExecutor

    site = _site_step_executor()
    helper = _lane_path("UMRS_STEP_HELPER", "helper_path", site)
    root = _lane_path("UMRS_SLURM_WORKDIR_ROOT", "workdir_root", site)
    if not (helper and root) and _gated_lane_open(site):
        helper, root = "", ""  # a gated-only reaper: gate verbs, no helper
    elif not (helper and root):
        return None
    try:
        return RemoteSlurmStepExecutor(helper_path=helper, workdir_root=root)
    except Exception:  # no SSH target (or no site.yaml): no remote lane here
        logger.info(
            "step lane reaper: no remote step lane on this server", exc_info=True
        )
        return None


#: ``StepProgress.extra`` key of a step's Slurm job facts, one entry per
#: workdir (one per attempt, plus an earlier attempt's it adopted): a newer
#: attempt, or an older attempt's late settle, never overwrites another's.
JOBS_KEY = "slurm_jobs"


def step_jobs(step: Any) -> dict[str, dict[str, Any]]:
    """Workdir -> job facts recorded for *step* (a StepProgress)."""
    entries = (getattr(step, "extra", None) or {}).get(JOBS_KEY)
    if not isinstance(entries, dict):
        return {}
    return {str(k): dict(v) for k, v in entries.items() if isinstance(v, dict)}


def _entry(facts: dict[str, Any]) -> str:
    return str(facts.get("workdir") or facts.get("job_id") or "")


def live_record(record: Any) -> Any:
    """The run's current record. A durable retry re-runs the same execution
    id in the same process and replaces the record; what the earlier run
    left behind (a settle thread, a reaper still walking its steps) must
    write to the live record, never persist its stale snapshot over the
    live row."""
    while getattr(record, "superseded_by", None) is not None:
        record = record.superseded_by
    return record


def record_step_job(record: Any, step: str, facts: dict[str, Any]) -> None:
    """Record one job's facts under its workdir (the step lane's sink)."""
    if _entry(facts):
        record.update_step_entry(step, JOBS_KEY, _entry(facts), dict(facts))


def lane_root(reaper: Any) -> str | None:
    """The workdir root of *reaper*'s lane; None for a reaper that names none
    (a test double), "" for an empty one (nothing is its lane's)."""
    root = getattr(reaper, "workdir_root", None)
    return None if root is None else str(root).rstrip("/")


def _in_lane(facts: dict[str, Any], root: str | None) -> bool:
    """Whether a job's facts are the lane's with *root* (None: any lane).
    ``mkwd`` makes every workdir a direct child of its lane's root. A gated
    job (ADR-112 B2) is this server's when its venue is this server's."""
    if root is None:
        return True
    gated = _gated_venue(facts)
    if gated is not None:
        return gated == _this_venue()
    return bool(root) and os.path.dirname(str(facts.get("workdir") or "")) == root


def _gated_venue(facts: dict[str, Any]) -> str | None:
    from umrs.server.gated_step_lane import parse_transport_tag

    parsed = parse_transport_tag(facts.get("transport"))
    return None if parsed is None else parsed[0]


def _this_venue() -> str:
    try:
        from umrs.orchestrator.site_config import get_site_config

        return str(get_site_config().name or "")
    except Exception:  # noqa: BLE001 - no site: no venue, nothing gated is ours
        return ""


def unreaped_steps(
    record: Any, root: str | None = None
) -> dict[str, list[dict[str, Any]]]:
    """Step name -> the facts of every job of the step that may have left a
    job or a workdir on the cluster; with *root*, only those of that lane.
    Every umrs-front server reads the one shared execution registry, and a
    server's reaper reaches only its own cluster: another cluster's job id
    there is an unrelated job (per-site wiring review, 2026-09-27)."""
    steps: dict[str, list[dict[str, Any]]] = {}
    for name, step in list(getattr(record, "steps", {}).items()):
        left = [
            f
            for f in step_jobs(step).values()
            if not f.get("cleaned") and _in_lane(f, root)
        ]
        if left:
            steps[name] = left
    return steps


def carry_step_jobs(prior: Any, record: Any) -> None:
    """A durable re-dispatch replaces the run's record: the jobs the earlier
    process left (a step the new run never reaches, a refused run) stay on
    the new record for the reaper."""
    for name, left in unreaped_steps(prior).items():
        for facts in left:
            record_step_job(record, name, facts)


def reap_record(
    reaper: Any,
    record: Any,
    durable_status: Callable[[str], str | None] | None = None,
    for_retry: bool | None = None,
) -> None:
    """Reap each step of *record* that left something; a step with nothing
    left is recorded ``cleaned`` (the next boot skips it). Stops once a
    durable retry replaced the record: the retry carries its uncleaned jobs
    (:func:`carry_step_jobs`) and reconciles or reaps them itself.
    *for_retry* None asks :func:`_may_retry`; False (a cancel, a refused
    dispatch — a kill switch must still kill) ends every job. Only the jobs
    of *reaper*'s own lane (:func:`lane_root`): another cluster's are left
    for that cluster's server."""
    if for_retry is None:
        for_retry = _may_retry(record, durable_status)
    for name, left in unreaped_steps(record, lane_root(reaper)).items():
        if live_record(record) is not record:
            logger.info(
                "step lane: run %s was dispatched again; its reaping is the "
                "new dispatch's",
                record.execution_id,
            )
            return
        ended: dict[str, str] = {}
        try:
            done = reaper.reap_step(
                str(record.execution_id),
                name,
                *left,
                for_retry=for_retry,
                ended=ended,
            )
        except Exception:
            logger.warning(
                "step lane: reaping step %s of run %s failed",
                name,
                record.execution_id,
                exc_info=True,
            )
            continue
        _keep_ends(record, name, left, ended)
        if done:
            _mark_cleaned(record, name, left)


def _keep_ends(
    record: Any, step: str, left: list[dict[str, Any]], ended: dict[str, str]
) -> None:
    """Move on the cancel record of each of the step's jobs whose final
    state the reap learnt (*ended*, by job id; ADR-139 D-5). After a restart
    or a settle that gave up, the reap is the only pass that still sees the
    job, and without this its record stayed ``cancel_acknowledged`` for
    good. The rule is the record's own (``cancel_record.advance``): only an
    accepted scancel and a ``CANCELLED`` end make it ``cancelled``; any
    other end is kept as the witness. The record moved on is the one the
    live run record holds now, so a settle thread's later write is not
    undone. Never raises: the reap goes on without the evidence."""
    from umrs.jobs.cancel_record import CANCEL_KEY, advance

    try:
        live = live_record(record)
        held = step_jobs(live.steps.get(step))
        for facts in left:
            state = ended.get(str(facts.get("job_id") or ""))
            stored = held.get(_entry(facts), {}).get(CANCEL_KEY)
            if state and isinstance(stored, dict):
                moved = {CANCEL_KEY: advance(stored, witness=state), "state": state}
                live.update_step_entry(step, JOBS_KEY, _entry(facts), moved)
    except Exception:
        logger.warning(
            "step lane: cancel evidence of step %s of run %s not kept",
            step,
            getattr(record, "execution_id", "?"),
            exc_info=True,
        )


def _may_retry(
    record: Any, durable_status: Callable[[str], str | None] | None = None
) -> bool:
    """A failed (not cancelled) run with a durable job may be dispatched again,
    and that dispatch's reconcile resumes a live job on the same inputs or
    adopts a COMPLETED one's outputs. Only while the job store says so: at
    boot (*durable_status*) the durable job is still planned, queued or
    running; at run end it is not cancelled and has attempts left. A spent
    job's jobs are reaped at once; an unreadable store leaves them (--time
    and the workdir sweep bound them)."""
    job = getattr(record, "durable_job_id", None)
    if (
        str(getattr(record, "status", "")) != "failed"
        or getattr(record, "cancel_requested", False)
        or not job
    ):
        return False
    if durable_status is None:
        return _durable_attempts_left(str(job))
    try:
        status = durable_status(str(job))
    except Exception:  # unreadable: leave the jobs, as _redispatched does
        logger.warning("step lane: durable job %s unreadable", job, exc_info=True)
        return True
    return str(status or "").lower() in _DISPATCHED


#: Job-level statuses after which the scheduler dispatches nothing again
#: (``failed`` is job-level: every retry spent).
_SPENT = frozenset({"cancelled", "failed", "completed", "all_complete"})


def _stored_job(store: Any, job_id: str) -> Any:
    """The durable job, None when the store has no such job."""
    from umrs.jobs.store import JobNotFoundError

    try:
        return store.get_job(job_id)
    except JobNotFoundError:
        return None


def durable_job_store() -> Any:
    """This process's job store: the HTTP sidecar's, else the durable
    runtime's (it dispatches the runs even when the sidecar never set up its
    own store); None when there is neither."""
    from umrs.api.jobs import get_optional_job_store

    store = get_optional_job_store()
    if store is not None:
        return store
    from umrs.server.durable_job_runtime import get_runtime_job_store

    return get_runtime_job_store()


def durable_job_cancelled(job_id: str | None) -> bool:
    """Whether the job store says durable job *job_id* was cancelled (a
    dispatch that raced the cancel runs nothing); False when there is no
    such job or no readable store."""
    if not job_id:
        return False
    try:
        store = durable_job_store()
        job = _stored_job(store, str(job_id)) if store is not None else None
    except Exception:
        logger.warning("step lane: durable job %s unreadable", job_id, exc_info=True)
        return False
    status = getattr(job, "status", None)
    return str(getattr(status, "value", status) or "").lower() == "cancelled"


def _durable_attempts_left(job_id: str) -> bool:
    """The job store's view at run end: False when the durable job is gone,
    cancelled or out of attempts; True when it may run again or the store
    is not there or not readable."""
    from umrs.jobs.tries import tries_of

    try:
        store = durable_job_store()
        if store is None:
            return True
        job = _stored_job(store, job_id)
        if job is None:
            return False
        if str(getattr(job.status, "value", job.status)).lower() in _SPENT:
            return False
        return bool(job.can_retry(tries_of(store.get_attempts_for_job(job_id))))
    except Exception:
        logger.warning("step lane: durable job %s unreadable", job_id, exc_info=True)
        return True


def _mark_cleaned(record: Any, step: str, left: list[dict[str, Any]]) -> None:
    """Record the step's jobs cleaned — on the live record, and there only
    the entries it carries, when a retry replaced *record* meanwhile."""
    live = live_record(record)
    held = step_jobs(live.steps.get(step)) if live is not record else None
    for facts in left:
        if held is None or _entry(facts) in held:
            live.update_step_entry(step, JOBS_KEY, _entry(facts), {"cleaned": True})


def reap_run_jobs(
    record: Any, for_retry: bool | None = None
) -> threading.Thread | None:
    """The run ended or was refused: no attempt of its steps will reconcile
    their jobs any more. They are reaped off the caller's thread
    (*for_retry*: :func:`reap_record`)."""
    if not unreaped_steps(record):
        return None
    reaper = step_lane_reaper()
    if reaper is None:
        logger.warning(
            "step lane: run %s left step jobs, but this server has no path to "
            "the lane's cluster (site.yaml helper_path / workdir_root / ssh_target)",
            record.execution_id,
        )
        return None
    thread = threading.Thread(
        target=reap_record,
        args=(reaper, record, None, for_retry),
        name=f"umrs-step-reap-{record.execution_id}",
        daemon=True,
    )
    thread.start()
    return thread


#: Durable job statuses whose job the scheduler still (re-)dispatches.
_DISPATCHED = frozenset({"planned", "queued", "running"})


def orphaned_runs(
    records: Iterable[Any],
    booted_at: float,
    durable_status: Callable[[str], str | None] | None = None,
    *,
    root: str | None = None,
) -> list[Any]:
    """Runs from before this process whose steps nothing will reconcile:
    ended ones (their settle threads died with the old process), ones
    without a durable job, and — given *durable_status* (the job store's
    status of a durable job, None when there is no such job; read after the
    boot reconciler ran) — open ones whose durable job will not run again:
    its last attempt was lost in the crash, or it was cancelled before the
    step thread's poll sent ``scancel``. An open run whose durable job is
    queued or running is re-dispatched: its steps reconcile, or its refusal
    reaps them. Without *durable_status* (no job store in this process, so
    the run is another process's to dispatch) an open durable run is left
    alone. *root* (a lane's workdir root) keeps the runs with a job of that
    lane: another cluster's run is neither reaped nor ended here."""
    return [
        r
        for r in records
        if float(r.submitted_at or 0) < booted_at
        and unreaped_steps(r, root)
        and not _redispatched(r, durable_status)
    ]


def _redispatched(
    record: Any, durable_status: Callable[[str], str | None] | None
) -> bool:
    if record.is_terminal() or not record.durable_job_id:
        return False
    if durable_status is None:
        return True
    try:
        status = durable_status(str(record.durable_job_id))
    except Exception:  # the store is unreadable: leave the run to its dispatch
        logger.warning(
            "step lane: durable job %s of run %s unreadable",
            record.durable_job_id,
            record.execution_id,
            exc_info=True,
        )
        return True
    return str(status or "").lower() in _DISPATCHED


def close_abandoned_run(
    record: Any, durable_status: Callable[[str], str | None] | None
) -> None:
    """An open run nothing will dispatch again ends here: cancelled when it
    was asked to be (or its durable job was), else failed — the next boot
    then sees an ended run. A record a retry replaced is left as it is: its
    update would persist the stale snapshot over the live row."""
    if record.is_terminal() or live_record(record) is not record:
        return
    job, status = record.durable_job_id, _job_status(record, durable_status)
    why = (
        f"its durable job {job} will not run again (job status: {status or 'unknown'})"
        if job
        else "nothing dispatches it again"
    )
    cancelled = bool(record.cancel_requested) or status == "cancelled"
    record.update(
        status="cancelled" if cancelled else "failed",
        error=f"the server restarted during this run and {why}",
        finished_at=time.time(),
    )


def _job_status(record: Any, durable_status: Callable[[str], str | None] | None) -> str:
    """The run's durable job status, lower case ("" when unknown)."""
    if durable_status is None or not record.durable_job_id:
        return ""
    with contextlib.suppress(Exception):
        return str(durable_status(str(record.durable_job_id)) or "").lower()
    return ""


def _list_records(registry: Any) -> list[Any]:
    try:
        return list(registry.list())
    except Exception:
        logger.warning("step lane: execution records unavailable", exc_info=True)
        return []


def reap_loop(
    reaper: Any,
    registry: Any,
    booted_at: float,
    *,
    interval: float = SWEEP_INTERVAL_SECONDS,
    stop: threading.Event | None = None,
    durable_status: Callable[[str], str | None] | None = None,
) -> None:
    """Reap the runs of *reaper*'s lane orphaned before *booted_at* (an open
    one is then ended: :func:`close_abandoned_run`), then sweep idle unused
    workdirs every *interval* seconds until *stop* is set."""
    records = _list_records(registry)
    for record in orphaned_runs(
        records, booted_at, durable_status, root=lane_root(reaper)
    ):
        reap_record(reaper, record, durable_status)
        close_abandoned_run(record, durable_status)
    stop = stop or threading.Event()
    gated = _GatedSweep()
    while True:
        try:
            removed = reaper.sweep_workdirs().get("removed") or []
            if removed:
                logger.warning("step lane: swept idle unused workdirs %s", removed)
        except Exception:
            logger.warning("step lane: workdir sweep failed", exc_info=True)
        gated.maybe_run(registry)
        if stop.wait(interval):
            return


def recent_gated_people(
    records: Iterable[Any], venue: str, since: float
) -> set[str]:
    """Usernames with a gated step record at *venue* submitted since *since*."""
    from umrs.server.gated_step_lane import parse_transport_tag

    people: set[str] = set()
    for record in records:
        if float(getattr(record, "submitted_at", 0) or 0) < since:
            continue
        for step in list(getattr(record, "steps", {}).values()):
            tags = [parse_transport_tag(f.get("transport")) for f in step_jobs(step).values()]
            people |= {user for v, user in filter(None, tags) if v == venue}
    return people


def sweep_gated_accounts(
    records: Iterable[Any], *, now: float | None = None, store: Any = None
) -> dict[str, Any]:
    """``sweep --older-than`` at the gate of each active site account here
    with a gated step in the last 7 days; ``{username: answer or error}``."""
    from umrs.server.gated_step_lane import sweep_person
    from umrs.shared.hpc_user_work_access import site_account_store

    venue = _this_venue()
    current = time.time() if now is None else now
    store = store if store is not None else site_account_store(venue)
    active = {a["username"] for a in store.list_accounts() if a.get("status") == "active"}
    swept: dict[str, Any] = {}
    for user in sorted(active & recent_gated_people(records, venue, current - GATED_RECENT_SECONDS)):
        try:
            swept[user] = sweep_person(venue, user, GATED_SWEEP_AGE_SECONDS)
        except Exception as exc:  # one person's gate never stops the others
            logger.warning("step lane: gated sweep for %s failed", user, exc_info=True)
            swept[user] = {"error": str(exc)[:200]}
    return swept


class _GatedSweep:
    """Once a day, on a site that allows gated runs."""

    def __init__(self) -> None:
        self.last = 0.0

    def maybe_run(self, registry: Any) -> None:
        now = time.monotonic()
        if self.last and now - self.last < GATED_SWEEP_INTERVAL_SECONDS:
            return
        self.last = now
        try:
            if _allows_gated_runs():
                sweep_gated_accounts(_list_records(registry))
        except Exception:
            logger.warning("step lane: gated sweep failed", exc_info=True)


def start_step_lane_reaper(
    registry: Any = None,
    booted_at: float | None = None,
    *,
    interval: float = SWEEP_INTERVAL_SECONDS,
    durable_status: Callable[[str], str | None] | None = None,
) -> threading.Thread | None:
    """Start :func:`reap_loop` in a daemon thread (None: no remote lane).
    *durable_status* is the job store's status of a durable job, read after
    the boot reconciler ran (:func:`orphaned_runs`)."""
    reaper = step_lane_reaper()
    if reaper is None:
        return None
    if registry is None:
        from umrs.server.workflow_execution_registry import get_execution_registry

        registry = get_execution_registry()
    thread = threading.Thread(
        target=reap_loop,
        args=(reaper, registry, time.time() if booted_at is None else booted_at),
        kwargs={"interval": interval, "durable_status": durable_status},
        name="umrs-step-reaper",
        daemon=True,
    )
    thread.start()
    return thread
