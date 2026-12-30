"""Account and project cascade (RS-0 S-2, remote-session platform plan).

Disabling an account, removing it from a project, and (ADR-097 ``enforce``)
losing a project membership all end what the account still runs on this
site, as ONE audited event (``audit_events.event = 'account.cascade'``):

- **leases** — ``SecretBroker.revoke_by_owner`` (scoped to the project for a
  removal). The inference proxy and the rail read leases live per request,
  so they refuse at once.
- **remote sessions** (``frontend_session`` jobs) — end through the lease:
  the session's status checker sees the revoked lease on its next cycle
  (5 s) and runs the venue backend's teardown. The cascade never cancels a
  session job itself: that flips the durable record without the teardown,
  which only the server process (the podman socket's owner) can run.
- **other jobs** — a durable cancel of every planned/queued/running job the
  account owns on this site (the project's only, for a removal); in the
  server process the in-process cancel bus is told too. A running Slurm job
  is not killed (the platform's cancel never does that).
- **CURVE/ZMQ sessions** — ``revoke_user`` on the server's provider when the
  whole account is lost. The admin CLI runs in another process; there the
  provider's own keystore sweep ends a disabled account's sessions (D-03,
  every 60 s). A project removal leaves them: the ZMQ project check (S-1)
  reads live memberships per command.
- **gated jobs** (ADR-112 B2) — when the whole account goes, its live gated
  jobs at this venue are cancelled through the person's own gate first
  (best-effort; a job the gate cannot reach still ends by ``--time``);
- **HPC site accounts** (ADR-112 B1) — a lost account's transport keys at
  this venue are destroyed, its ``site_accounts`` row is revoked and its
  project links suspended; a project removal suspends that project's link.

Where it runs: the admin CLI runs the cascade against the database at once;
``AccountStandingSweep`` runs inside the server every 30 s (at most 60 s) and
re-derives everything from live state — the account record, the live leases,
this venue's live site accounts and links and its open source imports — so
nothing depends on signalling between processes, and a person with a site
account but no live lease is cascaded too (B1 review, 2026-11-08), as is one
whose only trace is an import that still runs with a project's credential
(ADR-131). A site-account leg that failed is retried on the next tick: the
row stays live until it succeeds.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict, dataclass
from typing import Any

logger = logging.getLogger(__name__)

CASCADE_EVENT = "account.cascade"
ACCOUNT_DISABLED = "account_disabled"
MEMBERSHIP_REVOKED = "project_membership_revoked"
# ADR-097 D-3 admits admins to any project; service accounts are platform
# identities. Neither loses a project by not being listed in it.
_PROJECT_EXEMPT_ROLES = frozenset({"admin", "service"})
_SWEEP_DEFAULT_SEC = 30.0
_SWEEP_MIN_SEC = 5.0
_SWEEP_MAX_SEC = 60.0  # the plan's exit criterion: sessions end within a minute


@dataclass
class CascadeResult:
    """What one cascade ended; the audit event's details."""

    user: str
    project: str  # "" = the whole account
    reason: str
    trigger: str  # admin-cli | sweep
    venue: str = ""
    leases_revoked: int = 0
    sessions_ended: int = 0  # sessions whose lease was revoked
    jobs_cancelled: int = 0
    # Some open jobs could not be listed or cancelled: they may still run.
    jobs_left: bool = False
    # What became of the cancelled script jobs that ran on Slurm.
    scripts_on_slurm: str = ""
    curve_sessions_revoked: int = 0
    # ADR-112 B1: this venue's transport keys destroyed, project links
    # to the person's own site allocation suspended.
    transport_keys_destroyed: int = 0
    hpc_links_suspended: int = 0
    # ADR-112 B2: live gated jobs cancelled through the person's own gate
    # before the keys that reach it were destroyed.
    gated_jobs_cancelled: int = 0
    audited: bool = False

    def details(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("audited")
        return data


# ── standing: does the account still have access? ────────────────────────


def membership_enforced() -> bool:
    """ADR-097 D-4 on the UMRS side: ``UMRS_PROJECT_MEMBERSHIP=enforce``
    (set it with the gateway's ``GATEWAY_PROJECT_MEMBERSHIP``). Below
    ``enforce`` the gateway still admits a token's own project without a
    live membership, so the sweep must not end its sessions either."""
    raw = os.environ.get("UMRS_PROJECT_MEMBERSHIP", "token")
    return raw.strip().lower() == "enforce"


def owner_ids(record: Any, *identities: str) -> list[str]:
    """Every id a ``projects.owner_id`` of this account can carry: the
    record's username, its ``oidc_subject`` and the identity it was read
    by. A project created through the gateway is owned by the token ``sub``,
    which under JWKS/SAML is the IdP subject, not the username (ADR-097
    Amendment D-8, 2026-10-23).

    An id other than the username that is ANOTHER existing account's
    username is left out: ``bob.oidc_subject == "alice"`` must not hand bob
    the projects ``alice`` owns (2026-10-23, round 3; ``UserStore`` now
    refuses such a subject, this guards records written before)."""
    username = str(getattr(record, "username", "") or "").strip()
    ids = [username, getattr(record, "oidc_subject", ""), *identities]
    found = {i.strip() for i in ids if isinstance(i, str) and i.strip()}
    return sorted(i for i in found if i == username or not _another_account(i))


def _another_account(identity: str) -> bool:
    """``UserStore.names_account``. A lookup error propagates: the callers
    already treat an unreadable store as "unknown" (fail open in the guard,
    a skipped user in the sweep, ``null`` memberships for the gateway)."""
    from .user_store import UserStore

    return UserStore().names_account(identity)


def live_project_ids(conn: Any, record: Any, *identities: str) -> set[str]:
    """ADR-097 D-1 memberships (``umrs.api.projects.live_memberships``,
    restated below the api layer): the record's projects minus retired rows,
    plus the active projects the account owns under any of its ids
    (``owner_ids``)."""
    listed = [p.strip() for p in record.projects if isinstance(p, str) and p.strip()]
    owners = owner_ids(record, *identities)
    cur = conn.cursor()
    cur.execute(
        "SELECT project_id, owner_id, status FROM projects"
        " WHERE owner_id = ANY(%s) OR project_id = ANY(%s)",
        (owners, listed),
    )
    rows = cur.fetchall()
    retired = {r[0] for r in rows if r[2] == "retired"}
    owned = {r[0] for r in rows if r[1] in owners and r[2] != "retired"}
    return (set(listed) - retired) | owned


def project_exempt(record: Any) -> bool:
    return str(getattr(record, "role", "") or "") in _PROJECT_EXEMPT_ROLES


def standing_loss(
    record: Any, project: str, *, member_of: Callable[[], set[str]], enforce: bool
) -> str | None:
    """Why ``record`` may no longer act in ``project``; None when it may.

    No record → None: the sweep acts on evidence only, never on an absent
    or unreadable account (a lookup error must not end every session).
    """
    if record is None:
        return None
    if record.disabled:
        return ACCOUNT_DISABLED
    if not enforce or not project or project_exempt(record):
        return None
    return None if project in member_of() else MEMBERSHIP_REVOKED


def read_record(identity: str) -> Any:
    """The live account record for ``identity`` (a username, or an IdP
    subject mapped by ``oidc_subject``: under JWKS/SAML the token ``sub`` is
    e.g. a numeric RIKEN ID); None when there is no such account.

    The account is the one ``UserStore.resolve_user`` names: a username
    (the ``users`` row, then the JSON file) before any ``oidc_subject``
    mapping. A disable in either lane wins: the JSON file is the admin
    CLI's first write, the ``users`` row its mirror. The JSON lane is read
    FIRST and never raises, so a disable there holds while Postgres is down
    (ADR-097 Amendment D-8, 2026-10-23). Past that, raises when the row
    cannot be read, so a caller can tell "unknown" from "unreadable".

    A deleted account of the pg authority is its closed row, disabled: what it
    left running must not pass for the work of an unknown account.
    """
    from .user_store import UserStore

    store = UserStore()
    on_file, scanned = store.json_lookup(identity)
    if on_file is not None and on_file.disabled and on_file.username == identity:
        return on_file  # the identity's own file: no row can outrank it
    try:
        record = _resolve(store, identity, on_file, scanned=scanned)
    except Exception:
        # a subject-mapped JSON disable is still evidence while the row
        # that could outrank it (a users row named ``identity``) is unreadable
        if on_file is not None and on_file.disabled:
            return on_file
        raise
    if record is None:
        return store.closed(identity)
    if not record.disabled:
        record.disabled = store.json_disabled(record.username)
    return record


def _resolve(store: Any, identity: str, on_file: Any, *, scanned: bool) -> Any:
    """``resolve_user`` reusing the JSON lookup ``read_record`` already
    made: the username lanes first (a name that is no valid username, e.g.
    a numeric IdP subject, has neither), then the file's subject match;
    ``scanned`` with no match skips a second directory scan. None when no
    account maps ``identity``."""
    from .user_store import UserStoreError, validate_username

    try:
        validate_username(identity)
        return store.get(identity)
    except UserStoreError:
        pass
    if on_file is not None:
        try:
            return store.get(on_file.username)  # the mapped account's row
        except UserStoreError:
            return on_file
    if scanned:
        return None
    try:
        return store.resolve_user(identity)
    except UserStoreError:
        return None


def load_record(username: str) -> Any:
    """``read_record``, with an unreadable record read as None."""
    from .user_store import UserStoreError

    try:
        return read_record(username)
    except (UserStoreError, OSError, ValueError):
        return None


_UNREADABLE_WARN_SEC = 60.0
_unreadable_warned_at: dict[str, float] = {}


def warn_unreadable(
    log: logging.Logger, exc: BaseException, message: str, *args: Any
) -> None:
    """One traceback per ``message`` a minute at most, the rest at debug: an
    admin's every request reads its standing, and a user-store outage would
    otherwise log a traceback per request (2026-10-23)."""
    now = time.monotonic()
    if now - _unreadable_warned_at.get(message, float("-inf")) < _UNREADABLE_WARN_SEC:
        log.debug(message, *args)
        return
    _unreadable_warned_at[message] = now
    log.warning(message, *args, exc_info=exc)


def account_disabled(username: str) -> bool:
    """True only on evidence that ``username``'s account is disabled.

    The admin-credential check (2026-10-23, ADR-097 Amendment D-8): an admin
    JWT outlived its owner's disable. An absent or unreadable record is not
    evidence, so a user-store outage never locks the operator out of the
    admin routes (the sweep's rule: act on evidence only). A disable in the
    JSON lane is evidence even while the row is unreadable (``read_record``
    reads it first).
    """
    if not (username or "").strip():
        return False
    try:
        record = load_record(username.strip())
    except Exception as exc:  # noqa: BLE001 — e.g. a Postgres error: no evidence
        warn_unreadable(logger, exc, "standing of %s unreadable", username)
        return False
    return bool(record is not None and record.disabled)


def standing_now(owner: str, project: str, *, pool: Any) -> str | None:
    """``standing_loss`` of one (owner, project), read now. Raises when the
    account or its projects cannot be read."""
    record = read_record(owner)
    return standing_loss(
        record,
        project,
        member_of=lambda: _member_of(pool, record, owner),
        enforce=membership_enforced(),
    )


def refusal_for(owner: str, project: str, *, pool: Any) -> str | None:
    """``standing_now`` for the session provisioning guard. Fails open on
    lookup errors, like the sweep."""
    try:
        return standing_now(owner, project, pool=pool)
    except Exception:
        logger.warning("standing check failed for %s", owner, exc_info=True)
        return None


def _member_of(pool: Any, record: Any, identity: str) -> set[str]:
    conn = pool.getconn()
    try:
        return live_project_ids(conn, record, identity)
    finally:
        pool.putconn(conn)


# ── the cascade ───────────────────────────────────────────────────────────


def run_cascade(
    user: str,
    *,
    project: str | None,
    reason: str,
    actor: str,
    trigger: str,
    broker: Any,
    job_store: Any = None,
    curve_provider: Any = None,
    audit_pool: Any = None,
    in_process: bool = False,
    site_accounts: Any = None,
) -> CascadeResult:
    """End what ``user`` runs on this site (``project`` set: only there)
    and record it as one ``audit_events`` row. Lease revocation raises on a
    database error (it is the cascade's core); the other legs are
    best-effort and their counts say what happened; ``jobs_left`` makes the
    row's outcome ``error``."""
    from umrs.jobs.cancel_record import cancel_requester
    from umrs.jobs.hpc_script_cancel import stop_scripts

    result = CascadeResult(
        user=user,
        project=project or "",
        reason=reason,
        trigger=trigger,
        venue=str(getattr(broker, "venue", "") or ""),
    )
    revoked = broker.revoke_by_owner(user, project=project, actor=actor, reason=reason)
    result.leases_revoked = len(revoked)
    result.sessions_ended = len(
        {lease.session_id for lease in revoked if lease.session_id}
    )
    cancelled, result.jobs_left = cancel_owner_jobs(
        job_store, user, project, reason=f"{reason} ({actor})", broadcast=in_process
    )
    result.jobs_cancelled = len(cancelled)
    if project is None and curve_provider is not None:
        result.curve_sessions_revoked = int(curve_provider.revoke_user(user) or 0)
    cancel_gated_jobs(result)  # before the keys that reach the gate go
    end_site_accounts(
        site_accounts or site_account_store(audit_pool, result.venue), result
    )
    # Last: it may wait for the cluster, and the credentials are gone by now.
    result.scripts_on_slurm = stop_scripts(
        job_store,
        cancelled,
        wait=not in_process,
        requester=cancel_requester(actor, reason=reason),
    )
    result.audited = write_cascade_audit(audit_pool, result, actor)
    logger.info("account cascade: %s", result.details())
    return result


def site_account_store(pool: Any, venue: str) -> Any:
    """This venue's ``site_accounts`` store over ``pool`` (None without one)."""
    if pool is None or not venue:
        return None
    from umrs.hpc_accounts.store import SiteAccountStore

    return SiteAccountStore(pool, venue)


def _execution_records() -> list[Any]:
    from umrs.server.workflow_execution_registry import get_execution_registry

    return list(get_execution_registry().list())


def cancel_gated_jobs(result: CascadeResult, records: Any = None) -> None:
    """ADR-112 B2 leg (plan §5 B2.0 §10.6): when the whole account goes, its
    live gated jobs at this venue are cancelled through the person's own
    gate first; the transport keys that reach the gate are destroyed next.
    Best-effort like the other legs: the count says what happened."""
    if result.project or not result.venue:
        return
    try:
        from umrs.server.gated_step_lane import cancel_person_jobs

        found = _execution_records() if records is None else records
        result.gated_jobs_cancelled = cancel_person_jobs(
            result.venue, result.user, found
        )
    except Exception:
        logger.warning(
            "cascade: gated jobs of %s not cancelled", result.user, exc_info=True
        )


def end_site_accounts(store: Any, result: CascadeResult) -> None:
    """ADR-112 B1 leg: a lost account loses its transport keys at this venue
    (the gate can no longer be reached), its site account is revoked and
    its project links suspended; a project removal suspends that link only.
    Best-effort like the jobs leg: the counts say what happened."""
    if store is None:
        return
    from umrs.hpc_accounts.revoke import end_site_access

    try:
        keys, links = end_site_access(
            store, result.user, result.project or None, reason=result.reason
        )
    except Exception:
        logger.warning(
            "cascade: site accounts of %s not ended", result.user, exc_info=True
        )
        return
    result.transport_keys_destroyed, result.hpc_links_suspended = keys, links


def cancel_owner_jobs(
    job_store: Any, user: str, project: str | None, *, reason: str, broadcast: bool
) -> tuple[list[Any], bool]:
    """Durable cancel of the user's open jobs on this site, session jobs
    excepted (they end through their lease). Fan-out parents go first: each
    takes its children with it. Returns the jobs that were cancelled (scripts
    on Slurm are the caller's to stop), and whether some could not be listed
    or cancelled."""
    if job_store is None:
        return [], True
    try:
        jobs = _open_jobs(job_store, user, project)
    except Exception:
        logger.warning("cascade: jobs of %s not listed", user, exc_info=True)
        return [], True
    cancelled: dict[str, Any] = {}
    failed: set[str] = set()
    for job in sorted(jobs, key=_is_no_parent):
        if job.job_id not in cancelled:
            ended = _cancel_job(job_store, job, reason, broadcast)
            if ended is None:
                failed.add(job.job_id)
            cancelled |= ended or {}
    return list(cancelled.values()), bool(failed - cancelled.keys())


def _is_no_parent(job: Any) -> bool:
    return not getattr(job, "fan_out_child_job_ids", None)


#: The statuses a cascade cancels, in the order a job goes through them: one
#: that moves on while they are read is met again.
_OPEN_STATUSES = ("planned", "queued", "running")
_JOBS_PAGE = 1000


def _jobs_in(job_store: Any, filters: Any) -> Iterator[Any]:
    """Every job under *filters*, page by page."""
    from umrs.jobs.read_query import JobKeysetPosition

    after = None
    while True:
        page = job_store.list_jobs_page(filters, after=after, limit=_JOBS_PAGE)
        yield from page
        if len(page) < _JOBS_PAGE:
            return
        after = JobKeysetPosition(page[-1].created_at, page[-1].job_id)


def _open_jobs(job_store: Any, user: str, project: str | None) -> list[Any]:
    from umrs.jobs.models import JobType
    from umrs.jobs.read_query import JobReadFilters

    venue = str(getattr(job_store, "site_name", "") or "")
    jobs: list[Any] = []
    for status in _OPEN_STATUSES:
        filters = JobReadFilters(project_id=project, user_id=user, status=status)
        jobs += _jobs_in(job_store, filters)
    return [
        job
        for job in jobs
        if job.job_type != JobType.FRONTEND_SESSION and job.venue in (venue, "")
    ]


def _cancel_job(
    job_store: Any, job: Any, reason: str, broadcast: bool
) -> dict[str, Any] | None:
    """Cancel *job*; every job that was cancelled with it by id, None when it
    could not be cancelled."""
    from umrs.jobs.store import InvalidTransitionError

    try:
        cancelled = job_store.cancel_job(job.job_id, reason=reason) or [job]
    except InvalidTransitionError:
        return {}  # ended meanwhile
    except Exception:
        logger.warning("cascade: job %s not cancelled", job.job_id, exc_info=True)
        return None
    if broadcast:
        _notify_in_process(cancelled)
    return {one.job_id: one for one in cancelled}


def _notify_in_process(jobs: list[Any]) -> None:
    """Server process only: the cancel bus (downloads, fine-tunes, ...) and
    the in-process workflow registry."""
    from umrs.jobs.workflow_run import notify_cancelled

    try:
        notify_cancelled(jobs)
    except Exception:
        logger.info("cascade: a cancelled job's run goes on", exc_info=True)


def write_cascade_audit(pool: Any, result: CascadeResult, actor: str) -> bool:
    """One ``audit_events`` row for the cascade; False when not written."""
    if pool is None:
        return False
    row = (
        str(uuid.uuid4()),
        "1",
        time.time(),
        CASCADE_EVENT,
        actor[:128],
        result.project[:128],
        "",
        "error" if result.jobs_left else "success",
        "account",
        json.dumps(result.details()),
    )
    conn = pool.getconn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO audit_events (event_id, schema_version, ts, event,"
                " actor, project_id, request_id, outcome, scope, details)"
                " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                row,
            )
        conn.commit()
        return True
    except Exception:
        logger.warning("account cascade audit not written", exc_info=True)
        conn.rollback()
        return False
    finally:
        pool.putconn(conn)


# ── the server-side sweep ─────────────────────────────────────────────────


def sweep_interval_seconds() -> float:
    raw = os.environ.get("UMRS_ACCOUNT_SWEEP_SEC", str(_SWEEP_DEFAULT_SEC))
    try:
        value = float(raw)
    except ValueError:
        value = _SWEEP_DEFAULT_SEC
    return min(_SWEEP_MAX_SEC, max(_SWEEP_MIN_SEC, value))


class AccountStandingSweep:
    """Ends what disabled accounts and (``enforce``) ex-members still hold.

    Every tick reads the live leases of this site, groups them by owner and
    checks each owner's live record; a loss runs ``run_cascade`` in-process
    (CURVE provider and cancel bus included). The sessions themselves end on
    their status checker's next cycle, through the revoked lease.
    """

    def __init__(
        self,
        *,
        pool: Any,
        broker: Any = None,
        job_store: Any = None,
        job_store_factory: Callable[[], Any] | None = None,
        record_lookup: Callable[[str], Any] = load_record,
        curve_provider: Callable[[], Any] | None = None,
        interval: float | None = None,
        site_accounts: Any = None,
    ) -> None:
        self._pool = pool
        self._broker = broker
        self._job_store = job_store
        self._job_store_factory = job_store_factory
        self._lookup = record_lookup
        self._curve_provider = curve_provider or _shared_curve_provider
        self._site_accounts = site_accounts
        self.interval = interval if interval is not None else sweep_interval_seconds()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def broker(self) -> Any:
        if self._broker is None:
            from umrs.jobs.secret_broker import SecretBroker

            self._broker = SecretBroker(db_pool=self._pool)
        return self._broker

    @property
    def job_store(self) -> Any:
        """Built on first use (it needs the database); a failure skips the
        jobs leg for this tick, never the lease revocation."""
        if self._job_store is None and self._job_store_factory is not None:
            try:
                self._job_store = self._job_store_factory()
            except Exception:
                logger.warning("account sweep: job store unavailable", exc_info=True)
        return self._job_store

    @property
    def site_accounts(self) -> Any:
        """This venue's ``site_accounts`` store (None without a database)."""
        if self._site_accounts is None:
            venue = str(getattr(self.broker, "venue", "") or "")
            self._site_accounts = site_account_store(self._pool, venue)
        return self._site_accounts

    def run_once(self) -> list[CascadeResult]:
        """One sweep; returns the cascades it ran."""
        results = []
        for (user, project), reason in self.losses().items():
            results.append(
                run_cascade(
                    user,
                    project=project,
                    reason=reason,
                    actor="umrs:account-sweep",
                    trigger="sweep",
                    broker=self.broker,
                    job_store=self.job_store,
                    curve_provider=self._curve_provider() if project is None else None,
                    audit_pool=self._pool,
                    in_process=True,
                    site_accounts=self.site_accounts,
                )
            )
        return results

    def losses(self) -> dict[tuple[str, str | None], str]:
        """``{(user, project or None for the whole account): reason}``."""
        enforce = membership_enforced()
        found: dict[tuple[str, str | None], str] = {}
        for user, projects in self.work_list().items():
            try:
                found.update(self._user_losses(user, projects, enforce))
            except Exception:
                logger.warning("account sweep: %s skipped", user, exc_info=True)
        return found

    def work_list(self) -> dict[str, set[str]]:
        """Owners to check and their projects: live lease holders, plus this
        venue's live site-account holders with their active links' projects,
        plus the owners of its open source imports."""
        owners = _by_owner(self.broker.active_owner_projects())
        for more in (self._site_account_holders(), self._importers()):
            for user, projects in more.items():
                owners.setdefault(user, set()).update(projects)
        return owners

    def _importers(self) -> dict[str, set[str]]:
        if self.job_store is None:
            return {}
        try:
            return _by_owner(self.job_store.import_owners(_OPEN_STATUSES))
        except Exception:
            logger.warning("account sweep: open imports unreadable", exc_info=True)
            return {}

    def _site_account_holders(self) -> dict[str, set[str]]:
        store = self.site_accounts
        if store is None:
            return {}
        try:
            return site_account_holders(store)
        except Exception:
            logger.warning("account sweep: site accounts unreadable", exc_info=True)
            return {}

    def _user_losses(
        self, user: str, projects: Iterable[str], enforce: bool
    ) -> dict[tuple[str, str | None], str]:
        record = self._lookup(user)
        if record is not None and record.disabled:
            return {(user, None): ACCOUNT_DISABLED}
        members = _Memo(lambda: _member_of(self._pool, record, user))
        out: dict[tuple[str, str | None], str] = {}
        for project in projects:
            reason = standing_loss(
                record, project, member_of=members.get, enforce=enforce
            )
            if reason:
                out[(user, project)] = reason
        return out

    # ── thread ──

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(
            target=self._loop, name="umrs-account-sweep", daemon=True
        )
        self._thread.start()
        logger.info("account standing sweep started (every %.0fs)", self.interval)

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout)
            self._thread = None

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            try:
                self.run_once()
            except Exception:
                logger.warning("account standing sweep tick failed", exc_info=True)


class _Memo:
    """Compute once, on first use (one projects query per account)."""

    def __init__(self, fn: Callable[[], set[str]]) -> None:
        self._fn = fn
        self._value: set[str] | None = None

    def get(self) -> set[str]:
        if self._value is None:
            self._value = self._fn()
        return self._value


def site_account_holders(store: Any) -> dict[str, set[str]]:
    """``{username: projects of active links}`` for every account at the
    store's venue that is not revoked (ADR-112 B1)."""
    holders = {
        str(a["username"]): set()
        for a in store.list_accounts()
        if a["status"] != "revoked"
    }
    for link in store.list_links():
        if link["status"] == "active":
            holders.setdefault(str(link["username"]), set()).add(
                str(link["project_id"])
            )
    return holders


def _by_owner(pairs: Iterable[tuple[str, str]]) -> dict[str, set[str]]:
    grouped: dict[str, set[str]] = {}
    for owner, project in pairs:
        grouped.setdefault(owner, set()).add(project)
    return grouped


def _shared_curve_provider() -> Any:
    from umrs.core.session_curve_provider import get_shared_session_provider

    return get_shared_session_provider()


__all__ = [
    "ACCOUNT_DISABLED",
    "CASCADE_EVENT",
    "MEMBERSHIP_REVOKED",
    "AccountStandingSweep",
    "CascadeResult",
    "account_disabled",
    "cancel_gated_jobs",
    "cancel_owner_jobs",
    "live_project_ids",
    "load_record",
    "membership_enforced",
    "owner_ids",
    "project_exempt",
    "read_record",
    "refusal_for",
    "run_cascade",
    "standing_loss",
    "standing_now",
    "warn_unreadable",
    "write_cascade_audit",
]
