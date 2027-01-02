"""Agent host routes: enroll, heartbeat, own state, work (ADR-098 D-3..D-5,
SH-H3a and SH-H3b).

    POST /umrs/hosts/enroll      one-time enrollment token -> the host's key
    POST /umrs/hosts/heartbeat   heartbeat token, signed for this body; stamps
                                 the beat and stores what the host reports
    GET  /umrs/hosts/self        host token; the host's state and drain
    POST /umrs/hosts/claim       claim token; at most one assignment, with the
                                 worker's lease token, the open stop orders
                                 and the ids of what the host holds
    POST /umrs/hosts/report      report token; started, heartbeat or ended of
                                 one assignment of the calling host
    POST /umrs/hosts/ack-stop    ack-stop token; the sandbox is torn down

A work route takes a token signed for that route and for the exact body, and
spends it: a second use, or a token of another route, is refused by name.
The token is spent even when the call is then refused (a draining host, an
unknown assignment), so no refused call can be replayed later. An assignment
of another host or another site is unknown here (404). The claim answer holds
the worker's lease token; it is never logged or stored, and a claim repeated
before the start was reported replaces it.

No user identity is read here, and a host token is read nowhere else but on
the worker rail and the inference relay, beside a lease. The host id is the
one the verified token names and the site is this server's: a body that names
either is refused. Every route is a 404 unless ``UMRS_HOST_AGENT_API_ENABLED``
is on (owner and end date: ``umrs.shared.feature_flags``), and a 503 while
this process does not run the hosts janitor (``UMRS_HOSTS_ENABLED`` off is a
404), because without it a silent host might never turn ``down``.

A heartbeat states the whole profile each time, since placement reads a
missing capacity as "no limit". It never clears an admin's drain, and roles
are the server's to give, not the host's to claim. Work reaches an agent host
only through ``umrs.hosts.work.HostWork.offer``.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Annotated, Any, Literal, NoReturn, TypeVar

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError
from umrs_protocol.errors import PlatformError

from umrs.api.typed_errors import raise_typed
from umrs.hosts.enroll import EnrollmentError, redeem_enrollment
from umrs.hosts.identity import (
    ACK_STOP_USE,
    CLAIM_USE,
    HEARTBEAT_USE,
    HOST_TOKEN_HEADER,
    REPORT_USE,
    HostAuthError,
    HostClaims,
    HostKeyStore,
    check_token_body,
    host_keys_from_state,
    verify_host_token,
)
from umrs.hosts.janitor import down_after_seconds, heartbeat_seconds, hosts_enabled
from umrs.hosts.registry import HostRecord, HostRegistry
from umrs.hosts.work import (
    CLAIM_POLL_SECONDS,
    MAX_REASON,
    Assignment,
    Claim,
    HostWork,
    Outcome,
    assignment_view,
)
from umrs.shared.feature_flags import is_enabled
from umrs.venues.session_audit import audit_venue

logger = logging.getLogger(__name__)

MAX_BODY_BYTES = 16 * 1024
MAX_LABELS = 32
#: What an agent host may be given until the ``mcp`` role lands (SH-M3).
AGENT_ROLES = ("session",)


def _require_enabled(request: Request) -> None:
    if not (is_enabled("UMRS_HOST_AGENT_API_ENABLED") and hosts_enabled()):
        raise_typed(
            PlatformError.hosts(
                "agent_api_disabled", "agent hosts are not enabled at this site"
            )
        )
    maintenance = getattr(request.app.state, "host_maintenance", None)
    if maintenance is None or not maintenance.running:
        raise_typed(PlatformError.hosts("unavailable", "the hosts janitor is down"))


router = APIRouter(
    prefix="/umrs/hosts", tags=["hosts"], dependencies=[Depends(_require_enabled)]
)


# ── bodies ────────────────────────────────────────────────────────────────

#: No "=": placement reads a required label as ``key`` or ``key=value``.
LabelKey = Annotated[
    str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9._/-]{0,62}$", max_length=63)
]
LabelText = Annotated[
    str, StringConstraints(pattern=r"^[A-Za-z0-9._:/-]*$", max_length=63)
]
LabelNumber = Annotated[int, Field(ge=-(2**31), le=2**31)]


class _Body(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class EnrollBody(_Body):
    token: str = Field(max_length=128)
    public_key: str = Field(max_length=64)


class Capacity(_Body):
    cpus: float = Field(ge=0, le=65536)
    memory_gb: float = Field(ge=0, le=1048576)
    max_sessions: int = Field(ge=0, le=65536)


class Isolation(_Body):
    """No ``tier``: only the site declares one, for its inline host (D-7)."""

    runtime: Literal["crun", "runsc"]
    egress: Literal["nft", "squid-only"]


class HeartbeatBody(_Body):
    labels: dict[LabelKey, bool | LabelNumber | LabelText] = Field(
        max_length=MAX_LABELS
    )
    capacity: Capacity
    isolation: Isolation


AssignmentId = Annotated[str, StringConstraints(pattern=r"^asg-[0-9a-f]{32}$")]
#: A host's own words for why a sandbox ended: they reach the audit log.
ReasonText = Annotated[
    str, StringConstraints(pattern=r"^[A-Za-z0-9 ._:/=,()-]*$", max_length=MAX_REASON)
]


class ClaimBody(_Body):
    """Empty: a claim asks for whatever is next."""


class ReportBody(_Body):
    assignment_id: AssignmentId
    event: Literal["started", "heartbeat", "ended"]
    #: With ``ended`` only.
    reason: ReasonText = ""


class AckStopBody(_Body):
    assignment_id: AssignmentId


BodyT = TypeVar("BodyT", bound=_Body)
ResultT = TypeVar("ResultT")


async def _bounded_body(request: Request) -> bytes:
    """The body, refused at the first byte over :data:`MAX_BODY_BYTES`."""
    raw = bytearray()
    async for chunk in request.stream():
        raw += chunk
        if len(raw) > MAX_BODY_BYTES:
            raise_typed(
                PlatformError.hosts(
                    "body_too_large", f"the body is larger than {MAX_BODY_BYTES} bytes"
                )
            )
    return bytes(raw)


def _parse(model: type[BodyT], raw: bytes) -> BodyT:
    """The body as ``model``, or a 400 naming the first field at fault, never
    its value (it may be the enrollment token)."""
    try:
        return model.model_validate_json(raw)
    except ValidationError as exc:
        first = exc.errors(include_input=False, include_context=False)[0]
        where = ".".join(str(part) for part in first["loc"])[:100] or "body"
        raise_typed(PlatformError.hosts("bad_request", f"{where}: {first['type']}"))


# ── who is calling ────────────────────────────────────────────────────────


def _key_store(request: Request) -> HostKeyStore:
    store = host_keys_from_state(request.app.state)
    if store is None:
        raise_typed(PlatformError.hosts("unavailable", "no site database"))
    return store


def _registry(request: Request) -> HostRegistry:
    """This site's registry, cached on the app state like the key store."""
    state = request.app.state
    cached = getattr(state, "host_registry", None)
    if cached is None:
        pool = getattr(state, "umrs_db_pool", None)
        if pool is None:
            raise_typed(PlatformError.hosts("unavailable", "no site database"))
        cached = state.host_registry = HostRegistry(pool)
    return cached


def _work(request: Request) -> HostWork:
    """This site's assignments: the janitor's own store when it has one."""
    state = request.app.state
    cached = getattr(state, "host_work", None)
    if cached is not None:
        return cached
    janitor = getattr(getattr(state, "host_maintenance", None), "janitor", None)
    work = getattr(janitor, "work", None)
    if work is None:
        from umrs.jobs.secret_broker import SecretBroker

        registry = _registry(request)
        pool = getattr(state, "umrs_db_pool", None)
        broker = SecretBroker(db_pool=pool, venue=registry.venue)
        work = HostWork(pool, registry=registry, broker=broker)
    state.host_work = work
    return work


def _refuse_token(exc: HostAuthError) -> NoReturn:
    raise_typed(PlatformError.hosts(exc.reason, "host token refused"), cause=exc)


def verified_host(request: Request, use: str) -> HostClaims:
    """The verified host token of the request, signed for ``use``, else a
    named 401."""
    store = _key_store(request)
    token = request.headers.get(HOST_TOKEN_HEADER)
    try:
        if not token:
            raise HostAuthError("host_token_required")
        return verify_host_token(token, store, use=use)
    except HostAuthError as exc:
        _refuse_token(exc)


def host_claims(request: Request) -> HostClaims:
    return verified_host(request, "")


def heartbeat_claims(request: Request) -> HostClaims:
    return verified_host(request, HEARTBEAT_USE)


def claim_claims(request: Request) -> HostClaims:
    return verified_host(request, CLAIM_USE)


def report_claims(request: Request) -> HostClaims:
    return verified_host(request, REPORT_USE)


def ack_stop_claims(request: Request) -> HostClaims:
    return verified_host(request, ACK_STOP_USE)


# ── routes ────────────────────────────────────────────────────────────────


def _timing() -> dict[str, float]:
    beat = heartbeat_seconds()
    return {"heartbeat_seconds": beat, "down_after_seconds": down_after_seconds(beat)}


def _state_view(host: HostRecord) -> dict[str, Any]:
    """``draining`` stays true while the drain stands, ``down`` included."""
    return {
        "venue": host.venue,
        "host_id": host.host_id,
        "state": host.state,
        "draining": bool(host.drain_reason),
        "drain_reason": host.drain_reason,
        **_timing(),
    }


@router.post("/enroll", summary="Enroll an agent host with its one-time token")
def enroll_host(
    request: Request, raw: bytes = Depends(_bounded_body)
) -> dict[str, Any]:
    """Store the host's public key and use the token up.

    # auth: the one-time enrollment token an admin issued (ADR-098 D-5)

    The answer names the host id and site the host signs its tokens for."""
    body = _parse(EnrollBody, raw)
    store = _key_store(request)
    try:
        key = redeem_enrollment(store, body.token, body.public_key)
    except EnrollmentError as exc:
        logger.warning("host enrollment refused: %s", exc.code)
        name = exc.code.removeprefix("enroll.")
        raise_typed(PlatformError.enroll(name, "enrollment refused"), cause=exc)
    audit_venue(
        "host.enrolled",
        actor=f"host:{key.host_id}",
        session_id="",
        scope="system",
        host_id=key.host_id,
        venue=key.venue,
        key_id=key.key_id,
    )
    return {**key.to_dict(), **_timing()}


@router.post("/heartbeat", summary="Report a live agent host")
def heartbeat(
    request: Request,
    claims: HostClaims = Depends(heartbeat_claims),
    raw: bytes = Depends(_bounded_body),
) -> dict[str, Any]:
    """Stamp the heartbeat and store the reported profile; answers the state.

    # auth: heartbeat token signed for this body, spent by this call (ADR-098 D-5)

    The first heartbeat registers the host."""
    registry = _registry(request)
    try:
        check_token_body(claims, raw)
        profile = _parse(HeartbeatBody, raw).model_dump()
        current = registry.get(claims.host_id)
        host = _key_store(request).spend_token(
            claims,
            lambda cur: registry.register(
                claims.host_id,
                launch_mode="agent",
                roles=current.roles if current else AGENT_ROLES,
                cur=cur,
                **profile,
            ),
        )
    except HostAuthError as exc:
        _refuse_token(exc)
    return _state_view(host)


@router.get("/self", summary="The calling agent host's own state")
def own_state(
    request: Request, claims: HostClaims = Depends(host_claims)
) -> dict[str, Any]:
    """State and drain of the calling host. Not a heartbeat.

    # auth: host token (ADR-098 D-5)"""
    host = _registry(request).get(claims.host_id)
    if host is None:
        raise_typed(PlatformError.hosts("not_registered", "send a heartbeat first"))
    return _state_view(host)


# ── work (SH-H3b) ─────────────────────────────────────────────────────────

_WORK_REFUSALS = {
    "not_registered": "send a heartbeat first",
    "host_draining": "a draining host gets no new work",
    "host_down": "the host is down: send a heartbeat first",
    "assignment_not_found": "no such assignment on this host",
    "assignment_conflict": "the assignment was never claimed",
    "stop_not_requested": "no stop was ordered for this assignment",
}


def _spend(
    request: Request,
    claims: HostClaims,
    raw: bytes,
    model: type[BodyT],
    act: Callable[[BodyT, Any], ResultT],
) -> ResultT:
    """Check the token's body, parse it, then spend the token and act in one
    transaction. A bad body spends nothing; ``act`` must not raise to refuse."""
    try:
        check_token_body(claims, raw)
        body = _parse(model, raw)
        return _key_store(request).spend_once(claims, lambda cur: act(body, cur))
    except HostAuthError as exc:
        _refuse_token(exc)


def _refuse_work(code: str) -> NoReturn:
    raise_typed(PlatformError.hosts(code, _WORK_REFUSALS[code]))


def _settled(outcome: Outcome) -> dict[str, Any]:
    if outcome.refusal or outcome.assignment is None:
        _refuse_work(outcome.refusal)
    return assignment_view(outcome.assignment)


def _iso(value: Any) -> str | None:
    return value.isoformat() if value is not None else None


def _handed(claim: Claim) -> dict[str, Any] | None:
    """The claimed assignment as the host gets it: the two documents and the
    worker's lease. No owner name beyond the sandbox's, no user token."""
    item = claim.assignment
    if item is None:
        return None
    lease = claim.lease
    lease_document = {
        "lease_id": lease.lease_id,
        "token": claim.token,
        "expires_at": _iso(lease.expires_at),
        "max_lifetime_at": _iso(lease.max_lifetime_at),
    }
    if item.role == "mcp":
        return {
            "assignment_id": item.assignment_id,
            "role": item.role,
            "job_id": item.job_id,
            "mcp": item.worker,
            "lease": lease_document,
        }
    return {
        "assignment_id": item.assignment_id,
        "session_id": item.session_id,
        "role": item.role,
        "sandbox": item.sandbox,
        "worker": item.worker,
        "lease": lease_document,
    }


def _stop_order(item: Assignment) -> dict[str, str]:
    return {
        "assignment_id": item.assignment_id,
        "session_id": item.session_id,
        "reason": item.stop_reason,
    }


@router.post("/claim", summary="Take the next assignment of the calling host")
def claim_work(
    request: Request,
    claims: HostClaims = Depends(claim_claims),
    raw: bytes = Depends(_bounded_body),
) -> dict[str, Any]:
    """At most one assignment, the host's open stop orders and the ids of
    the assignments it holds (``live``).

    # auth: claim token signed for this body, spent by this call (ADR-098 D-5)

    ``assignment`` is null when nothing is offered. A host that claimed one
    and never reported ``started`` gets that one again, with a new
    ``lease.token`` for the same lease: the token of the earlier answer opens
    nothing more."""
    work = _work(request)
    claim = _spend(
        request,
        claims,
        raw,
        ClaimBody,
        lambda _body, cur: work.claim(claims.host_id, cur),
    )
    if claim.refusal:
        _refuse_work(claim.refusal)
    return {
        "assignment": _handed(claim),
        "stops": [_stop_order(item) for item in claim.stops],
        "live": claim.live,
        "poll_seconds": CLAIM_POLL_SECONDS,
        **_timing(),
    }


@router.post("/report", summary="Report on an assignment of the calling host")
def report_work(
    request: Request,
    claims: HostClaims = Depends(report_claims),
    raw: bytes = Depends(_bounded_body),
) -> dict[str, Any]:
    """``started``, ``heartbeat`` or ``ended`` of one assignment.

    # auth: report token signed for this body, spent by this call (ADR-098 D-5)

    The answer's ``stop_requested`` tells the host to tear the sandbox down."""
    work = _work(request)
    return _settled(
        _spend(
            request,
            claims,
            raw,
            ReportBody,
            lambda body, cur: work.report(
                claims.host_id, body.assignment_id, body.event, body.reason, cur
            ),
        )
    )


@router.post("/ack-stop", summary="Confirm that a stopped sandbox is torn down")
def ack_stop(
    request: Request,
    claims: HostClaims = Depends(ack_stop_claims),
    raw: bytes = Depends(_bounded_body),
) -> dict[str, Any]:
    """The sandbox of a ``stopping`` assignment is gone: it ends.

    # auth: ack-stop token signed for this body, spent by this call (ADR-098 D-5)"""
    work = _work(request)
    return _settled(
        _spend(
            request,
            claims,
            raw,
            AckStopBody,
            lambda body, cur: work.ack_stop(claims.host_id, body.assignment_id, cur),
        )
    )


__all__ = ["AGENT_ROLES", "MAX_BODY_BYTES", "MAX_LABELS", "router"]
