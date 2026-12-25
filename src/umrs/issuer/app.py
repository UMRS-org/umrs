"""The issuer's HTTP routes (ADR-137), behind the login path of the front end.

Every answer is JSON, may not be stored, and carries no CORS header: the
routes are for programs, not for a page of another origin. A browser visits two
of them, ``/console`` and ``/callback``. They redirect to configured addresses
only. The access log stays off, because a callback URL holds the provider's code.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import asdict
from typing import Any
from urllib.parse import urlencode, urlsplit

import psycopg2
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse, RedirectResponse, Response
from starlette.routing import Route
from umrs_protocol.errors import ERROR_CODE_HEADER
from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

from .console import STATE_PREFIX, ConsoleLogin
from .limits import OpenRequests, RateLimit, address_key
from .refusal import Refusal
from .service import Issuer, Login, SiteToken, audit_refusal

logger = logging.getLogger(__name__)

MAX_BODY = 16 * 1024
#: A request has to arrive within this time, however slowly it is sent.
BODY_SEC = 10.0
#: Requests of one address at once, far below what the server takes in all.
OPEN_PER_ADDRESS = 20
#: Audit rows a minute about one address whose requests name nobody.
ANONYMOUS_ROWS = 10
SWEEP_SEC = 30.0

_HEADERS = {
    "cache-control": "no-store",
    "pragma": "no-cache",
    "referrer-policy": "no-referrer",
    "x-content-type-options": "nosniff",
    "content-security-policy": "default-src 'none'; frame-ancestors 'none'",
}
_CODE = re.compile(r"[\x21-\x7e]{1,4096}")
_STATE = re.compile(r"[A-Za-z0-9_-]{1,128}")
_PROVIDER_ERROR = re.compile(r"[a-z_]{1,64}")

Handler = Callable[[Issuer, dict[str, str]], dict[str, Any]]


# ── one request ─────────────────────────────────────────────────────────────


async def _body(request: Request) -> bytes:
    async def read() -> bytes:
        body = b""
        async for chunk in request.stream():
            body += chunk
            if len(body) > MAX_BODY:
                raise Refusal(
                    "too_large", f"The request is larger than {MAX_BODY} bytes"
                )
        return body

    try:
        return await asyncio.wait_for(read(), BODY_SEC)
    except asyncio.TimeoutError:
        raise Refusal(
            "bad_request", "The request did not arrive in time", detail="too_slow"
        ) from None


async def _fields(request: Request, names: tuple[str, ...]) -> dict[str, str]:
    """The named texts of a JSON body: all of them, plain ASCII."""
    kind = request.headers.get("content-type", "").partition(";")[0].strip().lower()
    if kind != "application/json":
        raise Refusal("bad_request", "The request must be application/json")
    body = await _body(request)
    try:
        value = json.loads(body or b"{}")
    except (ValueError, RecursionError):
        value = None
    if not isinstance(value, dict):
        raise Refusal("bad_request", "The request is not a JSON object")
    fields = {name: value.get(name) for name in names}
    for name, text in fields.items():
        if not isinstance(text, str) or not re.fullmatch(r"[\x21-\x7e]+", text):
            raise Refusal(
                "bad_request", f"{name} must be a non-empty text without blanks"
            )
    return fields  # type: ignore[return-value]  # checked above


def _address(request: Request) -> str:
    return address_key(request.client.host if request.client else "")


def _worth_a_row(refusal: Refusal, request: Request) -> bool:
    """One row a minute for a limit; a few when nobody is named, so that
    nobody can fill the audit table without a login."""
    if refusal.detail in ("first", "repeated"):
        return refusal.detail == "first"
    if refusal.user or refusal.subject:
        return True
    return bool(request.app.state.anonymous_rows.allows(_address(request)))


def _refused(refusal: Refusal, request: Request) -> Response:
    if _worth_a_row(refusal, request):
        audit_refusal(refusal, request.url.path)
    error = refusal.error
    headers = {ERROR_CODE_HEADER: error.code}
    if refusal.name in ("bad_request", "too_large", "rate_limited"):
        # The rest of such a request may still be open; do not wait for it.
        headers["connection"] = "close"
    if refusal.retry_after:
        headers["retry-after"] = str(refusal.retry_after)
    body = {"error_id": error.code, "message": error.message}
    return JSONResponse(body, error.http_status, headers)


def _database_refusal(exc: psycopg2.Error) -> Refusal:
    logger.error("login issuer: database error %s", type(exc).__name__)
    return Refusal(
        "unavailable", "The login service cannot reach its database; try again"
    )


async def _guarded(
    request: Request, work: Callable[[], Awaitable[Response]]
) -> Response:
    """The answer of ``work``; every failure is a typed one."""
    route = request.url.path
    try:
        return await work()
    except Refusal as refusal:
        return await run_in_threadpool(_refused, refusal, request)
    except psycopg2.Error as exc:
        return await run_in_threadpool(_refused, _database_refusal(exc), request)
    except Exception as exc:  # noqa: BLE001 — named by its type: a message could quote a secret
        logger.error("login issuer: %s failed with %s", route, type(exc).__name__)
        return _refused(Refusal("failure", "The login service failed"), request)


def _post(path: str, names: tuple[str, ...], group: str, handler: Handler) -> Route:
    async def endpoint(request: Request) -> Response:
        async def work() -> Response:
            state, address = request.app.state, _address(request)
            state.limits[group].check(address)
            with state.open.one_more(address):
                fields = await _fields(request, names)
                answer = await run_in_threadpool(handler, state.issuer, fields)
            return JSONResponse(answer)

        return await _guarded(request, work)

    return Route(path, endpoint, methods=["POST"])


# ── the routes ──────────────────────────────────────────────────────────────


def _login_answer(login: Login) -> dict[str, Any]:
    return {
        "grant": login.grant,
        "username": login.username,
        "second_factor": login.second_factor,
        "expires_at": login.expires_at,
    }


def _site_token(issued: SiteToken) -> dict[str, Any]:
    return {
        "token": issued.token,
        "site": issued.site,
        "username": issued.username,
        "roles": issued.roles,
        "expires_at": issued.expires_at,
    }


def _keys(issuer: Issuer, fields: dict[str, str]) -> dict[str, Any]:
    names = ("fingerprint", "added_by", "added_at", "last_used_at")
    found = [asdict(key) for key in issuer.keys(fields["grant"])]
    return {"keys": [{name: key[name] for name in names} for key in found]}


#: Of the browser, between ``/console`` and ``/callback``. No page and no other
#: path of the login origin gets it.
CONSOLE_COOKIE = "__Secure-umrs-console-login"


def _cookie_rules(issuer: Issuer) -> dict[str, Any]:
    provider = issuer.config.provider
    path = urlsplit(provider.redirect_uri).path if provider else "/"
    # Lax: the browser comes back from the provider, another site.
    return {"path": path, "secure": True, "httponly": True, "samesite": "lax"}


async def _console(request: Request) -> Response:
    """The start of a login at a site's console, by the person's browser."""

    async def work() -> Response:
        # Apart from the logins: any page can make a browser ask for this.
        request.app.state.limits["consoles"].check(_address(request))
        issuer, query = request.app.state.issuer, request.query_params
        asked = [query.get(name, "") for name in ("site", "state", "code_challenge")]
        login, address = await run_in_threadpool(issuer.start_console, *asked)
        answer = RedirectResponse(address, 303)
        lifetime = issuer.config.lifetimes.login_sec
        rules = _cookie_rules(issuer)
        answer.set_cookie(CONSOLE_COOKIE, login.cookie, max_age=lifetime, **rules)
        return answer

    return await _guarded(request, work)


async def _console_callback(request: Request) -> Response:
    """The provider's answer to such a login: the browser goes back to the
    site's one address, with a code or with the word of the refusal."""
    issuer = request.app.state.issuer
    login = ConsoleLogin.from_cookie(request.cookies.get(CONSOLE_COOKIE, ""))
    site, answer = issuer.config.sites.get(login.site), _callback_answer(request)
    if site is None or not site.console_callback or answer["state"] != login.state:
        raise Refusal(
            "not_started", "This answer belongs to another login", detail="state"
        )
    outcome = await _console_outcome(request, login, answer)
    query = urlencode({**outcome, "state": login.site_state})
    back = RedirectResponse(f"{site.console_callback}?{query}", 303)
    back.delete_cookie(CONSOLE_COOKIE, **_cookie_rules(issuer))
    return back


async def _console_outcome(
    request: Request, login: ConsoleLogin, answer: dict[str, str]
) -> dict[str, str]:
    issuer = request.app.state.issuer
    try:
        if "error" in answer:
            message = "The identity provider refused the login"
            raise Refusal("provider_refused", message, detail=answer["error"])
        code = await run_in_threadpool(issuer.complete_console, login, **answer)
        return {"code": code}
    except (Refusal, psycopg2.Error) as exc:
        refusal = exc if isinstance(exc, Refusal) else _database_refusal(exc)
        await run_in_threadpool(_refused, refusal, request)  # its audit row
        return {"error": refusal.name}


async def _callback(request: Request) -> Response:
    """The provider's answer, passed on to the client on the person's own
    machine. Only the client that began the login can use it. ``iss`` is our
    configured address: a client that began at another service, which passed its
    login on to us, sees that and hands the code to nobody."""

    async def work() -> Response:
        request.app.state.limits["callbacks"].check(_address(request))
        if request.query_params.get("state", "").startswith(STATE_PREFIX):
            return await _console_callback(request)
        provider = request.app.state.issuer.config.provider
        if provider is None or not provider.client_callback:
            raise Refusal("method_off", "This issuer has no callback")
        answer = {**_callback_answer(request), "iss": provider.login_address}
        return RedirectResponse(f"{provider.client_callback}?{urlencode(answer)}", 303)

    return await _guarded(request, work)


def _callback_answer(request: Request) -> dict[str, str]:
    query = request.query_params
    state, code, error = (query.get(name, "") for name in ("state", "code", "error"))
    if not _STATE.fullmatch(state) or not (error or _CODE.fullmatch(code)):
        raise Refusal("bad_request", "This is not an answer of the identity provider")
    if error:
        known = error if _PROVIDER_ERROR.fullmatch(error) else "login_failed"
        return {"error": known, "state": state}
    return {"code": code, "state": state}


async def _info(request: Request) -> Response:
    """What a client needs to know before it logs in. Nothing here is secret."""
    config = request.app.state.issuer.config
    methods = {
        "provider": config.provider is not None,
        "old_token": bool(config.old_token_secret),
        "security_key": config.security_keys,
    }
    return JSONResponse(
        {
            "issuer": config.issuer,
            "login_methods": [name for name, on in methods.items() if on],
        }
    )


async def _health(_request: Request) -> Response:
    return JSONResponse({"status": "ok"})


_GRANT = ("grant",)
_ROUTES = [
    Route("/health", _health, methods=["GET"]),
    Route("/info", _info, methods=["GET"]),
    Route("/callback", _callback, methods=["GET"]),
    Route("/console", _console, methods=["GET"]),
    _post("/start", (), "logins", lambda issuer, _fields: issuer.start()),
    _post(
        "/complete",
        ("login", "state", "code"),
        "logins",
        lambda issuer, fields: _login_answer(issuer.complete(**fields)),
    ),
    _post(
        "/old-token",
        ("token",),
        "logins",
        lambda issuer, fields: _login_answer(issuer.accept_old_token(fields["token"])),
    ),
    _post(
        "/key-start",
        (),
        "logins",
        lambda issuer, _fields: issuer.start_key_login(),
    ),
    _post(
        "/key-complete",
        ("challenge", "signature"),
        "logins",
        lambda issuer, fields: _login_answer(issuer.complete_key_login(**fields)),
    ),
    _post(
        "/key-add-start",
        _GRANT,
        "logins",
        lambda issuer, fields: issuer.start_key_enrolment(fields["grant"]),
    ),
    _post(
        "/key-add",
        ("grant", "challenge", "signature"),
        "logins",
        lambda issuer, fields: {"fingerprint": issuer.add_key(*fields.values())},
    ),
    _post("/keys", _GRANT, "exchanges", _keys),
    _post(
        "/key-remove",
        ("grant", "fingerprint"),
        "exchanges",
        lambda issuer, fields: {"logins_ended": issuer.remove_key(*fields.values())},
    ),
    _post(
        "/site-token",
        ("grant", "site"),
        "exchanges",
        lambda issuer, fields: _site_token(issuer.exchange(*fields.values())),
    ),
    _post(
        "/console-token",
        ("site", "callback", "code", "verifier"),
        "redemptions",
        lambda issuer, fields: _site_token(issuer.redeem_code(**fields)),
    ),
    _post(
        "/sites",
        _GRANT,
        "exchanges",
        lambda issuer, fields: {"sites": issuer.sites(fields["grant"])},
    ),
    _post(
        "/logout",
        _GRANT,
        "exchanges",
        lambda issuer, fields: {"ended": issuer.logout(fields["grant"])},
    ),
]


# ── the app ─────────────────────────────────────────────────────────────────


class _FixedHeaders:
    """The same headers on every answer, a 404 included."""

    def __init__(self, app: Any) -> None:
        self._app = app
        self._raw = [
            (name.encode(), value.encode()) for name, value in _HEADERS.items()
        ]

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        async def with_headers(message: Any) -> None:
            if message["type"] == "http.response.start":
                message["headers"] = [*message.get("headers", ()), *self._raw]
            await send(message)

        await self._app(scope, receive, with_headers)


async def _sweep_forever(issuer: Issuer) -> None:
    while True:
        try:
            await run_in_threadpool(issuer.sweep)
        except Exception as exc:  # noqa: BLE001 — the next round tries again
            logger.error("login issuer: sweep failed with %s", type(exc).__name__)
        await asyncio.sleep(SWEEP_SEC)


@contextlib.asynccontextmanager
async def _lifespan(app: Starlette) -> AsyncIterator[None]:
    task = asyncio.create_task(_sweep_forever(app.state.issuer))
    try:
        yield
    finally:
        task.cancel()


def create_app(issuer: Issuer, clock: Callable[[], float] = time.time) -> Any:
    app = Starlette(routes=_ROUTES, lifespan=_lifespan)
    limits = issuer.config.limits
    app.state.issuer = issuer
    app.state.limits = {
        "logins": RateLimit(limits.logins_per_address, clock),
        "callbacks": RateLimit(limits.logins_per_address, clock),
        "consoles": RateLimit(limits.logins_per_address, clock),
        "exchanges": RateLimit(limits.exchanges_per_address, clock),
        "redemptions": RateLimit(limits.redemptions_per_address, clock),
    }
    app.state.open = OpenRequests(OPEN_PER_ADDRESS)
    app.state.anonymous_rows = RateLimit(ANONYMOUS_ROWS, clock)
    wrapped: Any = _FixedHeaders(app)
    if issuer.config.trusted_proxies:
        # The client's address from X-Forwarded-For, believed only from these.
        wrapped = ProxyHeadersMiddleware(
            wrapped, trusted_hosts=list(issuer.config.trusted_proxies)
        )
    return wrapped
