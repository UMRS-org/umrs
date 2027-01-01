"""Token and rate quotas at the inference proxy (ADR-099 D-5).

Before the proxy unseals a provider key it asks ``QuotaEnforcer.check`` with
the call's lease. The lease owner's effective limits (ADR-099 D-3; cached
30 s per ``(venue, user, project)`` by the session-policy provider) decide:

- ``budget.tokens_per_day_user`` set and the user's ``infer_proxy`` tokens
  today at this venue >= it: ``quota.tokens_per_day_exceeded``, scope user;
- ``budget.tokens_per_day_project`` set and the project's >= it: the same
  code, scope project;
- ``budget.rpm_user`` set and the user's calls in the last 60 s >= it:
  ``quota.rpm_exceeded`` (an in-process sliding window per ``(venue, user)``;
  the bound is per proxy process, as for the per-session limiter).
- ``budget.usd_per_day_user`` set and the user's estimated ``infer_proxy``
  cost today at this venue >= it: ``quota.usd_per_day_exceeded``.
- ``budget.usd_per_day_project`` set and the project's >= it: the same code,
  scope project.

All five answer 429 with ``x-platform-error-code`` and ``Retry-After``.
"Today" is the calendar day in ``UMRS_QUOTA_DAY_TZ`` (default UTC). With no
limit set (the default) nothing is queried. A limit that is set but whose
usage cannot be read refuses as ``quota.unavailable`` (503): fail closed.
The limits come from the session-policy cache, which serves a key's last
good limits when a re-read fails; only a key it never read fails closed. The check runs before a call; a
call already in flight can end above the limit.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone, tzinfo
from typing import Any

from starlette.responses import JSONResponse

from umrs.billing.cost_model import compute_cost, load_pricing

logger = logging.getLogger(__name__)

ERROR_CODE_HEADER = "x-platform-error-code"
TOKENS_EXCEEDED = "quota.tokens_per_day_exceeded"
RPM_EXCEEDED = "quota.rpm_exceeded"
COST_EXCEEDED = "quota.usd_per_day_exceeded"
UNAVAILABLE = "quota.unavailable"

RPM_WINDOW_S = 60.0
UNAVAILABLE_RETRY_S = 30
_MAX_WINDOWS = 4096
_RATE_NAMES = (
    "prompt",
    "completion",
    "cached_read",
    "cached_write",
    "reasoning",
    "audio",
)

LimitsFn = Callable[[str, str, str], dict[str, Any]]


@dataclass(frozen=True)
class QuotaDenial:
    code: str  # quota.tokens_per_day_exceeded | quota.rpm_exceeded | quota.usd_per_day_exceeded | quota.unavailable
    status: int  # 429 | 503
    scope: str
    subject: str
    limit: int | float
    used: int | float
    window: str  # "day" | "minute"
    resets_at: str
    retry_after_s: int
    message: str

    def body(self) -> dict[str, Any]:
        return {
            "error": self.code,
            "message": self.message,
            "scope": self.scope,
            "subject": self.subject,
            "limit": self.limit,
            "used": self.used,
            "window": self.window,
            "resets_at": self.resets_at,
        }

    def to_response(self) -> JSONResponse:
        return JSONResponse(
            self.body(),
            status_code=self.status,
            headers={
                ERROR_CODE_HEADER: self.code,
                "Retry-After": str(self.retry_after_s),
            },
        )


@dataclass(frozen=True)
class _Caller:
    venue: str
    user: str
    project: str

    @classmethod
    def of(cls, lease: Any) -> _Caller:
        return cls(
            venue=str(getattr(lease, "venue", "") or ""),
            user=str(getattr(lease, "owner_id", "") or ""),
            project=str(getattr(lease, "project", "") or ""),
        )

    @property
    def where(self) -> str:
        return self.venue or "this site"


def _limit(value: Any) -> int | None:
    """A positive integer limit; only ``null`` or absent means no limit."""
    from umrs.session_policy import limit_value

    if value is None:
        return None
    limit = limit_value(value)
    if limit is None:
        raise ValueError("token and RPM quotas must be positive integers")
    return limit


def _usd_limit(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("USD quota must be a positive finite number")
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("USD quota must be a positive finite number")
    return value


def _iso(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def day_zone(name: str) -> tzinfo:
    """``UMRS_QUOTA_DAY_TZ`` as a tzinfo; unknown names fall back to UTC."""
    name = (name or "UTC").strip()
    if name.upper() == "UTC":
        return timezone.utc
    try:
        from zoneinfo import ZoneInfo

        return ZoneInfo(name)
    except Exception:  # noqa: BLE001 — a bad name must not stop the proxy
        logger.warning("UMRS_QUOTA_DAY_TZ=%r unknown; quota days are UTC", name)
        return timezone.utc


def day_window(now_ts: float, zone: tzinfo) -> tuple[datetime, datetime]:
    """(start, end) of the calendar day holding ``now_ts`` in ``zone``."""
    now = datetime.fromtimestamp(now_ts, tz=zone)
    start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    # Aware arithmetic is wall-clock: the next local midnight, DST included.
    return start, start + timedelta(days=1)


_SUBJECT_COLUMNS = {"user": "user_id", "project": "project_id"}


def sum_tokens(
    pool: Any,
    *,
    venue: str,
    scope: str,
    subject: str,
    since: datetime,
    until: datetime | None = None,
) -> int:
    """``infer_proxy`` tokens of one user or project at ``venue`` since ``since``."""
    if pool is None:
        raise RuntimeError("usage ledger unavailable: no database pool")
    column = _SUBJECT_COLUMNS[scope]
    sql = (
        "SELECT COALESCE(SUM(total_tokens), 0) FROM llm_usage_log"
        f" WHERE origin = 'infer_proxy' AND venue = %s AND {column} = %s"
        " AND event_time >= %s"
    )
    params: tuple[Any, ...] = (venue, subject, since)
    if until is not None:
        sql += " AND event_time < %s"
        params += (until,)
    conn = pool.getconn()
    try:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            row = cur.fetchone()
        conn.commit()
    finally:
        pool.putconn(conn)
    value = row[0] if row else None
    if value is None:
        return 0
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("token usage aggregate must be a non-negative integer or NULL")
    return value


def _valid_rates(rates: Any) -> bool:
    for name in _RATE_NAMES:
        value = getattr(rates, name, None)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False
        if not math.isfinite(value) or value < 0:
            return False
    return True


def _row_tokens(row: Any) -> tuple[int, ...]:
    return tuple(int(value or 0) for value in row[1:7])


def _row_cost(row: Any, pricing: Any) -> float:
    model = str(row[0] or "")
    rates = pricing.overrides.get(model)
    if rates is None:
        raise ValueError(f"no explicit pricing for model {model!r}")
    tokens = _row_tokens(row)
    if not _valid_rates(rates) or any(value < 0 for value in tokens):
        raise ValueError(f"invalid pricing or token usage for model {model!r}")
    cost = compute_cost(
        prompt_tokens=tokens[0],
        completion_tokens=tokens[1],
        cached_read_tokens=tokens[2],
        cached_write_tokens=tokens[3],
        reasoning_tokens=tokens[4],
        audio_tokens=tokens[5],
        rates=rates,
    )["total_cost"]
    if not math.isfinite(cost) or cost < 0:
        raise ValueError(f"invalid estimated cost for model {model!r}")
    return cost


def sum_cost(
    pool: Any,
    pricing: Any,
    *,
    venue: str,
    scope: str = "user",
    subject: str,
    since: datetime,
    until: datetime | None = None,
) -> float:
    """Estimate one user's or project's venue/day cost from usage rows.

    Only an explicit model price is enforceable: the informational pricing
    fallback must not turn an unknown model into a zero-cost request. Invalid
    rates and token totals likewise fail closed.
    """
    column = _SUBJECT_COLUMNS[scope]
    sql = (
        "SELECT model, COALESCE(SUM(prompt_tokens), 0),"
        " COALESCE(SUM(completion_tokens), 0),"
        " COALESCE(SUM(cached_read_tokens), 0),"
        " COALESCE(SUM(cached_write_tokens), 0),"
        " COALESCE(SUM(reasoning_tokens), 0),"
        " COALESCE(SUM(audio_tokens), 0) FROM llm_usage_log"
        f" WHERE origin = 'infer_proxy' AND venue = %s AND {column} = %s"
        " AND event_time >= %s"
    )
    params: tuple[Any, ...] = (venue, subject, since)
    if until is not None:
        sql += " AND event_time < %s"
        params += (until,)
    sql += " GROUP BY model"
    conn = pool.getconn()
    try:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            rows = list(cur.fetchall())
        conn.commit()
    finally:
        pool.putconn(conn)

    total = sum(_row_cost(row, pricing) for row in rows)
    if not math.isfinite(total) or total < 0:
        raise ValueError("invalid total estimated cost")
    return total


def policy_limits(
    pool: Any, *, venue: str, user_id: str, project_id: str = ""
) -> dict[str, Any]:
    """Effective limits from the session policy (lane P's resolver)."""
    from umrs.session_policy.store import PolicyRuleStore, effective_limits_for

    return effective_limits_for(
        PolicyRuleStore(pool), venue=venue, user_id=user_id, project_id=project_id
    )


class QuotaEnforcer:
    """The proxy's per-call quota check (one instance per proxy process)."""

    def __init__(
        self,
        pool: Any,
        limits_fn: LimitsFn,
        *,
        day_tz: str = "UTC",
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._pool = pool
        self._limits_fn = limits_fn
        self._zone = day_zone(day_tz)
        self._clock = clock
        self._windows: dict[tuple[str, str], deque[float]] = {}
        self._lock = threading.Lock()

    # ── the check ─────────────────────────────────────────────────────

    def check(self, lease: Any) -> QuotaDenial | None:
        caller = _Caller.of(lease)
        try:
            limits = self._limits_fn(caller.venue, caller.user, caller.project)
        except Exception as exc:  # noqa: BLE001 — fail closed, named
            logger.warning("quota limits unreadable for %s: %s", caller.user, exc)
            return self._unavailable(caller, "session policy unreadable")
        budget = (limits or {}).get("budget") or {}
        try:
            rpm_limit = _limit(budget.get("rpm_user"))
            denial = self._token_denial(caller, budget)
        except (TypeError, ValueError) as exc:
            logger.warning("quota limit malformed for %s: %s", caller.user, exc)
            return self._unavailable(caller, "session policy malformed")
        if denial is None:
            denial = self._cost_denial(caller, budget.get("usd_per_day_user"))
        if denial is None:
            denial = self._cost_denial(
                caller, budget.get("usd_per_day_project"), scope="project"
            )
        if denial is None:
            denial = self._rpm_denial(caller, rpm_limit)
        return denial

    def _token_denial(
        self, caller: _Caller, budget: dict[str, Any]
    ) -> QuotaDenial | None:
        for scope, subject in (("user", caller.user), ("project", caller.project)):
            limit = _limit(budget.get(f"tokens_per_day_{scope}"))
            if limit is None or not subject:
                continue
            try:
                used = self.tokens_today(
                    venue=caller.venue, scope=scope, subject=subject
                )
            except Exception as exc:  # noqa: BLE001 — fail closed, named
                logger.warning(
                    "token usage unreadable for %s %s: %s", scope, subject, exc
                )
                return self._unavailable(caller, "token usage unreadable")
            if used >= limit:
                return self._tokens_exceeded(caller, scope, subject, limit, used)
        return None

    def tokens_today(self, *, venue: str, scope: str, subject: str) -> int:
        start, end = day_window(self._clock(), self._zone)
        return sum_tokens(
            self._pool,
            venue=venue,
            scope=scope,
            subject=subject,
            since=start,
            until=end,
        )

    def _cost_denial(
        self, caller: _Caller, raw_limit: Any, *, scope: str = "user"
    ) -> QuotaDenial | None:
        subject = caller.project if scope == "project" else caller.user
        if raw_limit is None or (scope == "project" and not subject):
            return None
        start, end = day_window(self._clock(), self._zone)
        try:
            limit = _usd_limit(raw_limit)
            used = sum_cost(
                self._pool,
                load_pricing(),
                venue=caller.venue,
                scope=scope,
                subject=subject,
                since=start,
                until=end,
            )
        except Exception as exc:  # noqa: BLE001 — usage or pricing: fail closed
            logger.warning("quota cost check failed for %s: %s", subject, exc)
            return self._unavailable(caller, "daily usage or model pricing unavailable")
        if used < limit:
            return None
        resets_at = _iso(end)
        return QuotaDenial(
            code=COST_EXCEEDED,
            status=429,
            scope=scope,
            subject=subject,
            limit=limit,
            used=used,
            window="day",
            resets_at=resets_at,
            retry_after_s=max(1, math.ceil(end.timestamp() - self._clock())),
            message=(
                f"daily estimated cost limit reached for {scope} {subject} at "
                f"{caller.where}: ${used:.6f} of ${limit:.6f} USD; resets {resets_at}"
            ),
        )

    def _rpm_denial(self, caller: _Caller, limit: int | None) -> QuotaDenial | None:
        if limit is None:
            return None
        now = self._clock()
        with self._lock:
            window = self._window(caller, now)
            if window is None:
                return self._unavailable(caller, "RPM window table full")
            used = len(window)
            if used < limit:
                window.append(now)
                return None
            oldest = window[0] if window else now
        retry = max(1, math.ceil(oldest + RPM_WINDOW_S - now))
        return self._rpm_exceeded(caller, limit, used, retry, now)

    def _window(self, caller: _Caller, now: float) -> deque[float] | None:
        key = (caller.venue, caller.user)
        window = self._windows.get(key)
        if window is None:
            if len(self._windows) >= _MAX_WINDOWS:
                self._prune(now)
            if len(self._windows) >= _MAX_WINDOWS:
                return None
            window = self._windows[key] = deque()
        while window and window[0] <= now - RPM_WINDOW_S:
            window.popleft()
        return window

    def _prune(self, now: float) -> None:
        for key, window in list(self._windows.items()):
            if not window or window[-1] <= now - RPM_WINDOW_S:
                del self._windows[key]

    # ── the denials ───────────────────────────────────────────────────

    def _tokens_exceeded(
        self, caller: _Caller, scope: str, subject: str, limit: int, used: int
    ) -> QuotaDenial:
        _start, end = day_window(self._clock(), self._zone)
        resets_at = _iso(end)
        return QuotaDenial(
            code=TOKENS_EXCEEDED,
            status=429,
            scope=scope,
            subject=subject,
            limit=limit,
            used=used,
            window="day",
            resets_at=resets_at,
            retry_after_s=max(1, math.ceil(end.timestamp() - self._clock())),
            message=(
                f"daily token limit reached for {scope} {subject} at {caller.where}: "
                f"{used} of {limit} tokens; resets {resets_at}"
            ),
        )

    def _rpm_exceeded(
        self, caller: _Caller, limit: int, used: int, retry: int, now: float
    ) -> QuotaDenial:
        resets_at = _iso(datetime.fromtimestamp(now + retry, tz=timezone.utc))
        return QuotaDenial(
            code=RPM_EXCEEDED,
            status=429,
            scope="user",
            subject=caller.user,
            limit=limit,
            used=used,
            window="minute",
            resets_at=resets_at,
            retry_after_s=retry,
            message=(
                f"request rate limit reached for user {caller.user} at "
                f"{caller.where}: {used} of {limit} requests per minute; "
                f"retry in {retry}s"
            ),
        )

    def _unavailable(self, caller: _Caller, why: str) -> QuotaDenial:
        return QuotaDenial(
            code=UNAVAILABLE,
            status=503,
            scope="user",
            subject=caller.user,
            limit=0,
            used=0,
            window="day",
            resets_at="",
            retry_after_s=UNAVAILABLE_RETRY_S,
            message=(
                f"quota check unavailable for user {caller.user} at {caller.where}: "
                f"{why}; refused while a limit may apply"
            ),
        )


__all__ = [
    "COST_EXCEEDED",
    "ERROR_CODE_HEADER",
    "RPM_EXCEEDED",
    "TOKENS_EXCEEDED",
    "UNAVAILABLE",
    "LimitsFn",
    "QuotaDenial",
    "QuotaEnforcer",
    "day_window",
    "day_zone",
    "policy_limits",
    "sum_cost",
    "sum_tokens",
]
