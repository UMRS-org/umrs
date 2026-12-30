"""Regression tests for the scheduler's five-field cron predicate."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from umrs.scheduler import ScheduleSpec, ScheduleStore, cron_matches

_SUNDAY = datetime(2026, 8, 2, tzinfo=timezone.utc)
_MONDAY = datetime(2026, 8, 3, tzinfo=timezone.utc)
_TUESDAY = datetime(2026, 8, 4, tzinfo=timezone.utc)
_WEDNESDAY = datetime(2026, 8, 5, tzinfo=timezone.utc)


@pytest.mark.parametrize(
    ("expression", "when", "expected"),
    [
        ("0 0 * * 0", _SUNDAY, True),
        ("0 0 * * 0", _MONDAY, False),
        ("0 0 * * 1", _MONDAY, True),
        ("0 0 * * 1", _SUNDAY, False),
        # With both fields restricted, either day field can match.
        ("0 0 2 * 1", _SUNDAY, True),
        ("0 0 2 * 1", _MONDAY, True),
        ("0 0 2 * 1", _TUESDAY, False),
        # A wildcard in one day field leaves the other field in control.
        ("0 0 2 * *", _SUNDAY, True),
        ("0 0 2 * *", _MONDAY, False),
        ("0 0 * * 1", _MONDAY, True),
        ("0 0 * * 1", _SUNDAY, False),
    ],
)
def test_cron_matches_standard_weekdays_and_day_or_semantics(expression, when, expected):
    assert cron_matches(expression, when) is expected


@pytest.mark.parametrize(
    ("expression", "when", "expected"),
    [
        ("0 0 * * *", _SUNDAY, True),
        ("0 0 * * 1-5", _MONDAY, True),
        ("0 0 * * 1-5", _SUNDAY, False),
        ("0 0 * * 1,3,5", _WEDNESDAY, True),
        ("0 0 * * 1,3,5", _TUESDAY, False),
        ("0 0 * * */2", _SUNDAY, True),
        ("0 0 * * */2", _MONDAY, False),
        ("0 0 1-3 * *", _SUNDAY, True),
        ("0 0 1-3 * *", _TUESDAY, False),
        ("0 0 1,3,5 * *", _MONDAY, True),
        ("0 0 1,3,5 * *", _SUNDAY, False),
        ("*/15 0 * * *", _SUNDAY.replace(minute=30), True),
        ("*/15 0 * * *", _SUNDAY.replace(minute=10), False),
        ("0 0 * 8 *", _SUNDAY, True),
        ("0 0 * 9 *", _SUNDAY, False),
    ],
)
def test_cron_matches_wildcard_range_list_and_step_regressions(expression, when, expected):
    assert cron_matches(expression, when) is expected


@pytest.mark.parametrize(
    "expression",
    ["0 0 * *", "0 0 * * 7", "0 0 2 * 7", "0 0 32 * 0", "0 0 * * nope", "0 0 */0 * *"],
)
def test_invalid_cron_expressions_do_not_match(expression):
    assert not cron_matches(expression, _SUNDAY)


def test_schedule_store_evaluates_cron_in_schedule_timezone():
    store = ScheduleStore()
    tokyo_schedule = ScheduleSpec(
        name="tokyo-monday-midnight",
        cron_expr="0 0,15 * * 1",
        timezone_name="Asia/Tokyo",
    )
    invalid_schedule = ScheduleSpec(
        name="invalid-timezone",
        cron_expr="* * * * *",
        timezone_name="Not/AZone",
    )
    for schedule in (tokyo_schedule, invalid_schedule):
        store.add(schedule)

    # Sunday 15:00 UTC is Monday 00:00 in Tokyo. The UTC wall time is Sunday,
    # so it does not match the Monday cron even though its hour is allowed.
    instant = _SUNDAY.replace(hour=15)
    equivalent_instant = instant.astimezone(timezone(timedelta(hours=-4)))
    assert store.get_due(instant) == [tokyo_schedule]

    store.mark_run(tokyo_schedule.schedule_id, instant)
    assert store.get_due(equivalent_instant.replace(second=30)) == []
    # UTC Monday 15:00 matches the UTC cron fields, but is Tuesday 00:00 in
    # Tokyo, so the local Monday restriction excludes it.
    assert store.get_due(_MONDAY.replace(hour=15)) == []

    utc_store = ScheduleStore()
    utc_schedule = ScheduleSpec(name="utc-sunday-afternoon", cron_expr="0 15 * * 0")
    utc_store.add(utc_schedule)
    assert utc_store.get_due(instant) == [utc_schedule]
    assert utc_store.get_due(equivalent_instant) == [utc_schedule]
