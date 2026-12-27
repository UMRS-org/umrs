"""Regression tests for the scheduler's five-field cron predicate."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from umrs.scheduler import cron_matches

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
