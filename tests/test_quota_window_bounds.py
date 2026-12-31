"""Bounds for the inference proxy's in-process RPM window table."""

from umrs.quotas.enforcer import (
    _MAX_WINDOWS,
    RPM_EXCEEDED,
    UNAVAILABLE,
    QuotaEnforcer,
    _Caller,
)


def test_rpm_window_table_has_a_hard_capacity_without_dropping_live_history():
    now = 1_000.0
    enforcer = QuotaEnforcer(None, lambda *_args: {}, clock=lambda: now)
    callers = [_Caller("venue", f"user-{index}", "project") for index in range(_MAX_WINDOWS)]

    for caller in callers:
        assert enforcer._rpm_denial(caller, 1) is None

    live_windows = enforcer._windows.copy()
    new_caller = _Caller("venue", "new-user", "project")
    denial = enforcer._rpm_denial(new_caller, 1)

    assert denial is not None
    assert (denial.code, len(enforcer._windows), enforcer._windows) == (
        UNAVAILABLE,
        _MAX_WINDOWS,
        live_windows,
    )

    existing_denial = enforcer._rpm_denial(callers[0], 1)
    assert existing_denial is not None
    assert (existing_denial.code, len(enforcer._windows)) == (RPM_EXCEEDED, _MAX_WINDOWS)
