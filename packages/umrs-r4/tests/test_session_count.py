"""R4's session cap consumes the live-count implementation owned by core."""

from umrs.quotas import session_count

from umrs_r4.quotas import session_cap


def test_session_cap_uses_the_core_objects():
    assert session_cap.count_live_sessions is session_count.count_live_sessions
    assert session_cap.session_limits is session_count.session_limits
    assert session_cap.SESSION_JOB_TYPE == session_count.SESSION_JOB_TYPE == "frontend_session"
