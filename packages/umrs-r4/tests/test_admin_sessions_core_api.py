"""The R4 admin-session router re-exports UMRS core's admin dependency."""

from umrs.api import admin_auth

from umrs_r4.api import admin_sessions


def test_admin_sessions_reexports_the_core_dependency():
    assert admin_sessions.require_session_admin is admin_auth.require_session_admin
