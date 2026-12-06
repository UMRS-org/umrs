"""Core session-provider re-registration after expiry, revocation or restart.

The R4 client's resume and reconnect tests live in the parent R4 suite.
These tests exercise only ``SessionCredentialsProvider`` in UMRS core.
"""

from __future__ import annotations

from unittest.mock import patch


class TestServerSideReRegistration:
    """After the server sweeps an expired session, a new registration works."""

    def test_sweep_then_reregister(self):
        """Provider accepts a new key after the old one was swept."""
        from umrs.core.session_curve_provider import SessionCredentialsProvider

        provider = SessionCredentialsProvider(max_ttl_seconds=86400)

        old_key = "A" * 40
        with patch("umrs.core.session_curve_provider.time") as mt:
            mt.time.return_value = 1000.0
            provider.register(old_key, user_id="alice", ttl_seconds=60)

        with patch("umrs.core.session_curve_provider.time") as mt:
            mt.time.return_value = 2000.0
            provider.cleanup_expired()
            assert provider.callback("*", old_key.encode()) is False

        new_key = "B" * 40
        provider.register(new_key, user_id="alice", ttl_seconds=3600)
        assert provider.callback("*", new_key.encode()) is True

    def test_reregister_same_user_different_key(self):
        """A user can register a new key after their old one expired."""
        from umrs.core.session_curve_provider import SessionCredentialsProvider

        provider = SessionCredentialsProvider(max_ttl_seconds=86400)

        key1 = "C" * 40
        entry1 = provider.register(key1, user_id="bob", ttl_seconds=3600)
        provider.revoke(entry1.session_id)
        assert provider.callback("*", key1.encode()) is False

        key2 = "D" * 40
        provider.register(key2, user_id="bob", ttl_seconds=3600)
        assert provider.callback("*", key2.encode()) is True
        assert provider.callback("*", key1.encode()) is False

    def test_server_restart_loses_sessions(self):
        """After server restart (new provider instance), old keys are rejected
        but new registrations work."""
        from umrs.core.session_curve_provider import SessionCredentialsProvider

        provider1 = SessionCredentialsProvider()
        key = "E" * 40
        provider1.register(key, user_id="carol", ttl_seconds=3600)
        assert provider1.callback("*", key.encode()) is True

        provider2 = SessionCredentialsProvider()
        assert provider2.callback("*", key.encode()) is False

        new_key = "F" * 40
        provider2.register(new_key, user_id="carol", ttl_seconds=3600)
        assert provider2.callback("*", new_key.encode()) is True
