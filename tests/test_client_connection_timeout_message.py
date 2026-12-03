"""The client's failed startup readiness check says where it tried to connect.

UMRS-org/umrs#170: both exits (the general startup path and ``experience``)
printed only "Server connection timeout — cannot continue!". They now share
one message with the profile, host:port, per-attempt timeout, tunnel mode,
ZMQ auth type and what the CURVE session refresh did, plus ``umrs ping`` /
``umrs info`` as hints. Hermetic: the queue and the refresh are fakes.
"""

from __future__ import annotations

import types

import client_umrs
import pytest

SECRETS = {
    "UMRS_JWT_TOKEN": "SENTINEL-jwt-must-not-leak",
    "UMRS_API_KEY": "SENTINEL-api-key-must-not-leak",
    "UMRS_ADMIN_TOKEN": "SENTINEL-admin-token-must-not-leak",
    "UMRS_ZMQ_CURVE_SERVER_PUBLIC_KEY": "SENTINEL-curve-server-public",
    "UMRS_ZMQ_CURVE_CLIENT_SECRET_KEY": "SENTINEL-curve-client-secret",
    "UMRS_ZMQ_CURVE_CLIENT_PUBLIC_KEY": "SENTINEL-curve-client-public",
    "UMRS_ZMQ_SESSION_ID": "SENTINEL-session-id",
}


def _connection(**overrides):
    fields = {
        "profile_name": "site-a",
        "server_host": "umrs.example.org",
        "control_port": 5555,
        "tunnel_mode": False,
        "health_check_timeout_ms": 5000,
        "zmq_auth_type": "session",
        "gateway_url": "https://gw.example.org/SENTINEL-gateway-path",
        "token": "SENTINEL-profile-token",
    }
    fields.update(overrides)
    return types.SimpleNamespace(**fields)


class _Queue:
    """A control queue whose readiness answers come from a script."""

    def __init__(self, answers, opened):
        self._answers = answers
        self.closed = False
        opened.append(self)

    def is_server_ready(self, timeout_ms):
        self.timeout_ms = timeout_ms
        return self._answers.pop(0)

    def close(self):
        self.closed = True


@pytest.fixture
def startup(monkeypatch):
    """Fake queue factory and refresh; returns a runner for the readiness check."""
    for name, value in SECRETS.items():
        monkeypatch.setenv(name, value)

    def run(connection, *, answers, refresh_result, exit_without_refresh):
        opened: list[_Queue] = []
        refreshes: list[object] = []
        answers = list(answers)

        def _refresh(conn):
            refreshes.append(conn)
            return refresh_result

        monkeypatch.setattr(
            client_umrs, "_open_control_queue", lambda _conn: _Queue(answers, opened)
        )
        monkeypatch.setattr(client_umrs, "_force_refresh_curve_session", _refresh)
        first = client_umrs._open_control_queue(connection)
        outcome = types.SimpleNamespace(opened=opened, refreshes=refreshes, first=first)
        try:
            outcome.queue = client_umrs._ready_control_queue_or_exit(
                connection, first, exit_without_refresh=exit_without_refresh
            )
            outcome.message = None
        except SystemExit as exit_info:
            outcome.queue = None
            outcome.message = exit_info.code
        return outcome

    return run


def _message(**kwargs):
    connection = kwargs.pop("connection", None) or _connection()
    return client_umrs._format_server_connection_timeout(connection, **kwargs)


class TestMessage:
    def test_names_the_target_and_how_it_was_reached(self):
        text = _message(curve_refresh_attempted=False, curve_refresh_succeeded=False)
        assert text.splitlines()[0].endswith("Server connection timeout — cannot continue!")
        assert "profile=site-a" in text
        assert "server=umrs.example.org:5555" in text
        assert "timeout=5000 ms/attempt" in text
        assert "tunnel=off" in text
        assert "zmq_auth=session" in text

    def test_hints_are_not_a_diagnosis(self):
        text = _message(curve_refresh_attempted=False, curve_refresh_succeeded=False)
        assert "A timeout alone does not identify the cause" in text
        assert "umrs ping" in text
        assert "umrs info" in text

    @pytest.mark.parametrize(
        ("attempted", "succeeded", "expected"),
        [
            (False, False, "CURVE session refresh: not applicable"),
            (True, False, "CURVE session refresh: attempted, but no fresh session"),
            (True, True, "fresh session established; the readiness retry still timed out"),
        ],
    )
    def test_refresh_state(self, attempted, succeeded, expected):
        text = _message(
            curve_refresh_attempted=attempted, curve_refresh_succeeded=succeeded
        )
        assert expected in text

    def test_no_profile_and_tunnel_mode(self):
        connection = _connection(profile_name=None, tunnel_mode=True, zmq_auth_type=None)
        text = _message(
            connection=connection,
            curve_refresh_attempted=False,
            curve_refresh_succeeded=False,
        )
        assert "profile=(none)" in text
        assert "tunnel=on" in text

    def test_auth_type_falls_back_to_the_environment(self, monkeypatch):
        connection = _connection(zmq_auth_type=None)
        monkeypatch.setenv("UMRS_ZMQ_AUTH_TYPE", " Curve ")
        assert client_umrs._effective_zmq_auth_type(connection) == "curve"
        monkeypatch.delenv("UMRS_ZMQ_AUTH_TYPE")
        assert client_umrs._effective_zmq_auth_type(connection) == "none"

    def test_unknown_auth_value_is_not_echoed(self, monkeypatch):
        monkeypatch.setenv("UMRS_ZMQ_AUTH_TYPE", "SENTINEL-pasted-key")
        text = _message(
            connection=_connection(zmq_auth_type=None),
            curve_refresh_attempted=False,
            curve_refresh_succeeded=False,
        )
        assert "zmq_auth=unrecognised" in text
        assert "SENTINEL" not in text


class TestGeneralPath:
    """``exit_without_refresh=True``: every command but ``experience``."""

    def test_ready_server_keeps_the_queue_and_skips_the_refresh(self, startup):
        outcome = startup(
            _connection(), answers=[True], refresh_result=True, exit_without_refresh=True
        )
        assert outcome.queue is outcome.first
        assert outcome.refreshes == []

    def test_non_session_auth_exits_with_refresh_not_applicable(self, startup):
        connection = _connection(zmq_auth_type="none")
        outcome = startup(
            connection, answers=[False], refresh_result=False, exit_without_refresh=True
        )
        assert "CURVE session refresh: not applicable" in outcome.message
        assert "zmq_auth=none" in outcome.message
        assert len(outcome.opened) == 1

    def test_failed_refresh_exits_without_a_retry(self, startup):
        outcome = startup(
            _connection(), answers=[False], refresh_result=False, exit_without_refresh=True
        )
        assert "attempted, but no fresh session was established" in outcome.message
        assert len(outcome.opened) == 1

    def test_refresh_then_ready_returns_the_new_queue(self, startup):
        outcome = startup(
            _connection(),
            answers=[False, True],
            refresh_result=True,
            exit_without_refresh=True,
        )
        assert outcome.message is None
        assert outcome.queue is outcome.opened[1]
        assert outcome.first.closed

    def test_refresh_then_second_timeout_exits(self, startup):
        outcome = startup(
            _connection(),
            answers=[False, False],
            refresh_result=True,
            exit_without_refresh=True,
        )
        assert "fresh session established" in outcome.message
        assert [q.timeout_ms for q in outcome.opened] == [5000, 5000]


class TestExperiencePath:
    """``exit_without_refresh=False``: unchanged control flow, same message."""

    def test_goes_on_when_no_fresh_session_could_be_had(self, startup):
        outcome = startup(
            _connection(), answers=[False], refresh_result=False, exit_without_refresh=False
        )
        assert outcome.message is None
        assert outcome.queue is outcome.first

    def test_refresh_then_second_timeout_exits(self, startup):
        outcome = startup(
            _connection(),
            answers=[False, False],
            refresh_result=True,
            exit_without_refresh=False,
        )
        assert "fresh session established" in outcome.message


def test_both_paths_exit_with_the_same_message_and_no_secret(startup):
    messages = [
        startup(
            _connection(),
            answers=[False, False],
            refresh_result=True,
            exit_without_refresh=exit_without_refresh,
        ).message
        for exit_without_refresh in (True, False)
    ]
    assert messages[0] == messages[1]
    for expected in (
        "profile=site-a",
        "server=umrs.example.org:5555",
        "timeout=5000 ms/attempt",
        "tunnel=off",
        "zmq_auth=session",
        "umrs ping",
        "umrs info",
    ):
        assert expected in messages[0]
    assert "SENTINEL" not in messages[0]


def test_main_uses_the_shared_check_at_both_exits():
    """Neither startup path keeps a private copy of the old one-line message."""
    import inspect

    source = inspect.getsource(client_umrs.main)
    assert source.count("_ready_control_queue_or_exit(") == 2
    assert "Server connection timeout" not in source
