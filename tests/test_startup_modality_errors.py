"""At startup a modality error stops the server, unless explicitly allowed."""

from __future__ import annotations

import pytest

server_umrs = pytest.importorskip("server_umrs")

USERS = [{"username": "ok"}, {"username": "broken"}, {"username": "never"}]


class _FakeMQ:
    closed = False

    def close(self):
        self.closed = True


@pytest.fixture
def configured(monkeypatch):
    """Replace configure_user: user 'broken' reports two modality errors."""
    seen = []

    def fake_configure_user(user, _server_cfg, modality_errors=None):
        seen.append(user["username"])
        if user["username"] == "broken":
            for modality in ("text", "text file"):
                modality_errors.append(
                    {"xp_name": "xp", "modality": modality, "error": "no spaCy model"}
                )

    monkeypatch.setattr(server_umrs, "configure_user", fake_configure_user)
    return seen


def test_stops_at_first_user_with_errors(configured):
    mq = _FakeMQ()
    with pytest.raises(SystemExit) as exc:
        server_umrs._configure_users_or_exit(USERS, None, mq, False)
    assert configured == ["ok", "broken"]
    assert mq.closed
    message = str(exc.value.code)  # a string code means exit status 1
    assert "2 modality error(s) for user 'broken'" in message
    assert "modality 'text': no spaCy model" in message
    assert "modality 'text file': no spaCy model" in message


def test_flag_keeps_the_tolerant_startup(configured):
    mq = _FakeMQ()
    server_umrs._configure_users_or_exit(USERS, None, mq, True)
    assert configured == ["ok", "broken", "never"]
    assert not mq.closed


def test_no_error_configures_everyone(configured):
    mq = _FakeMQ()
    users = [USERS[0], USERS[2]]
    server_umrs._configure_users_or_exit(users, None, mq, False)
    assert configured == ["ok", "never"]
    assert not mq.closed
