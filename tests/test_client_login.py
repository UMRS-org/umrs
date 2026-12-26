from __future__ import annotations

import base64
import json
from pathlib import Path
from types import SimpleNamespace

import client_umrs
import pytest
from umrs.shared.connection_profiles import (
    get_current_profile_name,
    get_profile_path,
    load_connection_profile,
)


def _jwt(claims: object) -> str:
    payload = (
        base64.urlsafe_b64encode(json.dumps(claims).encode("utf-8")).decode("ascii").rstrip("=")
    )
    return f"header.{payload}.signature"


def _args(token: str, **overrides) -> SimpleNamespace:
    values = {
        "jwt": token,
        "api_key": None,
        "host": "127.0.0.1",
        "port": 5555,
        "gateway_url": None,
        "mode": "direct",
        "username": None,
        "profile_name": None,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


@pytest.fixture
def login_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    config = tmp_path / "umrs"
    monkeypatch.setenv("UMRS_CONFIG", str(config))
    monkeypatch.setattr(client_umrs, "_ensure_user_config_after_login", lambda *_: 0)
    monkeypatch.setattr("umrs.client.login._advertised_services", lambda *_: {})
    return config


def _forbid_prompts_and_zmq(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("builtins.input", lambda *_: pytest.fail("login unexpectedly prompted"))
    monkeypatch.setattr(
        client_umrs,
        "MessageQueue",
        lambda *_args, **_kwargs: pytest.fail("login unexpectedly used ZMQ"),
    )


@pytest.mark.parametrize("interactive", [False, True])
def test_login_uses_jwt_gateway_and_profile_without_prompt(
    login_home: Path,
    monkeypatch: pytest.MonkeyPatch,
    interactive: bool,
) -> None:
    token = _jwt(
        {
            "sub": "scientist",
            "gateway_url": "https://gateway.example/rccs/",
            "profile": "rccs-cloud",
        }
    )
    calls = []
    monkeypatch.setattr(
        client_umrs.sys,
        "stdin",
        SimpleNamespace(isatty=lambda: interactive),
    )
    _forbid_prompts_and_zmq(monkeypatch)
    monkeypatch.setattr(
        client_umrs,
        "_http_ping",
        lambda url, key: calls.append((url, key)) or {"server_ready": True},
    )

    assert client_umrs._handle_login(_args(token)) == 0

    assert calls == [("https://gateway.example/rccs/", token)]
    profile = load_connection_profile("rccs-cloud")
    assert profile.mode == "direct"
    assert profile.gateway_url == "https://gateway.example/rccs"
    assert profile.server_host == "127.0.0.1"
    assert profile.username == "scientist"
    assert get_current_profile_name() == "rccs-cloud"
    assert get_profile_path("rccs-cloud").with_suffix(".token").read_text().strip() == token


def test_login_output_excludes_token_derived_identity_and_locations(
    login_home: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    token = _jwt(
        {
            "sub": "scientist",
            "email": "scientist@example.com",
            "gateway_url": "https://gateway.example/rccs",
            "profile": "rccs-cloud",
        }
    )
    monkeypatch.setattr(client_umrs.sys, "stdin", SimpleNamespace(isatty=lambda: False))
    _forbid_prompts_and_zmq(monkeypatch)
    monkeypatch.setattr(client_umrs, "_http_ping", lambda *_: {"server_ready": True})

    assert client_umrs._handle_login(_args(token)) == 0

    output = capsys.readouterr().out
    assert "scientist" not in output
    assert "rccs-cloud" not in output
    assert "gateway.example" not in output
    assert token not in output
    assert ".token" not in output
    assert "User config" not in output


def test_explicit_login_values_override_jwt_hints(
    login_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    token = _jwt(
        {
            "sub": "claim-user",
            "gateway_url": "https://claim.example/gw",
            "profile": "claim-profile",
        }
    )
    monkeypatch.setattr(client_umrs.sys, "stdin", SimpleNamespace(isatty=lambda: False))
    _forbid_prompts_and_zmq(monkeypatch)
    monkeypatch.setattr(client_umrs, "_http_ping", lambda *_: {"server_ready": True})

    args = _args(
        token,
        gateway_url="https://flag.example/gw",
        profile_name="flag-profile",
        username="flag-user",
    )
    assert client_umrs._handle_login(args) == 0

    profile = load_connection_profile("flag-profile")
    assert profile.gateway_url == "https://flag.example/gw"
    assert profile.username == "flag-user"
    assert not get_profile_path("claim-profile").exists()


def test_opaque_onboarding_token_supports_explicit_gateway(
    login_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(client_umrs.sys, "stdin", SimpleNamespace(isatty=lambda: False))
    _forbid_prompts_and_zmq(monkeypatch)
    monkeypatch.setattr(client_umrs, "_http_ping", lambda *_: {"server_ready": True})

    args = _args(
        "opaque-onboarding-token",
        gateway_url="https://gateway.example/rccs",
        profile_name="onboarding",
        username="scientist",
    )
    assert client_umrs._handle_login(args) == 0
    assert load_connection_profile("onboarding").mode == "direct"


def test_noninteractive_login_without_username_fails_before_writing_profile(
    login_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    token = _jwt({"gateway_url": "https://gateway.example/rccs"})
    monkeypatch.setattr(client_umrs.sys, "stdin", SimpleNamespace(isatty=lambda: False))
    _forbid_prompts_and_zmq(monkeypatch)

    assert client_umrs._handle_login(_args(token)) == 1
    assert not get_profile_path("127.0.0.1-gateway").exists()


def test_noninteractive_existing_user_config_is_preserved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = tmp_path / "umrs"
    users = config / "users"
    users.mkdir(parents=True)
    user_config = users / "scientist.json"
    original = '{"username": "scientist", "custom": true}\n'
    user_config.write_text(original, encoding="utf-8")
    monkeypatch.setenv("UMRS_CONFIG", str(config))
    monkeypatch.setattr(client_umrs.sys, "stdin", SimpleNamespace(isatty=lambda: False))
    monkeypatch.setattr("builtins.input", lambda *_: pytest.fail("unexpected overwrite prompt"))
    selected = []
    monkeypatch.setattr(client_umrs, "set_current_user_config", selected.append)

    assert client_umrs._ensure_user_config_after_login("scientist", _args("token")) == 0

    assert user_config.read_text(encoding="utf-8") == original
    assert selected == [str(user_config)]


def test_non_object_jwt_payload_is_not_treated_as_claims(
    login_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(client_umrs.sys, "stdin", SimpleNamespace(isatty=lambda: False))
    _forbid_prompts_and_zmq(monkeypatch)
    monkeypatch.setattr(client_umrs, "_http_ping", lambda *_: {"server_ready": True})
    args = _args(
        _jwt(["not", "an", "object"]),
        gateway_url="https://gateway.example/rccs",
        profile_name="array-claims",
        username="scientist",
    )

    assert client_umrs._handle_login(args) == 0
    assert load_connection_profile("array-claims").username == "scientist"


def test_jwt_profile_claim_is_confined_to_connections_directory(
    login_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    token = _jwt(
        {
            "sub": "scientist",
            "gateway_url": "https://gateway.example/rccs",
            "profile": "../rccs cloud\u2028",
        }
    )
    monkeypatch.setattr(client_umrs.sys, "stdin", SimpleNamespace(isatty=lambda: False))
    _forbid_prompts_and_zmq(monkeypatch)
    monkeypatch.setattr(client_umrs, "_http_ping", lambda *_: {"server_ready": True})

    assert client_umrs._handle_login(_args(token)) == 0

    current = get_current_profile_name()
    assert current is not None
    assert "/" not in current
    assert "\u2028" not in current
    assert " " not in current
    assert get_profile_path(current).resolve().parent == (login_home / "connections").resolve()
