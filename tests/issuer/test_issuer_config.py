"""Settings and key files (ADR-137 D-1, D-2, D-19): a wrong value stops the start."""

from __future__ import annotations

import json
import os
import stat

import pytest
from issuer_fakes import OLD_SECRET, SITES, read_config, settings
from umrs.issuer import cli, keys
from umrs.issuer.config import CONFIG_ENV, ConfigError, IssuerConfig, SecondFactor
from umrs.shared import site_tokens


def test_the_defaults_are_the_decided_ones(tmp_path):
    config = read_config(tmp_path, settings(tmp_path))
    times = config.lifetimes
    assert (times.site_token_sec, times.grant_sec, times.admin_sec) == (3600, 604800, 28800)
    assert times.service_token_days == 30
    assert config.second_factor == SecondFactor("off", "off")
    assert config.old_token_secret == ""


def _changed(tmp_path, where: str, value: object) -> dict:
    document = settings(tmp_path, second_factor={}, lifetimes={}, limits={})
    *path, name = where.split(".")
    place = document
    for step in path:
        place = place[step]
    if value is None:
        del place[name]
    else:
        place[name] = value
    return document


@pytest.mark.parametrize(
    ("where", "value"),
    [
        ("issuer", None),
        ("issuer", ""),
        ("issuer", " https://login.example.org"),
        ("isuer", "https://login.example.org"),
        ("sites", None),
        ("sites", {}),
        ("sites", ["site-a"]),
        ("sites.site-a.key_file", None),
        ("sites.site-a.key_file", "/nonexistent/key"),
        ("sites.site-a.path", "https://elsewhere.example"),
        ("sites.site-a.paht", "/site-a"),
        ("sites.site,a", {"key_file": "/nonexistent/key"}),
        ("provider.client_id", None),
        ("provider.client_id", 7),
        ("provider.keys_url", "http://idp.example.org/keys"),
        ("provider.token_url", "https://user:secret@idp.example.org/token"),
        ("provider.authorize_url", "https://idp.example.org/authorize?x=1"),
        ("provider.issuer", "https://idp.example.org:port"),
        ("provider.redirect_uri", "http://login.example.org/callback"),
        # Our callback route cannot name an address that a client knows.
        ("provider.redirect_uri", "http://127.0.0.1:18338/callback"),
        ("provider.redirect_uri", "https://login.example.org/callback"),
        ("provider.redirect_uri", "https://login.example.org//callback"),
        ("provider.redirect_uri", "https://login.example.org/umrs//callback"),
        ("provider.redirect_uri", "https://login.example.org/umrs/callback/"),
        ("provider.redirect_uri", "https://login.example.org/umrs/back"),
        ("provider.redirect_uri", "https://login.example.org/umrs/CALLBACK"),
        ("provider.redirect_uri", "https://login.example.org/a/../umrs/callback"),
        ("provider.redirect_uri", "https://login.example.org/um%72s/callback"),
        ("provider.client_callback", "http://elsewhere.example:18338/callback"),
        ("provider.client_callback", "https://127.0.0.1/callback"),
        ("provider.max_login_age_sec", 0),
        ("provider.max_login_age_sec", True),
        ("provider.accepted_acr", "urn:example:2fa"),
        ("provider.accepted_acr", ["urn:a urn:b"]),
        ("second_factor.admins", "enforced"),
        ("second_factor.everyone", False),
        ("second_factor.all", "off"),
        ("lifetimes.site_token_sec", 3601),
        ("lifetimes.grant_sec", 604801),
        ("lifetimes.admin_sec", 28801),
        ("lifetimes.service_token_days", 31),
        ("lifetimes.site_token_sec", "3600"),
        ("lifetimes.site_token_min", 60),
        ("limits.logins_per_user", 0),
        ("trusted_proxies", ["*"]),
        ("trusted_proxies", ["proxy.example.org"]),
        ("old_tokens", "yes"),
        ("old_tokens", True),
    ],
)
def test_a_wrong_setting_stops_the_start(tmp_path, monkeypatch, capsys, where, value):
    document = _changed(tmp_path, where, value)
    with pytest.raises(ConfigError):
        read_config(tmp_path, document)
    monkeypatch.setenv(CONFIG_ENV, str(tmp_path / "issuer.json"))
    monkeypatch.setenv("JWT_SECRET", OLD_SECRET)
    assert cli.main(["serve"]) == cli.EXIT_CONFIG
    assert "umrs-issuer:" in capsys.readouterr().err


@pytest.mark.parametrize("text", ["{", "[]", "[" * 100_000, '{"issuer": "a", "issuer": "b"}'])
def test_a_file_that_is_no_configuration_stops_the_start(tmp_path, text):
    with pytest.raises(ConfigError):
        read_config(tmp_path, text)
    with pytest.raises(ConfigError, match=CONFIG_ENV):
        IssuerConfig.from_env({})


@pytest.mark.parametrize("mode", [0o660, 0o606, 0o666])
def test_a_settings_file_others_can_change_stops_the_start(tmp_path, monkeypatch, capsys, mode):
    read_config(tmp_path, settings(tmp_path))
    path = tmp_path / "issuer.json"
    path.chmod(mode)
    monkeypatch.setenv(CONFIG_ENV, str(path))
    assert cli.main(["check"]) == cli.EXIT_CONFIG
    assert "changed by other users" in capsys.readouterr().err
    path.chmod(0o644)
    assert cli.main(["check"]) == 0


def test_a_settings_file_of_another_user_stops_the_start(tmp_path, monkeypatch):
    if os.geteuid() == 0:
        pytest.skip("a file of root is accepted")
    document, uid = settings(tmp_path), os.geteuid()
    monkeypatch.setattr(os, "geteuid", lambda: uid + 1)
    with pytest.raises(ConfigError, match="neither root"):
        read_config(tmp_path, document)


@pytest.mark.parametrize(
    ("changes", "asked"),
    [
        ({}, "urn:example:2fa"),
        ({"accepted_acr": []}, ""),
        ({"accepted_acr": [], "requested_acr": ["urn:a", "urn:b"]}, "urn:a urn:b"),
    ],
)
def test_a_second_factor_nobody_asks_for_is_said(tmp_path, monkeypatch, capsys, changes, asked):
    provider = {**settings(tmp_path)["provider"], **changes}
    document = settings(tmp_path, provider=provider, second_factor={"admins": "enforce"})
    config = read_config(tmp_path, document)
    assert config.provider.requested_acr == asked
    monkeypatch.setenv(CONFIG_ENV, str(tmp_path / "issuer.json"))
    assert cli.main(["check"]) == 0
    assert ("warning: a second factor" in capsys.readouterr().out) == (not asked)
    # Nothing is checked, so nothing is asked for and nothing is odd.
    quiet = read_config(tmp_path, settings(tmp_path, provider=provider))
    assert (quiet.provider.requested_acr, quiet.warnings()) == ("", [])


def test_a_second_factor_needs_a_value_that_proves_it(tmp_path):
    provider = settings(tmp_path)["provider"]
    del provider["accepted_acr"], provider["accepted_amr"]
    read_config(tmp_path, settings(tmp_path, provider=provider))
    for who in ("admins", "everyone"):
        with pytest.raises(ConfigError, match="accepted_acr"):
            read_config(
                tmp_path, settings(tmp_path, provider=provider, second_factor={who: "report"})
            )


def test_everyone_includes_the_administrators():
    assert SecondFactor("off", "enforce").mode(admin=True) == "enforce"
    assert SecondFactor("report", "off").mode(admin=True) == "report"
    assert SecondFactor("enforce", "off").mode(admin=False) == "off"


@pytest.mark.parametrize("secret", ["", "dev-secret-change-in-production"])
def test_old_tokens_need_a_real_secret(tmp_path, secret):
    document = settings(tmp_path, old_tokens="accept")
    with pytest.raises(ConfigError, match="JWT_SECRET"):
        read_config(tmp_path, document, JWT_SECRET=secret)
    assert OLD_SECRET not in repr(read_config(tmp_path, document))


def test_an_issuer_nobody_can_log_in_to_does_not_start(tmp_path):
    document = settings(tmp_path)
    del document["provider"]
    with pytest.raises(ConfigError, match="nobody"):
        read_config(tmp_path, document)
    assert read_config(tmp_path, {**document, "old_tokens": "accept"}).provider is None


# ── key files ───────────────────────────────────────────────────────────────


def test_a_new_key_file_is_for_its_owner_only(tmp_path, capsys):
    path = tmp_path / "new.key"
    old = os.umask(0)
    try:
        assert cli.main(["new-key", "--site", "site-a", "--out", str(path)]) == 0
    finally:
        os.umask(old)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    private = json.loads(path.read_text())["d"]
    said = capsys.readouterr()
    assert private not in said.out + said.err
    before = path.read_text()
    assert cli.main(["new-key", "--site", "site-a", "--out", str(path)]) == 1
    assert path.read_text() == before


@pytest.mark.parametrize("mode", [0o640, 0o604, 0o620, 0o601])
def test_a_key_file_open_to_others_stops_the_start(tmp_path, mode):
    document = settings(tmp_path)
    os.chmod(tmp_path / "site-b.key", mode)
    with pytest.raises(ConfigError, match="0600"):
        read_config(tmp_path, document)


def test_a_key_file_of_another_user_stops_the_start(tmp_path, monkeypatch):
    settings(tmp_path)
    uid = os.geteuid()
    monkeypatch.setattr(keys.os, "geteuid", lambda: uid + 1)
    with pytest.raises(keys.KeyFileError, match="another user"):
        keys.read_private_key(tmp_path / "site-a.key")


@pytest.mark.parametrize(
    "change",
    [
        {"d": "AAAA"},
        {"x": "AAAA"},
        {"kid": ""},
        {"kid": 5},
        {"crv": "X25519"},
        {"d": None},
    ],
)
def test_a_damaged_key_file_stops_the_start(tmp_path, change):
    document, path = settings(tmp_path), tmp_path / "site-a.key"
    content = json.loads(path.read_text())
    path.write_text(json.dumps({**content, **change}))
    with pytest.raises(ConfigError) as refused:
        read_config(tmp_path, document)
    assert content["d"] not in str(refused.value)


def test_two_sites_never_share_a_key(tmp_path):
    document = settings(tmp_path)
    document["sites"]["site-b"]["key_file"] = document["sites"]["site-a"]["key_file"]
    with pytest.raises(ConfigError, match="own"):
        read_config(tmp_path, document)
    content = json.loads((tmp_path / "site-a.key").read_text())
    (tmp_path / "site-b.key").write_text(json.dumps({**content, "kid": "renamed"}))
    with pytest.raises(ConfigError, match="own"):
        read_config(tmp_path, settings(tmp_path))


def test_the_public_key_file_is_what_a_site_reads(tmp_path, monkeypatch, capsys):
    """During a rotation it holds both keys, and only the first one signs."""
    document = settings(tmp_path)
    keys.write_private_key(tmp_path / "next.key", keys.new_key("site-a"))
    document["sites"]["site-a"]["other_key_file"] = str(tmp_path / "next.key")
    config = read_config(tmp_path, document)
    monkeypatch.setenv(CONFIG_ENV, str(tmp_path / "issuer.json"))
    out = tmp_path / "public.json"
    assert cli.main(["public-keys", "--site", "site-a", "--out", str(out)]) == 0
    assert stat.S_IMODE(out.stat().st_mode) == 0o644
    found = site_tokens._parse_keys(out.read_bytes())  # refuses a private key
    assert list(found) == [key.kid for key in config.sites["site-a"].published_keys()]
    assert len(found) == 2
    assert cli.main(["public-keys", "--site", "site-a"]) == 0
    assert capsys.readouterr().out == out.read_text()
    assert cli.main(["public-keys", "--site", "nowhere"]) == cli.EXIT_CONFIG


def test_check_says_what_the_file_means(tmp_path, monkeypatch, capsys):
    read_config(tmp_path, settings(tmp_path, old_tokens="accept"))
    monkeypatch.setenv(CONFIG_ENV, str(tmp_path / "issuer.json"))
    monkeypatch.setenv("JWT_SECRET", OLD_SECRET)
    assert cli.main(["check"]) == 0
    said = capsys.readouterr().out
    assert all(site in said for site in SITES)
    assert "older platform tokens: accept" in said
    assert OLD_SECRET not in said


@pytest.mark.parametrize("port", ["0", "65536", "80a", "-1", "9" * 5000])
def test_a_wrong_port_stops_the_start(tmp_path, monkeypatch, port):
    read_config(tmp_path, settings(tmp_path))
    monkeypatch.setenv(CONFIG_ENV, str(tmp_path / "issuer.json"))
    monkeypatch.setenv("UMRS_ISSUER_PORT", port)
    assert cli.main(["serve"]) == cli.EXIT_CONFIG


def test_no_database_stops_the_start(tmp_path, monkeypatch, capsys):
    read_config(tmp_path, settings(tmp_path))
    monkeypatch.setenv(CONFIG_ENV, str(tmp_path / "issuer.json"))
    for name in ("DB_HOST", "DATABASE_URL"):
        monkeypatch.delenv(name, raising=False)
    assert cli.main(["serve"]) == cli.EXIT_CONFIG
    assert "DB_HOST" in capsys.readouterr().err
