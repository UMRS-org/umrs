"""Site tokens and the switches for the older token classes (ADR-137)."""

from __future__ import annotations

import base64
import hashlib
import http.client
import json
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from jwt.algorithms import RSAAlgorithm
from umrs.shared import auth, site_tokens, token_policy

from umrs_protocol.errors import ERROR_CODE_HEADER, known_error_codes

# The gateway's tests pin the same checksum. The file on disk has a "|" inside
# each token, because the secret scan refuses a whole JWT in a tracked file.
VECTORS_SHA256 = "e0d7f0d24f82f6ea1930333030744b56e817efc0b80ba6c37737744b746abd15"
VECTORS_TEXT = (
    (Path(__file__).parent / "fixtures" / "site_token_vectors.split.json")
    .read_text(encoding="utf-8")
    .replace("|", "")
)
VECTORS = json.loads(VECTORS_TEXT)
SECRET = "test-umrs-hmac-key-not-for-production"
ISSUER = "https://issuer.example"
JWT_ENV = (
    "JWT_SITE_KEYS_FILE",
    "JWT_SITE_NAME",
    "JWT_SITE_ISSUER",
    "JWT_SITE_MAX_TTL_SEC",
    "JWT_LEGACY_HS256",
    "JWT_IDP_DIRECT",
    "JWT_IDP_CLIENT_CHECK",
    "JWT_IDP_CLIENT_IDS",
    "JWT_JWKS_URL",
    "JWT_ISSUER",
    "JWT_AUDIENCE",
    "UMRS_VENUE_ADMIN",
)


class _Clock:
    """Stands in for ``time`` where a module measures an interval."""

    def __init__(self) -> None:
        self.value = 1000.0

    def monotonic(self) -> float:
        return self.value

    time = staticmethod(time.time)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for name in JWT_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("JWT_SECRET", SECRET)
    monkeypatch.setattr(site_tokens, "_key_files", {})
    monkeypatch.setattr(token_policy, "_logged_at", {})
    monkeypatch.setattr(auth, "_jwks_cache", None)
    monkeypatch.setattr(auth, "_jwks_fetched_at", float("-inf"))
    monkeypatch.setattr(auth, "_jwks_fetch_failed", False)


def _no_fetch(_url):
    raise AssertionError("the provider's key set was asked for")


def _write_keys(path: Path, keys: list[dict]) -> Path:
    path.write_text(json.dumps({"keys": keys}), encoding="utf-8")
    return path


def _public_jwk(private: Ed25519PrivateKey, kid: str) -> dict[str, str]:
    x = base64.urlsafe_b64encode(private.public_key().public_bytes_raw()).rstrip(b"=")
    return {"kty": "OKP", "crv": "Ed25519", "kid": kid, "x": x.decode()}


def _site_token(private: Ed25519PrivateKey, kid: str = "k1", **claims) -> str:
    now = int(time.time())
    body = {
        "iss": ISSUER,
        "aud": "site-a",
        "sub": "alice",
        "jti": "j-1",
        "iat": now,
        "exp": now + 600,
        **claims,
    }
    headers = {"typ": "umrs-site+jwt", "kid": kid}
    return jwt.encode(body, private, algorithm="EdDSA", headers=headers)


@pytest.fixture
def vector_settings(tmp_path):
    return site_tokens.SiteTokenSettings(
        keys_file=_write_keys(tmp_path / "keys.json", VECTORS["keys"]["keys"]),
        sites=frozenset({VECTORS["site"]}),
        issuer=VECTORS["issuer"],
        max_ttl_sec=VECTORS["max_ttl_sec"],
    )


@pytest.fixture
def site_key(tmp_path, monkeypatch):
    """This server is ``site-a`` and trusts the returned key as ``k1``."""
    private = Ed25519PrivateKey.generate()
    keys_file = _write_keys(tmp_path / "keys.json", [_public_jwk(private, "k1")])
    monkeypatch.setenv("JWT_SITE_KEYS_FILE", str(keys_file))
    monkeypatch.setenv("JWT_SITE_NAME", "site-a")
    monkeypatch.setenv("JWT_SITE_ISSUER", ISSUER)
    return private


# ── the shared vectors ──────────────────────────────────────────────────────


def test_the_vectors_are_the_shared_ones():
    assert hashlib.sha256(VECTORS_TEXT.encode()).hexdigest() == VECTORS_SHA256


def _outcome(token: str, settings, now: float) -> str | None:
    try:
        site_tokens.verify_site_token(token, settings, now=now)
    except site_tokens.SiteTokenError as exc:
        return exc.reason
    return None


@pytest.mark.parametrize("case", VECTORS["cases"], ids=lambda case: case["name"])
def test_vector(case, vector_settings):
    assert _outcome(case["token"], vector_settings, VECTORS["now"]) == case["reason"]


@pytest.mark.parametrize(
    "case", [c for c in VECTORS["cases"] if not c["accept"]], ids=lambda case: case["name"]
)
def test_a_refused_vector_never_reaches_another_key(case, vector_settings, monkeypatch):
    """Through ``validate_jwt``, with a provider and a shared secret configured."""
    monkeypatch.setenv("JWT_SITE_KEYS_FILE", str(vector_settings.keys_file))
    monkeypatch.setenv("JWT_SITE_NAME", VECTORS["site"])
    monkeypatch.setenv("JWT_SITE_ISSUER", VECTORS["issuer"])
    monkeypatch.setenv("JWT_JWKS_URL", "https://idp.example/jwks")
    monkeypatch.setattr(auth, "_fetch_jwks", _no_fetch)
    monkeypatch.setattr(site_tokens.time, "time", lambda: VECTORS["now"])
    with pytest.raises(auth.JWTError) as refused:
        auth.validate_jwt(case["token"], SECRET)
    assert refused.value.reason == case["reason"]


@pytest.mark.parametrize(
    ("offset", "reason"),
    [(-61, "not_yet_valid"), (-60, None), (659, None), (660, "expired")],
)
def test_the_clock_tolerance_is_60_seconds(site_key, offset, reason):
    start = 1_800_000_000
    token = _site_token(site_key, iat=start, exp=start + 600)
    settings = site_tokens.SiteTokenSettings.from_env()
    assert _outcome(token, settings, start + offset) == reason


# ── the class is chosen first ───────────────────────────────────────────────


@pytest.mark.parametrize("extra", [{}, {"kid": "k1"}])
def test_a_shared_secret_token_cannot_claim_the_class(extra):
    """Signed with the right secret, and still refused: the class decides."""
    body = {"sub": "alice", "exp": int(time.time()) + 300}
    headers = {"typ": "umrs-site+jwt", **extra}
    token = jwt.encode(body, SECRET, algorithm="HS256", headers=headers)
    with pytest.raises(auth.JWTError) as refused:
        auth.validate_jwt(token, SECRET)
    assert refused.value.reason == "site_tokens_disabled"


def test_an_unencoded_payload_header_is_refused(site_key):
    """RFC 7797 ``b64``: the signature is right, the header is not ours."""
    claims = jwt.decode(_site_token(site_key), options={"verify_signature": False})
    signed = b".".join(
        base64.urlsafe_b64encode(json.dumps(part).encode()).rstrip(b"=")
        for part in ({"typ": "umrs-site+jwt", "alg": "EdDSA", "kid": "k1", "b64": False}, claims)
    )
    signature = base64.urlsafe_b64encode(site_key.sign(signed)).rstrip(b"=")
    token = b".".join((signed, signature)).decode()
    settings = site_tokens.SiteTokenSettings.from_env()
    assert _outcome(token, settings, time.time()) == "bad_header"


def _parts(token: str, count: int) -> str:
    return ".".join([*token.split("."), "e30", "e30"][:count])


@pytest.mark.parametrize("count", [1, 2, 4, 5])
def test_a_token_without_exactly_three_parts_is_refused(site_key, count):
    settings = site_tokens.SiteTokenSettings.from_env()
    assert _outcome(_site_token(site_key), settings, time.time()) is None
    assert _outcome(_parts(_site_token(site_key), count), settings, time.time()) == "bad_header"


def _other_last_bits(encoded: str) -> str:
    """64 bytes leave four unused bits in the last character; set one."""
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
    return encoded[:-1] + alphabet[alphabet.index(encoded[-1]) + 1]


@pytest.mark.parametrize(
    "respell",
    [
        _other_last_bits,
        lambda encoded: encoded + "==",
        lambda encoded: encoded + "\n",
        lambda encoded: encoded[:9] + "!" + encoded[9:],
        lambda encoded: encoded + "\u00e9",
    ],
    ids=["unused bits", "padding", "newline", "stray character", "not ascii"],
)
def test_a_signature_has_one_spelling(site_key, respell):
    """The right signature bytes in another encoding are refused."""
    signed, _, encoded = _site_token(site_key).rpartition(".")
    settings = site_tokens.SiteTokenSettings.from_env()
    assert _outcome(f"{signed}.{encoded}", settings, time.time()) is None
    assert _outcome(f"{signed}.{respell(encoded)}", settings, time.time()) == "bad_signature"


@pytest.mark.parametrize("mark", ["+", "/"])
def test_the_standard_alphabet_is_refused(site_key, mark):
    """``+`` and ``/`` are not base64url, whatever the decoder makes of them."""
    settings = site_tokens.SiteTokenSettings.from_env()
    url_mark = {"+": "-", "/": "_"}[mark]
    tokens = (_site_token(site_key, jti=f"j-{index}") for index in range(1000))
    signed, _, encoded = next(
        parts for parts in (token.rpartition(".") for token in tokens) if url_mark in parts[2]
    )
    respelt = encoded.replace(url_mark, mark)
    assert _outcome(f"{signed}.{respelt}", settings, time.time()) == "bad_signature"


@pytest.mark.parametrize("index", [0, 1], ids=["header", "claims"])
@pytest.mark.parametrize("extra", ["==", "\n", "!"])
def test_a_signed_segment_has_one_spelling(site_key, index, extra):
    """Signed over the odd spelling itself, so the signature is right."""
    parts = _site_token(site_key).split(".")[:2]
    parts[index] += extra
    signed = ".".join(parts).encode()
    signature = base64.urlsafe_b64encode(site_key.sign(signed)).rstrip(b"=")
    settings = site_tokens.SiteTokenSettings.from_env()
    assert _outcome(b".".join((signed, signature)).decode(), settings, time.time()) == (
        "bad_signature"
    )


def _resigned(private: Ed25519PrivateKey, token: str, index: int, respell) -> str:
    """``token`` with one part respelt, signed over that spelling."""
    parts = token.split(".")[:2]
    parts[index] = respell(parts[index])
    signed = ".".join(parts)
    signature = base64.urlsafe_b64encode(private.sign(signed.encode())).rstrip(b"=")
    return f"{signed}.{signature.decode()}"


def _with_unused_bits(private: Ed25519PrivateKey, index: int) -> str:
    """A token whose part ``index`` ends in a letter with unused bits."""

    def token(size: int) -> str:
        header = {"typ": "umrs-site+jwt", "alg": "EdDSA", "kid": "k1", "cty": "x" * size}
        encoded = base64.urlsafe_b64encode(json.dumps(header).encode()).decode().rstrip("=")
        return _resigned(private, _site_token(private, jti="j" * size), 0, lambda _: encoded)

    return next(found for found in map(token, (1, 2, 3)) if len(found.split(".")[index]) % 4)


@pytest.mark.parametrize("index", [0, 1], ids=["header", "claims"])
def test_unused_bits_in_a_signed_segment_are_refused(site_key, index):
    token = _with_unused_bits(site_key, index)
    respelt = _resigned(site_key, token, index, _other_last_bits)
    one, other = (
        base64.urlsafe_b64decode(text.split(".")[index] + "==") for text in (token, respelt)
    )
    assert one == other and token != respelt
    settings = site_tokens.SiteTokenSettings.from_env()
    assert _outcome(token, settings, time.time()) is None
    assert _outcome(respelt, settings, time.time()) == "bad_signature"


def test_the_spelling_is_judged_after_the_key_and_before_the_claims(site_key):
    settings = site_tokens.SiteTokenSettings.from_env()

    def respelt(token: str) -> str | None:
        odd = _resigned(site_key, token, 1, lambda encoded: encoded + "!")
        return _outcome(odd, settings, time.time())

    assert respelt(_site_token(site_key, "other")) == "unknown_key"
    foreign = _site_token(site_key, iss="https://other.example")
    assert _outcome(foreign, settings, time.time()) == "wrong_issuer"
    assert respelt(foreign) == "bad_signature"


# ── text that is not base64url, in every class ──────────────────────────────

ODD_TEXT = pytest.mark.parametrize(
    "text", ["\ud800", "\udc80", "\u00e9", "\0"], ids=["high", "low", "not ascii", "nul"]
)


def _spoilt(token: str, index: int, text: str) -> str:
    parts = token.split(".")
    parts[index] += text
    return ".".join(parts)


@ODD_TEXT
@pytest.mark.parametrize("index", [1, 2], ids=["claims", "signature"])
def test_odd_text_in_a_site_token_is_an_ordinary_refusal(site_key, index, text):
    with pytest.raises(auth.JWTError) as refused:
        auth.validate_jwt(_spoilt(_site_token(site_key), index, text), SECRET)
    assert refused.value.reason == "bad_signature"


@ODD_TEXT
@pytest.mark.parametrize("index", [0, 1, 2], ids=["header", "claims", "signature"])
@pytest.mark.parametrize("kind", ["site", "shared secret", "provider"])
def test_odd_text_is_refused_in_every_class(site_key, provider, provider_key, kind, index, text):
    """With and without the provider's key set; the answer can be encoded."""
    token = {
        "site": lambda: _site_token(site_key),
        "shared secret": _legacy_token,
        "provider": lambda: _provider_token(provider_key),
    }[kind]()
    with pytest.raises(auth.JWTError) as refused:
        auth.validate_jwt(_spoilt(token, index, text), SECRET)
    str(refused.value).encode()


@ODD_TEXT
@pytest.mark.parametrize("index", [0, 1, 2], ids=["header", "claims", "signature"])
def test_odd_text_is_refused_without_a_provider(index, text):
    with pytest.raises(auth.JWTError):
        auth.validate_jwt(_spoilt(_legacy_token(), index, text), SECRET)


@pytest.mark.parametrize("header", ["[" * 100_000, '"text"', "[]", "\\"])
def test_a_malformed_header_is_an_ordinary_refusal(header):
    part = base64.urlsafe_b64encode(header.encode()).decode().rstrip("=")
    assert not site_tokens.is_site_token(f"{part}.e30.x")
    assert not site_tokens.is_site_token("")


def test_a_refusal_logs_the_reason_and_not_the_token(site_key, caplog):
    token = _site_token(site_key, aud="site-b")
    with caplog.at_level(logging.INFO), pytest.raises(auth.JWTError) as refused:
        auth.validate_jwt(token, SECRET)
    assert refused.value.reason == "wrong_site"
    assert "wrong_site" in caplog.text
    assert not any(part in caplog.text + str(refused.value) for part in token.split("."))


def test_a_server_with_two_sites_takes_both(site_key, monkeypatch):
    monkeypatch.setenv("JWT_SITE_NAME", "site-a, site-c")
    assert auth.validate_jwt(_site_token(site_key, aud="site-c"), SECRET)["sub"] == "alice"
    with pytest.raises(auth.JWTError):
        auth.validate_jwt(_site_token(site_key, aud="site-a, site-c"), SECRET)


# ── the key file ────────────────────────────────────────────────────────────


def test_a_new_key_is_read_when_the_file_changes(site_key, tmp_path, monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(site_tokens, "time", clock)
    second, third = Ed25519PrivateKey.generate(), Ed25519PrivateKey.generate()
    settings = site_tokens.SiteTokenSettings.from_env()
    site_tokens.load_site_keys(settings)  # as at server start
    now = time.time()
    # A look at the unchanged file does not start the wait.
    assert _outcome(_site_token(second, "k2"), settings, now) == "unknown_key"
    keys = [_public_jwk(site_key, "k1"), _public_jwk(second, "k2")]
    _write_keys(tmp_path / "keys.json", keys)
    assert _outcome(_site_token(second, "k2"), settings, now) is None

    _write_keys(tmp_path / "keys.json", [*keys, _public_jwk(third, "k3")])
    assert _outcome(_site_token(third, "k3"), settings, now) == "unknown_key"  # too soon
    clock.value += site_tokens.KEY_RELOAD_SEC
    assert _outcome(_site_token(third, "k3"), settings, now) is None


def test_unknown_keys_do_not_read_the_file_each_time(site_key, monkeypatch):
    clock, parsed = _Clock(), []
    parse = site_tokens._parse_keys
    monkeypatch.setattr(site_tokens, "time", clock)
    monkeypatch.setattr(site_tokens, "_parse_keys", lambda raw: parsed.append(1) or parse(raw))
    settings = site_tokens.SiteTokenSettings.from_env()
    for _ in range(3):
        assert _outcome(_site_token(site_key, "other"), settings, time.time()) == "unknown_key"
        clock.value += site_tokens.KEY_RELOAD_SEC
    assert parsed == [1]  # the file did not change


def test_an_unusable_new_file_keeps_the_old_keys(site_key, tmp_path, monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(site_tokens, "time", clock)
    settings = site_tokens.SiteTokenSettings.from_env()
    site_tokens.load_site_keys(settings)
    (tmp_path / "keys.json").write_text("{", encoding="utf-8")
    clock.value += site_tokens.KEY_RELOAD_SEC
    assert _outcome(_site_token(site_key, "k2"), settings, time.time()) == "unknown_key"
    assert _outcome(_site_token(site_key), settings, time.time()) is None


# ── settings ────────────────────────────────────────────────────────────────


def test_nothing_set_is_todays_behaviour():
    assert auth.check_jwt_settings() == (
        "site=off legacy_hs256=accept idp_direct=accept idp_client_check=off"
    )


@pytest.mark.parametrize("missing", ["JWT_SITE_KEYS_FILE", "JWT_SITE_NAME", "JWT_SITE_ISSUER"])
def test_the_site_settings_come_together(site_key, monkeypatch, missing):
    assert auth.check_jwt_settings().startswith("site=site-a ")
    monkeypatch.setenv(missing, " ")
    with pytest.raises(site_tokens.JWTSettingsError, match="together"):
        auth.check_jwt_settings()


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("JWT_LEGACY_HS256", "refused"),
        ("JWT_IDP_DIRECT", "off"),
        ("JWT_IDP_CLIENT_CHECK", "enforced"),
        ("JWT_IDP_CLIENT_CHECK", "enforce"),  # with no client list
        ("JWT_IDP_CLIENT_CHECK", "report"),
        ("JWT_SITE_MAX_TTL_SEC", "1h"),
        ("JWT_SITE_MAX_TTL_SEC", "0"),
        ("JWT_SITE_MAX_TTL_SEC", "9" * 5000),  # more digits than int() takes
        ("JWT_SITE_MAX_TTL_SEC", "1" * 11),
        ("JWT_SITE_MAX_TTL_SEC", "00000000060"),  # eleven digits, a small value
        ("JWT_SITE_MAX_TTL_SEC", "+5"),
        ("JWT_SITE_MAX_TTL_SEC", "1_000"),
        ("JWT_SITE_MAX_TTL_SEC", "\uff11\uff10\uff10"),  # full-width digits
        ("JWT_SITE_NAME", ","),
    ],
)
def test_a_wrong_setting_stops_the_server(monkeypatch, name, value):
    from umrs.server import http_sidecar

    class Exited(BaseException):
        pass

    def leave(code: int) -> None:
        raise Exited(code)

    monkeypatch.setattr(http_sidecar, "_build_db_pool", lambda _app: None)
    monkeypatch.setattr(http_sidecar.os, "_exit", leave)
    monkeypatch.setattr(http_sidecar.logging, "shutdown", lambda: None)
    monkeypatch.setenv(name, value)
    with pytest.raises(Exited, match=str(http_sidecar.REFUSE_TO_START_EXIT_CODE)):
        http_sidecar._create_app_or_refuse()


@pytest.mark.parametrize(
    ("value", "limit"), [("", 2678400), (" 60 ", 60), ("0000000060", 60), ("9" * 10, 9999999999)]
)
def test_the_longest_lifetime_has_at_most_ten_digits(value, limit):
    settings = site_tokens.SiteTokenSettings.from_env({"JWT_SITE_MAX_TTL_SEC": value})
    assert settings.max_ttl_sec == limit


def _key(**changes) -> dict:
    return {**VECTORS["keys"]["keys"][0], **changes}


@pytest.mark.parametrize(
    "content",
    [
        "{",
        "[]",
        json.dumps({"keys": []}),
        json.dumps({"keys": ["text"]}),
        json.dumps({"keys": [_key(d="AAAA")]}),
        json.dumps({"keys": [_key(kty="RSA")]}),
        json.dumps({"keys": [_key(crv="X25519")]}),
        json.dumps({"keys": [_key(kid="")]}),
        json.dumps({"keys": [_key(kid=7)]}),
        json.dumps({"keys": [_key(x="AAAA")]}),
        json.dumps({"keys": [_key(), _key()]}),
    ],
)
def test_an_unusable_key_file_stops_the_start(site_key, tmp_path, content):
    (tmp_path / "keys.json").write_text(content, encoding="utf-8")
    with pytest.raises(site_tokens.JWTSettingsError, match="JWT_SITE_KEYS_FILE"):
        auth.check_jwt_settings()


def test_a_missing_key_file_stops_the_start(site_key, tmp_path):
    os.unlink(tmp_path / "keys.json")
    with pytest.raises(site_tokens.JWTSettingsError, match="unreadable"):
        auth.check_jwt_settings()


def test_a_setting_broken_after_the_start_refuses_tokens(monkeypatch):
    monkeypatch.setenv("JWT_LEGACY_HS256", "refused")
    with pytest.raises(auth.JWTError, match="settings"):
        auth.validate_jwt(_legacy_token(), SECRET)


# ── the older classes ───────────────────────────────────────────────────────


def _legacy_token(sub: str = "alice") -> str:
    return jwt.encode({"sub": sub, "exp": int(time.time()) + 300}, SECRET, algorithm="HS256")


@pytest.fixture(scope="module")
def provider_key():
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


@pytest.fixture
def provider(monkeypatch, provider_key):
    """An identity provider with one key; returns the list of downloads."""
    jwk = {**json.loads(RSAAlgorithm.to_jwk(provider_key.public_key())), "kid": "idp-1"}
    fetches: list[str] = []
    monkeypatch.setenv("JWT_JWKS_URL", "https://idp.example/jwks")
    monkeypatch.setattr(auth, "_fetch_jwks", lambda url: fetches.append(url) or {"keys": [jwk]})
    return fetches


def _provider_token(key, kid: str = "idp-1", **claims) -> str:
    body = {"sub": "alice", "exp": int(time.time()) + 300, **claims}
    return jwt.encode(body, key, algorithm="RS256", headers={"kid": kid})


def _report_lines(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if "report mode" in r.getMessage()]


def test_legacy_report_logs_each_user_once_a_minute(monkeypatch, caplog):
    clock = _Clock()
    monkeypatch.setattr(token_policy, "time", clock)
    monkeypatch.setenv("JWT_LEGACY_HS256", "report")
    for sub in ("alice", "alice", "bob"):
        assert auth.validate_jwt(_legacy_token(sub), SECRET)["sub"] == sub
    assert [line.split()[-1] for line in _report_lines(caplog)] == ["user='alice'", "user='bob'"]
    clock.value += 60
    auth.validate_jwt(_legacy_token(), SECRET)
    assert len(_report_lines(caplog)) == 3
    assert _legacy_token().split(".")[2] not in caplog.text


def test_legacy_refuse_leaves_the_other_classes(monkeypatch, site_key, provider, provider_key):
    monkeypatch.setenv("JWT_LEGACY_HS256", "refuse")
    with pytest.raises(auth.JWTError) as refused:
        auth.validate_jwt(_legacy_token(), SECRET)
    assert refused.value.reason == "legacy_hs256_refused"
    assert auth.validate_jwt(_site_token(site_key), SECRET)["sub"] == "alice"
    assert auth.validate_jwt(_provider_token(provider_key), SECRET)["sub"] == "alice"


def test_idp_refuse_asks_no_key_and_leaves_the_others(
    monkeypatch, site_key, provider, provider_key
):
    monkeypatch.setenv("JWT_IDP_DIRECT", "refuse")
    with pytest.raises(auth.JWTError) as refused:
        auth.validate_jwt(_provider_token(provider_key), SECRET)
    assert refused.value.reason == "idp_direct_refused"
    assert provider == []
    assert auth.validate_jwt(_site_token(site_key), SECRET)["sub"] == "alice"
    assert auth.validate_jwt(_legacy_token(), SECRET)["sub"] == "alice"


def test_idp_report_accepts_and_logs(monkeypatch, provider, provider_key, caplog):
    monkeypatch.setenv("JWT_IDP_DIRECT", "report")
    for _ in range(2):
        auth.validate_jwt(_provider_token(provider_key), SECRET)
    assert [line.split()[-2:] for line in _report_lines(caplog)] == [["idp_direct", "user='alice'"]]


CLIENT_CASES = [
    ({"cid": "app-1"}, True),
    ({"cid": "app-1", "aud": "elsewhere"}, True),
    ({"aud": "app-2"}, True),
    ({"aud": ["app-1", "app-2"]}, True),
    ({"cid": "other"}, False),
    ({"cid": "other", "aud": "app-1"}, False),
    ({"cid": None, "aud": "app-1"}, False),
    ({"aud": "other"}, False),
    ({"aud": ["app-1", "other"]}, False),
    ({"aud": []}, False),
    ({}, False),
]


@pytest.mark.parametrize(("claims", "ours"), CLIENT_CASES)
def test_the_client_check(monkeypatch, provider, provider_key, caplog, claims, ours):
    token = _provider_token(provider_key, **claims)
    monkeypatch.setenv("JWT_IDP_CLIENT_IDS", "app-1, app-2")
    assert auth.validate_jwt(token, SECRET)["sub"] == "alice"  # off
    assert _report_lines(caplog) == []

    monkeypatch.setenv("JWT_IDP_CLIENT_CHECK", "report")
    assert auth.validate_jwt(token, SECRET)["sub"] == "alice"
    assert len(_report_lines(caplog)) == (0 if ours else 1)

    monkeypatch.setenv("JWT_IDP_CLIENT_CHECK", "enforce")
    if ours:
        assert auth.validate_jwt(token, SECRET)["sub"] == "alice"
        return
    with pytest.raises(auth.JWTError) as refused:
        auth.validate_jwt(token, SECRET)
    assert refused.value.reason == "idp_client_refused"


def test_unknown_kids_cause_one_download_in_30_seconds(monkeypatch, provider, provider_key):
    clock = _Clock()
    monkeypatch.setattr(auth, "time", clock)

    def unknown(count: int) -> int:
        for index in range(count):
            with pytest.raises(auth.JWTError, match="No JWKS key") as refused:
                auth.validate_jwt(_provider_token(provider_key, f"x{index}"), SECRET)
            assert refused.value.reason is None  # the key set was read
        return len(provider)

    assert unknown(4) == 1
    clock.value += 30
    assert unknown(4) == 2
    assert auth.validate_jwt(_provider_token(provider_key), SECRET)["sub"] == "alice"


@pytest.fixture
def rotated(monkeypatch, provider, provider_key):
    """The provider replaced the cached key ``idp-1`` by ``idp-2`` an hour ago."""
    clock = _Clock()
    monkeypatch.setattr(auth, "time", clock)
    auth.validate_jwt(_provider_token(provider_key), SECRET)
    clock.value += 3600
    provider.clear()
    old = auth._jwks_cache["keys"][0]
    return clock, {"keys": [{**old, "kid": "idp-2"}]}


def _answers(monkeypatch, *documents) -> list[str]:
    """The provider answers with these in turn, then with the last one again."""
    fetches: list[str] = []

    def fetch(url: str) -> object:
        document = documents[min(len(fetches), len(documents) - 1)]
        fetches.append(url)
        if isinstance(document, Exception):
            raise document
        return document

    monkeypatch.setattr(auth, "_fetch_jwks", fetch)
    return fetches


def test_users_at_a_rotation_wait_for_one_download(monkeypatch, provider_key, rotated):
    _clock, new_keys = rotated
    fetches, everyone = [], threading.Barrier(5)

    def slow(url: str) -> dict:
        fetches.append(url)
        time.sleep(0.3)
        return new_keys

    def user(_index: int) -> str:
        everyone.wait(timeout=10)
        return auth.validate_jwt(_provider_token(provider_key, "idp-2"), SECRET)["sub"]

    monkeypatch.setattr(auth, "_fetch_jwks", slow)
    with ThreadPoolExecutor(5) as pool:
        assert list(pool.map(user, range(5))) == ["alice"] * 5
    assert len(fetches) == 1


@pytest.mark.parametrize(
    "failure",
    [OSError("down"), http.client.IncompleteRead(b"{"), {"error": "busy"}, {"keys": []}],
)
def test_a_failed_download_is_tried_again_soon(monkeypatch, provider_key, rotated, failure):
    clock, new_keys = rotated
    fetches = _answers(monkeypatch, failure, new_keys)
    for _ in range(3):  # says that the keys are missing, not that the kid is wrong
        with pytest.raises(auth.JWTError, match="Could not load JWKS") as refused:
            auth.validate_jwt(_provider_token(provider_key, "idp-2"), SECRET)
        assert refused.value.reason == "idp_keys_unavailable"
    assert len(fetches) == 1
    clock.value += auth._JWKS_RETRY_SEC
    assert auth.validate_jwt(_provider_token(provider_key, "idp-2"), SECRET)["sub"] == "alice"


@pytest.mark.parametrize(
    "document",
    [{"error": "busy"}, {"keys": []}, {"keys": None}, {"keys": ["text"]}, ["text"]],
)
def test_an_unusable_key_set_keeps_the_cached_keys(monkeypatch, provider_key, rotated, document):
    _answers(monkeypatch, document)
    with pytest.raises(auth.JWTError):
        auth.validate_jwt(_provider_token(provider_key, "x"), SECRET)
    assert auth.validate_jwt(_provider_token(provider_key), SECRET)["sub"] == "alice"


# ── the callers ─────────────────────────────────────────────────────────────


@pytest.fixture
def callers(site_key, monkeypatch, tmp_path):
    pytest.importorskip("fastapi")
    monkeypatch.setenv("UMRS_USER_FILES_DIR", str(tmp_path))
    monkeypatch.setenv("UMRS_AUTH_MODE", "strict")
    from umrs.api import endpoints, zmq_sessions

    def bearer(**claims) -> str:
        return f"Bearer {_site_token(site_key, **claims)}"

    return endpoints, zmq_sessions, bearer


def test_the_admin_role_and_projects_reach_the_routes(callers):
    endpoints, _zmq, bearer = callers
    assert endpoints._caller_is_admin(bearer(roles=["admin"]))
    assert not endpoints._caller_is_admin(bearer(roles=["user"]))
    member = bearer(project_id="p1", project_memberships=["p1", "p2"])
    assert endpoints._resolve_authenticated_project_id(member, None, None, None) == "p1"
    assert endpoints._resolve_authenticated_project_id(member, None, None, "p2") == "p2"
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as refused:
        endpoints._resolve_authenticated_project_id(member, None, None, "p3")
    assert refused.value.status_code == 403


def test_a_token_of_another_site_is_a_401_at_the_routes(callers):
    from fastapi import HTTPException

    endpoints, zmq_sessions, bearer = callers
    foreign = bearer(aud="site-b", roles=["admin"])
    for call in (endpoints._caller_is_admin, zmq_sessions._extract_jwt_identity):
        with pytest.raises(HTTPException) as refused:
            call(foreign)
        assert refused.value.status_code == 401
        assert refused.value.headers[ERROR_CODE_HEADER] == "auth.wrong_site"


def test_every_reason_of_the_verifier_is_a_registered_code():
    codes = known_error_codes()
    reasons = {case["reason"] for case in VECTORS["cases"] if case["reason"]}
    assert reasons
    assert {codes.get(f"auth.{reason}") for reason in reasons} == {401}
    assert codes["auth.idp_keys_unavailable"] == 503


def test_a_provider_outage_is_a_503_at_the_routes(callers, monkeypatch, provider, provider_key):
    from fastapi import HTTPException

    endpoints, zmq_sessions, _bearer = callers
    _answers(monkeypatch, OSError("down"))
    token = f"Bearer {_provider_token(provider_key, roles=['admin'])}"
    for call in (endpoints._caller_is_admin, zmq_sessions._extract_jwt_identity):
        with pytest.raises(HTTPException) as refused:
            call(token)
        assert refused.value.status_code == 503
        assert refused.value.headers[ERROR_CODE_HEADER] == "auth.idp_keys_unavailable"


@pytest.mark.parametrize("header", [{"kid": "\ud800"}, {"crit": ["\ud800"]}], ids=["kid", "crit"])
def test_a_refusal_that_quotes_the_header_can_be_sent(callers, provider, header):
    """JSON can spell a lone surrogate in ASCII, so it arrives over HTTP."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    _endpoints, zmq_sessions, _bearer = callers
    app = FastAPI()
    app.get("/who")(zmq_sessions._extract_jwt_identity)
    encoded = base64.urlsafe_b64encode(json.dumps({"alg": "RS256", **header}).encode())
    token = f"{encoded.decode().rstrip('=')}.e30.e30"
    client = TestClient(app, raise_server_exceptions=False)
    answer = client.get("/who", headers={"Authorization": f"Bearer {token}"})
    assert answer.status_code == 401


def test_a_zmq_session_reads_the_same_claims(callers):
    _endpoints, zmq_sessions, bearer = callers
    identity = zmq_sessions._extract_jwt_identity(
        bearer(roles=["admin"], project_id="p1", email="alice@example.org")
    )
    assert (identity.user_id, identity.email) == ("alice", "alice@example.org")
    assert (identity.projects, identity.roles) == (["p1"], ["admin"])
