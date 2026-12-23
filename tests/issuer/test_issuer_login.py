"""Who logged in (ADR-137 D-8 to D-10, D-17)."""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric.ec import ECDSA
from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature
from cryptography.hazmat.primitives.hashes import SHA256
from issuer_fakes import EC_KEY, OLD_SECRET, OTHER_RSA_KEY, P384_KEY, RSA_KEY, account
from jwt.utils import base64url_encode
from umrs.issuer.refusal import Refusal
from umrs.issuer.service import PROVIDER_CALLS
from umrs.shared import auth

DAY = 86400
TWO_FACTORS = {"acr": "urn:example:2fa"}


def _refusal(call, *args, **kwargs) -> Refusal:
    with pytest.raises(Refusal) as refused:
        call(*args, **kwargs)
    return refused.value


# ── the login at the provider ───────────────────────────────────────────────


def test_a_login_gives_the_canonical_username(institution):
    place = institution()
    login = place.log_in()
    assert login.username == "alice"  # the token said "subject-alice"
    assert login.expires_at == place.clock() + 7 * DAY
    assert login.grant.startswith("umrs-grant-") and len(login.grant) > 50


def test_an_es256_token_is_taken(institution):
    assert institution().log_in(key=EC_KEY, alg="ES256", kid="ec").username == "alice"


def test_the_provider_is_asked_for_what_is_checked(institution):
    place = institution(second_factor={"admins": "report"})
    asked = dict(httpx.URL(place.issuer.start()["authorize_url"]).params)
    assert (asked["max_age"], asked["acr_values"]) == ("3600", "urn:example:2fa")
    assert asked["code_challenge_method"] == "S256"
    quiet = institution()  # nothing about a second factor when it is off
    assert "acr_values" not in quiet.issuer.start()["authorize_url"]


@pytest.mark.parametrize(
    ("claims", "why"),
    [
        ({"iss": "https://other.example.org"}, "wrong_issuer"),
        ({"iss": None}, "wrong_issuer"),
        ({"aud": "another-application"}, "wrong_client"),
        ({"aud": ["umrs-test-client", "another-application"]}, "wrong_client"),
        ({"aud": None}, "wrong_client"),
        ({"azp": "another-application"}, "wrong_client"),
        ({"nonce": "of-another-login"}, "wrong_nonce"),
        ({"nonce": None}, "wrong_nonce"),
        ({"auth_time": None}, "no_login_time"),
        ({"auth_time": True}, "no_login_time"),
        ({"auth_time": "1"}, "no_login_time"),
        ({"exp": None}, "bad_times"),
        ({"iat": 1.5}, "bad_times"),
        ({"sub": None}, "no_subject"),
        ({"sub": ""}, "no_subject"),
        ({"key": OTHER_RSA_KEY}, "bad_signature"),
        ({"kid": "nobody"}, "unknown_key"),
        ({"kid": "encryption"}, "bad_signature"),
        ({"key": "a-shared-secret-of-enough-length-0123", "alg": "HS256"}, "bad_signature"),
        ({"alg": "RS512"}, "bad_signature"),
    ],
)
def test_an_id_token_that_is_not_ours_is_refused(institution, claims, why):
    refused = _refusal(institution().log_in, **claims)
    assert (refused.name, refused.detail) == ("id_token_refused", why)


def test_an_es256_token_has_the_one_curve_of_its_name(institution):
    place = institution()
    begun = place.issuer.start()
    claims = place.provider.claims(begun["authorize_url"])
    signed = ".".join(
        base64url_encode(json.dumps(part).encode()).decode()
        for part in ({"alg": "ES256", "kid": "p384"}, claims)
    )
    r, s = decode_dss_signature(P384_KEY.sign(signed.encode(), ECDSA(SHA256())))
    signature = base64url_encode(r.to_bytes(48, "big") + s.to_bytes(48, "big")).decode()
    code = place.provider.hand_out(begun["authorize_url"], f"{signed}.{signature}")
    refused = _refusal(place.issuer.complete, begun["login"], begun["state"], code)
    assert refused.detail == "bad_signature"


@pytest.mark.parametrize(
    ("claim", "offset", "why"),
    [
        ("exp", -59, None),
        ("exp", -60, "expired"),
        ("iat", 60, None),
        ("iat", 61, "not_yet_valid"),
        ("auth_time", 61, "not_yet_valid"),
        ("auth_time", -3659, None),
        ("auth_time", -3660, "login_too_old"),
    ],
)
def test_the_times_of_an_id_token(institution, claim, offset, why):
    place = institution()
    value = int(place.clock()) + offset
    if why is None:
        assert place.log_in(**{claim: value}).username == "alice"
    else:
        assert _refusal(place.log_in, **{claim: value}).detail == why


def test_a_login_completes_once(institution):
    place = institution()
    begun = place.issuer.start()
    code = place.provider.log_in(begun["authorize_url"])
    place.issuer.complete(begun["login"], begun["state"], code)
    asked = len(place.provider.requests)
    again = place.provider.log_in(begun["authorize_url"])
    assert _refusal(place.issuer.complete, begun["login"], begun["state"], again).name == (
        "not_started"
    )
    assert len(place.provider.requests) == asked  # the provider was not even asked


def test_a_refused_login_is_used_up_too(institution):
    place = institution()
    begun = place.issuer.start()
    bad = place.provider.log_in(begun["authorize_url"], aud="another-application")
    assert _refusal(place.issuer.complete, begun["login"], begun["state"], bad).name == (
        "id_token_refused"
    )
    good = place.provider.log_in(begun["authorize_url"])
    assert _refusal(place.issuer.complete, begun["login"], begun["state"], good).name == (
        "not_started"
    )


def test_two_requests_at_once_complete_one_login(institution):
    place = institution()
    begun = place.issuer.start()
    codes = [place.provider.log_in(begun["authorize_url"]) for _ in range(8)]

    def attempt(code: str) -> str:
        try:
            return place.issuer.complete(begun["login"], begun["state"], code).username
        except Refusal as refused:
            return refused.name

    with ThreadPoolExecutor(8) as threads:
        results = sorted(threads.map(attempt, codes))
    assert results == ["alice", *["not_started"] * 7]


def test_a_login_waits_ten_minutes(institution):
    place = institution()
    begun = place.issuer.start()
    place.clock.value += 600
    code = place.provider.log_in(begun["authorize_url"])
    assert _refusal(place.issuer.complete, begun["login"], begun["state"], code).name == (
        "not_started"
    )


def test_the_code_of_one_login_does_not_complete_another(institution):
    """Whoever sees a code and its state still lacks the ``login`` value."""
    place = institution()
    seen, own = place.issuer.start(), place.issuer.start()
    code = place.provider.log_in(seen["authorize_url"])
    complete = place.issuer.complete
    assert _refusal(complete, own["login"], seen["state"], code).name == "not_started"
    assert _refusal(complete, seen["state"], seen["state"], code).name == "not_started"
    assert _refusal(complete, own["login"], own["state"], code).name == "provider_refused"
    assert complete(seen["login"], seen["state"], place.provider.log_in(seen["authorize_url"]))


def test_a_swapped_id_token_fails_on_its_nonce(institution):
    place = institution()
    first, second = place.issuer.start(), place.issuer.start()
    token = jwt.encode(
        place.provider.claims(first["authorize_url"]), RSA_KEY, "RS256", headers={"kid": "rsa"}
    )
    code = place.provider.hand_out(second["authorize_url"], token)
    refused = _refusal(place.issuer.complete, second["login"], second["state"], code)
    assert refused.detail == "wrong_nonce"


@pytest.mark.parametrize(
    ("answer", "name"),
    [
        (httpx.ConnectError("down"), "provider_unavailable"),
        (httpx.ReadTimeout("slow"), "provider_unavailable"),
        (httpx.Response(500), "provider_unavailable"),
        (httpx.Response(302, headers={"location": "https://x.example"}), "provider_unavailable"),
        (httpx.Response(200, text="<html>"), "provider_unavailable"),
        (httpx.Response(200, text="x" * 70_000), "provider_unavailable"),
        (httpx.Response(200, json=["id_token"]), "id_token_refused"),
        (httpx.Response(200, json={"id_token": 5}), "id_token_refused"),
        (httpx.Response(200, json={"id_token": "a.b.c"}), "id_token_refused"),
        (httpx.Response(400, json={"error": "invalid_grant"}), "provider_refused"),
    ],
)
def test_a_failing_provider_is_a_typed_refusal(institution, answer, name):
    place = institution()
    place.provider.answer = answer
    assert _refusal(place.log_in).name == name


def test_a_slow_provider_does_not_take_every_thread(institution, monkeypatch):
    place = institution()
    monkeypatch.setattr(place.issuer, "_provider_calls", threading.BoundedSemaphore(1))
    waiting, go_on = threading.Event(), threading.Event()
    exchange = place.issuer._provider.id_token

    def slow(*args):
        waiting.set()
        assert go_on.wait(20)
        return exchange(*args)

    monkeypatch.setattr(place.issuer._provider, "id_token", slow)
    grants = [place.issuer.start() for _ in range(2)]
    codes = [place.provider.log_in(begun["authorize_url"]) for begun in grants]

    def complete(index: int):
        begun = grants[index]
        return place.issuer.complete(begun["login"], begun["state"], codes[index])

    with ThreadPoolExecutor(1) as threads:
        first = threads.submit(complete, 0)
        try:
            assert waiting.wait(20)
            refused = _refusal(complete, 1)
        finally:
            go_on.set()
        assert first.result(20).username == "alice"
    assert (refused.name, refused.detail) == ("provider_unavailable", "busy")
    assert complete(1).username == "alice"  # refused before the login was used up
    assert PROVIDER_CALLS < 40  # the worker threads of the server


def test_unreadable_provider_keys_are_an_outage(institution, monkeypatch):
    def down(_url):
        raise OSError("down")

    place = institution()
    monkeypatch.setattr(auth, "_fetch_jwks", down)
    refused = _refusal(place.log_in)
    assert (refused.name, refused.error.http_status) == ("provider_unavailable", 503)


def test_no_provider_means_no_such_login(institution):
    issuer = institution().issuer
    issuer._provider = None
    assert _refusal(issuer.start).name == "method_off"
    assert _refusal(issuer.complete, "l", "s", "c").name == "method_off"


# ── whose login it is ───────────────────────────────────────────────────────


def test_an_unknown_identity_gets_no_account(institution, audit):
    refused = _refusal(institution().log_in, sub="stranger")
    assert refused.name == "identity_unknown"
    assert refused.subject == "stranger"  # the administrator can link it


def test_a_username_is_a_subject_only_where_no_record_says_otherwise(institution):
    place = institution()
    assert place.log_in(sub="bob").username == "bob"
    # Alice's records name her subject, so somebody called "alice" is not her.
    assert _refusal(place.log_in, sub="alice").name == "identity_ambiguous"


def test_records_that_disagree_are_refused(institution):
    place = institution()
    place.store.put(account("site-b", "carol", subject="subject-carol"))
    place.store.put(account("site-a", "carol", subject="another-carol"))
    assert _refusal(place.log_in, sub="subject-carol").name == "identity_ambiguous"
    place.store.put(account("site-b", "alice2", subject="subject-dora"))
    place.store.put(account("site-a", "dora", subject="subject-dora"))
    assert _refusal(place.log_in, sub="subject-dora").name == "identity_ambiguous"


def test_a_disabled_account_cannot_log_in(institution):
    place = institution()
    place.store.put(account("site-a", "alice", subject="subject-alice", disabled=True))
    assert place.log_in().username == "alice"  # site-b still has her
    place.store.put(account("site-b", "alice", subject="subject-alice", disabled=True))
    assert _refusal(place.log_in).name == "account_disabled"


def test_another_claim_can_name_the_person(institution, tmp_path):
    from issuer_fakes import settings

    provider = {**settings(tmp_path)["provider"], "subject_claim": "employee"}
    place = institution(provider=provider)
    assert place.log_in(sub="opaque", employee="subject-alice").username == "alice"
    assert _refusal(place.log_in).detail == "no_subject"


# ── the second factor ───────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("claims", "proven"),
    [
        ({"acr": "urn:example:2fa"}, True),
        ({"acr": "urn:example:1fa"}, False),
        ({"acr": "urn:example:1fa", "amr": ["mfa"]}, False),  # acr decides when present
        ({"acr": ["urn:example:2fa"]}, False),
        ({"acr": ""}, False),
        ({"amr": ["pwd", "mfa"]}, True),
        ({"amr": ["pwd"]}, False),
        ({"amr": "mfa"}, False),
        ({"amr": [["mfa"]]}, False),
        ({"amr": None}, False),
    ],
)
def test_only_the_signed_claim_proves_a_second_factor(institution, claims, proven):
    place = institution(second_factor={"everyone": "enforce"})
    if proven:
        assert place.log_in(**claims).second_factor
    else:
        assert _refusal(place.log_in, **claims).name == "second_factor_required"


def test_administrators_can_be_asked_first(institution, audit):
    place = institution(second_factor={"admins": "enforce", "everyone": "report"})
    assert not place.log_in().second_factor
    assert audit[-1]["details"]["second_factor"] == "missing"
    assert _refusal(place.log_in, sub="bob").name == "second_factor_required"
    assert place.log_in(sub="bob", **TWO_FACTORS).second_factor


# ── an older platform token as proof ────────────────────────────────────────


def _old_token(secret: str = OLD_SECRET, algorithm: str = "HS256", **claims) -> str:
    body = {"sub": "alice", "exp": int(time.time()) + 3 * DAY, "roles": ["admin"], **claims}
    headers = {"typ": claims.pop("typ")} if "typ" in claims else None
    body = {name: value for name, value in body.items() if value is not None and name != "typ"}
    return jwt.encode(body, secret, algorithm, headers=headers)


def test_an_old_token_is_off_unless_switched_on(institution):
    assert _refusal(institution().issuer.accept_old_token, _old_token()).name == "method_off"


def test_an_old_token_is_accepted_once_and_not_beyond_its_expiry(institution):
    place = institution(old_tokens="accept")
    ends = int(time.time()) + 3 * DAY
    token = _old_token(exp=ends)
    login = place.issuer.accept_old_token(token)
    assert (login.username, login.expires_at, login.second_factor) == ("alice", ends, False)
    assert place.issuer.exchange(login.grant, "site-a").roles == ["user"]  # as the record says
    assert _refusal(place.issuer.accept_old_token, token).name == "old_token_used"


def test_another_spelling_of_a_used_token_gives_no_second_login(institution):
    place = institution(old_tokens="accept")
    token = _old_token()
    place.issuer.accept_old_token(token)
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
    respelt = token[:-1] + alphabet[alphabet.index(token[-1]) ^ 1]
    for other in (respelt, token + "="):
        name = _refusal(place.issuer.accept_old_token, other).name
        assert name in ("old_token_used", "old_token_refused")


def test_an_old_token_used_at_once_gives_one_grant(institution):
    place, token = institution(old_tokens="accept"), _old_token()

    def attempt(_index: int) -> str:
        try:
            return place.issuer.accept_old_token(token).username
        except Refusal as refused:
            return refused.name

    with ThreadPoolExecutor(6) as threads:
        assert sorted(threads.map(attempt, range(6))) == ["alice", *["old_token_used"] * 5]


def test_a_long_old_token_gives_an_ordinary_grant(institution):
    place = institution(old_tokens="accept")
    login = place.issuer.accept_old_token(_old_token(exp=10**400))
    assert login.expires_at == place.clock() + 7 * DAY


@pytest.mark.parametrize(
    ("changes", "why"),
    [
        ({"exp": 1000}, "expired"),
        ({"exp": None}, "invalid"),
        ({"sub": None}, "invalid"),
        ({"sub": ""}, "invalid"),  # would name every record without a link
        ({"secret": "somebody-else-signed-this-0123456789"}, "invalid"),
        ({"algorithm": "HS512"}, "invalid"),
        ({"typ": "umrs-site+jwt"}, "invalid"),
    ],
)
def test_an_invalid_old_token_is_refused(institution, changes, why):
    refused = _refusal(
        institution(old_tokens="accept").issuer.accept_old_token, _old_token(**changes)
    )
    assert (refused.name, refused.detail) == ("old_token_refused", why)


@pytest.mark.parametrize("sub", ["stranger", "alice", "bob"])
def test_an_old_token_does_not_get_around_the_rules(institution, sub):
    place = institution(old_tokens="accept", second_factor={"admins": "enforce"})
    place.store.put(
        *(
            account(site, "alice", subject="subject-alice", disabled=True)
            for site in ("site-a", "site-b")
        )
    )
    wanted = {
        "stranger": "identity_unknown",
        "alice": "account_disabled",
        "bob": "second_factor_required",
    }
    token = _old_token(sub=sub)
    assert _refusal(place.issuer.accept_old_token, token).name == wanted[sub]
    # Refused before it counted as used.
    assert _refusal(place.issuer.accept_old_token, token).name == wanted[sub]


def test_an_old_token_does_not_choose_between_two_people(institution):
    place = institution(old_tokens="accept")
    place.store.put(
        account("site-a", "carol", subject="subject-carol"),
        account("site-b", "carol", subject="another-carol", role="admin"),
    )
    accept = place.issuer.accept_old_token
    assert _refusal(accept, _old_token(sub="carol")).name == "identity_ambiguous"
    place.store.put(account("site-b", "carol", role="admin"))
    grant = accept(_old_token(sub="carol")).grant
    # A disagreement that appears later counts as well.
    place.store.put(account("site-b", "carol", subject="another-carol", role="admin"))
    for site in ("site-a", "site-b"):
        assert _refusal(place.issuer.exchange, grant, site).name == "identity_ambiguous"


def test_an_old_token_opens_every_record_of_its_username(institution):
    """Linking the records one by one logs nobody out (D-17)."""
    place = institution(old_tokens="accept")
    place.store.put(account("site-b", "bob"))
    grant = place.issuer.accept_old_token(_old_token(sub="bob")).grant
    place.store.put(account("site-b", "bob", subject="subject-bob"))
    for site in ("site-a", "site-b"):
        assert place.issuer.exchange(grant, site).username == "bob"


def test_an_old_token_that_names_a_subject_opens_the_linked_record_only(institution):
    place = institution(old_tokens="accept")
    place.store.put(account("site-b", "bob", subject="subject-mallory"))
    grant = place.issuer.accept_old_token(_old_token(sub="subject-mallory")).grant
    assert place.issuer.exchange(grant, "site-b").roles == ["user"]
    assert _refusal(place.issuer.exchange, grant, "site-a").name == "identity_ambiguous"


# ── what is kept ────────────────────────────────────────────────────────────


def test_no_secret_is_stored_audited_or_logged(institution, audit, caplog):
    caplog.set_level("DEBUG")
    place = institution(old_tokens="accept")
    begun = place.issuer.start()
    code = place.provider.log_in(begun["authorize_url"])
    login = place.issuer.complete(begun["login"], begun["state"], code)
    token = place.issuer.exchange(login.grant, "site-a").token
    old = _old_token()
    second = place.issuer.accept_old_token(old)
    place.issuer.logout(login.grant)
    asked = dict(httpx.URL(begun["authorize_url"]).params)
    sent = place.provider.requests[-1]
    kept = place.store.stored_text() + json.dumps(audit) + caplog.text
    assert [row["event"] for row in audit] == [
        "login.granted",
        "login.site_token",
        "login.granted",
        "login.revoked",
    ]
    for secret in (
        *(begun["login"], begun["state"], asked["nonce"], code, sent["code_verifier"]),
        *(login.grant, second.grant, *token.split("."), *old.split(".")[1:]),
    ):
        assert secret not in kept
