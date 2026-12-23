"""What a login grant gives, and how it ends (ADR-137 D-2 to D-7)."""

from __future__ import annotations

import time
from dataclasses import replace

import jwt
import pytest
from issuer_fakes import ISSUER, account
from umrs.issuer.keys import public_key_file
from umrs.issuer.refusal import Refusal
from umrs.shared import site_tokens

HOUR, DAY = 3600, 86400
TWO_FACTORS = {"acr": "urn:example:2fa"}


def _name(call, *args, **kwargs) -> str:
    with pytest.raises(Refusal) as refused:
        call(*args, **kwargs)
    return refused.value.name


def _claims(token: str) -> dict:
    return jwt.decode(token, options={"verify_signature": False})


@pytest.fixture
def at_site(tmp_path, monkeypatch):
    """The verifier of one site, with the public key file the issuer writes."""
    monkeypatch.setattr(site_tokens, "_key_files", {})

    def verify(place, token: str, site: str, *, keys_of: str | None = None) -> dict:
        path = tmp_path / f"{site}-{keys_of}.json"
        keys = place.issuer.config.sites[keys_of or site].published_keys()
        path.write_text(public_key_file(keys))
        settings = site_tokens.SiteTokenSettings(path, frozenset({site}), ISSUER)
        return site_tokens.verify_site_token(token, settings, now=place.clock())

    return verify


# ── the token of a site ─────────────────────────────────────────────────────


def test_one_login_gives_a_token_for_each_site(institution, at_site):
    place = institution()
    grant = place.log_in().grant
    for site in ("site-a", "site-b"):
        issued = place.issuer.exchange(grant, site)
        claims = at_site(place, issued.token, site)
        assert (claims["sub"], claims["aud"], claims["iss"]) == ("alice", site, ISSUER)
        assert claims["exp"] - claims["iat"] == HOUR
        assert claims["roles"] == issued.roles == ["user"]
        assert (claims["project_id"], claims["project_memberships"]) == ("p1", ["p1", "p2"])


def test_a_token_of_one_site_is_refused_at_another(institution, at_site):
    place = institution()
    token = place.issuer.exchange(place.log_in().grant, "site-a").token
    with pytest.raises(site_tokens.SiteTokenError) as refused:
        at_site(place, token, "site-b")
    assert refused.value.reason == "unknown_key"
    # Even a site that was given the wrong key file by mistake refuses it.
    with pytest.raises(site_tokens.SiteTokenError) as refused:
        at_site(place, token, "site-b", keys_of="site-a")
    assert refused.value.reason == "wrong_site"


def test_every_token_has_its_own_id(institution):
    place = institution()
    grant = place.log_in().grant
    ids = {_claims(place.issuer.exchange(grant, "site-a").token)["jti"] for _ in range(5)}
    assert len(ids) == 5


def test_a_record_without_projects_or_mail_names_none(institution):
    place = institution()
    place.store.put(account("site-a", "eve", projects=(), email=""))
    grant = place.log_in(sub="eve").grant
    claims = _claims(place.issuer.exchange(grant, "site-a").token)
    assert not {"project_id", "project_memberships", "email"} & claims.keys()
    assert place.issuer.sites(grant)[0]["account"] == "enabled"  # as the guide says


# ── the record of the target site decides ───────────────────────────────────


def test_the_record_of_the_target_site_is_read_each_time(institution):
    place = institution()
    grant = place.log_in().grant
    assert place.issuer.exchange(grant, "site-a").roles == ["user"]
    place.store.put(account("site-a", "alice", subject="subject-alice", disabled=True))
    assert _name(place.issuer.exchange, grant, "site-a") == "account_disabled"
    assert place.issuer.exchange(grant, "site-b").site == "site-b"


def test_no_record_at_a_site_means_no_token(institution):
    place = institution()
    grant = place.log_in(sub="bob").grant
    assert _name(place.issuer.exchange, grant, "site-b") == "account_absent"
    assert _name(place.issuer.exchange, grant, "site-c") == "site_unknown"


def test_every_site_is_listed_with_the_state_of_the_account(institution):
    place = institution()

    def states(grant: str) -> dict[str, str]:
        return {site["name"]: site["account"] for site in place.issuer.sites(grant)}

    alice, bob = place.log_in().grant, place.log_in(sub="bob").grant
    assert states(alice) == {"site-a": "enabled", "site-b": "enabled"}
    assert states(bob) == {"site-a": "enabled", "site-b": "absent"}
    place.store.put(account("site-b", "alice", subject="subject-alice", disabled=True))
    assert states(alice) == {"site-a": "enabled", "site-b": "disabled"}
    place.store.put(account("site-b", "alice"))
    assert states(alice) == {"site-a": "enabled", "site-b": "not_linked"}
    assert place.issuer.sites(alice)[0] == {
        "name": "site-a",
        "label": "SITE-A",
        "path": "/site-a",
        "account": "enabled",
    }


def test_a_link_at_one_site_does_not_open_the_name_at_another(institution):
    """The same name at two sites can be two people."""
    place = institution()
    place.store.put(
        account("site-a", "tanaka", subject="subject-tanaka"),
        account("site-b", "tanaka", role="admin"),
        account("site-b", "bob", subject="subject-mallory"),
    )
    tanaka = place.log_in(sub="subject-tanaka").grant
    assert place.issuer.exchange(tanaka, "site-a").roles == ["user"]
    assert _name(place.issuer.exchange, tanaka, "site-b") == "identity_ambiguous"
    mallory = place.log_in(sub="subject-mallory").grant  # "bob" of site-a is somebody else
    assert _name(place.issuer.exchange, mallory, "site-a") == "identity_ambiguous"
    assert place.issuer.exchange(mallory, "site-b").roles == ["user"]


def test_the_second_factor_of_an_account_not_opened_is_not_asked(institution):
    place = institution(second_factor={"admins": "enforce"})
    place.store.put(
        account("site-a", "tanaka", subject="subject-tanaka"),
        account("site-b", "tanaka", role="admin"),
    )
    assert place.log_in(sub="subject-tanaka").username == "tanaka"


def test_a_removed_link_ends_what_it_gave(institution):
    place = institution()
    grant = place.log_in().grant
    place.store.put(account("site-a", "alice"))
    assert _name(place.issuer.exchange, grant, "site-a") == "identity_ambiguous"
    assert place.issuer.exchange(grant, "site-b")  # still linked there


def test_a_username_as_subject_stops_when_a_record_names_somebody(institution):
    place = institution()
    grant = place.log_in(sub="bob").grant
    assert place.issuer.exchange(grant, "site-a")
    place.store.put(account("site-b", "bob", subject="subject-bob"))
    for site in ("site-a", "site-b"):
        assert _name(place.issuer.exchange, grant, site) == "identity_ambiguous"


def test_an_account_linked_to_somebody_else_later_is_not_opened(institution):
    place = institution()
    grant = place.log_in().grant
    place.store.put(account("site-b", "alice", subject="another-alice"))
    assert _name(place.issuer.exchange, grant, "site-b") == "identity_ambiguous"
    assert place.issuer.exchange(grant, "site-a")


def test_the_admin_role_is_per_site(institution):
    place = institution()
    place.store.put(account("site-b", "bob"))
    grant = place.log_in(sub="bob").grant
    assert place.issuer.exchange(grant, "site-a").roles == ["admin"]
    assert place.issuer.exchange(grant, "site-b").roles == ["user"]
    place.store.put(account("site-a", "bob"))  # demoted
    assert place.issuer.exchange(grant, "site-a").roles == ["user"]


def test_a_service_account_keeps_its_role(institution):
    place = institution()
    place.store.put(account("site-a", "robot", role="service"))
    assert place.issuer.exchange(place.log_in(sub="robot").grant, "site-a").roles == ["service"]


def test_admin_rights_end_eight_hours_after_the_login(institution):
    place = institution()
    login_time = int(place.clock()) - 1800
    grant = place.log_in(sub="bob", auth_time=login_time).grant
    place.clock.value = login_time + 7.5 * HOUR
    late = _claims(place.issuer.exchange(grant, "site-a").token)
    assert (late["roles"], late["exp"]) == (["admin"], login_time + 8 * HOUR)
    place.clock.value = login_time + 8 * HOUR - 59
    assert place.issuer.exchange(grant, "site-a").roles == ["user"]
    place.clock.value = login_time + 6 * DAY
    assert place.issuer.exchange(grant, "site-a").roles == ["user"]


def test_an_administrator_without_a_second_factor_is_refused(institution):
    """Also with a grant from before the switch, and after a promotion."""
    place = institution()
    admin, user = place.log_in(sub="bob").grant, place.log_in().grant
    strict = institution(second_factor={"admins": "enforce"})
    assert _name(strict.issuer.exchange, admin, "site-a") == "second_factor_required"
    assert strict.issuer.exchange(user, "site-a").roles == ["user"]
    place.store.put(account("site-a", "alice", subject="subject-alice", role="admin"))
    assert _name(strict.issuer.exchange, user, "site-a") == "second_factor_required"
    proven = strict.log_in(**TWO_FACTORS).grant
    assert strict.issuer.exchange(proven, "site-a").roles == ["admin"]


# ── the end of a grant ──────────────────────────────────────────────────────


def test_a_grant_ends_after_seven_days_and_so_do_its_tokens(institution):
    place = institution()
    login = place.log_in()
    place.clock.value += 7 * DAY - 600
    assert place.issuer.exchange(login.grant, "site-a").expires_at == login.expires_at
    place.clock.value += 600
    assert _name(place.issuer.exchange, login.grant, "site-a") == "grant_expired"
    assert _name(place.issuer.sites, login.grant) == "grant_expired"


def test_logout_ends_one_login(institution, audit):
    place = institution()
    first, second = place.log_in().grant, place.log_in().grant
    assert place.issuer.logout(first)
    assert (audit[-1]["event"], audit[-1]["actor"]) == ("login.revoked", "alice")
    assert _name(place.issuer.exchange, first, "site-a") == "grant_revoked"
    assert place.issuer.exchange(second, "site-a")
    assert not place.issuer.logout(first)
    assert not place.issuer.logout("umrs-grant-unknown")


def test_an_administrator_ends_every_login_of_a_person(institution, audit):
    place = institution()
    grants = [place.log_in().grant for _ in range(2)]
    other = place.log_in(sub="bob").grant
    assert place.issuer.revoke_user("alice") == 2
    assert audit[-1]["details"]["count"] == 2
    assert {_name(place.issuer.exchange, grant, "site-a") for grant in grants} == {"grant_revoked"}
    assert place.issuer.exchange(other, "site-a")


@pytest.mark.parametrize("how", ["disabled", "deleted"])
def test_the_end_of_an_account_ends_its_logins_for_good(institution, audit, how):
    place = institution()
    grant, other = place.log_in().grant, place.log_in(sub="bob").grant
    records = [account(site, "alice", subject="subject-alice") for site in ("site-a", "site-b")]
    if how == "disabled":
        place.store.put(*(replace(record, disabled=True) for record in records))
    else:
        place.store.remove("alice")
    place.issuer.sweep()
    row = audit[-1]
    assert (row["actor"], row["details"]["reason"]) == ("issuer", "account_disabled")
    place.store.put(*records)  # enabled again, or somebody new under the old name
    assert _name(place.issuer.exchange, grant, "site-a") == "grant_revoked"
    assert place.issuer.exchange(other, "site-a")


def test_an_account_disabled_at_one_site_keeps_its_login(institution):
    place = institution()
    grant = place.log_in().grant
    place.store.put(account("site-a", "alice", subject="subject-alice", disabled=True))
    place.issuer.sweep()
    assert place.issuer.exchange(grant, "site-b")


def test_a_login_begun_and_left_is_swept(institution):
    place = institution()
    place.issuer.start()
    place.clock.value += 601
    before = place.store.stored_text()
    place.issuer.sweep()
    if not hasattr(place.store, "starts"):  # the database deletes the row
        assert before and not place.store.stored_text()


def test_requests_are_limited_per_account(institution):
    place = institution(limits={"logins_per_user": 2, "exchanges_per_user": 3})
    grant, other = place.log_in().grant, place.log_in(sub="bob").grant
    place.log_in()
    assert _name(place.log_in) == "rate_limited"
    for _ in range(3):
        place.issuer.exchange(grant, "site-a")
    assert _name(place.issuer.exchange, grant, "site-a") == "rate_limited"
    assert place.issuer.exchange(other, "site-a")
    place.clock.value += 60
    assert place.issuer.exchange(grant, "site-a")


# ── service tokens ──────────────────────────────────────────────────────────


def test_a_service_token_is_for_one_site(institution, at_site, audit):
    place = institution()
    place.store.put(account("site-a", "robot", role="service"))
    issued = place.issuer.service_token("robot", "site-a", 30)
    claims = at_site(place, issued.token, "site-a")
    assert (claims["exp"] - claims["iat"], claims["roles"]) == (30 * DAY, ["service"])
    row = audit[-1]
    assert (row["event"], row["details"]["jti"]) == ("login.service_token", claims["jti"])
    assert issued.token not in str(audit)
    with pytest.raises(site_tokens.SiteTokenError):
        at_site(place, issued.token, "site-b", keys_of="site-a")


@pytest.mark.parametrize("days", [31, 0, -1])
def test_a_service_token_is_never_longer_than_the_limit(institution, days):
    assert _name(institution().issuer.service_token, "alice", "site-a", days) == "bad_request"


def test_a_service_token_needs_an_enabled_record_there(institution):
    place = institution()
    make = place.issuer.service_token
    assert _name(make, "robot", "site-a", 1) == "account_absent"
    assert _name(make, "bob", "site-b", 1) == "account_absent"
    place.store.put(account("site-a", "alice", disabled=True))
    assert _name(make, "alice", "site-a", 1) == "account_disabled"


def test_a_service_token_needs_no_link(institution):
    """The operator names the record; nobody logged in."""
    place = institution()
    place.store.put(account("site-b", "bob", subject="subject-bob"))
    assert place.issuer.service_token("bob", "site-a", 1).username == "bob"
    assert place.issuer.service_token("bob", "site-b", 1).username == "bob"


def test_a_service_token_is_admin_only_when_asked_and_recorded(institution):
    make = institution().issuer.service_token
    assert make("bob", "site-a", 1).roles == ["user"]
    assert make("bob", "site-a", 1, admin=True).roles == ["admin"]
    assert _name(lambda: make("alice", "site-a", 1, admin=True)) == "bad_request"


def test_the_clock_of_the_tests_is_near_the_real_one(institution):
    """PyJWT reads the real one for older tokens."""
    assert abs(institution().clock() - time.time()) < 60
