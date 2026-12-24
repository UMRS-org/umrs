"""A login with a FIDO2 security key and its PIN (ADR-137 D-11)."""

from __future__ import annotations

import base64
import json
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor

import pytest
from issuer_fakes import ISSUER, account, read_config, settings
from soft_key import PIN, PLAIN, SK_ECDSA, SK_ED25519, TOUCH, SoftKey, string
from starlette.testclient import TestClient
from umrs.issuer.app import create_app
from umrs.issuer.config import ConfigError
from umrs.issuer.refusal import Refusal
from umrs.issuer.security_key import check_signature, enrolment_text, login_text, read_public_key
from umrs.issuer.service import KEY_CHALLENGE_SEC, KEY_CHANGE_SEC, MOST_KEYS

ACCEPT = {"security_keys": "accept"}
TWO_FACTORS = {"acr": "urn:example:2fa"}
TEXT = login_text(ISSUER, "challenge")


def _refusal(call, *args, **kwargs) -> Refusal:
    with pytest.raises(Refusal) as refused:
        call(*args, **kwargs)
    return refused.value


def _why(call, *args, **kwargs) -> tuple[str, str]:
    refused = _refusal(call, *args, **kwargs)
    return refused.name, refused.detail


def _enrol(place, key, grant):
    begun = place.issuer.start_key_enrolment(grant)
    text = enrolment_text(ISSUER, begun["username"], begun["challenge"])
    return place.issuer.add_key(grant, begun["challenge"], key.sign(text))


def _log_in(place, key, **how):
    challenge = place.issuer.start_key_login()["challenge"]
    signature = key.sign(login_text(ISSUER, challenge), **how)
    return place.issuer.complete_key_login(challenge, signature)


@pytest.fixture
def enrolled(institution):
    """An issuer that accepts keys, and Alice's key."""

    def build(kind: str = SK_ED25519, **changes):
        place, key = institution(**{**ACCEPT, **changes}), SoftKey(kind)
        assert _enrol(place, key, place.log_in(**TWO_FACTORS).grant) == key.fingerprint
        return place, key

    return build


# ── the signature ───────────────────────────────────────────────────────────


@pytest.mark.parametrize("hash_name", ["sha256", "sha512"])
@pytest.mark.parametrize("kind", [SK_ED25519, SK_ECDSA])
def test_a_signature_with_touch_and_pin_is_taken(kind, hash_name):
    key = SoftKey(kind, counter=6)
    proof = check_signature(key.sign(TEXT, hash_name=hash_name), TEXT)
    assert (proof.fingerprint, proof.counter) == (key.fingerprint, 7)


@pytest.mark.parametrize("kind", [SK_ED25519, SK_ECDSA])
def test_openssh_takes_what_the_test_key_signs(kind, tmp_path):
    """So the formats here are OpenSSH's, not only this module's own."""
    program = shutil.which("ssh-keygen")
    if program is None:
        pytest.skip("needs ssh-keygen")
    key = SoftKey(kind)
    body = key.sign(TEXT)
    lines = "\n".join(body[at : at + 70] for at in range(0, len(body), 70))
    signature, signers = tmp_path / "sig", tmp_path / "signers"
    signature.write_text(
        f"-----BEGIN SSH SIGNATURE-----\n{lines}\n-----END SSH SIGNATURE-----\n",
        encoding="ascii",
    )
    signers.write_text(f"alice {key.line}", encoding="ascii")
    verify = [program, "-Y", "verify", "-I", "alice", "-n", "umrs-login-v1"]
    done = subprocess.run(
        [*verify, "-f", str(signers), "-s", str(signature)],
        input=TEXT,
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert key.fingerprint.encode() in done.stdout


@pytest.mark.parametrize("kind", [SK_ED25519, SK_ECDSA])
@pytest.mark.parametrize(
    ("how", "why"),
    [
        ({"flags": TOUCH}, "no_pin"),
        ({"flags": PIN}, "no_touch"),
        ({"flags": 0}, "no_touch"),
        # The flags and the counter are under the key's signature.
        ({"flags": TOUCH, "claims": {"flags": TOUCH | PIN}}, "bad_signature"),
        ({"claims": {"counter": 99}}, "bad_signature"),
        ({"namespace": "umrs-intent-v1@example.org"}, "namespace"),
        ({"namespace": "umrs-login-v1\0"}, "namespace"),
        ({"namespace": "file"}, "namespace"),
        ({"hash_name": "sha1"}, "format"),
        ({"reserved": b"x"}, "format"),
        ({"more": b"\0"}, "format"),
    ],
)
def test_a_signature_that_proves_less_is_refused(kind, how, why):
    assert _why(check_signature, SoftKey(kind).sign(TEXT, **how), TEXT) == ("key_refused", why)


def test_the_text_and_the_key_have_to_be_the_signed_ones():
    key, other = SoftKey(), SoftKey()
    for text in (
        login_text("https://other.example.org", "challenge"),
        login_text(ISSUER, "another"),
        enrolment_text(ISSUER, "alice", "challenge"),
    ):
        assert _why(check_signature, key.sign(text), TEXT) == ("key_refused", "bad_signature")
    forged = other.with_blob_of(key).sign(TEXT)
    assert _why(check_signature, forged, TEXT) == ("key_refused", "bad_signature")


def test_a_key_for_a_web_site_or_without_hardware_is_refused():
    plain, web = SoftKey(PLAIN), SoftKey(application=b"example.org")
    assert _why(check_signature, plain.sign(TEXT), TEXT) == ("key_refused", "key_type")
    assert _why(check_signature, web.sign(TEXT), TEXT) == ("key_refused", "application")
    assert _why(read_public_key, plain.line) == ("key_refused", "key_type")
    assert _why(read_public_key, web.line) == ("key_refused", "application")


@pytest.mark.parametrize("kind", [SK_ED25519, SK_ECDSA])
def test_a_signature_is_read_to_its_last_byte(kind):
    whole = SoftKey(kind).signature(TEXT)
    cut = [whole[:length] for length in range(len(whole))]
    for blob in (*cut, whole + b"\0", whole + whole, b"SSHSIG\0\0\0\2" + whole[10:]):
        encoded = base64.b64encode(blob).decode()
        assert _refusal(check_signature, encoded, TEXT).name == "key_refused"
    check_signature(base64.b64encode(whole).decode(), TEXT)


@pytest.mark.parametrize(
    "text", ["", "a", "%%%%", "-----BEGIN", "\N{SNOWMAN}", base64.b64encode(b"x" * 99).decode()]
)
def test_what_is_no_signature_is_typed(text):
    assert _why(check_signature, text, TEXT) == ("key_refused", "format")


@pytest.mark.parametrize(
    "raw",
    [
        b"",
        string(b"\1"),
        string(b"\0") + string(b"\1"),  # r = 0
        string(b"\xff") + string(b"\1"),  # r < 0
        string(b"\1" * 40) + string(b"\1"),
        string(b"\1") * 3,
    ],
)
def test_a_malformed_ecdsa_signature_is_typed(monkeypatch, raw):
    key = SoftKey(SK_ECDSA)
    monkeypatch.setattr(SoftKey, "_raw", lambda *_: raw)
    assert _why(check_signature, key.sign(TEXT), TEXT) == ("key_refused", "format")


def test_a_public_key_file_is_read(tmp_path):
    for kind in (SK_ED25519, SK_ECDSA):
        key = SoftKey(kind)
        assert read_public_key(key.line).fingerprint == key.fingerprint
        name, blob = key.line.split()[:2]
        longer = base64.b64encode(key.blob + b"\0").decode()
        other = SK_ECDSA if kind == SK_ED25519 else SK_ED25519
        for line in ("", name, key.line * 2, f"{name} {longer}", f"{other} {blob}", f"{name} %"):
            assert _why(read_public_key, line) == ("key_refused", "format")


# ── the login ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize("kind", [SK_ED25519, SK_ECDSA])
def test_a_key_login_proves_a_second_factor(enrolled, audit, kind):
    place, key = enrolled(kind, second_factor={"everyone": "enforce"})
    login = _log_in(place, key)
    assert (login.username, login.second_factor) == ("alice", True)
    row = audit[-1]
    assert (row["event"], row["actor"]) == ("login.granted", "alice")
    said = {name: row["details"][name] for name in ("method", "second_factor", "key")}
    assert said == {"method": "security_key", "second_factor": "proven", "key": key.fingerprint}
    assert place.issuer.exchange(login.grant, "site-a").roles == ["user"]


def test_a_challenge_is_good_once_even_when_the_proof_was_not(enrolled):
    place, key = enrolled()
    challenge = place.issuer.start_key_login()["challenge"]
    signature = key.sign(login_text(ISSUER, challenge))
    place.issuer.complete_key_login(challenge, signature)
    assert _refusal(place.issuer.complete_key_login, challenge, signature).name == "not_started"
    challenge = place.issuer.start_key_login()["challenge"]
    weak = key.sign(login_text(ISSUER, challenge), flags=TOUCH)
    assert _why(place.issuer.complete_key_login, challenge, weak) == ("key_refused", "no_pin")
    good = key.sign(login_text(ISSUER, challenge))
    assert _refusal(place.issuer.complete_key_login, challenge, good).name == "not_started"


def test_a_challenge_ends(enrolled):
    place, key = enrolled()
    begun = place.issuer.start_key_login()
    assert begun["expires_in"] == KEY_CHALLENGE_SEC
    place.clock.value += KEY_CHALLENGE_SEC
    signature = key.sign(login_text(ISSUER, begun["challenge"]))
    refused = _refusal(place.issuer.complete_key_login, begun["challenge"], signature)
    assert refused.name == "not_started"


def test_one_of_two_uses_at_once_wins(enrolled):
    place, key = enrolled()
    challenge = place.issuer.start_key_login()["challenge"]
    signatures = [key.sign(login_text(ISSUER, challenge)) for _ in range(6)]

    def use(signature: str) -> str:
        try:
            return place.issuer.complete_key_login(challenge, signature).username
        except Refusal as refused:
            return refused.name

    with ThreadPoolExecutor(6) as threads:
        results = sorted(threads.map(use, signatures))
    assert results == ["alice", *["not_started"] * 5]


def test_a_challenge_is_for_its_purpose_and_its_account(enrolled):
    place, key = enrolled()
    grant = place.log_in(**TWO_FACTORS).grant
    login = place.issuer.start_key_login()["challenge"]
    adding = place.issuer.start_key_enrolment(grant)["challenge"]
    new = SoftKey()
    for text in (login_text(ISSUER, adding), enrolment_text(ISSUER, "alice", adding)):
        refused = _refusal(place.issuer.complete_key_login, adding, key.sign(text))
        assert refused.name == "not_started"
    refused = _refusal(
        place.issuer.add_key, grant, login, new.sign(enrolment_text(ISSUER, "alice", login))
    )
    assert refused.name == "not_started"
    place.store.put(account("site-a", "bob", subject="subject-bob"))
    bob = place.log_in(sub="subject-bob", **TWO_FACTORS).grant
    signature = new.sign(enrolment_text(ISSUER, "bob", adding))
    assert _refusal(place.issuer.add_key, bob, adding, signature).name == "not_started"
    # None of these used up what they did not name.
    signature = new.sign(enrolment_text(ISSUER, "alice", adding))
    assert place.issuer.add_key(grant, adding, signature) == new.fingerprint


def test_an_unknown_key_is_refused_only_after_its_signature(enrolled, audit):
    place, _key = enrolled()
    stranger = SoftKey()
    assert _why(_log_in, place, stranger) == ("key_unknown", "unknown")
    assert _why(_log_in, place, stranger, flags=TOUCH) == ("key_refused", "no_pin")


def test_the_counter_has_to_rise(enrolled):
    place, key = enrolled()
    _log_in(place, key)
    _log_in(place, key)
    key.counter -= 1  # a copy of the key that has not seen the last use
    refused = _refusal(_log_in, place, key)
    assert (refused.name, refused.detail, refused.user) == ("key_refused", "counter", "alice")
    _log_in(place, key)


def test_a_key_without_a_counter_can_be_used(institution):
    place = institution(**ACCEPT)
    key = SoftKey(counter=-1)
    _enrol(place, key, place.log_in(**TWO_FACTORS).grant)
    for _ in range(2):
        key.counter = -1
        assert _log_in(place, key).username == "alice"
    key.counter = 4
    _log_in(place, key)
    key.counter = -1  # a counter that was seen does not go away
    assert _why(_log_in, place, key) == ("key_refused", "counter")


def test_a_disabled_account_is_refused_and_its_keys_end_for_good(enrolled, audit):
    place, key = enrolled()
    sites = ("site-a", "site-b")
    alice = [account(site, "alice", subject="subject-alice") for site in sites]
    off = [account(site, "alice", subject="subject-alice", disabled=True) for site in sites]
    place.store.put(*off)
    assert _refusal(_log_in, place, key).name == "account_disabled"
    place.issuer.sweep()
    assert [row["event"] for row in audit[-2:]] == ["login.revoked", "login.key_removed"]
    place.store.put(*alice)
    assert _why(_log_in, place, key) == ("key_unknown", "removed")
    place.store.remove("alice")
    assert place.issuer.keys_of("alice") == []


def test_a_key_opens_what_the_login_that_added_it_opens(enrolled):
    """Removing or changing the link of a record ends the key there too."""
    place, key = enrolled()
    place.store.put(account("site-b", "alice"))  # the same name, not linked
    grant = _log_in(place, key).grant
    assert place.issuer.exchange(grant, "site-a").username == "alice"
    assert _refusal(place.issuer.exchange, grant, "site-b").name == "identity_ambiguous"
    place.store.put(account("site-a", "alice"))
    assert _refusal(_log_in, place, key).name == "identity_ambiguous"
    place.store.put(account("site-a", "alice", subject="of-somebody-else"))
    assert _refusal(_log_in, place, key).name == "identity_ambiguous"
    place.store.remove("alice")
    assert _refusal(_log_in, place, key).name == "identity_unknown"


# ── adding and removing keys ────────────────────────────────────────────────


@pytest.mark.parametrize("mode", ["off", "report", "enforce"])
def test_one_factor_adds_no_key(institution, mode):
    """A key counts as a second factor, so it takes one to add it."""
    place = institution(**ACCEPT, second_factor={"admins": mode}, old_tokens="accept")
    grant = place.log_in().grant
    assert _refusal(place.issuer.start_key_enrolment, grant).name == "second_factor_required"
    refused = _refusal(place.issuer.add_key, grant, "c", "s")
    assert refused.name == "second_factor_required"


def test_an_old_login_adds_no_key(institution):
    place = institution(**ACCEPT)
    grant = place.log_in(**TWO_FACTORS).grant
    begun = place.issuer.start_key_enrolment(grant)
    place.clock.value += KEY_CHANGE_SEC
    assert _refusal(place.issuer.start_key_enrolment, grant).name == "login_too_old"
    signature = SoftKey().sign(enrolment_text(ISSUER, "alice", begun["challenge"]))
    refused = _refusal(place.issuer.add_key, grant, begun["challenge"], signature)
    assert refused.name == "login_too_old"
    # The age is that of the second factor, not of the login here: a session
    # left open at the provider does not add a key.
    for age, adds in ((KEY_CHANGE_SEC, False), (KEY_CHANGE_SEC - 1, True)):
        login = place.log_in(auth_time=int(place.clock()) - age, **TWO_FACTORS)
        if adds:
            assert place.issuer.start_key_enrolment(login.grant)["username"] == "alice"
        else:
            refused = _refusal(place.issuer.start_key_enrolment, login.grant)
            assert refused.name == "login_too_old"


@pytest.mark.parametrize("mode", ["off", "enforce"])
def test_removing_a_key_takes_the_same_proof_as_adding_one(institution, mode):
    place = institution(**ACCEPT, second_factor={"admins": mode})
    key, one_factor = SoftKey(), place.log_in().grant
    grant = place.log_in(**TWO_FACTORS).grant
    _enrol(place, key, grant)
    refused = _refusal(place.issuer.remove_key, one_factor, key.fingerprint)
    assert refused.name == "second_factor_required"
    place.clock.value += KEY_CHANGE_SEC
    assert _refusal(place.issuer.remove_key, grant, key.fingerprint).name == "login_too_old"
    assert [found.fingerprint for found in place.issuer.keys(one_factor)] == [key.fingerprint]
    assert place.issuer.remove_key(_log_in(place, key).grant, key.fingerprint) == 1


def test_a_key_login_can_add_the_next_key(enrolled):
    place, key = enrolled()
    second = SoftKey(SK_ECDSA)
    _enrol(place, second, _log_in(place, key).grant)
    assert _log_in(place, second).username == "alice"


def test_the_new_key_has_to_prove_its_pin(institution):
    place = institution(**ACCEPT)
    grant = place.log_in(**TWO_FACTORS).grant
    begun = place.issuer.start_key_enrolment(grant)
    text = enrolment_text(ISSUER, "alice", begun["challenge"])
    refused = _why(place.issuer.add_key, grant, begun["challenge"], SoftKey().sign(text, flags=1))
    assert refused == ("key_refused", "no_pin")
    assert place.issuer.keys(grant) == []


def test_a_key_belongs_to_one_account_and_there_are_a_few(enrolled):
    place, key = enrolled()
    place.store.put(account("site-a", "bob", subject="subject-bob"))
    bob = place.log_in(sub="subject-bob", **TWO_FACTORS).grant
    assert _refusal(_enrol, place, key, bob).name == "key_known"
    grant = place.log_in(**TWO_FACTORS).grant
    assert _refusal(_enrol, place, key, grant).name == "key_known"
    for _ in range(MOST_KEYS - 1):
        _enrol(place, SoftKey(), grant)
    assert _refusal(_enrol, place, SoftKey(), grant).name == "key_limit"
    assert len(place.issuer.keys(grant)) == MOST_KEYS


def test_keys_added_at_once_do_not_pass_the_most(institution):
    place = institution(**ACCEPT)
    lines = [SoftKey().line for _ in range(MOST_KEYS + 3)]

    def add(line: str) -> str:
        try:
            return place.issuer.add_key_of("alice", line)[:7]
        except Refusal as refused:
            return refused.name

    with ThreadPoolExecutor(8) as threads:
        results = sorted(threads.map(add, lines))
    assert results == ["SHA256:"] * MOST_KEYS + ["key_limit"] * 3


def test_a_removed_key_and_its_logins_end(enrolled, audit):
    place, key = enrolled()
    other = place.log_in(**TWO_FACTORS).grant
    mine = _log_in(place, key).grant
    assert place.issuer.remove_key(other, key.fingerprint) == 1
    assert [(row["event"], row["actor"]) for row in audit[-2:]] == [
        ("login.key_removed", "alice"),
        ("login.revoked", "issuer"),
    ]
    assert _refusal(place.issuer.exchange, mine, "site-a").name == "grant_revoked"
    assert place.issuer.exchange(other, "site-a").username == "alice"
    assert _why(_log_in, place, key) == ("key_unknown", "removed")
    assert _refusal(place.issuer.remove_key, other, key.fingerprint).name == "key_unknown"


def test_a_key_removed_during_its_login_gives_no_grant(enrolled, monkeypatch):
    place, key = enrolled()
    before = place.store.key(key.fingerprint)
    place.issuer.remove_keys_of("alice", None)
    monkeypatch.setattr(place.store, "key", lambda _fingerprint: before)
    assert _refusal(_log_in, place, key).name == "key_refused"


def test_nobody_removes_the_key_of_somebody_else(enrolled):
    place, key = enrolled()
    place.store.put(account("site-a", "bob", subject="subject-bob"))
    bob = place.log_in(sub="subject-bob", **TWO_FACTORS).grant
    assert place.issuer.keys(bob) == []
    assert _refusal(place.issuer.remove_key, bob, key.fingerprint).name == "key_unknown"
    assert _log_in(place, key).username == "alice"


def test_a_removed_key_comes_back_with_its_counter(enrolled):
    place, key = enrolled()
    for _ in range(3):
        _log_in(place, key)
    seen = key.counter
    assert place.issuer.remove_keys_of("alice", None) == 1
    assert place.issuer.add_key_of("alice", key.line) == key.fingerprint
    key.counter = seen - 1
    assert _why(_log_in, place, key) == ("key_refused", "counter")
    assert _log_in(place, key).username == "alice"


def test_the_operator_adds_a_key_for_somebody_without_a_provider(institution, audit):
    place = institution(**ACCEPT)
    key = SoftKey()
    assert place.issuer.add_key_of("bob", key.line) == key.fingerprint
    assert (audit[-1]["event"], audit[-1]["actor"]) == ("login.key_added", "operator")
    assert audit[-1]["details"]["key"] == key.fingerprint
    login = _log_in(place, key)
    assert place.issuer.exchange(login.grant, "site-a").roles == ["admin"]
    assert _refusal(place.issuer.add_key_of, "nobody", SoftKey().line).name == "identity_unknown"
    assert _why(place.issuer.add_key_of, "bob", SoftKey(PLAIN).line) == ("key_refused", "key_type")
    place.store.put(account("site-b", "bob", subject="b"), account("site-a", "bob", subject="a"))
    assert _refusal(place.issuer.add_key_of, "bob", SoftKey().line).name == "identity_ambiguous"


@pytest.mark.parametrize("disabled", [False, True])
def test_the_operator_adds_no_key_to_a_name_that_may_be_two_people(institution, disabled):
    """Bob at site-a is not linked; the one at site-b is somebody else."""
    place = institution(**ACCEPT)
    other = account("site-b", "bob", role="admin", subject="somebody", disabled=disabled)
    place.store.put(other)
    refused = _refusal(place.issuer.add_key_of, "bob", SoftKey().line)
    assert (refused.name, refused.user) == ("identity_ambiguous", "bob")
    assert place.issuer.keys_of("bob") == []
    # A closed record that names nobody does not stand in the way.
    place.store.put(account("site-b", "bob", disabled=True))
    assert place.issuer.add_key_of("bob", SoftKey().line)


@pytest.mark.parametrize("added", ["before the link", "after the link"])
def test_a_link_to_a_subject_equal_to_the_name_is_the_same_person(institution, added):
    """As for a login at the provider with ``sub`` bob."""
    place, key = institution(**ACCEPT), SoftKey()
    if added == "before the link":
        place.issuer.add_key_of("bob", key.line)
    place.store.put(account("site-b", "bob", subject="bob"))
    if added == "after the link":
        place.issuer.add_key_of("bob", key.line)
    for grant in (place.log_in(sub="bob").grant, _log_in(place, key).grant):
        opened = [place.issuer.exchange(grant, site).username for site in ("site-a", "site-b")]
        assert opened == ["bob", "bob"]
    place.store.put(account("site-b", "bob", subject="somebody"))
    assert _refusal(_log_in, place, key).name == "identity_ambiguous"
    assert _refusal(place.issuer.add_key_of, "bob", SoftKey().line).name == "identity_ambiguous"


def test_a_key_of_nobody_in_particular_ends_when_a_record_is_linked(institution):
    place, key = institution(**ACCEPT), SoftKey()
    place.issuer.add_key_of("bob", key.line)
    assert _log_in(place, key).username == "bob"
    place.store.put(account("site-b", "bob", role="admin", subject="somebody"))
    refused = _refusal(_log_in, place, key)
    assert (refused.name, refused.key) == ("identity_ambiguous", key.fingerprint)


def test_a_key_does_not_outlive_its_account_while_keys_are_off(enrolled, institution, audit):
    place, key = enrolled()
    off = institution()
    off.issuer.sweep()
    assert len(place.issuer.keys_of("alice")) == 1
    sites = ("site-a", "site-b")
    place.store.put(*(account(s, "alice", subject="subject-alice", disabled=True) for s in sites))
    off.issuer.sweep()
    assert audit[-1]["event"] == "login.key_removed"
    place.store.put(*(account(s, "alice", subject="subject-alice") for s in sites))
    assert _why(_log_in, place, key) == ("key_unknown", "removed")


# ── settings and HTTP ───────────────────────────────────────────────────────

ROUTES = {
    "/key-start": {},
    "/key-complete": {"challenge": "c", "signature": "s"},
    "/key-add-start": {"grant": "g"},
    "/key-add": {"grant": "g", "challenge": "c", "signature": "s"},
    "/keys": {"grant": "g"},
    "/key-remove": {"grant": "g", "fingerprint": "f"},
}


def _client(place) -> TestClient:
    return TestClient(create_app(place.issuer, place.clock), raise_server_exceptions=False)


def test_it_is_off_unless_configured(institution, tmp_path):
    http = _client(institution())
    assert "security_key" not in http.get("/info").json()["login_methods"]
    for route, fields in ROUTES.items():
        answer = http.post(route, json=fields)
        assert (answer.status_code, answer.json()["error_id"]) == (403, "login.method_off")
    for wrong in ("on", "Accept", True, ""):
        with pytest.raises(ConfigError, match="security_keys"):
            read_config(tmp_path, settings(tmp_path, security_keys=wrong))


def test_keys_can_be_the_only_login_and_the_only_second_factor(tmp_path):
    document = settings(tmp_path, **ACCEPT, second_factor={"everyone": "enforce"})
    del document["provider"]["accepted_acr"], document["provider"]["accepted_amr"]
    assert read_config(tmp_path, document).warnings() == []
    del document["provider"]
    assert read_config(tmp_path, document).security_keys
    with pytest.raises(ConfigError, match="issuer"):
        read_config(tmp_path, {**document, "issuer": "one\nissuer: two"})
    with pytest.raises(ConfigError, match="nobody could log in"):
        read_config(tmp_path, {**document, "security_keys": "off"})


def _post(http, route: str, **fields) -> dict:
    return http.post(route, json=fields).json()


def _add_over_http(http, key, grant: str) -> tuple[dict, str]:
    """The answer to the start, and the signature that was sent."""
    begun = _post(http, "/key-add-start", grant=grant)
    signature = key.sign(enrolment_text(ISSUER, begun["username"], begun["challenge"]))
    sent = {"grant": grant, "challenge": begun["challenge"], "signature": signature}
    assert _post(http, "/key-add", **sent) == {"fingerprint": key.fingerprint}
    return begun, signature


def _log_in_over_http(http, key) -> tuple[dict, dict]:
    """What was sent, and the answer."""
    begun = _post(http, "/key-start")
    assert begun.keys() == {"challenge", "expires_in"}
    signature = key.sign(login_text(ISSUER, begun["challenge"]))
    sent = {"challenge": begun["challenge"], "signature": signature}
    return sent, _post(http, "/key-complete", **sent)


def test_from_enrolment_to_removal_over_http(institution):
    place, key = institution(**ACCEPT), SoftKey()
    http, grant = _client(place), place.log_in(**TWO_FACTORS).grant
    assert http.get("/info").json()["login_methods"] == ["provider", "security_key"]
    begun, _ = _add_over_http(http, key, grant)
    assert begun.keys() == {"username", "challenge", "expires_in"}
    sent, login = _log_in_over_http(http, key)
    assert (login["username"], login["second_factor"]) == ("alice", True)
    assert _post(http, "/key-complete", **sent)["error_id"] == "login.not_started"
    listed = {
        "fingerprint": key.fingerprint,
        "added_by": "person",
        "added_at": place.clock(),
        "last_used_at": place.clock(),
    }
    assert _post(http, "/keys", grant=grant) == {"keys": [listed]}
    removed = _post(http, "/key-remove", grant=grant, fingerprint=key.fingerprint)
    assert removed == {"logins_ended": 1}
    assert _post(http, "/keys", grant=grant) == {"keys": []}


def test_nothing_secret_is_written_down(institution, audit, caplog):
    caplog.set_level("DEBUG")
    place, key = institution(**ACCEPT), SoftKey()
    http = _client(place)
    begun, signature = _add_over_http(http, key, place.log_in(**TWO_FACTORS).grant)
    sent, login = _log_in_over_http(http, key)
    _post(http, "/key-complete", **sent)
    open_challenge = _post(http, "/key-start")["challenge"]
    written = json.dumps(audit) + caplog.text + place.store.stored_text()
    assert key.fingerprint in written
    secrets = [begun["challenge"], signature, *sent.values(), login["grant"], open_challenge]
    assert [secret for secret in secrets if secret in written] == []


def test_key_logins_are_limited_by_address_and_by_account(enrolled):
    place, key = enrolled(limits={"logins_per_address": 3, "logins_per_user": 2})
    http = _client(place)
    codes = [http.post("/key-start", json={}).status_code for _ in range(4)]
    assert codes == [200, 200, 200, 429]
    _log_in(place, key)  # the second of this minute, after the one that added the key
    assert _refusal(_log_in, place, key).name == "rate_limited"


def test_unknown_keys_cannot_fill_the_audit_table(enrolled, audit):
    place, _key = enrolled(limits={"logins_per_address": 1000})
    http, stranger, before = _client(place), SoftKey(), len(audit)
    for _ in range(30):
        challenge = http.post("/key-start", json={}).json()["challenge"]
        signature = stranger.sign(login_text(ISSUER, challenge))
        http.post("/key-complete", json={"challenge": challenge, "signature": signature})
    assert len(audit) - before == 10
    assert audit[-1]["details"]["key"] == stranger.fingerprint
