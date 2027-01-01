"""``/umrs/sources``: the data source record, its routes and its custody
(ADR-131 wave S-4).

What must hold:

* another user's or project's source is invisible (404, and not listed);
* a host the site's ``sources`` setting does not list exactly is refused for
  the server lane, an internal address and a look-alike spelling included;
* without the setting every server-lane request refuses by name;
* a credential is sealed to the transfer recipient before it is stored, and
  is in no answer, log line or audit event, also when the create is refused;
* this process never contacts a source and holds nothing that opens one.

Hermetic: an in-memory store, a site config object, signed headers.
"""

from __future__ import annotations

import inspect
import json
import logging

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from source_record_store import InMemorySourceStore
from umrs.orchestrator import site_config
from umrs.orchestrator.site_sources import SourcesPolicy
from umrs.security.seal import SealError, generate_recipient_keypair
from umrs.security.source_seal import (
    TRANSFER_PUBKEY_ENV,
    SourceBinding,
    unseal_source_credential,
)

from umrs_protocol.handshake_hmac import sign_claims

pytest.importorskip("cryptography")

HMAC_SECRET = "sources-test-secret"
ERROR_HEADER = "x-platform-error-code"
SECRET = "app-password-9f3c1e77aa"
REMOTE_USER = "svc-reader-41"
HOST = "files.site-a.example"
BASE = f"https://{HOST}/remote.php/dav/files/lab"
OWNED = {("alice-data", "alice"), ("bob-data", "bob")}
OWNERS = {"proj-a": "alice", "proj-b": "bob"}
SOURCE_KEYS = {
    "id",
    "kind",
    "scope",
    "owner",
    "project_id",
    "name",
    "base_url",
    "root_path",
    "host",
    "lane",
    "has_credential",
    "seal_key_id",
    "created_at",
    "updated_at",
}


def _headers(user: str = "alice", project: str = "proj-a", admin: bool = False) -> dict:
    return {
        "X-User-ID": user,
        "X-Verified-Project-ID": project,
        "X-Verified-Is-Admin": "true" if admin else "false",
        "X-Verified-HMAC": sign_claims(HMAC_SECRET, user, project, admin),
    }


def _site(monkeypatch, policy: SourcesPolicy | None) -> None:
    config = site_config.SiteConfig(name="site-a")
    config.sources = policy
    monkeypatch.setattr(site_config, "_site_config", config)


def _allow(monkeypatch, *hosts: str) -> None:
    _site(monkeypatch, SourcesPolicy({"webdav": tuple(hosts)}))


@pytest.fixture
def store() -> InMemorySourceStore:
    return InMemorySourceStore()


@pytest.fixture
def keys(monkeypatch) -> tuple[str, str]:
    priv, pub = generate_recipient_keypair()
    monkeypatch.setenv(TRANSFER_PUBKEY_ENV, pub)
    monkeypatch.delenv("UMRS_SEAL_PUBKEY_B64", raising=False)
    return priv, pub


@pytest.fixture
def audit(monkeypatch) -> list[dict]:
    """Every audit event as it is written (after redaction)."""
    import umrs.api.audit_events as audit_events

    seen: list[dict] = []
    real = audit_events.emit_audit

    def record(event: str, **kwargs):
        seen.append({"event": event, **kwargs})
        return real(event, **kwargs)

    monkeypatch.setattr(audit_events, "emit_audit", record)
    return seen


@pytest.fixture
def client(store, keys, audit, monkeypatch, caplog) -> TestClient:
    import umrs.api.sources as mod
    import umrs.server.step_staging as staging

    monkeypatch.setenv("UMRS_AUTH_MODE", "strict")
    monkeypatch.setenv("UMRS_HANDSHAKE_HMAC_SECRET", HMAC_SECRET)
    monkeypatch.setattr(mod, "_store", store)
    monkeypatch.setattr(mod, "project_owner", lambda _request, pid: OWNERS.get(pid))
    monkeypatch.setattr(staging, "bucket_owned_by", lambda b, u: (b, u) in OWNED)
    _allow(monkeypatch, f"{HOST}:443")
    caplog.set_level(logging.DEBUG)
    app = FastAPI()
    app.include_router(mod.router)
    return TestClient(app)


def _body(**over) -> dict:
    body = {
        "name": "nc-lab",
        "kind": "webdav",
        "base_url": BASE,
        "root_path": "/data",
        "lane": "server",
        "credential": {"username": REMOTE_USER, "password": SECRET},
    }
    body.update(over)
    return {k: v for k, v in body.items() if v is not None}


def _create(client, user: str = "alice", project: str = "proj-a", admin: bool = False, **over):
    return client.post("/umrs/sources", json=_body(**over), headers=_headers(user, project, admin))


def _made(client, **kwargs) -> dict:
    resp = _create(client, **kwargs)
    assert resp.status_code == 201, resp.text
    return resp.json()["source"]


def _everything_said(resp, caplog, audit) -> str:
    """The answer, its headers, every log line and every audit event."""
    logs = "\n".join(
        f"{r.getMessage()} {r.exc_text or ''} {r.__dict__.get('args', '')}" for r in caplog.records
    )
    return "\n".join([resp.text, str(dict(resp.headers)), logs, json.dumps(audit, default=str)])


def _events(audit: list[dict], name: str) -> list[dict]:
    return [e for e in audit if e["event"] == name]


# -- create: the record and the sealed credential ---------------------------------------


def test_create_stores_metadata_and_a_sealed_credential(client):
    source = _made(client)
    assert set(source) == SOURCE_KEYS
    assert {k: source[k] for k in ("kind", "scope", "owner", "project_id", "name", "lane")} == {
        "kind": "webdav",
        "scope": "user",
        "owner": "alice",
        "project_id": "",
        "name": "nc-lab",
        "lane": "server",
    }
    assert (source["base_url"], source["root_path"], source["host"]) == (BASE, "/data", f"{HOST}:443")
    assert source["has_credential"] is True
    assert source["seal_key_id"].startswith("v1:")


def _binding(record, principal: str = "user:alice") -> SourceBinding:
    return SourceBinding(
        principal=principal,
        source_id=record.id,
        kind=record.kind,
        host=record.host,
        base_url=record.base_url,
        root_path=record.root_path,
    )


def test_only_the_transfer_key_opens_the_stored_credential(client, store, keys):
    source = _made(client)
    record = store.rows[source["id"]]
    blob = store.sealed[record.id]
    opened = unseal_source_credential(blob, privkey_b64=keys[0], binding=_binding(record))
    assert opened == {"username": REMOTE_USER, "password": SECRET}


def test_create_writes_one_audit_event_without_the_credential(client, store, audit):
    source = _made(client)
    record = store.rows[source["id"]]
    (event,) = _events(audit, "data.source_bound")
    assert event["actor"] == "alice"
    assert event["details"] == {
        "source_id": record.id,
        "kind": "webdav",
        "lane": "server",
        "host": HOST,
        "sealed": True,
        "seal_key_id": source["seal_key_id"],
        "data_schema": event["details"]["data_schema"],
    }


def _every_route(client) -> list:
    """One answer of each route, for one source with a credential."""
    made = _create(client)
    path = f"/umrs/sources/{made.json()['source']['id']}"
    body = {"paths": ["/a.mp4"], "bucket": "alice-data"}
    return [
        made,
        client.get(path, headers=_headers()),
        client.get("/umrs/sources", headers=_headers()),
        client.post(f"{path}/import", json=body, headers=_headers()),
        client.delete(path, headers=_headers()),
    ]


def test_the_credential_is_in_no_answer_log_or_audit_event(client, caplog, audit):
    answers = _every_route(client)
    assert [r.status_code for r in answers] == [201, 200, 200, 503, 200]
    said = "\n".join(_everything_said(r, caplog, audit) for r in answers)
    assert SECRET not in said
    assert REMOTE_USER not in said


def test_every_answer_is_metadata_only(client):
    _made_, one, listed, _asked, _gone = _every_route(client)
    assert set(one.json()["source"]) == SOURCE_KEYS
    assert [set(s) for s in listed.json()["sources"]] == [SOURCE_KEYS]


def test_the_stored_envelope_holds_no_plaintext_and_this_process_cannot_open_it(
    client, store, keys, monkeypatch
):
    source = _made(client)
    blob = store.sealed[source["id"]]
    stored = blob.ciphertext + blob.nonce + blob.dek_wrapped
    assert SECRET.encode() not in stored and REMOTE_USER.encode() not in stored
    # The API process is configured with the public half only.
    import os

    assert not [name for name in os.environ if "TRANSFER" in name and "PRIV" in name]
    # The public half does not open the envelope.
    record = store.rows[source["id"]]
    binding = SourceBinding(
        "user:alice", record.id, "webdav", record.host, record.base_url, record.root_path
    )
    with pytest.raises(SealError):
        unseal_source_credential(blob, privkey_b64=keys[1], binding=binding)


def test_the_api_modules_neither_unseal_nor_contact_a_source():
    import umrs.api._source_rules as rules
    import umrs.api.sources as mod

    for module in (mod, rules):
        text = inspect.getsource(module)
        # Every other piece is a docstring: keep the code between them.
        code = "\n".join(text.split('"""')[2::2])
        for word in ("unseal", "WebDAV", "requests", "httpx", "urlopen", "socket", "getaddrinfo"):
            assert word not in code, (module.__name__, word)


def test_a_token_credential_is_sealed_too(client, store, keys):
    source = _made(client, credential={"token": SECRET})
    record = store.rows[source["id"]]
    binding = SourceBinding(
        "user:alice", record.id, "webdav", record.host, record.base_url, record.root_path
    )
    opened = unseal_source_credential(store.sealed[record.id], privkey_b64=keys[0], binding=binding)
    assert opened == {"token": SECRET}


def test_a_public_source_needs_no_credential(client, store):
    source = _made(client, credential=None)
    assert (source["has_credential"], source["seal_key_id"]) == (False, None)
    assert store.sealed == {}


# -- create: a refused body never echoes the credential ---------------------------------


@pytest.mark.parametrize(
    "over",
    [
        {"name": None},  # a required field is missing
        {"name": "bad name"},
        {"kind": "WebDAV"},
        {"scope": "everyone"},
        {"lane": "sideways"},
        {"owner": "mallory"},  # unknown key
        {"project_id": "proj-b"},  # unknown key: a project is never named in the body
        {"credential": {"username": REMOTE_USER, "password": SECRET, "extra": SECRET}},
        {"credential": {"password": SECRET}},  # a password needs a username
        {"credential": {"username": REMOTE_USER, "password": SECRET, "token": SECRET}},
        {"credential": {"username": REMOTE_USER}},
        {"credential": {"username": REMOTE_USER, "password": SECRET + "\n"}},
        {"credential": {"username": REMOTE_USER, "password": [SECRET]}},
        {"credential": SECRET},
        {"base_url": 7},
    ],
)
def test_a_malformed_create_is_400_and_never_echoes_its_body(client, store, caplog, audit, over):
    resp = _create(client, **over)
    assert resp.status_code == 400, resp.text
    assert resp.headers[ERROR_HEADER] == "sources.bad_request"
    assert store.rows == {}
    said = _everything_said(resp, caplog, audit)
    assert SECRET not in said and REMOTE_USER not in said


def test_a_malformed_create_names_the_fields_at_fault(client):
    resp = _create(client, name=None, credential={"password": SECRET})
    detail = resp.json()["detail"]
    assert detail["error"] == "invalid_source"
    assert {"loc": ["name"], "type": "missing"} in detail["problems"]
    (own,) = [p for p in detail["problems"] if p["type"] == "value_error"]
    assert "a password needs a username" in own["msg"]


@pytest.mark.parametrize("raw", [b"", b"[]", b'"x"', b"{not json", b"null"])
def test_a_body_that_is_not_an_object_is_400(client, raw):
    resp = client.post(
        "/umrs/sources",
        content=raw,
        headers={**_headers(), "content-type": "application/json"},
    )
    assert resp.status_code == 400


def test_an_oversized_body_is_400_without_being_parsed(client, store):
    raw = json.dumps(_body(root_path="/" + "a" * 70_000)).encode()
    resp = client.post(
        "/umrs/sources", content=raw, headers={**_headers(), "content-type": "application/json"}
    )
    assert resp.status_code == 400
    assert "larger than" in resp.json()["detail"]
    assert store.rows == {}


def test_a_url_carrying_a_password_is_refused_and_not_quoted(client, store, caplog, audit):
    resp = _create(client, base_url=f"https://{REMOTE_USER}:{SECRET}@{HOST}/dav", credential=None)
    assert resp.status_code == 400
    assert "must not carry a user name or password" in resp.json()["detail"]
    assert store.rows == {}
    said = _everything_said(resp, caplog, audit)
    assert SECRET not in said and REMOTE_USER not in said


# -- create: where a source may point -----------------------------------------------------


@pytest.mark.parametrize(
    "base_url",
    [
        "https://10.20.0.5/dav",  # a private address
        "https://127.0.0.1/dav",
        "https://169.254.169.254/latest/meta-data",
        "https://[::1]/dav",
        "https://localhost/dav",
        "https://umrs-db/dav",  # a service name on the server's own network
        "https://other.site-b.example/dav",  # a public host the site did not list
        f"https://{HOST}:8443/dav",  # another port of the listed host
        f"https://sub.{HOST}/dav",
        f"https://{HOST}.evil.example/dav",
    ],
)
def test_a_host_the_site_did_not_list_is_refused_for_the_server_lane(
    client, store, audit, base_url
):
    resp = _create(client, base_url=base_url)
    assert resp.status_code == 409, resp.text
    assert resp.headers[ERROR_HEADER] == "sources.host_not_allowed"
    assert resp.json()["detail"]["error"] == "host_not_allowed"
    assert store.rows == {}
    (event,) = _events(audit, "data.source_refused")
    assert (event["outcome"], event["details"]["reason"]) == ("denied", "host_not_allowed")


@pytest.mark.parametrize(
    "base_url",
    [
        f"http://{HOST}/dav",  # not https
        f"HTTPS://{HOST}/dav",
        f"https://{HOST.upper()}/dav",  # not as the site wrote it
        f"https://{HOST}./dav",
        f"https://{HOST}@evil.example/dav",  # the listed host as a user name
        f"https://evil.example\\@{HOST}/dav",
        f"https://evil.example/dav#@{HOST}",
        f"https://evil.example/dav?next=https://{HOST}",
        f"https://{HOST}/dav/../../etc",
        f"https://{HOST}/dav/%2e%2e/secret",
        f"https://{HOST}/dav/%5c..%5csecret",
        f"https://{HOST} /dav",
        f"https://{HOST}:notaport/dav",
        f"https://{HOST}:0/dav",
        "https://2130706433/dav",  # 127.0.0.1 as one number
        "https://0x7f.0.0.1/dav",
        "https://127.1/dav",
        "https:///dav",
        "ftp://files.site-a.example/dav",
        "//files.site-a.example/dav",
    ],
)
def test_a_url_that_is_not_a_plain_https_location_is_400(client, store, base_url):
    resp = _create(client, base_url=base_url)
    assert resp.status_code == 400, resp.text
    assert resp.headers[ERROR_HEADER] == "sources.bad_request"
    assert store.rows == {}


@pytest.mark.parametrize(
    "root_path", ["/data/../..", "../up", "/a/./b", "C:\\data", "~/data", "/da\x00ta", "file:///x"]
)
def test_a_root_that_could_leave_itself_is_400(client, store, root_path):
    resp = _create(client, root_path=root_path)
    assert resp.status_code == 400, resp.text
    assert store.rows == {}


def test_the_stored_location_is_tidy(client):
    source = _made(client, base_url=BASE + "//", root_path="data//cam-a/")
    assert (source["base_url"], source["root_path"]) == (BASE, "/data/cam-a")


def test_an_internal_host_the_site_listed_exactly_is_allowed(client, monkeypatch):
    """The site's own decision (an exact-host exception), and only that host."""
    _allow(monkeypatch, "10.20.0.5:443")
    assert _made(client, base_url="https://10.20.0.5/dav")["host"] == "10.20.0.5:443"
    assert _create(client, name="next", base_url="https://10.20.0.6/dav").status_code == 409


def test_an_unknown_kind_is_400(client, store):
    resp = _create(client, kind="ftp")
    assert resp.status_code == 400
    assert "unknown source kind" in resp.json()["detail"]


def test_a_kind_the_site_did_not_list_is_refused(client, store, monkeypatch):
    import umrs.api._source_rules as rules

    monkeypatch.setattr(rules, "SOURCE_KINDS", ("webdav", "s3"))
    resp = _create(client, kind="s3")
    assert resp.status_code == 409
    assert resp.headers[ERROR_HEADER] == "sources.kind_not_allowed"
    assert store.rows == {}


# -- without the site setting the server lane is off ----------------------------------------


def test_without_the_setting_a_server_source_is_refused_by_name(client, store, monkeypatch, audit):
    _site(monkeypatch, None)
    resp = _create(client)
    assert resp.status_code == 409
    assert resp.headers[ERROR_HEADER] == "sources.server_lane_off"
    assert resp.json()["detail"]["error"] == "server_lane_off"
    assert store.rows == {}
    assert _events(audit, "data.source_refused")[0]["details"]["reason"] == "server_lane_off"


def test_without_the_setting_an_import_is_refused_by_name(client, monkeypatch):
    source = _made(client)
    _site(monkeypatch, None)
    resp = client.post(
        f"/umrs/sources/{source['id']}/import",
        json={"paths": ["/a.mp4"], "bucket": "alice-data"},
        headers=_headers(),
    )
    assert resp.status_code == 409
    assert resp.headers[ERROR_HEADER] == "sources.server_lane_off"


def test_without_the_setting_a_credential_is_never_stored(client, store, monkeypatch, caplog, audit):
    """No lane named: the source would be client-lane, which holds none."""
    _site(monkeypatch, None)
    resp = _create(client, lane=None)
    assert resp.status_code == 400
    assert "client-lane source holds no credential" in resp.json()["detail"]
    assert (store.rows, store.sealed) == ({}, {})
    assert SECRET not in _everything_said(resp, caplog, audit)


def test_the_default_lane_follows_the_site(client, monkeypatch):
    assert _made(client, lane=None)["lane"] == "server"
    unlisted = _made(
        client, name="vpn", lane=None, credential=None, base_url="https://nas.site-b.example/dav"
    )
    assert (unlisted["lane"], unlisted["has_credential"]) == ("client", False)
    _site(monkeypatch, None)
    assert _made(client, name="off", lane=None, credential=None)["lane"] == "client"


def test_a_client_source_needs_no_setting_and_takes_no_credential(client, store, monkeypatch):
    _site(monkeypatch, None)
    source = _made(client, lane="client", credential=None, base_url="https://10.20.0.5/dav")
    assert (source["lane"], source["has_credential"]) == ("client", False)
    refused = _create(client, name="two", lane="client")
    assert refused.status_code == 400
    assert store.sealed == {}


# -- sealing must be possible, or nothing is stored -------------------------------------------


def test_without_a_transfer_key_a_credential_is_refused(client, store, monkeypatch, caplog, audit):
    monkeypatch.delenv(TRANSFER_PUBKEY_ENV)
    resp = _create(client)
    assert resp.status_code == 503
    assert resp.headers[ERROR_HEADER] == "sources.sealing_unavailable"
    assert (store.rows, store.sealed) == ({}, {})
    assert SECRET not in _everything_said(resp, caplog, audit)
    assert _made(client, credential=None)["has_credential"] is False


def test_the_inference_key_is_not_accepted_as_the_transfer_key(client, store, keys, monkeypatch):
    monkeypatch.setenv("UMRS_SEAL_PUBKEY_B64", keys[1])
    resp = _create(client)
    assert resp.status_code == 503
    assert resp.headers[ERROR_HEADER] == "sources.sealing_unavailable"
    assert store.rows == {}


# -- names and room ----------------------------------------------------------------------


def test_a_name_is_unique_per_owner_among_live_sources(client):
    first = _made(client)
    assert _create(client).status_code == 409
    assert _made(client, user="bob", project="proj-b")["name"] == "nc-lab"
    assert client.delete(f"/umrs/sources/{first['id']}", headers=_headers()).status_code == 200
    assert _made(client)["id"] != first["id"]


def test_an_owner_holds_a_bounded_number(client, monkeypatch):
    import umrs.api.sources as mod

    monkeypatch.setattr(mod, "MAX_SOURCES_PER_OWNER", 2)
    _made(client, name="one")
    _made(client, name="two")
    resp = _create(client, name="three")
    assert resp.status_code == 409
    assert resp.headers[ERROR_HEADER] == "sources.conflict"


def test_a_store_failure_is_one_answer_without_the_credential(client, store, monkeypatch, caplog, audit):
    def boom(_record, _sealed):
        raise RuntimeError(f"insert failed near {SECRET}")

    monkeypatch.setattr(store, "insert", boom)
    resp = _create(client)
    assert resp.status_code == 500
    assert resp.headers[ERROR_HEADER] == "sources.failure"
    assert SECRET not in _everything_said(resp, caplog, audit)


# -- whose source it is ---------------------------------------------------------------------


def test_another_users_source_is_invisible(client, store):
    source = _made(client)
    path = f"/umrs/sources/{source['id']}"
    for other in (_headers("bob", "proj-a"), _headers("bob", "proj-b"), _headers("root", "proj-a", True)):
        assert client.get(path, headers=other).status_code == 404
        assert client.delete(path, headers=other).status_code == 404
        asked = client.post(
            f"{path}/import", json={"paths": ["/a.mp4"], "bucket": "bob-data"}, headers=other
        )
        assert asked.status_code == 404
        assert client.get("/umrs/sources", headers=other).json()["sources"] == []
    assert store.get(source["id"]) is not None
    assert source["id"] in store.sealed


def test_a_foreign_id_answers_as_a_missing_one(client):
    source = _made(client)
    foreign = client.get(f"/umrs/sources/{source['id']}", headers=_headers("bob", "proj-b"))
    missing = client.get("/umrs/sources/src-00000000000000ff", headers=_headers("bob", "proj-b"))
    assert (foreign.status_code, missing.status_code) == (404, 404)
    assert foreign.headers[ERROR_HEADER] == missing.headers[ERROR_HEADER] == "sources.not_found"
    assert client.get("/umrs/sources/not-an-id", headers=_headers()).status_code == 422


def test_only_a_projects_owner_or_an_admin_connects_a_project_source(client, store):
    member = _create(client, user="carol", project="proj-a", scope="project")
    assert member.status_code == 403
    assert member.headers[ERROR_HEADER] == "sources.forbidden"
    assert store.rows == {}
    source = _made(client, scope="project")  # alice owns proj-a
    assert (source["scope"], source["project_id"], source["owner"]) == ("project", "proj-a", "alice")
    by_admin = _made(client, user="root", project="proj-b", admin=True, scope="project", name="two")
    assert by_admin["project_id"] == "proj-b"


def test_a_projects_members_see_its_source_and_cannot_disconnect_it(client):
    source = _made(client, scope="project")
    path = f"/umrs/sources/{source['id']}"
    carol = _headers("carol", "proj-a")
    assert client.get(path, headers=carol).status_code == 200
    listed = client.get("/umrs/sources", headers=carol).json()["sources"]
    assert [s["id"] for s in listed] == [source["id"]]
    assert client.delete(path, headers=carol).status_code == 403
    assert client.delete(path, headers=_headers("root", "proj-a", admin=True)).status_code == 200


def test_another_projects_source_is_invisible(client, store):
    source = _made(client, scope="project")
    path = f"/umrs/sources/{source['id']}"
    for other in (_headers("bob", "proj-b"), _headers("alice", "proj-b"), _headers("root", "proj-b", True)):
        assert client.get(path, headers=other).status_code == 404
        assert client.delete(path, headers=other).status_code == 404
        assert client.get("/umrs/sources", headers=other).json()["sources"] == []
    assert store.get(source["id"]) is not None


def test_a_project_credential_is_bound_to_the_project(client, store, keys):
    source = _made(client, scope="project")
    record = store.rows[source["id"]]
    as_project = SourceBinding(
        "project:proj-a", record.id, "webdav", record.host, record.base_url, record.root_path
    )
    as_user = SourceBinding(
        "user:alice", record.id, "webdav", record.host, record.base_url, record.root_path
    )
    blob = store.sealed[record.id]
    assert unseal_source_credential(blob, privkey_b64=keys[0], binding=as_project)
    with pytest.raises(SealError):
        unseal_source_credential(blob, privkey_b64=keys[0], binding=as_user)


def test_an_unreadable_project_grants_nothing(client, store, monkeypatch):
    import umrs.api.sources as mod

    monkeypatch.setattr(mod, "project_owner", lambda _request, _pid: None)
    assert _create(client, scope="project").status_code == 403
    assert store.rows == {}


def test_the_caller_must_be_verified(client, store):
    assert client.post("/umrs/sources", json=_body()).status_code == 401
    assert client.get("/umrs/sources").status_code == 401
    forged = {**_headers("bob", "proj-b"), "X-User-ID": "alice"}
    assert client.get("/umrs/sources", headers=forged).status_code == 401
    legacy = {"X-Project-ID": "proj-a"}
    assert client.post("/umrs/sources", json=_body(), headers=legacy).status_code == 401
    assert store.rows == {}


# -- delete -----------------------------------------------------------------------------------


def test_delete_is_a_tombstone_that_erases_the_credential(client, store, audit):
    source = _made(client)
    path = f"/umrs/sources/{source['id']}"
    resp = client.delete(path, headers=_headers())
    assert resp.json() == {"status": "ok", "id": source["id"], "tombstoned": True}
    assert source["id"] in store.tombstoned and source["id"] in store.rows
    assert source["id"] not in store.sealed
    assert client.get(path, headers=_headers()).status_code == 404
    assert client.delete(path, headers=_headers()).status_code == 404
    assert client.get("/umrs/sources", headers=_headers()).json()["sources"] == []
    (event,) = _events(audit, "data.source_revoked")
    assert event["details"]["source_id"] == source["id"]


# -- import: as far as it goes without a transfer worker -------------------------------------


def _import(client, source_id: str, headers: dict | None = None, **over):
    body = {"paths": ["/cam-a/clip.mp4", "/cam-a/clip2.mp4"], "bucket": "alice-data"}
    body.update(over)
    return client.post(f"/umrs/sources/{source_id}/import", json=body, headers=headers or _headers())


def test_a_valid_import_is_refused_by_name_and_recorded(client, audit):
    source = _made(client)
    resp = _import(client, source["id"], prefix="intake/nc-lab", batch_id="batch-1")
    assert resp.status_code == 503, resp.text
    assert resp.headers[ERROR_HEADER] == "sources.server_lane_unavailable"
    detail = resp.json()["detail"]
    assert (detail["error"], detail["source_id"]) == ("server_lane_unavailable", source["id"])
    assert "server lane not available" in detail["message"]
    (event,) = _events(audit, "data.import_refused")
    assert (event["actor"], event["outcome"]) == ("alice", "denied")
    assert {k: event["details"][k] for k in ("source_id", "reason", "bucket", "files")} == {
        "source_id": source["id"],
        "reason": "server_lane_unavailable",
        "bucket": "alice-data",
        "files": 2,
    }


def test_an_import_into_somebody_elses_bucket_is_403(client):
    source = _made(client)
    resp = _import(client, source["id"], bucket="bob-data")
    assert resp.status_code == 403
    assert resp.headers[ERROR_HEADER].startswith("files.")


def test_an_import_from_a_client_source_is_refused_by_name(client):
    source = _made(client, lane="client", credential=None)
    resp = _import(client, source["id"])
    assert resp.status_code == 409
    assert resp.headers[ERROR_HEADER] == "sources.client_lane_source"


def test_an_import_is_refused_once_the_site_stops_listing_the_host(client, monkeypatch):
    source = _made(client)
    _allow(monkeypatch, "other.site-b.example:443")
    resp = _import(client, source["id"])
    assert resp.status_code == 409
    assert resp.headers[ERROR_HEADER] == "sources.host_not_allowed"


@pytest.mark.parametrize(
    "over",
    [
        {"paths": []},
        {"paths": ["/a/../../etc/passwd"]},
        {"paths": ["https://evil.example/x"]},
        {"paths": ["/a.mp4", "/a.mp4"]},
        {"paths": [""]},
        {"paths": ["/a.mp4"], "prefix": "/abs"},
        {"paths": ["/a.mp4"], "prefix": "a/../b"},
        {"paths": ["/a.mp4"], "base_url": "https://evil.example"},  # unknown key
        {"paths": ["/a.mp4"], "lane": "server"},  # unknown key
    ],
)
def test_a_malformed_import_is_422(client, over):
    source = _made(client)
    assert _import(client, source["id"], **over).status_code == 422


def test_more_paths_than_the_cap_is_422(client):
    source = _made(client)
    paths = [f"/f{i}.bin" for i in range(1001)]
    assert _import(client, source["id"], paths=paths).status_code == 422


def test_there_is_no_credential_route_and_no_update_route(client):
    """Browsing is the transfer worker's: without one it is a named 503."""
    source = _made(client)
    path = f"/umrs/sources/{source['id']}"
    tree = client.get(f"{path}/tree", headers=_headers())
    assert (tree.status_code, tree.headers[ERROR_HEADER]) == (
        503,
        "sources.server_lane_unavailable",
    )
    assert client.get(f"{path}/credential", headers=_headers()).status_code == 404
    for method in ("put", "patch"):
        resp = getattr(client, method)(path, json={"lane": "server"}, headers=_headers())
        assert resp.status_code == 405


# -- with a transfer worker (wave S-5) -------------------------------------------


class _Worker:
    """``TransferWorkerClient`` as the routes use it."""

    def __init__(self) -> None:
        self.asked: list[tuple] = []
        self.fails: Exception | None = None

    def tree(self, *asked):
        self.asked.append(asked)
        if self.fails is not None:
            raise self.fails
        return [{"name": "a.mp4", "path": "a.mp4", "is_dir": False}]


class _JobStore:
    def __init__(self) -> None:
        self.graphs: list[dict] = []

    def create_fan_out_graph(self, **graph) -> str:
        self.graphs.append(graph)
        return "job-parent"


@pytest.fixture
def worker(monkeypatch) -> _Worker:
    import umrs.api.sources as mod

    found = _Worker()
    monkeypatch.setattr(mod, "_worker", lambda: found)
    return found


@pytest.fixture
def jobs(monkeypatch) -> _JobStore:
    import umrs.api.jobs as jobs_mod

    found = _JobStore()
    monkeypatch.setattr(jobs_mod, "get_job_store", lambda: found)
    return found


def test_an_import_queues_one_job_per_file(client, worker, jobs, audit):
    source = _made(client)
    resp = _import(client, source["id"], paths=["cam/a.mp4", "/cam/b.mp4"], batch_id="b-1")
    assert resp.status_code == 202, resp.text
    assert resp.json() == {"status": "queued", "job_id": "job-parent", "files": 2}
    (graph,) = jobs.graphs
    _assert_import_graph(
        graph,
        [
            {
                "source_id": source["id"],
                "path": path,
                "bucket": "alice-data",
                "key": f"intake/webdav/nc-lab/cam/{name}",
                "batch_id": "b-1",
            }
            for path, name in (("cam/a.mp4", "a.mp4"), ("/cam/b.mp4", "b.mp4"))
        ],
    )
    assert graph["parent_spec"]["files"] == 2
    (event,) = _events(audit, "data.import_queued")
    assert (event["details"]["job_id"], event["details"]["files"]) == ("job-parent", 2)
    assert SECRET not in json.dumps(graph, default=str)
    assert worker.asked == []


def _assert_import_graph(graph, specs):
    assert (graph["user_id"], graph["project_id"]) == ("alice", "proj-a")
    assert [child["spec"] for child in graph["children"]] == specs


def _recursive_listing(listings):
    def tree(_source, _user, _project, path):
        answer = listings[path]
        if isinstance(answer, Exception):
            raise answer
        return answer

    return tree


def _assert_recursive_refusal(client, source_id, jobs, audit, status, reason):
    refused = _import(client, source_id, paths=["/a"], recursive=True)
    assert (refused.status_code, refused.headers[ERROR_HEADER]) == (status, f"sources.{reason}")
    assert jobs.graphs == []
    assert _events(audit, "data.import_refused")[-1]["details"]["reason"] == reason


def test_recursive_import_preserves_remote_directories(client, worker, jobs, audit):
    from umrs.sources.worker_client import WorkerRefused, WorkerUnavailable

    source = _made(client)
    listings = {
        "/a": [
            {"path": "/a/b", "is_dir": True, "name": "b"},
            {"path": "/a/empty", "is_dir": True},
            {"path": "/a/root.txt", "is_dir": False, "size": 12},
        ],
        "/a/b": [
            {"path": "/a/b/c.txt", "is_dir": False, "remote_version": "etag-1"},
            {"path": "/a/b/deep", "is_dir": True},
        ],
        "/a/b/deep": [{"path": "/a/b/deep/d.txt", "is_dir": False}],
        "/a/empty": [],
    }

    worker.tree = _recursive_listing(listings)
    resp = _import(client, source["id"], paths=["/a"], prefix="incoming", recursive=True)
    assert resp.status_code == 202, resp.text
    (graph,) = jobs.graphs
    assert (resp.json()["files"], graph["parent_spec"]["files"]) == (3, 3)
    _assert_import_graph(
        graph,
        [
            {
                "source_id": source["id"],
                "path": path,
                "bucket": "alice-data",
                "key": key,
            }
            for path, key in (
                ("/a/root.txt", "incoming/a/root.txt"),
                ("/a/b/c.txt", "incoming/a/b/c.txt"),
                ("/a/b/deep/d.txt", "incoming/a/b/deep/d.txt"),
            )
        ],
    )
    assert _events(audit, "data.import_queued")[0]["details"]["files"] == 3

    jobs.graphs.clear()
    worker.tree = _recursive_listing(
        {"/a": [{"path": "/a/empty", "is_dir": True}], "/a/empty": []}
    )
    _assert_recursive_refusal(client, source["id"], jobs, audit, 400, "bad_request")

    failures = [
        (WorkerRefused("remote_refused", "nested listing failed"), 502, "remote_failed"),
        (WorkerUnavailable("nested worker unavailable"), 503, "server_lane_unavailable"),
        ([{"path": "/a/b/nested/file.txt", "is_dir": False}], 400, "bad_request"),
    ]
    for answer, expected_status, reason in failures:
        listings = {
            "/a": [
                {"path": "/a/first.txt", "is_dir": False},
                {"path": "/a/b", "is_dir": True},
            ],
            "/a/b": answer,
        }
        worker.tree = _recursive_listing(listings)
        _assert_recursive_refusal(
            client, source["id"], jobs, audit, expected_status, reason
        )

    worker.tree = lambda *_args: [
        {"path": f"/a/file-{number}.txt", "is_dir": False} for number in range(1001)
    ]
    _assert_recursive_refusal(client, source["id"], jobs, audit, 400, "bad_request")


@pytest.mark.parametrize(
    "over",
    [
        {"paths": ["a.mp4", "/a.mp4"]},  # one destination for two files
        {"prefix": "../bob"},
        {"paths": ["a" * 1020]},
    ],
)
def test_a_destination_that_is_refused_queues_nothing(client, worker, jobs, over):
    source = _made(client)
    assert _import(client, source["id"], **over).status_code in (400, 403, 422)
    assert jobs.graphs == []


def test_the_tree_is_what_the_worker_reads(client, worker):
    source = _made(client)
    path = f"/umrs/sources/{source['id']}/tree"
    resp = client.get(path, params={"path": "cam"}, headers=_headers())
    assert resp.json()["entries"][0]["name"] == "a.mp4"
    assert worker.asked == [(source["id"], "alice", "proj-a", "cam")]
    assert client.get(path, headers=_headers("bob", "proj-b")).status_code == 404
    assert client.get(path, params={"path": "../x"}, headers=_headers()).status_code == 400
    assert len(worker.asked) == 1


def test_source_tree_pages_large_listings_without_truncation(client, monkeypatch):
    import umrs.api.sources as mod

    source = _made(client)
    worker = _Worker()
    monkeypatch.setattr(mod, "_worker", lambda: worker)
    entries = [
        {"path": f"/f{i:03}.bin", "name": f"f{i:03}.bin", "is_dir": False}
        for i in range(175)
    ]

    def tree(*asked):
        worker.asked.append(asked)
        return list(reversed(entries))

    worker.tree = tree
    url = f"/umrs/sources/{source['id']}/tree"
    first = client.get(url, headers=_headers())
    first_page = first.json()
    assert (first.status_code, first_page) == (
        200,
        {
            "status": "ok",
            "source_id": source["id"],
            "path": "",
            "entries": entries[:100],
            "next_offset": 100,
        },
    )

    second = client.get(
        url, params={"offset": first_page["next_offset"]}, headers=_headers()
    )
    second_page = second.json()
    assert (second.status_code, second_page) == (
        200,
        {
            "status": "ok",
            "source_id": source["id"],
            "path": "",
            "entries": entries[100:],
            "next_offset": None,
        },
    )
    assert first_page["entries"] + second_page["entries"] == entries

    for params in ({"offset": -1}, {"limit": 0}, {"limit": 1001}):
        assert client.get(url, params=params, headers=_headers()).status_code == 422
    assert len(worker.asked) == 2


def test_a_failed_tree_names_the_reason(client, worker):
    from umrs.sources.worker_client import WorkerRefused, WorkerUnavailable

    source = _made(client)
    answers = []
    for exc in (
        WorkerRefused("remote_refused", "HTTP status 401"),
        WorkerRefused("not_found", "gone"),
        WorkerRefused("busy", "try again"),
        WorkerUnavailable("ConnectError"),
    ):
        worker.fails = exc
        resp = client.get(f"/umrs/sources/{source['id']}/tree", headers=_headers())
        answers.append((resp.status_code, resp.headers[ERROR_HEADER]))
    assert answers == [
        (502, "sources.remote_failed"),
        (404, "sources.not_found"),
        (503, "sources.unavailable"),
        (503, "sources.server_lane_unavailable"),
    ]


def test_one_user_does_not_hold_every_listing(client, worker, monkeypatch):
    import umrs.api.sources as mod

    path = f"/umrs/sources/{_made(client)['id']}/tree"
    monkeypatch.setattr(mod, "_TREE_SLOTS", mod.Slots(3, 2))
    with mod._TREE_SLOTS.hold("alice"), mod._TREE_SLOTS.hold("bob"):
        assert client.get(path, headers=_headers()).status_code == 200
        with mod._TREE_SLOTS.hold("carol"):  # all three are held
            assert client.get(path, headers=_headers()).status_code == 503
    with mod._TREE_SLOTS.hold("alice"), mod._TREE_SLOTS.hold("alice"):
        resp = client.get(path, headers=_headers())
    assert (resp.status_code, resp.headers[ERROR_HEADER]) == (503, "sources.unavailable")
    assert client.get(path, headers=_headers()).status_code == 200


# -- the adapter a worker will build from a record ----------------------------------------------


class _Redirecting:
    """A remote that answers every request with a redirect to another host."""

    status_code = 302
    headers = {"Location": "https://10.20.0.9/internal", "Content-Length": "0"}
    content = b""
    text = ""

    def close(self) -> None:
        return None


class _RecordingSession:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, dict]] = []

    def request(self, method: str, url: str, **kwargs):
        self.calls.append((method, url, kwargs))
        return _Redirecting()


def test_a_remote_that_redirects_off_the_listed_host_is_not_followed(client):
    """The stored ``base_url`` and ``root_path`` build the read-only adapter;
    it asks the listed host once, forbids redirects, and fails on the 302."""
    from umrs.sources import SourceError, WebDAVAdapter

    source = _made(client)
    session = _RecordingSession()
    adapter = WebDAVAdapter(source["base_url"], source["root_path"], session=session)
    for read in (lambda: adapter.list(""), lambda: adapter.stat("a.mp4"), lambda: adapter.open("a.mp4")):
        with pytest.raises(SourceError):
            read()
    assert session.calls
    for _method, url, kwargs in session.calls:
        assert url.startswith(f"https://{HOST}/")
        assert kwargs["allow_redirects"] is False
    with pytest.raises(SourceError):
        adapter.list("../../outside")
