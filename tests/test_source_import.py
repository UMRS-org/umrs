"""Wave S-5 (ADR-131 D-4): the transfer worker copies one file into the intake.

Hermetic: the real importer, WebDAV adapter, sealing and intake completion
over the recording S3, ledger database and job store of the intake tests, and
a WebDAV responder in place of the guarded session.
"""

from __future__ import annotations

import asyncio
import json
import types

import pytest
import source_import_site
from source_import_site import CREDENTIAL, DATA, KEY, SHA
from starlette.testclient import TestClient
from test_intake_complete_verify import FINAL_ETAG
from umrs.jobs import source_import as lane
from umrs.jobs.models import JobStatus, JobType
from umrs.security.seal import generate_recipient_keypair
from umrs.sources.worker_client import (
    TransferWorkerClient,
    WorkerRefused,
    WorkerUnavailable,
)
from umrs.transfer import importer
from umrs.transfer.app import Attempts, create_app
from umrs.transfer.importer import ImportFailed, list_tree

site = source_import_site.site
TOKEN = "t" * 40


# -- the copy ------------------------------------------------------------------------


def test_a_file_lands_as_a_verifying_upload_of_the_server_lane(site):
    found = site.run()
    assert (found["state"], found["sha256"], found["size"]) == ("verifying", SHA, len(DATA))
    stored = b"".join(site.s3.parts[key] for key in sorted(site.s3.parts))
    assert stored == DATA
    assert site.remote.credentials == [CREDENTIAL]
    manifest = site.uploads.get(found["manifest_id"])
    assert (manifest.owner, manifest.batch_id, manifest.sha256_declared) == ("alice", "b-1", SHA)
    ref = json.loads(site.db.row(KEY)["source_ref"])
    assert (ref["lane"], ref["source_id"], ref["remote_version"]) == ("server", "src-1", '"v1"')
    ((job_type, spec, project, user),) = site.queue.created
    assert (job_type, project, user) == (JobType.OBJECT_VERIFY, "proj-a", "alice")
    assert SHA in json.dumps(spec)


def test_a_dropped_connection_goes_on_at_the_same_byte(site):
    site.remote.drops = 2
    assert site.run()["sha256"] == SHA
    assert site.remote.gets == [0, 10_000, 20_000]


def test_a_source_that_keeps_dropping_fails_the_attempt(site):
    site.remote.data = b""
    site.remote.size = 100
    assert site.refused() == "remote_dropped"


def test_a_file_that_changes_meanwhile_is_not_kept(site):
    site.remote.after_get = lambda: setattr(site.remote, "etag", '"v2"')
    assert site.refused() == "remote_changed"
    assert site.db.rows == {}


def test_a_file_longer_than_it_said_is_not_cut(site):
    site.remote.size = 100
    assert site.refused() == "remote_changed"


def test_a_cancelled_job_stops_at_the_next_part(site):
    site.remote.after_get = lambda: setattr(site.job, "status", JobStatus.CANCELLED)
    assert site.refused() == "superseded"
    assert len(site.s3.ops("upload_part")) == 1


def test_the_same_version_is_copied_once(site):
    first = site.run()
    again = site.run()
    assert (again["state"], again["manifest_id"]) == ("verifying", first["manifest_id"])
    site.uploads.transition(first["manifest_id"], "verifying", status="verified")
    site.db.rows[("alice-data", KEY, FINAL_ETAG)][5] = "verified"
    assert site.run()["state"] == "already_present"
    assert len(site.s3.ops("create")) == 1
    site.remote.etag = '"v2"'
    assert site.run()["state"] == "verifying"
    assert len(site.s3.ops("create")) == 2


def test_a_retry_drops_what_its_lost_attempt_left(site, monkeypatch):
    monkeypatch.setattr(importer, "_abort", lambda *_a: None)
    site.s3.fail["upload_part"] = "InternalError"
    with pytest.raises(ImportFailed):
        site.run()
    monkeypatch.undo()
    assert len(site.uploads.list(status="uploading")) == 1
    (left,) = site.uploads.list(status="uploading")
    importer._drop_earlier_attempts(site.worker, site.job)
    assert site.uploads.get(left.manifest_id).status == "aborted"
    assert site.db.state.reservations == {}


# -- the checks the worker makes itself --------------------------------------------------


@pytest.mark.parametrize(
    ("change", "code"),
    [
        (lambda s: s.change(owner="bob"), "not_found"),
        (lambda s: s.records.tombstone("src-1"), "not_found"),
        (lambda s: s.change(lane="client"), "client_lane_source"),
        (lambda s: s.policy("none"), "web_policy"),
        (lambda s: s.change(host="files.site-b.example:443"), "host_not_allowed"),
        (lambda s: s.change(root_path="/other"), "credential_unreadable"),
        (lambda s: setattr(s.job, "job_type", JobType.OBJECT_VERIFY), "superseded"),
        (lambda s: setattr(s.job, "active_attempt_id", "att-2"), "superseded"),
        (lambda s: s.job.spec.update(path="cam/none.mp4"), "remote_refused"),
        (lambda s: s.job.spec.update(path="../../etc/x"), "remote_refused"),
    ],
)
def test_the_worker_refuses(site, change, code):
    change(site)
    assert site.refused() == code
    assert site.remote.gets == []


def test_a_full_quota_refuses_before_a_byte_is_read(site, monkeypatch):
    monkeypatch.setenv("UMRS_USER_DISK_BYTES_MAX", "10")
    assert site.refused() == "intake_refused"
    assert site.remote.gets == []


def test_a_listing_needs_the_same_checks(site):
    assert list_tree(site.worker, "src-1", "alice", "proj-a", "")[0]["path"] == "cam/a.mp4"
    with pytest.raises(ImportFailed, match="not_found"):
        list_tree(site.worker, "src-1", "bob", "proj-a", "")


# -- the service and the server's side of it ----------------------------------------------


@pytest.fixture
def service(site):
    app = create_app(site.worker, TOKEN)
    with TestClient(app) as http:
        yield http


def test_every_call_needs_the_shared_secret(service):
    for headers in ({}, {"Authorization": "Bearer wrong"}):
        assert service.get("/v1/attempts/att-1", headers=headers).status_code == 401
        assert service.post("/v1/tree", json={}, headers=headers).status_code == 401
        assert service.post("/v1/attempts", json={}, headers=headers).status_code == 401
    assert service.get("/health").json() == {"status": "ok"}
    with pytest.raises(ValueError):
        create_app(None, "")


def _client_over(service) -> TransferWorkerClient:
    """The server's client, its calls answered by the app in this process."""
    import httpx

    def answer(request: httpx.Request) -> httpx.Response:
        got = service.request(
            request.method,
            request.url.raw_path.decode(),
            content=request.content,
            headers=dict(request.headers),
        )
        return httpx.Response(got.status_code, content=got.content)

    return TransferWorkerClient("http://worker", TOKEN, transport=httpx.MockTransport(answer))


def _until_done(client: TransferWorkerClient, attempt: str) -> dict:
    import time

    for _ in range(500):
        found = client.attempt(attempt)
        if found["state"] != "running":
            return found
        time.sleep(0.01)
    raise AssertionError("never finished")


def test_the_job_lane_runs_an_attempt_to_its_result(site, service, monkeypatch):
    client = _client_over(service)
    monkeypatch.setattr(lane, "configured_client", lambda: client)
    attempt = types.SimpleNamespace(attempt_id="att-1")
    check = lane.SourceImportStatusChecker().check_status
    assert asyncio.run(check(attempt, site.job)).status == "failed"  # not known: lost
    asyncio.run(lane.SourceImportBackend().submit_job(site.job, attempt))
    asyncio.run(lane.SourceImportBackend().submit_job(site.job, attempt))
    _until_done(client, "att-1")
    done = asyncio.run(check(attempt, site.job))
    assert (done.status, done.metrics["sha256"]) == ("succeeded", SHA)
    assert len(site.s3.ops("create")) == 1
    assert client.tree("src-1", "alice", "proj-a", "")[0]["name"] == "a.mp4"
    with pytest.raises(WorkerRefused, match="not_found"):
        client.tree("src-1", "bob", "proj-b", "")


def test_a_worker_that_does_not_answer_says_nothing_of_the_attempt(site, monkeypatch):
    monkeypatch.setattr(lane, "configured_client", lambda: None)
    attempt = types.SimpleNamespace(attempt_id="att-1")
    found = asyncio.run(lane.SourceImportStatusChecker().check_status(attempt, site.job))
    assert found.status == "unknown"
    with pytest.raises(WorkerUnavailable):
        asyncio.run(lane.SourceImportBackend().submit_job(site.job, attempt))


def test_an_attempt_never_stays_running_after_a_crash():
    def crash(_job: str, _attempt: str) -> dict:
        raise RuntimeError("secret detail")

    attempts = Attempts(crash)
    assert attempts.start("job-1", "att-1")
    attempts._pool.shutdown(wait=True)
    assert attempts.get("att-1") == {"state": "failed", "reason": "failure: RuntimeError"}


def test_nobody_submits_a_source_import_by_hand():
    from umrs.server.job_tracking_handler import spec_resource_refusal

    for admin in (False, True):
        said = spec_resource_refusal(JobType.SOURCE_IMPORT, {}, "alice", is_admin=admin)
        assert "/umrs/sources/{id}/import" in said


def test_the_worker_refuses_a_key_that_is_not_the_servers(tmp_path, monkeypatch):
    from umrs.security.seal import SealError
    from umrs.transfer.__main__ import PRIVKEY_PATH_ENV, read_privkey

    private, public = generate_recipient_keypair()
    path = tmp_path / "key"
    path.write_text(private + "\n", encoding="utf-8")
    monkeypatch.setenv(PRIVKEY_PATH_ENV, str(path))
    monkeypatch.setenv("UMRS_TRANSFER_SEAL_PUBKEY_B64", public)
    assert read_privkey() == private
    monkeypatch.setenv("UMRS_TRANSFER_SEAL_PUBKEY_B64", generate_recipient_keypair()[1])
    with pytest.raises(SealError):
        read_privkey()
