"""Wave S-5 (ADR-131 D-4): the transfer worker copies one file into the intake.

Hermetic: the real importer, WebDAV adapter, sealing and intake completion
over the recording S3, ledger database and job store of the intake tests, and
a WebDAV responder in place of the guarded session.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
import types

import psycopg2
import pytest
import source_import_site
from source_import_site import CREDENTIAL, DATA, KEY, SHA
from starlette.testclient import TestClient
from test_intake_complete_verify import FINAL_ETAG
from umrs.api import _intake_janitor as janitor
from umrs.jobs import source_import as lane
from umrs.jobs.models import JobStatus, JobType
from umrs.orchestrator.site_sources import SourcesPolicy
from umrs.security.seal import generate_recipient_keypair
from umrs.sources import worker_client
from umrs.sources.base import SourceEntry
from umrs.sources.worker_client import (
    LISTING_SECONDS,
    TransferWorkerClient,
    WorkerRefused,
    WorkerUnavailable,
)
from umrs.transfer import app as transfer_app
from umrs.transfer import importer
from umrs.transfer.app import Attempts, create_app
from umrs.transfer.importer import ImportFailed, list_tree

site = source_import_site.site
TOKEN = "t" * 40
MIB = 1 << 20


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


def test_a_remote_sha256_mismatch_is_not_completed(site):
    site.remote.checksum = "SHA256:" + "0" * 64
    assert site.refused() == "checksum_mismatch"
    assert site.s3.objects == {}
    assert site.db.rows == {}


def test_a_matching_remote_sha256_is_completed(site):
    site.remote.checksum = "SHA256:" + SHA
    found = site.run()
    assert (found["state"], found["sha256"]) == ("verifying", SHA)
    manifest = site.uploads.get(found["manifest_id"])
    assert (manifest.status, manifest.sha256_declared) == ("verifying", SHA)
    ref = json.loads(site.db.row(KEY)["source_ref"])
    assert (ref["remote_version"], ref["remote_checksum"]) == ('"v1"', "SHA256:" + SHA)
    ((job_type, spec, _project, _user),) = site.queue.created
    assert (job_type, spec["sha256"]) == (JobType.OBJECT_VERIFY, SHA)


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


def test_a_file_whose_verify_job_ended_is_fetched_again(site):
    """The old record was the answer, and no new verify job was made."""
    first = site.run()
    site.queue.status[site.queue.enqueued[-1]] = JobStatus.FAILED
    again = site.run()
    assert (again["state"], again["manifest_id"] != first["manifest_id"]) == ("verifying", True)
    assert len(site.queue.enqueued) == 2
    janitor.run_pass(site.uploads, site.db, site.worker.default_store)
    assert site.db.state.reservations.keys() == {again["manifest_id"]}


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


def _verified_import(site) -> dict:
    found = site.run()
    site.uploads.transition(found["manifest_id"], "verifying", status="verified")
    site.db.rows[("alice-data", KEY, FINAL_ETAG)][5] = "verified"
    return found


def test_an_object_deleted_since_is_fetched_again(site):
    """Its provenance row outlives it."""
    _verified_import(site)
    site.s3.objects.clear()
    assert site.run()["state"] == "verifying"
    assert KEY in site.s3.objects


def test_a_clients_copy_does_not_stand_for_the_servers(site):
    """A client may claim any origin for bytes of its own."""
    _verified_import(site)
    row = site.db.rows[("alice-data", KEY, FINAL_ETAG)]
    row[8] = json.dumps({**json.loads(row[8]), "lane": "client"})
    assert site.run()["state"] == "verifying"
    assert len(site.s3.ops("create")) == 2


def test_a_job_store_away_for_a_moment_does_not_cost_the_copy(site):
    site.queue.down = True
    site.worker.pause = lambda _s: setattr(site.queue, "down", False)
    assert site.run()["state"] == "verifying"
    assert len(site.s3.ops("create")) == 1


@pytest.mark.parametrize("where", ["create_job", "transition", "get"])
def test_a_database_away_for_a_moment_does_not_cost_the_copy(site, monkeypatch, where):
    """Jobs and upload records share a database: the retry met the same outage
    in ``uploads.get``, and gave up."""
    store = site.queue if where == "create_job" else site.uploads
    pauses: list[list[float]] = []

    def every_part_sent(*_a) -> None:
        pauses.append(site.outage(monkeypatch, (store, where)))

    monkeypatch.setattr(importer, "require_unchanged", every_part_sent)
    found = site.run()
    assert (found["state"], pauses) == ("verifying", [[4.0, 8.0]])
    assert len(site.s3.ops("create")) == 1
    assert site.uploads.get(found["manifest_id"]).status == "verifying"


def test_an_abort_that_fails_does_not_hide_the_reason(site, monkeypatch):
    def gone(_id):
        raise psycopg2.OperationalError("server closed the connection")

    site.remote.after_get = lambda: monkeypatch.setattr(site.uploads, "get", gone)
    site.remote.data, site.remote.size = b"", 100
    with pytest.raises(ImportFailed) as caught:
        site.run()
    assert caught.value.code == "remote_dropped"


@pytest.mark.parametrize("how", ["deleted", "replaced", "replaced by the same bytes"])
def test_an_object_gone_before_its_verdict_is_fetched_again(site, how):
    """Its record still says ``verifying``."""
    first = site.run()
    if how == "deleted":
        site.s3.objects.clear()
    elif how == "replaced":
        site.s3.objects[KEY]["ETag"] = '"someone-elses"'
    else:
        site.s3.objects[KEY]["Metadata"] = {"upload_manifest_id": "ul-other"}
    again = site.run()
    assert (again["state"], again["manifest_id"] != first["manifest_id"]) == ("verifying", True)
    assert len(site.s3.ops("create")) == 2
    janitor.run_pass(site.uploads, site.db, site.worker.default_store)
    assert site.uploads.get(first["manifest_id"]).status == "aborted"
    assert site.uploads.get(again["manifest_id"]).status == "verifying"
    assert site.db.state.reservations.keys() == {again["manifest_id"]}


def test_a_completion_that_never_succeeds_leaves_no_object(site):
    site.queue.down = True
    assert site.refused() == "intake_refused"
    assert site.s3.objects == {}


class _Trickle:
    """A connection that brings *size* bytes in all. Each read takes the
    source's ``seconds``, unless the time limit cuts it first."""

    def __init__(self, remote, size: int) -> None:
        self.remote, self.left, self.limits = remote, size, []

    def limit(self, seconds: float) -> None:
        self.limits.append(seconds)

    def read(self, size: int) -> bytes:
        self.remote.now += min(self.remote.seconds, self.limits[-1])
        if self.remote.seconds > self.limits[-1]:
            raise OSError("cut")
        size = min(size, self.left)
        self.left -= size
        return b"x" * size

    def close(self) -> None:
        return None


class _Source:
    """An adapter whose connections drop after *each* bytes."""

    def __init__(self, size: int, each: int, seconds: float = 0.0) -> None:
        self.entry = SourceEntry("a", "a", False, size=size, version="v")
        self.each, self.seconds, self.now = each, seconds, 0.0
        self.opened: list[_Trickle] = []

    def stat(self, _path: str) -> SourceEntry:
        return self.entry

    def open(self, _path: str, _offset: int = 0) -> _Trickle:
        self.opened.append(_Trickle(self, self.each))
        return self.opened[-1]

    def read_all(self) -> int:
        worker = types.SimpleNamespace(clock=lambda: self.now, pause=lambda _s: None)
        remote = importer._RemoteFile(worker, self, self.entry, "a", lambda: None)
        got = 0
        while got < self.entry.size:
            remote.allow(MIB)
            got += len(remote.read(MIB))
        return got


def test_drops_with_progress_between_them_are_not_counted_together():
    """A file that needed more than six connections never arrived."""
    source = _Source(size=20 * MIB, each=2 * MIB)
    assert source.read_all() == 20 * MIB
    assert len(source.opened) == 10


def test_a_source_that_brings_almost_nothing_each_time_is_given_up():
    source = _Source(size=20 * MIB, each=10)
    with pytest.raises(ImportFailed, match="remote_dropped"):
        source.read_all()
    assert len(source.opened) == importer.MAX_REOPENS + 1


def test_a_part_that_takes_too_long_ends_the_file_whatever_size_it_names():
    source = _Source(size=500_000 * MIB, each=500_000 * MIB, seconds=1000.0)
    with pytest.raises(ImportFailed, match="too_slow"):
        source.read_all()
    assert source.now <= 901.0


def test_a_file_has_a_cap_whatever_size_it_names():
    source = _Source(size=500_000 * MIB, each=500_000 * MIB, seconds=800.0)
    with pytest.raises(ImportFailed, match="too_slow"):
        source.read_all()
    assert source.now <= importer.MAX_FILE_SECONDS


def test_long_remote_metadata_is_bounded(site):
    site.remote.etag = "v" * 300
    assert site.refused() == "remote_refused"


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
        (lambda s: setattr(s.job, "status", JobStatus.CANCELLED), "superseded"),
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


def _unlist(site) -> None:
    importer.rules.get_site_config().sources = SourcesPolicy({})


STOPS = pytest.mark.parametrize(
    ("change", "code"),
    [
        (lambda s: s.records.tombstone("src-1"), "not_found"),
        (lambda s: s.change(root_path="/other"), "source_changed"),
        (_unlist, "kind_not_allowed"),
        (lambda s: s.policy("none"), "web_policy"),
    ],
    ids=["disconnected", "changed", "unlisted", "policy"],
)


@STOPS
def test_a_copy_stops_when_its_source_may_not_be_used_any_more(site, change, code):
    """The open session kept the credential to the end of the file."""
    site.remote.after_get = lambda: change(site)
    assert site.refused() == code
    assert site.remote.gets == [0]
    assert len(site.s3.ops("upload_part")) == 1


@STOPS
def test_a_dropped_connection_is_not_opened_again_then(site, change, code):
    site.remote.drops = 1
    site.remote.after_get = lambda: change(site)
    assert site.refused() == code
    assert site.remote.gets == [0]


def test_a_web_policy_away_for_a_moment_does_not_cost_the_copy(site, monkeypatch):
    real, down = importer.web_policy.resolve_ingest_web_policy, [False]

    def resolve(**kw):
        if down[0]:
            raise importer.web_policy.IngestPolicyUnavailable("no answer")
        return real(**kw)

    monkeypatch.setattr(importer.web_policy, "resolve_ingest_web_policy", resolve)
    site.remote.after_get = lambda: down.__setitem__(0, True)
    site.worker.pause = lambda _s: down.__setitem__(0, False)
    assert site.run()["state"] == "verifying"
    assert site.remote.gets == [0]


def test_only_a_listing_has_one_limit_for_everything(site):
    """It ends before the server stops waiting for it."""
    list_tree(site.worker, "src-1", "alice", "proj-a", "")
    assert site.remote.seconds == LISTING_SECONDS < worker_client._TREE_TIMEOUT.read
    site.run()
    assert site.remote.seconds is None


# -- the service and the server's side of it ----------------------------------------------


@pytest.fixture
def service(site):
    app = create_app(site.worker, TOKEN)
    with TestClient(app) as http:
        yield http


def test_every_call_needs_the_shared_secret(service):
    for headers in ({}, {"Authorization": "Bearer wrong"}):
        assert service.get("/v1/attempts", headers=headers).status_code == 401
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


ATTEMPT = types.SimpleNamespace(attempt_id="att-1")


def _check(site):
    """One status check that reads the worker again (no cached answer)."""
    lane._view._until = 0.0
    return asyncio.run(lane.SourceImportStatusChecker().check_status(ATTEMPT, site.job))


@pytest.fixture
def lane_over(monkeypatch):
    """The job lane with *client* as its worker and a fresh view."""

    def over(client, refusal: str | None = None) -> None:
        monkeypatch.setattr(lane, "_view", lane._WorkerView())
        monkeypatch.setattr(lane, "configured_client", lambda: client)
        monkeypatch.setattr(lane, "_destination_check", lambda *_a: refusal)

    return over


def test_a_slow_source_leaves_room_for_the_others(site, service, monkeypatch):
    """Its listings held every thread the listings share."""
    slow, begun = threading.Event(), threading.Semaphore(0)

    def listing(_worker, source_id, *_asked):
        if source_id == "src-slow":
            begun.release()
            slow.wait(20)
        return []

    monkeypatch.setattr(transfer_app, "list_tree", listing)
    client = _client_over(service)
    calls = []
    for _ in range(transfer_app.LISTINGS_OF_A_SOURCE):
        calls.append(
            threading.Thread(target=client.tree, args=("src-slow", "alice", "p", ""), daemon=True)
        )
        calls[-1].start()
        assert begun.acquire(timeout=10)
    try:
        with pytest.raises(WorkerRefused) as refused:
            client.tree("src-slow", "bob", "p", "")
        assert refused.value.code == "busy"
        assert client.tree("src-1", "bob", "p", "") == []
    finally:
        slow.set()
        for call in calls:
            call.join(timeout=20)
    assert client.tree("src-slow", "bob", "p", "") == []


def _until_done(site):
    for _ in range(500):
        found = _check(site)
        if found.status != "running":
            return found
        time.sleep(0.01)
    raise AssertionError("never finished")


def test_the_job_lane_runs_an_attempt_to_its_result(site, service, lane_over):
    client = _client_over(service)
    lane_over(client)
    asyncio.run(lane.SourceImportBackend().submit_job(site.job, ATTEMPT))
    done = _until_done(site)
    assert (done.status, done.metrics["sha256"]) == ("succeeded", SHA)
    assert len(site.s3.ops("create")) == 1
    assert client.tree("src-1", "alice", "proj-a", "")[0]["name"] == "a.mp4"
    with pytest.raises(WorkerRefused, match="not_found"):
        client.tree("src-1", "bob", "proj-b", "")


class _Client:
    """``TransferWorkerClient`` as the lane uses it."""

    def __init__(self, free: int = 1) -> None:
        self.known, self.free, self.down = {}, free, False
        self.reads, self.started = 0, []

    def attempts(self):
        self.reads += 1
        if self.down:
            raise WorkerUnavailable("ReadTimeout")
        return dict(self.known), self.free

    def start(self, job_id: str, attempt_id: str) -> None:
        assert job_id == "job-1"
        self.started.append(attempt_id)


def test_an_outage_costs_an_attempt_nothing_and_is_asked_once(site, lane_over):
    """Each check of a hanging worker took its whole timeout, one attempt
    after the other, and held up every other job of the front."""
    client = _Client()
    client.down = True
    lane_over(client)
    asyncio.run(lane.SourceImportBackend().submit_job(site.job, ATTEMPT))
    checker = lane.SourceImportStatusChecker()
    for _ in range(20):
        assert asyncio.run(checker.check_status(ATTEMPT, site.job)).status == "unknown"
    assert client.reads == 1
    client.down = False
    assert _check(site).status == "running"
    assert client.started == ["att-1"]


def test_an_attempt_waits_for_a_free_slot(site, lane_over):
    client = _Client(free=0)
    lane_over(client)
    assert (_check(site).status, client.started) == ("running", [])
    client.free = 1
    assert (_check(site).status, client.started) == ("running", ["att-1"])


def test_an_attempt_a_restart_lost_is_handed_over_again_but_not_for_ever(site, lane_over):
    client = _Client()
    lane_over(client)
    states = [_check(site).status for _ in range(lane.MAX_STARTS + 1)]
    assert states == ["running"] * lane.MAX_STARTS + ["failed"]
    assert len(client.started) == lane.MAX_STARTS


def test_a_destination_the_owner_lost_is_not_written(site, lane_over):
    """A share revoked after the import was queued, or an old job run again."""
    client = _Client()
    lane_over(client, refusal="files.forbidden")
    found = _check(site)
    assert (found.status, client.started) == ("failed", [])
    assert "destination_refused: files.forbidden" in found.exit_reason


def test_the_destination_rule_is_the_upload_routes_own(site, monkeypatch):
    import umrs.api.sources as mod
    import umrs.server.step_staging as staging

    monkeypatch.setattr(mod.files_api, "get_s3_config", lambda: site.worker.default_store)
    monkeypatch.setattr(staging, "bucket_owned_by", lambda b, u: (b, u) == ("alice-data", "alice"))
    assert lane._destination_check is mod._destination_refusal
    assert mod._destination_refusal("alice-data", KEY, "alice", "proj-a") is None
    assert mod._destination_refusal("bob-data", KEY, "alice", "proj-a")


def test_an_attempt_never_stays_running_after_a_crash():
    def crash(_job: str, _attempt: str) -> dict:
        raise RuntimeError("secret detail")

    attempts = Attempts(crash)
    assert attempts.start("job-1", "att-1")
    attempts._pool.shutdown(wait=True)
    assert attempts.snapshot() == {
        "attempts": {"att-1": {"state": "failed", "reason": "failure: RuntimeError"}},
        "free": 8,
    }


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
