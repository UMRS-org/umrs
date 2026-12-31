"""The transfer worker over stand-ins, for the wave S-5 tests: a WebDAV
responder, the recording S3 and the ledger database of the intake tests."""

from __future__ import annotations

import hashlib
import io
import types
from dataclasses import replace

import psycopg2
import pytest
from source_record_store import InMemorySourceStore
from test_intake_complete_verify import S3, Db, Jobs
from test_intake_relay_parts import _Config
from test_intake_upload_record import _NoBindings
from umrs.data_catalog import provenance
from umrs.data_catalog.intake_uploads import InMemoryIntakeUploadStore
from umrs.jobs.models import JobStatus, JobType
from umrs.orchestrator import site_config
from umrs.orchestrator.site_sources import SourcesPolicy
from umrs.security.seal import SealedBlob, generate_recipient_keypair
from umrs.security.source_seal import SourceBinding, seal_source_credential
from umrs.sources.records import SourceRecord
from umrs.transfer import importer
from umrs.transfer.importer import ImportFailed, Worker, import_file

HOST = "files.site-a.example:443"
BASE = "https://files.site-a.example/dav"
DATA = bytes(range(256)) * 200  # 51,200 bytes, four parts of 16 KiB
SHA = hashlib.sha256(DATA).hexdigest()
KEY = "intake/webdav/nc-lab/cam/a.mp4"
CREDENTIAL = {"username": "remote-user", "password": "remote-secret-123"}


class Response:
    def __init__(self, status: int, body: bytes = b"", headers: dict | None = None) -> None:
        self.status_code = status
        self.raw = io.BytesIO(body)
        self.headers = headers or {}

    def close(self) -> None:
        return None


class Remote:
    """One file, ``/dav/data/cam/a.mp4``; ``drops`` cuts that many GETs short."""

    def __init__(self) -> None:
        self.data, self.etag, self.size = DATA, '"v1"', None
        self.checksum = None
        self.drops, self.gets = 0, []
        self.credentials: list = []
        self.after_get = lambda: None

    def session(self, host: str, credential, seconds=None) -> Remote:
        assert host == HOST
        self.seconds = seconds
        self.credentials.append(credential)
        return self

    def request(self, method: str, url: str, **kw) -> Response:
        if method == "PROPFIND":
            return self._propfind(url)
        value = kw["headers"].get("Range", "")
        offset = int(value.removeprefix("bytes=").split("-")[0]) if value else 0
        self.gets.append(offset)
        body = self.data[offset:]
        if self.drops:
            self.drops -= 1
            body = body[:10_000]
        self.after_get()
        ranged = {"Content-Range": f"bytes {offset}-{len(self.data) - 1}/{len(self.data)}"}
        return Response(206, body, ranged) if offset else Response(200, body)

    def _propfind(self, url: str) -> Response:
        if not url.rstrip("/").endswith(("/cam/a.mp4", "/data")):
            return Response(404)
        size = len(self.data) if self.size is None else self.size
        checksum = (
            f"<oc:checksums><oc:checksum>{self.checksum}</oc:checksum></oc:checksums>"
            if self.checksum
            else ""
        )
        return Response(
            207,
            (
                '<d:multistatus xmlns:d="DAV:" xmlns:oc="http://owncloud.org/ns"><d:response>'
                "<d:href>/dav/data/cam/a.mp4</d:href><d:propstat><d:prop><d:resourcetype/>"
                f"<d:getcontentlength>{size}</d:getcontentlength>"
                f"<d:getetag>{self.etag}</d:getetag>"
                f"{checksum}"
                "</d:prop><d:status>HTTP/1.1 200 OK</d:status></d:propstat>"
                "</d:response></d:multistatus>"
            ).encode(),
        )


def bound_source(public: str) -> tuple[SourceRecord, SealedBlob]:
    """Alice's source and its credential, sealed for *public*."""
    record = SourceRecord(
        id="src-1",
        scope="user",
        owner="alice",
        project_id="",
        name="nc-lab",
        kind="webdav",
        base_url=BASE,
        host=HOST,
        root_path="/data",
        lane="server",
    )
    binding = SourceBinding(record.principal, "src-1", "webdav", HOST, BASE, "/data")
    return record, seal_source_credential(CREDENTIAL, pubkey_b64=public, binding=binding)


class Site:
    """A worker and everything it talks to."""

    def __init__(self, monkeypatch) -> None:
        self.s3, self.db, self.remote = S3(), Db(), Remote()
        self.uploads = InMemoryIntakeUploadStore()
        self.records = InMemorySourceStore()
        self.queue = Jobs()
        self.job = types.SimpleNamespace(
            job_id="job-1",
            job_type=JobType.SOURCE_IMPORT,
            user_id="alice",
            project_id="proj-a",
            active_attempt_id="att-1",
            status=JobStatus.RUNNING,
            spec={
                "source_id": "src-1",
                "path": "cam/a.mp4",
                "bucket": "alice-data",
                "key": KEY,
                "batch_id": "b-1",
            },
        )
        private, public = generate_recipient_keypair()
        self.public = public
        self.records.insert(*bound_source(public))
        sources = types.SimpleNamespace(
            get=self.records.get, sealed=lambda source_id: self.records.sealed.get(source_id)
        )
        self.worker = Worker(
            pool=self.db,
            jobs=types.SimpleNamespace(get_job=lambda _id: self.job),
            sources=sources,
            uploads=self.uploads,
            default_store=_Config(self.s3),
            privkey=private,
            site_name="site-a",
            pause=lambda _s: None,
        )
        self.policy("public")
        monkeypatch.setattr(importer, "GuardedSession", self.remote.session)
        monkeypatch.setattr(
            importer.web_policy,
            "resolve_ingest_web_policy",
            lambda **_kw: self.web,
        )

    def policy(self, mode: str) -> None:
        self.web = importer.web_policy.IngestWebPolicy(mode=mode)

    def change(self, **changes) -> None:
        self.records.rows["src-1"] = replace(self.records.rows["src-1"], **changes)

    def outage(self, monkeypatch, before) -> list[float]:
        """The database goes away at the first call *before* names (a store
        and its method) and is back after two pauses; the pauses made."""
        store, method = before
        down, pauses = [False], []

        def through(real, first: bool):
            def call(*args, **kw):
                down[0] = down[0] or (first and not pauses)
                if down[0]:
                    raise psycopg2.OperationalError("server closed the connection")
                return real(*args, **kw)

            return call

        for name in ("get", "transition"):
            first = store is self.uploads and name == method
            real = getattr(self.uploads, name)
            monkeypatch.setattr(self.uploads, name, through(real, first))
        first = store is self.queue
        real = self.queue.create_job
        monkeypatch.setattr(self.queue, "create_job", through(real, first))

        def pause(seconds: float) -> None:
            pauses.append(seconds)
            down[0] = len(pauses) < 2

        self.worker.pause = pause
        return pauses

    def run(self, attempt: str = "att-1") -> dict:
        return import_file(self.worker, "job-1", attempt)

    def refused(self) -> str:
        """The attempt's reason; nothing may be left behind."""
        with pytest.raises(ImportFailed) as caught:
            self.run()
        assert self.db.state.reservations == {}
        assert self.s3.open == set()
        assert self.uploads.list(status="uploading") == []
        assert "remote-secret" not in str(caught.value)
        return caught.value.code


@pytest.fixture
def site(monkeypatch):
    import umrs.api._intake_complete as complete_mod
    import umrs.api._intake_record as record_mod
    from umrs.shared.storage import project_storage

    config = site_config.SiteConfig(name="site-a")
    config.sources = SourcesPolicy({"webdav": (HOST,)})
    monkeypatch.setattr(site_config, "_site_config", config)
    monkeypatch.setenv("UMRS_USER_DISK_BYTES_MAX", str(1 << 30))
    monkeypatch.setattr(record_mod, "plan_parts", lambda size, _p: (16384, -(-size // 16384)))
    # No test may dial the database this machine happens to have.
    monkeypatch.setattr("umrs.shared.pg.get_default_sync_pool", lambda: None)
    project_storage.set_project_storage_resolver(_NoBindings())
    made = Site(monkeypatch)
    monkeypatch.setattr(complete_mod, "job_store", lambda: made.queue)
    provenance.set_provenance_pool(made.db)
    yield made
    provenance.set_provenance_pool(None)
    project_storage.set_project_storage_resolver(None)
