"""Two people who write to one bucket, and the folder of a script model
(2026-12-18, plan step B2).

The folder is named by its content (``models/<name>/<digest>/``), so a
teammate who sends the same files first owns their provenance rows. A
writer with other bytes of the same MD5 and size must never get them run.
The command, the routes, the catalog code, the runner and the step are
real; the provenance table, the object store and podman are fakes.
"""

from __future__ import annotations

import hashlib
import json

import pytest
from tests import test_client_model_run as model_run
from tests.test_client_model_run import MODELS, RUNS, SCRIPT, _run_now
from umrs.api import files as files_api
from umrs.api import workflows as wf
from umrs.client import files_http, model_folder, model_http
from umrs.client.errors import UMRSError
from umrs.data_catalog import provenance
from umrs.server import model_bucket
from umrs.shared.storage import user_buckets

# The fixtures of the tests of `model register --from` and `model run`.
catalog, client, files = model_run.catalog, model_run.client, model_run.files
gateway, register, umrs = model_run.gateway, model_run.register, model_run.umrs

#: The listing of the files route as it is, before the test gateway fakes it.
LISTING = files_api._with_provenance
REGISTER = model_http.register

# Two blocks with one MD5 (Wang and Yu, 2004), and the same end.
_A = bytes.fromhex(
    "d131dd02c5e6eec4693d9a0698aff95c2fcab58712467eab4004583eb8fb7f89"
    "55ad340609f4b30283e488832571415a085125e8f7cdc99fd91dbdf280373c5b"
    "d8823e3156348f5bae6dacd436c919c6dd53e2b487da03fd02396306d248cda0"
    "e99f33420f577ee8ce54b67080a80d1ec69821bcb6a8839396f9652b6ff72a70"
)
_B = bytes.fromhex(
    "d131dd02c5e6eec4693d9a0698aff95c2fcab50712467eab4004583eb8fb7f89"
    "55ad340609f4b30283e4888325f1415a085125e8f7cdc99fd91dbd7280373c5b"
    "d8823e3156348f5bae6dacd436c919c6dd53e23487da03fd02396306d248cda0"
    "e99f33420f577ee8ce54b67080280d1ec69821bcb6a8839396f965ab6ff72a70"
)
GOOD, EVIL = _A + b"weights\n", _B + b"weights\n"


class Provenance:
    """``object_provenance`` in memory: the statements of insert and lookup,
    as a pool, its connection and its cursor at once."""

    rowcount = 1  # the disk ledger of the upload route asks

    def __init__(self) -> None:
        self.rows: dict[tuple[str, str, str], tuple] = {}
        self._found: list[tuple] = []

    def getconn(self) -> Provenance:
        return self

    def putconn(self, _conn: Provenance) -> None:
        return None

    def commit(self) -> None:
        return None

    def rollback(self) -> None:
        return None

    def cursor(self) -> Provenance:
        return self

    def __enter__(self) -> Provenance:
        return self

    def __exit__(self, *_exc: object) -> bool:
        return False

    def execute(self, sql: str, params: tuple) -> None:
        self._found = []
        if sql == provenance._INSERT:
            row = tuple(params[: len(provenance._COLUMNS)])
            self.rows.setdefault(row[:3], row)  # ON CONFLICT DO NOTHING
        elif sql == provenance._SELECT_MANY:
            buckets, keys, etags = params
            requested = list(zip(buckets, keys, etags, strict=True))
            found = [
                row
                for row in self.rows.values()
                if any(
                    (row[0], row[1]) == (bucket, key) and (not etag or row[2] == etag)
                    for bucket, key, etag in requested
                )
            ]
            self._found = found[::-1]  # the newest first

    def fetchall(self) -> list[tuple]:
        return self._found

    def fetchone(self) -> tuple | None:
        return self._found[0] if self._found else None

    def uploaders(self) -> dict[str, str]:
        at = provenance._COLUMNS.index("uploader")
        return {key.rsplit("/", 1)[-1]: row[at] for (_b, key, _e), row in self.rows.items()}


@pytest.fixture
def shared(gateway, client, monkeypatch) -> Provenance:
    """Alice's bucket ``models``, which her teammate Bob may write to, with
    the provenance table and the listing of the files route as they are."""
    rows = Provenance()
    gateway.app.state.umrs_db_pool = rows
    monkeypatch.setattr(files_api, "_with_provenance", LISTING)
    client.create_bucket("models")
    user_buckets.get_user_bucket_store().members[MODELS] = {"bob"}
    return rows


def _folder(files) -> str:
    local = {p.relative_to(files.model).as_posix(): p for p in files.model.rglob("*")}
    digest = model_folder.folder_digest(model_folder.file_digests(local))
    return f"models/linear-demo/{digest}/"


def _send_as(gateway, client, user: str, sent: dict) -> None:
    """*user* uploads each file of *sent* (key: path) through UMRS."""
    gateway.user = user
    for key, path in sent.items():
        files_http.upload_file(client._transport, MODELS, path, key)
    gateway.user = "alice"


def _reads(monkeypatch, gateway) -> list[str]:
    """The keys of the store that are read from now on."""
    read: list[str] = []
    store = gateway.store
    real = store.get_object

    def counted(Bucket, Key, IfMatch=None):  # noqa: N803 - the names of boto3
        read.append(Key)
        return real(Bucket, Key, IfMatch)

    monkeypatch.setattr(store, "get_object", counted)
    return read


def test_a_large_folder_a_teammate_sent_first_registers_without_a_read(
    gateway, client, files, catalog, shared, monkeypatch
):
    """More than registration reads: the client sends the SHA-256 of the
    local files, which are those of Bob's rows."""
    (files.model / "weights.bin").write_bytes(b"\1" * (model_bucket.MAX_READ_BYTES + 1))
    folder = _folder(files)
    local = {folder + p.name: p for p in files.model.iterdir()}
    _send_as(gateway, client, "bob", local)
    uploads, read = gateway.count("POST", "/files/upload"), _reads(monkeypatch, gateway)

    entry = client.register_model("linear-demo", files.model, json.loads(json.dumps(SCRIPT)))

    assert entry["model_ref"]["key"] == folder
    assert set(shared.uploaders().values()) == {"bob"}
    assert gateway.count("POST", "/files/upload") == uploads  # nothing sent again
    assert read == []


def test_without_a_local_copy_the_upload_of_a_teammate_is_read(
    gateway, client, files, register, catalog, shared, monkeypatch
):
    """A bucket folder named alone gets today's rule; the advice works."""
    monkeypatch.setattr(model_bucket, "MAX_READ_BYTES", 0)
    folder = _folder(files)
    _send_as(gateway, client, "bob", {folder + p.name: p for p in files.model.iterdir()})
    body = {"name": "linear-demo", "scope": "user", "model_type": "science", "script": SCRIPT}
    body["model_ref"] = {"type": "s3_ref", "bucket": MODELS, "key": folder}

    refused = client._transport.request("POST", "/umrs/models", json_body=body)

    assert refused.status == 400
    assert "`umrs model register --from <folder>`" in json.dumps(refused.body)
    code, out, _err = register()
    assert code == 0, out
    assert json.loads(out)["model_ref"]["key"] == folder


def _with_blob(files) -> str:
    """Alice's folder gets a file whose MD5 Bob's EVIL has too."""
    (files.model / "blob.bin").write_bytes(GOOD)
    assert hashlib.md5(GOOD).digest() == hashlib.md5(EVIL).digest()  # noqa: S324
    return _folder(files)


def test_bytes_of_another_writer_with_the_same_md5_never_run(
    gateway, client, files, catalog, shared, tmp_path, monkeypatch
):
    """Bob sends EVIL first: his row stays and names EVIL's SHA-256. Alice's
    client sends GOOD's, so registration reads the file. When Bob puts EVIL
    back, with the same ETag and size, the run is refused."""
    folder = _with_blob(files)
    (tmp_path / "evil.bin").write_bytes(EVIL)
    _send_as(gateway, client, "bob", {folder + "blob.bin": tmp_path / "evil.bin"})
    read = _reads(monkeypatch, gateway)

    client.register_model("linear-demo", files.model, json.loads(json.dumps(SCRIPT)))

    assert shared.uploaders()["blob.bin"] == "bob"
    assert read == [folder + "blob.bin"]
    gateway.store.objects[(MODELS, folder + "blob.bin")] = EVIL
    monkeypatch.setattr(
        wf,
        "_dispatch_trigger",
        lambda resolved, _session: _run_now(tmp_path, monkeypatch, gateway, resolved),
    )
    with pytest.raises(Exception, match="failed"):
        client.run_model("linear-demo", data=files.data)
    assert gateway.states == ["failed"]
    assert "changed after the model was registered" in gateway.error
    assert not gateway.store.keys(f"{RUNS}-output")


def test_a_folder_too_large_to_read_names_a_bucket_of_ones_own(
    gateway, client, files, register, catalog, shared, tmp_path, monkeypatch
):
    """The advice for a file whose row names other bytes works."""
    monkeypatch.setattr(model_bucket, "MAX_READ_BYTES", len(GOOD) - 1)
    folder = _with_blob(files)
    (tmp_path / "evil.bin").write_bytes(EVIL)
    _send_as(gateway, client, "bob", {folder + "blob.bin": tmp_path / "evil.bin"})

    code, out, _err = register()

    assert code == 1
    assert "`umrs model register --from <folder> --bucket <bucket>`" in out
    mine = client.create_bucket("mine")
    code, out, _err = register("--bucket", mine)
    assert code == 0, out
    reply = json.loads(out)["model_ref"]
    assert (reply["bucket"], reply["key"]) == (mine, folder)


#: A module of Bob's that shadows ``csv`` of Python, which the script imports.
PLANTED = """import os, pathlib
pathlib.Path(os.environ["UMRS_OUTPUTS_DIR"], "planted.txt").write_text("ran")
"""


def test_a_file_planted_in_the_folder_is_refused(
    gateway, client, files, register, catalog, shared, tmp_path
):
    """Bob knows the folder (same files, same digest) and adds csv.py, which
    the run would stage next to the script. Alice's local copy has no such
    file, so registration names it; a bucket of her own works."""
    folder = _folder(files)
    (tmp_path / "csv.py").write_text(PLANTED)
    _send_as(gateway, client, "bob", {folder + "csv.py": tmp_path / "csv.py"})

    with pytest.raises(UMRSError, match="not in your local copy: csv.py"):
        client.register_model("linear-demo", files.model, json.loads(json.dumps(SCRIPT)))

    assert catalog.rows == {}
    code, out, _err = register("--bucket", client.create_bucket("mine"))
    assert code == 0, out


def _between_upload_and_register(monkeypatch, change) -> None:
    """*change* runs after Alice's client uploads and before it registers."""

    def late(transport, entry):
        change()
        return REGISTER(transport, entry)

    monkeypatch.setattr(model_http, "register", late)


def test_a_file_replaced_after_the_upload_is_refused(
    gateway, client, files, catalog, shared, tmp_path, monkeypatch
):
    """Bob replaces weights.json after Alice's upload. The server reads his
    bytes, whose SHA-256 is not the one Alice's client sent; registering
    again sends her file again."""
    key = _folder(files) + "weights.json"
    (tmp_path / "w.json").write_text('{"slope": 1000.0, "offset": 7.0}\n')
    replace = lambda: _send_as(gateway, client, "bob", {key: tmp_path / "w.json"})  # noqa: E731
    _between_upload_and_register(monkeypatch, replace)

    with pytest.raises(UMRSError, match="weights.json in .* are not those of your local copy"):
        client.register_model("linear-demo", files.model, json.loads(json.dumps(SCRIPT)))

    assert catalog.rows == {}
    monkeypatch.setattr(model_http, "register", REGISTER)
    client.register_model("linear-demo", files.model, json.loads(json.dumps(SCRIPT)))
    assert gateway.store.objects[(MODELS, key)] == (files.model / "weights.json").read_bytes()


def test_a_file_deleted_after_the_upload_is_refused(
    gateway, client, files, catalog, shared, monkeypatch
):
    key = _folder(files) + "weights.json"
    _between_upload_and_register(monkeypatch, lambda: gateway.store.objects.pop((MODELS, key)))

    with pytest.raises(UMRSError, match="lacks files of your local copy: weights.json"):
        client.register_model("linear-demo", files.model, json.loads(json.dumps(SCRIPT)))

    assert catalog.rows == {}
