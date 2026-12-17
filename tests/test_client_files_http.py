"""Files over HTTPS: the client against the real UMRS file and bucket routes."""

from __future__ import annotations

import contextlib
import os
import tracemalloc
from pathlib import Path

import pytest
from tests.client_gateway_support import TOKEN, running_gateway
from umrs.client import errors, files_http
from umrs.client.errors import UMRSError
from umrs.client.transport import GatewayTransport, HTTPResult, TransportConfig

BUCKET = "alice.demo.scans"
MIB = 1024 * 1024


@pytest.fixture
def gateway(monkeypatch):
    with running_gateway(monkeypatch) as running:
        yield running


@pytest.fixture
def pauses(monkeypatch):
    seen: list[float] = []
    monkeypatch.setattr(errors.time, "sleep", seen.append)
    return seen


@pytest.fixture
def transport(gateway):
    client = GatewayTransport(TransportConfig(gateway.url, TOKEN))
    assert files_http.create_bucket(client, "demo", "scans")["bucket"] == BUCKET
    return client


def _write(path: Path, body: bytes = b"x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body)
    return path


def test_create_bucket_makes_the_pair_and_can_be_repeated(transport, gateway):
    again = files_http.create_bucket(transport, "demo", "scans")

    assert again["output_bucket"] == f"{BUCKET}-output"
    assert gateway.store.buckets == {BUCKET, f"{BUCKET}-output"}


def test_upload_stores_the_bytes_at_the_key(transport, gateway, tmp_path):
    body = bytes(range(256)) * 5000  # line ends, quotes and zero bytes, over one block
    path = _write(tmp_path / 'a "b" é.bin', body)

    key = files_http.upload_file(transport, BUCKET, path, "in put/é.bin")

    assert key == "in put/é.bin"
    assert gateway.store.objects == {(BUCKET, "in put/é.bin"): body}


def test_upload_of_an_empty_file(transport, gateway, tmp_path):
    files_http.upload_file(transport, BUCKET, _write(tmp_path / "empty", b""), "empty")

    assert gateway.store.objects == {(BUCKET, "empty"): b""}


def test_a_large_file_is_not_held_in_memory(monkeypatch, tmp_path):
    """Both directions, without a server in this process to blur the count."""
    size = 48 * MIB
    path = tmp_path / "large"
    with path.open("wb") as handle:
        handle.truncate(size)
    client = GatewayTransport(TransportConfig("https://gateway.example", TOKEN))
    sent = []

    class _Reply:
        status = 200
        headers = {"content-length": str(size)}
        left = size

        def read(self, amount=None):
            block = min(amount or self.left, self.left)
            self.left -= block
            return bytes(block)

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

    def opened(request, timeout):
        if request.method == "GET":
            return _Reply()
        sent.append(sum(len(block) for block in request.data))
        raise OSError("stop here")

    client._opener.open = opened
    tracemalloc.start()
    try:
        with pytest.raises(UMRSError, match="stop here"):
            files_http.upload_file(client, BUCKET, path, "large")
        files_http.download_object(client, BUCKET, "large", tmp_path / "copy")
        _now, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert sent[0] > size
    assert (tmp_path / "copy").stat().st_size == size
    assert peak < 8 * MIB


def test_upload_refuses_a_file_that_changes_while_it_is_sent(transport, gateway, tmp_path):
    path = _write(tmp_path / "growing", b"12345")
    body = files_http._UploadBody(path, {"bucket": BUCKET, "key": "k"})
    path.write_bytes(b"1234567")

    with pytest.raises(UMRSError, match="changed while it was sent") as refused:
        transport.send_blocks(
            "/umrs/files/upload",
            body,
            length=body.length,
            content_type=body.content_type,
            timeout=5,
        )

    assert refused.value.code == "input_changed"
    assert gateway.store.objects == {}


def test_upload_refuses_when_the_server_stored_other_bytes(transport, monkeypatch, tmp_path):
    answer = HTTPResult(200, {"key": "k", "sha256": "0" * 64})

    def stored(_path, blocks, **_kw):
        list(blocks)
        return answer

    monkeypatch.setattr(transport, "send_blocks", stored)
    with pytest.raises(UMRSError) as refused:
        files_http.upload_file(transport, BUCKET, _write(tmp_path / "a"), "k")

    assert refused.value.code == "upload_mismatch"


def test_the_rate_limit_of_the_gateway_is_waited_out(transport, gateway, pauses, tmp_path):
    gateway.refusals = [("POST", "/files/upload", 429), ("POST", "/files/upload", 429)]

    files_http.upload_file(transport, BUCKET, _write(tmp_path / "a", b"body"), "a")

    assert pauses == [1.0, 2.0]
    assert gateway.store.objects == {(BUCKET, "a"): b"body"}


def test_a_failed_upload_is_not_sent_again(transport, gateway, pauses, tmp_path):
    gateway.refusals = [("POST", "/files/upload", 503)]

    with pytest.raises(UMRSError) as refused:
        files_http.upload_file(transport, BUCKET, _write(tmp_path / "a"), "a")

    assert refused.value.http_status == 503
    assert pauses == []
    assert gateway.count("POST", "/files/upload") == 1


def test_a_typed_429_of_umrs_is_an_answer(pauses):
    quota = HTTPResult(429, {"message": "quota"}, "quota.exceeded")

    assert errors.send(lambda: quota) is quota
    assert pauses == []


def test_another_users_bucket_is_refused_with_the_server_code(transport):
    with pytest.raises(UMRSError) as refused:
        files_http.list_objects(transport, "bob.demo.scans")

    assert refused.value.http_status == 403
    assert "bob.demo.scans" in refused.value.message


def test_list_reads_every_page(transport, gateway):
    gateway.store.page_size = 2
    for number in range(5):
        gateway.store.objects[(BUCKET, f"a/{number}")] = b"x"

    keys = [item["key"] for item in files_http.list_objects(transport, BUCKET, "a/")]

    assert keys == [f"a/{number}" for number in range(5)]


def test_download_copies_the_folder_and_leaves_no_partial_file(transport, gateway, tmp_path):
    gateway.store.objects = {
        (BUCKET, "runs/1/a b#?.txt"): b"one",
        (BUCKET, "runs/1/sub/c.txt"): b"two",
        (BUCKET, "runs/1/sub/"): b"",
        (BUCKET, "runs/10/other.txt"): b"no",
    }

    files = files_http.download_prefix(transport, BUCKET, "runs/1", tmp_path / "out")

    found = {
        path.relative_to(tmp_path / "out").as_posix(): path.read_bytes()
        for path in (tmp_path / "out").rglob("*")
        if path.is_file()
    }
    assert found == {"a b#?.txt": b"one", "sub/c.txt": b"two"}
    assert sorted(files) == [tmp_path / "out" / "a b#?.txt", tmp_path / "out" / "sub" / "c.txt"]


def test_a_broken_download_is_tried_again_then_leaves_nothing(transport, gateway, pauses, tmp_path):
    gateway.store.objects = {(BUCKET, "a"): b"one"}
    gateway.refusals = [("GET", "/a", 502)]
    files_http.download_object(transport, BUCKET, "a", tmp_path / "a")
    assert (tmp_path / "a").read_bytes() == b"one"

    gateway.refusals = [("GET", "/a", 502)] * 5
    (tmp_path / "a").write_bytes(b"old")
    with pytest.raises(UMRSError):
        files_http.download_object(transport, BUCKET, "a", tmp_path / "a")

    assert [path.name for path in tmp_path.iterdir()] == ["a"]
    assert (tmp_path / "a").read_bytes() == b"old"


def test_a_body_that_ends_early_is_a_failure():
    client = GatewayTransport(TransportConfig("https://gateway.example", TOKEN))

    class _Short:
        status = 200
        headers = {"content-length": "10"}
        blocks = [b"1234", b""]

        def read(self, _amount):
            return self.blocks.pop(0)

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

    client._opener.open = lambda *_args, **_kw: _Short()
    with open(os.devnull, "wb") as sink:
        result = client.fetch_to("/umrs/files/download/a", sink, timeout=5)

    assert result.status == 0
    assert "4 of 10 bytes" in result.body["message"]


@pytest.mark.parametrize(
    "name",
    ["../evil", "a/../../evil", "..", "a\\..\\evil", "C:evil", "nul\x00", "", "//"],
)
def test_a_key_cannot_leave_the_folder(tmp_path, name):
    with pytest.raises(UMRSError) as refused:
        files_http.local_target(tmp_path, f"runs/1/{name}", "runs/1/")

    assert refused.value.code == "unsafe_path"


def test_an_absolute_looking_key_stays_inside(tmp_path):
    assert files_http.local_target(tmp_path, "runs/1//etc/x", "runs/1/") == tmp_path / "etc" / "x"


def test_a_local_link_cannot_lead_a_download_outside(transport, gateway, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    dest = tmp_path / "out"
    dest.mkdir()
    (dest / "sub").symlink_to(outside)
    gateway.store.objects = {(BUCKET, "a"): b"1", (BUCKET, "sub/b"): b"2"}

    with pytest.raises(UMRSError) as refused:
        files_http.download_prefix(transport, BUCKET, "", dest)

    assert refused.value.code == "unsafe_path"
    assert list(outside.iterdir()) == []
    assert not (dest / "a").exists()


def test_two_keys_for_one_local_file_are_refused(transport, gateway, tmp_path):
    gateway.store.objects = {(BUCKET, "p/a"): b"1", (BUCKET, "p//a"): b"2"}

    with pytest.raises(UMRSError, match="same local file"):
        files_http.download_prefix(transport, BUCKET, "p", tmp_path)


def test_names_that_are_one_file_here_do_not_replace_each_other(transport, gateway, tmp_path):
    """Both are copied where case matters; else the second one is an error."""
    gateway.store.objects = {(BUCKET, "runs/1/Out.csv"): b"1", (BUCKET, "runs/1/out.csv"): b"2"}
    (tmp_path / "Case").touch()
    case_matters = not (tmp_path / "case").exists()
    expected = contextlib.nullcontext() if case_matters else pytest.raises(UMRSError)

    with expected as refused:
        files_http.download_prefix(transport, BUCKET, "runs/1/", tmp_path / "out")

    assert (tmp_path / "out" / "Out.csv").read_bytes() == b"1"
    assert case_matters or refused.value.code == "unsafe_path"


def test_the_other_files_are_copied_when_two_names_are_one_file(
    transport, gateway, monkeypatch, tmp_path
):
    """The same on every system: the identity of a file ignores case here."""
    for number, name in enumerate(["Out.csv", "out.csv", "z.csv"]):
        gateway.store.objects[(BUCKET, f"runs/1/{name}")] = b"%d" % number
    monkeypatch.setattr(files_http, "_file_id", lambda path: (0, hash(str(path).lower())))
    seen = []

    with pytest.raises(UMRSError, match="'runs/1/out.csv'") as refused:
        files_http.download_prefix(
            transport, BUCKET, "runs/1/", tmp_path / "out", on_file=seen.append
        )

    assert refused.value.code == "unsafe_path"
    assert [path.name for path in seen] == ["Out.csv", "z.csv"]


def test_a_second_download_replaces_the_files_of_the_first(transport, gateway, tmp_path):
    gateway.store.objects[(BUCKET, "runs/1/a")] = b"1"
    files_http.download_prefix(transport, BUCKET, "runs/1/", tmp_path)
    gateway.store.objects[(BUCKET, "runs/1/a")] = b"2"

    files_http.download_prefix(transport, BUCKET, "runs/1/", tmp_path)

    assert (tmp_path / "a").read_bytes() == b"2"


def test_a_subfolder_that_cannot_be_read_is_an_error(monkeypatch, tmp_path):
    (tmp_path / "a").write_text("1", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    scandir = os.scandir

    def refuse_sub(path):
        if str(path).endswith("sub"):
            raise PermissionError(13, "Permission denied", os.fspath(path))
        return scandir(path)

    monkeypatch.setattr(os, "scandir", refuse_sub)

    with pytest.raises(UMRSError, match="sub") as refused:
        files_http.local_files(tmp_path)

    assert refused.value.code == "input_unreadable"


def test_local_files_of_a_folder_are_relative_to_it(tmp_path):
    _write(tmp_path / "in" / "b" / "two.txt")
    _write(tmp_path / "in" / ".hidden")

    keys = [key for _path, key in files_http.local_files(tmp_path / "in", "texts/")]

    assert keys == ["texts/.hidden", "texts/b/two.txt"]


@pytest.mark.parametrize("target", ["outside.txt", "outside_folder", "missing"])
def test_a_link_out_of_the_folder_is_refused(tmp_path, target):
    _write(tmp_path / "outside.txt")
    _write(tmp_path / "outside_folder" / "x")
    _write(tmp_path / "in" / "a")
    (tmp_path / "in" / "link").symlink_to(tmp_path / target)

    with pytest.raises(UMRSError) as refused:
        files_http.local_files(tmp_path / "in")

    assert refused.value.code == "unsafe_path"


@pytest.mark.parametrize("name", ["missing", "empty"])
def test_no_input_is_an_error(tmp_path, name):
    (tmp_path / "empty").mkdir()

    with pytest.raises(UMRSError) as refused:
        files_http.local_files(tmp_path / name)

    assert refused.value.code == "input_missing"


def test_only_a_verified_hash_means_already_stored(tmp_path):
    path = _write(tmp_path / "a", b"one")
    digest = files_http._file_sha256(path)
    verified = {"size": 3, "provenance": {"sha256": digest, "sha256_state": "verified"}}
    pending = {"size": 3, "provenance": {"sha256": digest, "sha256_state": "pending"}}
    other = {"size": 3, "provenance": {"sha256": "0" * 64, "sha256_state": "verified"}}

    assert files_http.is_stored(path, verified) is True
    for record in (pending, other, {"size": 3}, None):
        assert files_http.is_stored(path, record) is False
