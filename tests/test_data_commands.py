"""``umrs data upload`` and ``umrs data download`` through the server's file
routes: keys, file checks, refusals, and the wait before a download."""

from __future__ import annotations

import ast
import hashlib
import io

import pytest
from PIL import Image
from tests.data_commands_support import ALIAS, BUCKET, data_site

OUTPUT = f"{BUCKET}-output"


@pytest.fixture
def site_for(monkeypatch, tmp_path):
    """Start a site whose bucket has the given modality."""
    opened = []

    def start(**options):
        manager = data_site(monkeypatch, tmp_path, **options)
        opened.append(manager)
        return manager.__enter__()

    yield start
    for manager in opened:
        manager.__exit__(None, None, None)


@pytest.fixture
def site(site_for):
    return site_for()


# -- upload --------------------------------------------------------------------


def test_one_file_below_a_subdir(site, tmp_path):
    (tmp_path / "a.txt").write_text("one")
    done = site.umrs("data", "upload", "--blocking", tmp_path / "a.txt", f"{ALIAS}/x/y")
    assert (done.code, done.reply["s3_key"]) == (0, "x/y/a.txt")
    assert site.control.data.sent == [f"s3://{BUCKET}/x/y/a.txt"]
    assert site.control.notified == [(1, True)]


def test_each_line_of_a_text_is_an_object(site_for, tmp_path):
    site = site_for(modality="text")
    (tmp_path / "lines.txt").write_text("  first \n\nsecond\n")
    keys = [f"s/{hashlib.md5(text).hexdigest()}.txt" for text in (b"first", b"second")]
    done = site.umrs("data", "upload", tmp_path / "lines.txt", f"{ALIAS}/s")
    assert (done.code, done.reply["s3_key"]) == (0, keys)
    assert [site.gateway.store.objects[(BUCKET, key)] for key in keys] == [b"first", b"second"]
    assert site.control.notified == [(2, False)]


@pytest.mark.parametrize("modality", ["image", "volume"])
def test_an_image_bucket_takes_images(site_for, tmp_path, modality):
    """A volume is no image file: it is not checked, as before."""
    site = site_for(modality=modality)
    folder = tmp_path / "in"
    folder.mkdir()
    picture = io.BytesIO()
    Image.new("RGB", (2, 2)).save(picture, format="PNG")
    (folder / "a.png").write_bytes(picture.getvalue())
    (folder / "b.bin").write_bytes(b"\x00")
    done = site.umrs("data", "dir-upload", folder, ALIAS)
    wanted = ["a.png"] if modality == "image" else ["a.png", "b.bin"]
    assert (done.code, done.reply["s3_key_list"]) == (0, wanted)
    assert ("is not an image" in done.out) == (modality == "image")


def test_nothing_acceptable_is_an_error(site, tmp_path):
    folder = tmp_path / "empty"
    folder.mkdir()
    done = site.umrs("data", "dir-upload", folder, ALIAS)
    assert done.code == 1 and "Cannot process directory" in done.reply["message"]
    done = site.umrs("data", "upload", folder / "absent.txt", ALIAS)
    assert done.code == 1 and "Cannot process file" in done.reply["message"]
    assert site.control.notified == []


@pytest.mark.parametrize("command", ["upload", "dir-upload"])
def test_metadata_is_refused_not_dropped(site, tmp_path, command):
    """The route stores none, so the columns would stay empty in silence."""
    (tmp_path / "a.txt").write_text("one")
    source = tmp_path / "a.txt" if command == "upload" else tmp_path
    done = site.umrs("-k", "author:me", "data", command, source, ALIAS)
    assert done.code == 1 and "-k metadata cannot be sent" in done.reply["message"]
    assert site.gateway.requests == [] and site.control.calls == []


def test_an_unknown_alias_or_user_is_named(site, tmp_path):
    done = site.umrs("data", "upload", tmp_path / "a", "other")
    assert done.code == 1 and f"Available aliases: {ALIAS}" in done.reply["message"]
    done = site.umrs("data", "upload", tmp_path / "a", ALIAS, "bob")
    assert done.code == 1 and "for user bob" in done.reply["message"]
    assert site.gateway.requests == []


def test_a_configuration_that_cannot_be_read_is_named(site, tmp_path):
    (tmp_path / "user_alice.json").write_text("{}")
    done = site.umrs("data", "upload", tmp_path / "a", ALIAS)
    assert done.code == 1 and "user configuration" in done.reply["message"]


# -- download ------------------------------------------------------------------


@pytest.fixture
def results(site, tmp_path):
    """An output bucket with two files and a folder marker; the local folder."""
    for key, body in {"r/a.csv": b"1", "r/deep/b.csv": b"2", "r/": b""}.items():
        site.gateway.store.objects[(OUTPUT, key)] = body
    folder = tmp_path / "out"
    folder.mkdir()
    return folder


def _received(done):
    return [path.rsplit("/", 1)[1] for path in ast.literal_eval(done.reply["objects_received"])]


def test_download_flattens_names_and_skips_the_same_bytes(site, results):
    done = site.umrs("data", "download", ALIAS, results)
    assert done.code == 0 and _received(done) == ["a.csv", "b.csv"]
    assert sorted(path.name for path in results.iterdir()) == ["a.csv", "b.csv"]
    site.gateway.requests.clear()
    done = site.umrs("data", "download", ALIAS, results)
    assert done.code == 0 and _received(done) == ["a.csv", "b.csv"]
    assert site.gateway.count("GET", "/files/download/") == 0


def test_another_local_file_is_kept_unless_forced(site, results, capsys):
    (results / "a.csv").write_bytes(b"mine")
    done = site.umrs("data", "download", ALIAS, results)
    assert done.code == 0 and _received(done) == ["b.csv"]
    assert (results / "a.csv").read_bytes() == b"mine"
    assert "a.csv: r/a.csv differs" in capsys.readouterr().err
    done = site.umrs("data", "download", "--force-overwrite", ALIAS, results)
    assert done.code == 0 and (results / "a.csv").read_bytes() == b"1"


def test_a_failed_download_is_an_error(site, results):
    """Before, it was printed and then reported as received."""
    site.gateway.refusals = [("GET", "r/deep/b.csv", 404)]
    done = site.umrs("data", "download", ALIAS, results)
    assert done.code == 1 and "r/deep/b.csv" in done.reply["message"]
    assert [path.name for path in results.iterdir()] == ["a.csv"]


def test_a_name_that_leaves_the_folder_stops_before_the_first_file(site, results):
    site.gateway.store.objects[(OUTPUT, "r/..")] = b"x"
    done = site.umrs("data", "download", ALIAS, results)
    assert done.code == 1 and "does not stay inside" in done.reply["message"]
    assert list(results.iterdir()) == []


def test_an_empty_output_bucket_is_a_warning(site, results):
    done = site.umrs("data", "download", f"{ALIAS}/none", results)
    assert (done.code, done.reply["status"]) == (0, "warning")
    assert "(prefix 'none')" in done.reply["message"]


def test_download_waits_for_the_work_of_the_bucket(site, results, capsys):
    site.control.statuses = ["Running", "Running", "Done"]
    site.control.waits = ["TIMEOUT", "UPDATE"]
    assert site.umrs("data", "download", ALIAS, results).code == 0
    assert site.control.calls == ["status", "wait", "status", "wait", "status"]
    assert "Waiting for results (status: Running" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("options", "wait", "message"),
    [
        (["--no-wait"], "UPDATE", "still incomplete (status: Running)"),
        (["--timeout", "0"], "UPDATE", "Timed out after 0s"),
        ([], "NO_SUCH_BUCKET", "server returned 'NO_SUCH_BUCKET'"),
        ([], "what", "Unexpected reply"),
    ],
)
def test_unfinished_work_downloads_nothing(site, results, options, wait, message):
    site.control.statuses, site.control.waits = ["Running"], [wait]
    done = site.umrs("data", "download", *options, ALIAS, results)
    assert done.code == 1 and message in done.reply["message"]
    assert site.gateway.requests == [] and list(results.iterdir()) == []


def test_a_bucket_without_outputs_is_named(site_for, tmp_path):
    site = site_for(need_output=False)
    done = site.umrs("data", "download", ALIAS, tmp_path)
    assert done.code == 1 and "No output bucket" in done.reply["message"]


def test_the_local_folder_must_exist(site, tmp_path):
    (tmp_path / "file").write_text("x")
    for name, message in (("absent", "does not exists"), ("file", "is not a directory")):
        done = site.umrs("data", "download", ALIAS, tmp_path / name)
        assert done.code == 1 and message in done.reply["message"]
    assert site.control.calls == []


# -- what the pipeline stores for an object of the upload route ------------------


def test_an_uploaded_object_has_no_metadata_the_table_cannot_store(site, tmp_path, monkeypatch):
    """The upload route names the file in the object's metadata. The table has
    no such column, and a key without a column made the write of the row fail:
    an object sent through the server was never indexed."""
    from umrs.server import sql

    (tmp_path / "a.txt").write_text("one")
    assert site.umrs("data", "upload", tmp_path / "a.txt", ALIAS).code == 0
    written = site.gateway.store.metadata[(BUCKET, "a.txt")]
    assert written == {"filename": "a.txt"}

    rows = []
    monkeypatch.setattr(
        sql, "store_one_embedding_in_db", lambda _db, **row: rows.append(row["metadata"])
    )
    data_base = sql.DataBase(None, "db", "alice")
    for columns in ({"author": "text"}, {"filename": "text"}):
        data_base.add_table("words", columns)
        sql.store_embeddings_in_db(
            data_base,
            [[0.0]],
            "words",
            BUCKET,
            ["a.txt"],
            [None],
            "image",
            ["sum"],
            "m",
            metadata_list=[{**written, "mine": "x"}],
        )
    # A column of that name is filled, and a key of the user still fails.
    assert rows == [{"mine": "x"}, {"filename": "a.txt", "mine": "x"}]
