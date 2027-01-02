"""KNN on the client side: the refused ``umrs knn``, the query object that
``umrs.client.knn`` puts up for ``bench_knn``, and the control request
(port of upstream 487e3efb / e04b3d4e / bd0e6bc1; plan U1 A6).

``umrs knn`` needs the query image in the object store and the server has no
operation that takes one, so the command is refused
(``test_client_no_store_access.py`` runs it through ``main()``).
"""

from __future__ import annotations

import argparse
import json

import pytest
from umrs.client import knn
from umrs.client.control_api import UMRSControlAPI

client_umrs = pytest.importorskip("client_umrs")

BUCKET = "alice.xp.images"


class _S3:
    def __init__(self):
        self.uploads = []
        self.deleted = []

    def upload_file(self, path, bucket, key, **_kwargs):
        self.uploads.append((path, bucket, key))

    def delete_object(self, Bucket, Key):  # noqa: N803 — boto3 signature
        self.deleted.append((Bucket, Key))


class _MQ:
    def __init__(self, reply):
        self.reply = reply

    def request_knn(self, *_args, **_kwargs):
        if isinstance(self.reply, BaseException):
            raise self.reply
        return self.reply


@pytest.fixture
def image(tmp_path):
    path = tmp_path / "q.png"
    path.write_bytes(b"png")
    return path


# --- replies that are not a JSON object ------------------------------------------------


@pytest.mark.parametrize(
    ("reply", "message"),
    [("SERVER_OVERLOADED", "Server overloaded"),
     ("UNAUTHORIZED:KNN", "Authorization denied for KNN"),
     ("CMD_ERROR", "Unexpected server reply for KNN"),
     (TimeoutError("Timeout waiting for KNN reply"), "Timeout waiting for KNN reply"),
     (None, "No reply")],
)
def test_non_json_replies_are_clear_errors(reply, message):
    """Review U1: a timeout surfaced as 'the JSON object must be str ... not
    NoneType' and SERVER_OVERLOADED as 'Expecting value: line 1 column 1'."""
    try:
        shown = json.dumps(UMRSControlAPI(_MQ(reply), "alice").knn(2, "q.png", BUCKET))
    except Exception as exc:  # noqa: BLE001 — either way the caller gets the text
        shown = str(exc)
    assert message in shown


# --- the query object -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("subdir", "folder"), [("pets", "pets/.umrs-knn/"), (None, ".umrs-knn/")]
)
def test_the_query_never_overwrites_an_object_of_the_bucket(image, subdir, folder):
    """Review U1: the query went up under its basename, and so replaced the
    bucket's own (maybe a collaborator's) object of that name."""
    s3 = _S3()
    keys = []
    for _query in range(2):
        with knn.uploaded_query(s3, BUCKET, str(image), subdir) as key:
            keys.append(key)
    assert s3.uploads == [(str(image), BUCKET, key) for key in keys]
    assert s3.deleted == [(BUCKET, key) for key in keys]  # removed after the reply
    assert len(set(keys)) == 2  # one fresh key per query
    assert {key.rsplit("/", 1)[0] + "/" for key in keys} == {folder}


def test_the_query_object_is_removed_after_an_error(image):
    s3 = _S3()
    with pytest.raises(RuntimeError), knn.uploaded_query(s3, BUCKET, str(image), None) as key:
        raise RuntimeError("no")
    assert s3.deleted == [(BUCKET, key)]


def test_the_reserved_query_dir_matches_the_server():
    from umrs.server.knn_worker import QUERY_UPLOAD_DIR

    assert knn.QUERY_UPLOAD_DIR == QUERY_UPLOAD_DIR


# --- the command -----------------------------------------------------------------------


def test_knn_parser_and_dispatch():
    parser = argparse.ArgumentParser()
    client_umrs._add_knn_parser(parser.add_subparsers(dest="action"))
    args = parser.parse_args(["knn", "5", "q.png", "images/pets"])
    assert (args.n, args.image_path, args.bucket_alias, args.username) == (5, "q.png",
                                                                           "images/pets", None)
    assert client_umrs._ACTION_HANDLERS["knn"] is client_umrs._action_knn
