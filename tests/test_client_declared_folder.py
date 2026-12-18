"""A declared S3 folder is matched against the bucket of the run."""

from __future__ import annotations

import pytest
from umrs.client.errors import UMRSError
from umrs.client.session import Session


def _session_for_declaration(declaration, uploads, checks):
    client = Session.__new__(Session)
    client._definition = lambda _name: {
        "steps": [{"stage_inputs": {"prefixes": [declaration]}}]
    }

    def send(bucket, files, _tell, _digests=None):
        uploads.extend((bucket, key.rpartition("/")[0] + "/") for key in files)
        return []

    client._send = send
    client._check_prefixes = lambda bucket, prefixes, _sent: checks.append(
        (bucket, prefixes)
    )
    return client


def test_run_accepts_a_same_bucket_s3_declaration(tmp_path) -> None:
    source = tmp_path / "a.txt"
    source.write_text("text", encoding="utf-8")
    uploads, checks = [], []
    client = _session_for_declaration("s3://run-bucket/images/", uploads, checks)

    client._send_inputs("workflow", source, {"bucket": "run-bucket"}, lambda _message: None)

    assert uploads == [("run-bucket", "images/")]
    assert checks == [("run-bucket", ("images/",))]


def test_run_uploads_a_one_shot_input_iterable(tmp_path) -> None:
    source = tmp_path / "a.txt"
    source.write_text("text", encoding="utf-8")
    uploads, checks = [], []
    client = _session_for_declaration("s3://run-bucket/images/", uploads, checks)
    data = (path for path in [source])

    client._send_inputs("workflow", data, {"bucket": "run-bucket"}, lambda _message: None)

    assert uploads == [("run-bucket", "images/")]
    assert checks == [("run-bucket", ("images/",))]


def test_run_accepts_a_same_bucket_s3_destination(tmp_path) -> None:
    source = tmp_path / "a.txt"
    source.write_text("text", encoding="utf-8")
    uploads, checks = [], []
    client = _session_for_declaration("s3://run-bucket/images/", uploads, checks)

    client._send_inputs(
        "workflow",
        {"s3://run-bucket/images/": source},
        {"bucket": "run-bucket"},
        lambda _message: None,
    )

    assert uploads == [("run-bucket", "images/")]
    assert checks == [("run-bucket", ("images/",))]


def test_run_refuses_a_foreign_bucket_s3_declaration_before_upload(tmp_path) -> None:
    source = tmp_path / "a.txt"
    source.write_text("text", encoding="utf-8")
    uploads, checks = [], []
    client = _session_for_declaration("s3://other-bucket/images/", uploads, checks)

    with pytest.raises(UMRSError) as refused:
        client._send_inputs(
            "workflow", {"images/": source}, {"bucket": "run-bucket"}, lambda _message: None
        )

    assert refused.value.code == "destination_unknown"
    assert uploads == []
    assert checks == []


def test_an_undeclared_input_keeps_the_present_message(tmp_path) -> None:
    source = tmp_path / "a.txt"
    source.write_text("text", encoding="utf-8")
    uploads, checks = [], []
    client = _session_for_declaration("images/", uploads, checks)

    with pytest.raises(UMRSError) as refused:
        client._send_inputs(
            "workflow", {"other/": source}, {"bucket": "run-bucket"}, lambda _message: None
        )

    assert refused.value.code == "destination_unknown"
    assert refused.value.message == (
        "The workflow has no input 'other/'. It declares: images/"
    )
    assert uploads == []
    assert checks == []
