"""Contract tests for the server-side sandboxed media-probe adapter."""

from __future__ import annotations

import base64
import io
import json
from types import SimpleNamespace
from typing import Any

import pytest
from umrs.data_catalog import media_probe as mp
from umrs.knowledge import embed_sandbox as es
from umrs.knowledge import media_probe_worker as mpw


class _FakeS3:
    def __init__(self, content: bytes) -> None:
        self.content = content
        self.ranges: list[str] = []

    def head_object(self, *, Bucket: str, Key: str) -> dict[str, int]:
        assert (Bucket, Key) == ("bucket", "clip.mp4")
        return {"ContentLength": len(self.content)}

    def get_object(self, *, Bucket: str, Key: str, Range: str | None = None) -> dict[str, Any]:
        assert (Bucket, Key) == ("bucket", "clip.mp4")
        if Range is None:
            pytest.fail("media probe attempted an unbounded get_object")
        self.ranges.append(Range)
        start, end = (int(part) for part in Range.removeprefix("bytes=").split("-"))
        return {"Body": io.BytesIO(self.content[start : end + 1])}


def _valid_reply(size: int) -> dict[str, Any]:
    return {
        "duration_us": 2_500_000,
        "frame_rate": 30000 / 1001,
        "time_base": "1/30000",
        "size_bytes": size,
        "mime_type": "video/mp4",
        "probe_version": mp.MEDIA_PROBE_VERSION,
    }


def _configure_sandbox(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(es.SANDBOX_ENV, "podman")
    monkeypatch.setenv(es.IMAGE_ENV, "umrs-step:test")


def _range_size(value: str) -> int:
    start, end = value.removeprefix("bytes=").split("-")
    return int(end) - int(start) + 1


def _assert_bounded_payload(ranges, content: bytes, head: bytes, tail_offset: int) -> None:
    assert all(0 < item["length"] <= mp.MAX_RANGE_BYTES for item in ranges)
    assert all(
        len(base64.b64decode(item["data_b64"])) == item["length"] for item in ranges
    )
    assert tuple(base64.b64decode(item["data_b64"]) for item in ranges) == (
        head,
        content[tail_offset:],
    )


def _assert_worker_call(calls, content: bytes, head: bytes, tail_offset: int) -> None:
    assert len(calls) == 1
    argv, request, _timeout = calls[0]
    assert argv[-3:] == ["python", "-m", "umrs.knowledge.media_probe_worker"]
    assert (request["op"], request["size_bytes"]) == ("probe", len(content))
    ranges = request["ranges"]
    assert len(ranges) == 2
    assert [item["offset"] for item in ranges] == [0, tail_offset]
    _assert_bounded_payload(ranges, content, head, tail_offset)


def _probe_with_reply(monkeypatch: pytest.MonkeyPatch, reply: Any) -> mp.MediaProbeResult:
    _configure_sandbox(monkeypatch)
    monkeypatch.setattr(es, "run_worker", lambda *_args, **_kwargs: reply)
    return mp.probe_video(
        _FakeS3(b"head"),
        "bucket",
        "clip.mp4",
        sampled_content=b"head",
        total_size=4,
        mime_type="video/mp4",
    )


def test_probe_uses_bounded_ranges_and_sandbox_worker(monkeypatch):
    head = b"\x00\x00\x00\x18ftypisom" + bytes(48)
    content = head + bytes(2 * mp.MAX_RANGE_BYTES)
    client = _FakeS3(content)
    calls = []
    _configure_sandbox(monkeypatch)

    def fake_runner(argv, *, input_text, timeout):
        calls.append((argv, json.loads(input_text), timeout))
        return SimpleNamespace(
            returncode=0,
            stdout=json.dumps(_valid_reply(len(content))),
            stderr="",
        )

    def in_process_ffprobe(*_args, **_kwargs):
        pytest.fail("media probe invoked ffprobe in the server process")

    monkeypatch.setattr(mpw, "_ffprobe", in_process_ffprobe)
    result = mp.probe_video(
        client,
        "bucket",
        "clip.mp4",
        sampled_content=head,
        total_size=len(content),
        mime_type="video/mp4",
        runner=fake_runner,
    )

    tail_offset = len(content) - mp.MAX_RANGE_BYTES
    assert client.ranges == [f"bytes={tail_offset}-{len(content) - 1}"]
    _assert_worker_call(calls, content, head, tail_offset)
    assert all(_range_size(value) <= mp.MAX_RANGE_BYTES for value in client.ranges)
    assert (result.facets, result.extractor) == (
        _valid_reply(len(content)),
        mp.MEDIA_PROBE_VERSION,
    )


def test_missing_sandbox_is_named_unavailable(monkeypatch):
    monkeypatch.delenv(es.SANDBOX_ENV, raising=False)
    monkeypatch.setattr(
        es,
        "run_worker",
        lambda *_args, **_kwargs: pytest.fail("worker ran without sandbox configuration"),
    )

    with pytest.raises(mp.MediaProbeError, match="unavailable") as caught:
        mp.probe_video(None, "bucket", "clip.mp4", sampled_content=b"head", total_size=4)

    assert caught.value.state == "unavailable"


def test_sandbox_execution_failure_is_named_unavailable(monkeypatch):
    _configure_sandbox(monkeypatch)

    def failed_runner(_argv, *, input_text, timeout):
        return SimpleNamespace(returncode=1, stdout='{"error": "worker crashed"}', stderr="")

    with pytest.raises(mp.MediaProbeError, match="unavailable") as caught:
        mp.probe_video(
            _FakeS3(b"head"),
            "bucket",
            "clip.mp4",
            sampled_content=b"head",
            total_size=4,
            runner=failed_runner,
        )

    assert caught.value.state == "unavailable"


def test_nonzero_reply_shape_error_remains_unavailable(monkeypatch):
    _configure_sandbox(monkeypatch)

    def failed_runner(_argv, *, input_text, timeout):
        return SimpleNamespace(returncode=1, stdout="not-json", stderr="")

    with pytest.raises(mp.MediaProbeError, match="unavailable") as caught:
        mp.probe_video(
            _FakeS3(b"head"),
            "bucket",
            "clip.mp4",
            sampled_content=b"head",
            total_size=4,
            runner=failed_runner,
        )

    assert caught.value.state == "unavailable"


@pytest.mark.parametrize("stdout", ["not-json", "[]"])
def test_malformed_process_reply_is_named_malformed(monkeypatch, stdout):
    _configure_sandbox(monkeypatch)

    def fake_runner(_argv, *, input_text, timeout):
        return SimpleNamespace(returncode=0, stdout=stdout, stderr="")

    with pytest.raises(mp.MediaProbeError, match="malformed") as caught:
        mp.probe_video(
            _FakeS3(b"head"),
            "bucket",
            "clip.mp4",
            sampled_content=b"head",
            total_size=4,
            runner=fake_runner,
        )

    assert caught.value.state == "malformed"


@pytest.mark.parametrize("reply", [None, [], {}, {"facets": {}}])
def test_malformed_worker_replies_are_named_malformed(monkeypatch, reply):
    with pytest.raises(mp.MediaProbeError, match="malformed") as caught:
        _probe_with_reply(monkeypatch, reply)

    assert caught.value.state == "malformed"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("duration_us", -1),
        ("duration_us", float("nan")),
        ("duration_us", float("inf")),
        ("frame_rate", -0.1),
        ("frame_rate", float("nan")),
        ("frame_rate", float("inf")),
        ("size_bytes", 5),
        ("time_base", "0/0"),
    ],
)
def test_invalid_worker_fields_are_named_malformed(monkeypatch, field, value):
    reply = _valid_reply(4)
    reply[field] = value

    with pytest.raises(mp.MediaProbeError, match="malformed") as caught:
        _probe_with_reply(monkeypatch, reply)

    assert caught.value.state == "malformed"


def test_missing_time_base_is_named_malformed(monkeypatch):
    reply = _valid_reply(4)
    del reply["time_base"]

    with pytest.raises(mp.MediaProbeError, match="missing time_base") as caught:
        _probe_with_reply(monkeypatch, reply)

    assert caught.value.state == "malformed"
