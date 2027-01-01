"""Hermetic contract tests for the bounded header-only ffprobe worker."""

from __future__ import annotations

import base64
import io
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from umrs.knowledge import media_probe_worker as mpw


def _range(offset: int, data: bytes, *, length: int | None = None) -> dict[str, Any]:
    return {
        "offset": offset,
        "length": len(data) if length is None else length,
        "data_b64": base64.b64encode(data).decode("ascii"),
    }


def _request(
    ranges: list[dict[str, Any]] | None = None,
    *,
    size: int = 4,
    mime_type: str | None = "video/mp4",
) -> dict[str, Any]:
    return {
        "op": "probe",
        "size_bytes": size,
        "mime_type": mime_type,
        "ranges": [_range(0, b"head")] if ranges is None else ranges,
    }


def _ffprobe_reply() -> dict[str, Any]:
    return {
        "format": {
            "format_name": "mov,mp4,m4a,3gp,3g2,mj2",
            "duration": "2.5",
        },
        "streams": [
            {"codec_type": "audio", "avg_frame_rate": "0/0", "time_base": "1/48000"},
            {
                "codec_type": "video",
                "duration": "99",
                "avg_frame_rate": "30000/1001",
                "r_frame_rate": "30000/1001",
                "time_base": "1/30000",
            },
        ],
    }


def _completed(reply: dict[str, Any]) -> SimpleNamespace:
    return SimpleNamespace(returncode=0, stdout=json.dumps(reply).encode(), stderr=b"")


def _run_main(
    monkeypatch: pytest.MonkeyPatch,
    request: dict[str, Any],
    completed: SimpleNamespace | None = None,
) -> tuple[int, dict[str, Any]]:
    output = io.StringIO()
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(request)))
    monkeypatch.setattr("sys.stdout", output)

    def fake_run(*_args: Any, **_kwargs: Any) -> SimpleNamespace:
        if completed is None:
            pytest.fail("ffprobe ran for an invalid bounded request")
        return completed

    monkeypatch.setattr(mpw.subprocess, "run", fake_run)
    status = mpw.main()
    return status, json.loads(output.getvalue())


def test_probe_worker_returns_normalized_header_facets(monkeypatch):
    head = b"\x00\x00\x00\x18ftypisom" + b"HEAD"
    tail = b"TAIL-moov" + bytes(range(16))
    total_size = 4096
    tail_offset = total_size - len(tail)
    request = _request(
        [_range(0, head), _range(tail_offset, tail)],
        size=total_size,
    )
    output = io.StringIO()
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(request)))
    monkeypatch.setattr("sys.stdout", output)
    calls = []

    def fake_run(argv, **kwargs):
        path = Path(argv[-1])
        reconstructed = path.read_bytes()
        assert path.stat().st_size == total_size
        assert reconstructed[: len(head)] == head
        assert reconstructed[tail_offset:] == tail
        assert reconstructed[len(head) : tail_offset] == bytes(tail_offset - len(head))
        calls.append((argv, kwargs, path))
        return _completed(_ffprobe_reply())

    monkeypatch.setattr(mpw.subprocess, "run", fake_run)

    assert mpw.main() == 0
    facets = json.loads(output.getvalue())
    assert facets == {
        "duration_us": 2_500_000,
        "frame_rate": pytest.approx(30000 / 1001),
        "time_base": "1/30000",
        "size_bytes": total_size,
        "mime_type": "video/mp4",
        "probe_version": "ffprobe-header-v1",
    }

    assert len(calls) == 1
    argv, kwargs, temporary_path = calls[0]
    assert argv[:-1] == [
        "ffprobe",
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-show_entries",
        "format=duration,format_name:stream=codec_type,avg_frame_rate,r_frame_rate,time_base",
        "-of",
        "json",
    ]
    assert argv[-1] == str(temporary_path)
    assert kwargs == {
        "stdin": subprocess.DEVNULL,
        "capture_output": True,
        "timeout": mpw.FFPROBE_TIMEOUT_SECONDS,
        "check": False,
    }
    assert (temporary_path.exists(), temporary_path.parent.exists()) == (False, False)


@pytest.mark.parametrize(
    ("requested_mime", "expected_mime"),
    [
        (None, "application/octet-stream"),
        ("video/webm", "video/webm"),
        ("video/x-matroska", "video/x-matroska"),
    ],
)
def test_probe_worker_does_not_guess_ambiguous_matroska_webm_mime(
    monkeypatch, requested_mime, expected_mime
):
    ffprobe_reply = _ffprobe_reply()
    ffprobe_reply["format"]["format_name"] = "matroska,webm"

    status, facets = _run_main(
        monkeypatch, _request(mime_type=requested_mime), _completed(ffprobe_reply)
    )

    assert (status, facets["mime_type"]) == (0, expected_mime)


@pytest.mark.parametrize(
    ("requested_mime", "expected_mime"),
    [
        (None, "application/octet-stream"),
        ("application/octet-stream", "application/octet-stream"),
        ("video/quicktime", "video/quicktime"),
        ("video/3gpp", "video/3gpp"),
        ("video/3gpp2", "video/3gpp2"),
        ("video/mj2", "video/mj2"),
    ],
)
def test_probe_worker_does_not_guess_shared_mov_demuxer_mime(
    monkeypatch, requested_mime, expected_mime
):
    status, facets = _run_main(
        monkeypatch,
        _request(mime_type=requested_mime),
        _completed(_ffprobe_reply()),
    )

    assert (status, facets["mime_type"]) == (0, expected_mime)


@pytest.mark.parametrize(
    ("probe_request", "reason"),
    [
        (
            _request([dict(_range(0, b"head"), data_b64="!!!!")]),
            "invalid probe range encoding",
        ),
        (
            _request(
                [_range(0, b"0123456789abcdef"), _range(8, b"0123456789abcdef")],
                size=64,
            ),
            "probe ranges overlap",
        ),
        (
            _request([_range(8, b"0123456789abcdef")], size=16),
            "outside the declared object",
        ),
        (
            _request(
                [_range(0, b"x", length=mpw.MAX_RANGE_BYTES + 1)],
                size=2 * mpw.MAX_RANGE_BYTES,
            ),
            "bounded input limit",
        ),
    ],
    ids=["invalid-base64", "overlap", "out-of-object", "excessive-range-bytes"],
)
def test_probe_worker_rejects_unbounded_or_invalid_ranges(monkeypatch, probe_request, reason):
    status, reply = _run_main(monkeypatch, probe_request)

    assert status == 1
    assert set(reply) == {"error"}
    assert reply["error"].startswith("ValueError: ")
    assert reason in reply["error"]


@pytest.mark.parametrize(
    ("completed", "reason"),
    [
        (
            SimpleNamespace(returncode=0, stdout=b"{not-json", stderr=b""),
            "ffprobe returned malformed JSON",
        ),
        (
            SimpleNamespace(returncode=1, stdout=b"", stderr=b"invalid header"),
            "ffprobe failed: invalid header",
        ),
    ],
    ids=["malformed-ffprobe-json", "ffprobe-failure"],
)
def test_probe_worker_names_ffprobe_failures(monkeypatch, completed, reason):
    status, reply = _run_main(monkeypatch, _request(), completed)

    assert status == 1
    assert set(reply) == {"error"}
    assert reply["error"].startswith("ValueError: ")
    assert reason in reply["error"]


@pytest.mark.parametrize(
    ("reply", "reason"),
    [
        (
            {
                "format": {"format_name": "mov,mp4"},
                "streams": [
                    {"codec_type": "video", "avg_frame_rate": "25/1", "time_base": "1/1000"}
                ],
            },
            "omitted format duration",
        ),
        (
            {
                "format": {"duration": "2.5"},
                "streams": [
                    {
                        "codec_type": "video",
                        "avg_frame_rate": "0/0",
                        "r_frame_rate": "N/A",
                        "time_base": "1/1000",
                    }
                ],
            },
            "omitted video frame rate",
        ),
        (
            {
                "format": {"duration": "2.5"},
                "streams": [{"codec_type": "video", "avg_frame_rate": "25/1", "time_base": "0/0"}],
            },
            "invalid time_base",
        ),
    ],
    ids=["missing-duration", "missing-frame-rate", "invalid-time-base"],
)
def test_probe_worker_does_not_invent_missing_timing(monkeypatch, reply, reason):
    status, worker_reply = _run_main(monkeypatch, _request(), _completed(reply))

    assert status == 1
    assert set(worker_reply) == {"error"}
    assert reason in worker_reply["error"]


def test_probe_worker_bounds_the_json_request(monkeypatch):
    monkeypatch.setattr(mpw, "_MAX_REQUEST_CHARS", 32)
    output = io.StringIO()
    monkeypatch.setattr("sys.stdin", io.StringIO(" " * 33))
    monkeypatch.setattr("sys.stdout", output)

    assert mpw.main() == 1
    reply = json.loads(output.getvalue())
    assert set(reply) == {"error"}
    assert "bounded input limit" in reply["error"]
