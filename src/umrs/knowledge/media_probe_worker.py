"""Bounded, header-only video probing inside the embedding-job sandbox.

The server supplies at most two base64 byte ranges and the object's declared
size.  This worker reconstructs one sparse file in its private temporary
directory, invokes the image's pinned ``ffprobe`` on that file only, and
returns timing metadata for the first video stream.  It never opens an
object-store connection, accepts a caller path, or decodes video frames.

One JSON request on stdin produces one JSON reply on stdout::

    {"op": "probe", "size_bytes": 4096, "mime_type": "video/mp4",
     "ranges": [{"offset": 0, "length": 16, "data_b64": "..."}]}
    -> {"duration_us": 2500000, "frame_rate": 25.0,
        "time_base": "1/1000", "size_bytes": 4096,
        "mime_type": "video/mp4", "probe_version": "ffprobe-header-v1"}

Every failure is returned as ``{"error": "<message>"}`` with exit status 1.
Only the Python standard library is imported so the step image needs no
object-store or catalog packages.
"""

from __future__ import annotations

import base64
import binascii
import json
import math
import subprocess
import sys
import tempfile
from fractions import Fraction
from itertools import pairwise
from pathlib import Path
from typing import Any

MEDIA_PROBE_VERSION = "ffprobe-header-v1"
MAX_RANGE_BYTES = 1024 * 1024
FFPROBE_TIMEOUT_SECONDS = 30
_MAX_RANGES = 2
_MAX_ENCODED_RANGE_BYTES = 4 * ((MAX_RANGE_BYTES + 2) // 3)
_MAX_REQUEST_CHARS = 2 * _MAX_ENCODED_RANGE_BYTES + 64 * 1024


def _nonnegative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"invalid {name}")
    return value


def _request_range(item: Any, size: int) -> tuple[int, bytes]:
    if not isinstance(item, dict):
        raise TypeError("invalid probe range")
    offset = _nonnegative_int(item.get("offset"), "probe range offset")
    length = _nonnegative_int(item.get("length"), "probe range length")
    if length > MAX_RANGE_BYTES:
        raise ValueError("probe range exceeds the bounded input limit")
    if length < 1 or offset + length > size:
        raise ValueError("probe range lies outside the declared object")
    encoded = item.get("data_b64")
    encoded_limit = 4 * ((length + 2) // 3)
    if not isinstance(encoded, str) or len(encoded) > encoded_limit:
        raise ValueError("invalid probe range encoding")
    try:
        data = base64.b64decode(encoded.encode("ascii"), validate=True)
    except (UnicodeEncodeError, binascii.Error, ValueError):
        raise ValueError("invalid probe range encoding") from None
    if len(data) != length:
        raise ValueError("probe range length does not match its data")
    return offset, data


def _bounded_request(request: Any) -> tuple[int, list[tuple[int, bytes]], str | None]:
    """Validate and decode the complete request before creating a file."""
    if not isinstance(request, dict) or request.get("op") != "probe":
        raise ValueError("unsupported media worker operation")
    size = _nonnegative_int(request.get("size_bytes"), "size_bytes")
    ranges = _request_ranges(request.get("ranges"), size)
    mime_type = request.get("mime_type")
    if mime_type is not None and not isinstance(mime_type, str):
        raise ValueError("invalid mime_type")
    return size, ranges, mime_type.strip() if mime_type else None


def _request_ranges(raw_ranges: Any, size: int) -> list[tuple[int, bytes]]:
    if not isinstance(raw_ranges, list) or not 1 <= len(raw_ranges) <= _MAX_RANGES:
        raise ValueError("media probe requires one or two bounded ranges")
    ranges = sorted(
        (_request_range(item, size) for item in raw_ranges),
        key=lambda item: item[0],
    )
    for previous, current in pairwise(ranges):
        if previous[0] + len(previous[1]) > current[0]:
            raise ValueError("probe ranges overlap")
    return ranges


def _probe_file(size: int, ranges: list[tuple[int, bytes]]) -> dict[str, Any]:
    """Reconstruct the declared ranges in one private sparse local file."""
    with tempfile.TemporaryDirectory(prefix="umrs-media-probe-") as directory:
        path = Path(directory) / "bounded-input.bin"
        with path.open("wb") as stream:
            for offset, data in ranges:
                stream.seek(offset)
                stream.write(data)
            stream.truncate(size)
        return _ffprobe(path)


def _ffprobe(path: Path) -> dict[str, Any]:
    """Read metadata only; ``path`` is always the worker-created file."""
    argv = [
        "ffprobe",
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-show_entries",
        "format=duration,format_name:stream=codec_type,avg_frame_rate,r_frame_rate,time_base",
        "-of",
        "json",
        str(path),
    ]
    done = subprocess.run(
        argv,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=FFPROBE_TIMEOUT_SECONDS,
        check=False,
    )
    if done.returncode != 0:
        stderr = (
            done.stderr if isinstance(done.stderr, bytes) else str(done.stderr or "")
        )
        detail = (
            stderr.decode("utf-8", "replace") if isinstance(stderr, bytes) else stderr
        )
        raise ValueError(f"ffprobe failed: {detail[-240:]}")
    try:
        payload = json.loads(done.stdout)
    except (TypeError, ValueError) as exc:
        raise ValueError("ffprobe returned malformed JSON") from exc
    if not isinstance(payload, dict):
        raise TypeError("ffprobe returned a non-object")
    return payload


def _video_stream(streams: Any) -> dict[str, Any]:
    if not isinstance(streams, list):
        raise TypeError("ffprobe omitted streams")
    for stream in streams:
        if isinstance(stream, dict) and stream.get("codec_type") == "video":
            return stream
    raise ValueError("ffprobe found no video stream")


def _usable_probe_value(value: Any) -> bool:
    return value is not None and str(value).strip().upper() not in {"", "N/A", "0/0"}


def _duration_us(value: Any) -> int:
    if not _usable_probe_value(value):
        raise ValueError("ffprobe omitted format duration")
    try:
        duration = Fraction(str(value).strip())
    except (ValueError, TypeError, ZeroDivisionError) as exc:
        raise ValueError("invalid format duration") from exc
    if duration < 0:
        raise ValueError("invalid format duration")
    return int(duration * 1_000_000)


def _frame_rate(video: dict[str, Any]) -> float:
    value = video.get("avg_frame_rate")
    if not _usable_probe_value(value):
        value = video.get("r_frame_rate")
    if not _usable_probe_value(value):
        raise ValueError("ffprobe omitted video frame rate")
    try:
        rate = float(Fraction(str(value).strip()))
    except (ValueError, TypeError, ZeroDivisionError, OverflowError) as exc:
        raise ValueError("invalid frame_rate") from exc
    if not math.isfinite(rate) or rate < 0:
        raise ValueError("invalid frame_rate")
    return rate


def _time_base(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("missing time_base")
    try:
        parsed = Fraction(value.strip())
    except (ValueError, ZeroDivisionError):
        raise ValueError("invalid time_base") from None
    if parsed <= 0:
        raise ValueError("invalid time_base")
    return value.strip()


def _mime_for_format(format_name: Any) -> str:
    name = str(format_name or "").lower()
    # FFmpeg reports this same demuxer list for both containers; without a
    # caller-supplied MIME there is no basis for choosing either video type.
    if "matroska" in name and "webm" in name:
        return "application/octet-stream"
    if "matroska" in name:
        return "video/x-matroska"
    if "webm" in name:
        return "video/webm"
    # This shared demuxer list also describes QuickTime, 3GP, 3G2 and MJ2;
    # it does not identify which of those containers supplied the bytes.
    if {"mov", "mp4"} <= set(name.split(",")):
        return "application/octet-stream"
    if "mp4" in name or "mov" in name:
        return "video/mp4"
    return "application/octet-stream"


def _resolved_mime(requested: str | None, format_name: Any) -> str:
    if requested and requested != "application/octet-stream":
        return requested
    return _mime_for_format(format_name)


def _worker_facets(
    payload: dict[str, Any], size: int, mime_type: str | None
) -> dict[str, Any]:
    video = _video_stream(payload.get("streams"))
    format_info = payload.get("format")
    if not isinstance(format_info, dict):
        raise TypeError("ffprobe omitted format")
    return {
        "duration_us": _duration_us(format_info.get("duration")),
        "frame_rate": _frame_rate(video),
        "time_base": _time_base(video.get("time_base")),
        "size_bytes": size,
        "mime_type": _resolved_mime(mime_type, format_info.get("format_name")),
        "probe_version": MEDIA_PROBE_VERSION,
    }


def _load_request() -> Any:
    raw = sys.stdin.read(_MAX_REQUEST_CHARS + 1)
    if len(raw) > _MAX_REQUEST_CHARS:
        raise ValueError("media probe request exceeds the bounded input limit")
    return json.loads(raw)


def handle(request: Any) -> dict[str, Any]:
    """Process one validated request (the media worker's only operation)."""
    size, ranges, mime_type = _bounded_request(request)
    return _worker_facets(_probe_file(size, ranges), size, mime_type)


def main() -> int:
    """JSON stdin/stdout entry point used by the existing sandbox runner."""
    try:
        reply = handle(_load_request())
    except Exception as exc:  # noqa: BLE001 - the reply names every failure
        json.dump({"error": f"{type(exc).__name__}: {exc}"}, sys.stdout)
        return 1
    json.dump(reply, sys.stdout)
    return 0


if __name__ == "__main__":
    sys.exit(main())
