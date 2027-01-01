"""Server-side bounded video probing through the embedding sandbox.

The caller supplies the head sample already read during ingestion.  This
adapter fetches at most one bounded tail, sends both ranges to the existing
media worker, and validates its normalized reply before returning facets for
catalog ingestion.  It never invokes a media parser in the server process.
"""

from __future__ import annotations

import base64
import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from umrs.knowledge import embed_sandbox, media_probe_worker

from .store import get_object_range

MEDIA_PROBE_VERSION = media_probe_worker.MEDIA_PROBE_VERSION
PROBE_VERSION = MEDIA_PROBE_VERSION
MEDIA_WORKER_MODULE = "umrs.knowledge.media_probe_worker"
WORKER_MODULE = MEDIA_WORKER_MODULE
MAX_RANGE_BYTES = media_probe_worker.MAX_RANGE_BYTES
HEADER_RANGE_BYTES = MAX_RANGE_BYTES


class MediaProbeError(ValueError):
    """A named media-probe failure: ``unavailable`` or ``malformed``."""

    def __init__(self, state: str, message: str) -> None:
        super().__init__(f"media probe {state}: {message}")
        self.state = state


@dataclass(frozen=True)
class MediaProbeResult:
    """Validated facets and their extractor name for catalog ingestion."""

    facets: dict[str, Any]

    @property
    def extractor(self) -> str:
        return str(self.facets["probe_version"])


def run_media_probe(request: dict[str, Any], *, runner: Any = None) -> dict[str, Any]:
    """Invoke the media worker without an in-process fallback."""
    try:
        config = embed_sandbox.worker_sandbox_config()
        if config is None:
            raise MediaProbeError(
                "unavailable", "UMRS_EMBEDDING_SANDBOX=podman is not configured"
            )
        return embed_sandbox.run_worker(
            config,
            request,
            module=MEDIA_WORKER_MODULE,
            runner=runner,
        )
    except embed_sandbox.EmbeddingSandboxError as exc:
        state = _sandbox_error_state(exc)
        raise MediaProbeError(state, str(exc)) from exc


def _sandbox_error_state(exc: embed_sandbox.EmbeddingSandboxError) -> str:
    """Keep reply-shape failures distinct from sandbox execution failures."""
    message = str(exc)
    if "sandbox exit=" in message and "sandbox exit=0:" not in message:
        return "unavailable"
    if ": unreadable reply;" in message or message.endswith(": not an object"):
        return "malformed"
    return "unavailable"


def probe_video(
    s3_client: Any,
    bucket: str,
    s3_key: str,
    *,
    sampled_content: bytes,
    total_size: int,
    mime_type: str | None = None,
    runner: Any = None,
) -> MediaProbeResult:
    """Return validated video-header facets using only bounded object ranges."""
    ranges = _header_ranges(s3_client, bucket, s3_key, sampled_content, total_size)
    reply = run_media_probe(
        {
            "op": "probe",
            "size_bytes": total_size,
            "mime_type": mime_type,
            "ranges": ranges,
        },
        runner=runner,
    )
    return MediaProbeResult(_facets_from_reply(reply, total_size))


def _header_ranges(
    s3_client: Any,
    bucket: str,
    s3_key: str,
    sampled_content: bytes,
    total_size: int,
) -> list[dict[str, Any]]:
    total_size = _object_size(total_size)
    head = bytes(sampled_content[: min(MAX_RANGE_BYTES, total_size)])
    ranges = [_range_payload(0, head)] if head else []
    if total_size <= len(head):
        return ranges

    tail_offset = max(len(head), total_size - MAX_RANGE_BYTES)
    tail_length = total_size - tail_offset
    tail, _ = get_object_range(
        s3_client,
        bucket,
        s3_key,
        offset=tail_offset,
        length=tail_length,
    )
    if len(tail) != tail_length or len(tail) > MAX_RANGE_BYTES:
        raise MediaProbeError("unavailable", "bounded tail read returned the wrong length")
    if tail:
        ranges.append(_range_payload(tail_offset, tail))
    if not ranges:
        raise MediaProbeError("malformed", "no bounded video-header data")
    return ranges


def _object_size(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise MediaProbeError("malformed", "invalid object size")
    return value


def _range_payload(offset: int, data: bytes) -> dict[str, Any]:
    if not data or len(data) > MAX_RANGE_BYTES:
        raise MediaProbeError("malformed", "invalid bounded probe range")
    return {
        "offset": offset,
        "length": len(data),
        "data_b64": base64.b64encode(data).decode("ascii"),
    }


def _facets_from_reply(reply: Any, total_size: int) -> dict[str, Any]:
    if not isinstance(reply, dict):
        raise MediaProbeError("malformed", "worker reply is not an object")
    size_bytes = _nonnegative_int(reply.get("size_bytes"), "size_bytes")
    if size_bytes != total_size:
        raise MediaProbeError("malformed", "worker size_bytes does not match the object size")
    return {
        "duration_us": _nonnegative_int(reply.get("duration_us"), "duration_us"),
        "frame_rate": _frame_rate(reply.get("frame_rate")),
        "time_base": _time_base(reply.get("time_base")),
        "size_bytes": size_bytes,
        "mime_type": _nonempty_string(reply.get("mime_type"), "mime_type"),
        "probe_version": _nonempty_string(reply.get("probe_version"), "probe_version"),
    }


def _nonnegative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise MediaProbeError("malformed", f"invalid {name}")
    return value


def _frame_rate(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MediaProbeError("malformed", "invalid frame_rate")
    try:
        rate = float(value)
    except (OverflowError, ValueError):
        raise MediaProbeError("malformed", "invalid frame_rate") from None
    if not math.isfinite(rate) or rate < 0:
        raise MediaProbeError("malformed", "invalid frame_rate")
    return rate


def _time_base(value: Any) -> str:
    text = _nonempty_string(value, "time_base")
    try:
        parsed = Fraction(text)
    except (ValueError, ZeroDivisionError):
        raise MediaProbeError("malformed", "invalid time_base") from None
    if parsed <= 0:
        raise MediaProbeError("malformed", "invalid time_base")
    return text


def _nonempty_string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise MediaProbeError("malformed", f"missing {name}")
    return value.strip()
