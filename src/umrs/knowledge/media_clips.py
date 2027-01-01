"""Cut a recording into short clips for the media encoder (ADR-083 amendment
2027-01-02).

An encoder reads about a minute of video or five minutes of sound at once, and
a search result must name the moment it found. So a recording is cut into
clips of :data:`CLIP_SECONDS`; one with more than :data:`MAX_CLIPS` of them
gets longer clips, and past :data:`MAX_CLIP_SECONDS` its rest is left out and
reported. Video clips are two frames a second, at most 640 pixels wide,
without sound; sound clips are 16 kHz mono MP3.

ffmpeg reads uploaded bytes, so :func:`cut` runs only where the document
parser may: in the ``umrs-docmodels`` service or the ``embedding-job``
sandbox (:func:`cut_isolated`), never in the server process. It opens the one
local file it wrote, with a closed list of containers (no playlist format,
which could name other files) and the ``file`` protocol alone.
"""

from __future__ import annotations

import base64
import json
import math
import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CLIP_SECONDS = 30
MAX_CLIPS = 60
MAX_CLIP_SECONDS = 300
MAX_SOURCE_BYTES = 64 * 1024 * 1024
PROBE_TIMEOUT_S = 30.0
CUT_TIMEOUT_S = 180.0
# What the caller allows the docmodels service: the work above plus its queue
# wait (30 s) and room to spare. A request that overran it would make the
# service restart (docmodels_server, "Deadlines").
SERVICE_BUDGET_S = 270.0
#: ffmpeg demuxer names; "mov" covers MP4, M4A and QuickTime.
_CONTAINERS = "mov,matroska,webm,avi,flv,mpeg,mpegts,wav,mp3,flac,ogg,aac,aiff,au"
_INPUT = ["-protocol_whitelist", "file", "-format_whitelist", _CONTAINERS, "-i"]
_STREAM = {"audio": "a:0", "video": "v:0"}
_MIME = {"audio": "audio/mpeg", "video": "video/mp4"}
_SUFFIX = {"audio": "mp3", "video": "mp4"}


class ClipError(RuntimeError):
    """No clips were made. ``permanent``: this content never gives any."""

    def __init__(self, message: str, *, permanent: bool = False) -> None:
        super().__init__(message)
        self.permanent = permanent


@dataclass(frozen=True)
class Clip:
    t_start: float
    t_end: float
    mime: str
    content: bytes


@dataclass(frozen=True)
class Clips:
    duration: float
    clips: tuple[Clip, ...]

    @property
    def covered(self) -> float:
        return self.clips[-1].t_end if self.clips else 0.0


def clip_seconds(duration: float) -> int:
    """The clip length that covers ``duration`` in at most MAX_CLIPS clips."""
    return min(max(CLIP_SECONDS, math.ceil(duration / MAX_CLIPS)), MAX_CLIP_SECONDS)


def _run(argv: list[str], timeout: float) -> bytes:
    try:
        done = subprocess.run(
            argv,
            check=False,
            capture_output=True,
            timeout=timeout,
            stdin=subprocess.DEVNULL,
            env={"PATH": os.environ.get("PATH", os.defpath)},  # no service token
        )
    except FileNotFoundError as exc:
        raise ClipError(f"{argv[0]} is not installed here") from exc
    except subprocess.TimeoutExpired as exc:
        raise ClipError(f"{argv[0]} ran over {timeout:.0f}s") from exc
    if done.returncode != 0:
        lines = done.stderr.decode("utf-8", "replace").strip().splitlines() or [""]
        raise ClipError(f"not a readable recording: {lines[-1][-200:]}", permanent=True)
    return done.stdout


def _duration(source: Path, modality: str) -> float:
    """The recording's length; refused when it has no stream of ``modality``."""
    argv = ["ffprobe", "-v", "error", "-select_streams", _STREAM[modality]]
    argv += ["-show_entries", "stream=codec_type:format=duration", "-of", "json"]
    found = json.loads(_run([*argv, *_INPUT, str(source)], PROBE_TIMEOUT_S) or b"{}")
    if not found.get("streams"):
        raise ClipError(f"the recording has no {modality} stream", permanent=True)
    try:
        duration = float(found["format"]["duration"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ClipError("the recording names no duration", permanent=True) from exc
    if not (math.isfinite(duration) and duration > 0):
        raise ClipError("the recording names no duration", permanent=True)
    return duration


def _encode_args(modality: str, seconds: int) -> list[str]:
    if modality == "audio":
        return ["-vn", "-ac", "1", "-ar", "16000", "-c:a", "libmp3lame", "-b:a", "48k"]
    cuts = f"expr:gte(t,n_forced*{seconds})"
    size = "fps=2,scale=w='trunc(min(640,iw)/2)*2':h=-2"
    return ["-an", "-vf", size, "-c:v", "libx264", "-preset", "veryfast",
            "-pix_fmt", "yuv420p", "-force_key_frames", cuts]  # fmt: skip


def cut(data: bytes, modality: str) -> Clips:
    """The clips of one recording (``audio`` or ``video``)."""
    if modality not in _STREAM:
        raise ClipError(f"cannot cut {modality!r}", permanent=True)
    if len(data) > MAX_SOURCE_BYTES:
        raise ClipError(f"recording over {MAX_SOURCE_BYTES} bytes", permanent=True)
    with tempfile.TemporaryDirectory(prefix="umrs-clips-") as folder:
        source = Path(folder, "source")
        source.write_bytes(data)
        duration = _duration(source, modality)
        seconds = clip_seconds(duration)
        covered = min(duration, seconds * MAX_CLIPS)
        target = Path(folder, f"clip-%03d.{_SUFFIX[modality]}")
        _run(
            ["ffmpeg", "-v", "error", "-nostdin", *_INPUT, str(source), "-t", str(covered),
             "-map", f"0:{_STREAM[modality]}", "-map_metadata", "-1", "-sn", "-dn",
             *_encode_args(modality, seconds), "-f", "segment", "-segment_time", str(seconds),
             "-reset_timestamps", "1", str(target)],
            CUT_TIMEOUT_S,
        )  # fmt: skip
        files = sorted(Path(folder).glob("clip-*"))[:MAX_CLIPS]
        clips = tuple(
            Clip(
                float(i * seconds),
                min(float((i + 1) * seconds), covered),
                _MIME[modality],
                path.read_bytes(),
            )
            for i, path in enumerate(files)
            if i * seconds < covered
        )
    if not clips:
        raise ClipError("no clip could be cut", permanent=True)
    return Clips(duration, clips)


# ── the JSON both isolated lanes speak ──────────────────────────────────────


def request_body(data: bytes, modality: str) -> dict[str, Any]:
    return {"modality": modality, "data_b64": base64.b64encode(data).decode("ascii")}


def answer(body: dict[str, Any]) -> dict[str, Any]:
    """:func:`cut` of one request body. A permanent refusal is an answer, not
    an error of the service."""
    data = base64.b64decode(str(body.get("data_b64") or ""), validate=True)
    try:
        made = cut(data, str(body.get("modality") or ""))
    except ClipError as exc:
        if not exc.permanent:
            raise
        return {"refused": str(exc)}
    return {
        "duration": made.duration,
        "clips": [
            {
                "t_start": clip.t_start,
                "t_end": clip.t_end,
                "mime": clip.mime,
                "data_b64": base64.b64encode(clip.content).decode("ascii"),
            }
            for clip in made.clips
        ],
    }


def from_reply(reply: dict[str, Any]) -> Clips:
    if "refused" in reply:
        raise ClipError(str(reply["refused"]), permanent=True)
    try:
        clips = tuple(
            Clip(
                float(row["t_start"]),
                float(row["t_end"]),
                str(row["mime"]),
                base64.b64decode(row["data_b64"], validate=True),
            )
            for row in reply["clips"]
        )
        return Clips(float(reply["duration"]), clips)
    except (KeyError, TypeError, ValueError) as exc:
        raise ClipError("malformed clip reply") from exc


def cut_isolated(data: bytes, modality: str) -> Clips:
    """:func:`cut` in the site's isolated lane: the docmodels service when one
    is configured, else the sandbox. Refused by name without either."""
    from . import docmodels_client, ingest_models
    from .embed_sandbox import run_worker, worker_sandbox_config

    body = request_body(data, modality)
    if ingest_models.configured_docmodels_url():
        try:
            return from_reply(docmodels_client.clips(body, SERVICE_BUDGET_S))
        except docmodels_client.DocmodelsUnavailable as exc:
            raise ClipError(
                f"clip service unavailable: {exc.reason}",
                permanent=exc.reason == "too_large",
            ) from exc
    config = worker_sandbox_config()
    if config is None:
        raise ClipError(
            f"no isolated lane to cut {modality}: configure the docmodels service "
            "(UMRS_KNOWLEDGE_DOCMODELS_URL) or UMRS_EMBEDDING_SANDBOX=podman"
        )
    request = {"op": "clips", **body}
    return from_reply(
        run_worker(config, request, module="umrs.knowledge.ingest_worker")
    )
