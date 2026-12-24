"""Unit tests for the browser-playable H.264 derivative step."""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
from pathlib import Path

import pytest
from umrs.pipeline_sdk.step import StepContext
from umrs.pipeline_sdk.templates import playback_derivative_step as module
from umrs.pipeline_sdk.templates.playback_derivative_step import (
    MAX_INPUT_BYTES,
    PlaybackDerivativeStep,
)


class _UnreadableBody:
    def read(self, *_args):
        raise AssertionError("an oversized object must not be read")


class _FakeS3:
    def __init__(self, objects):
        self.objects = objects
        self.uploads = {}
        self.content_types = {}

    def get_object(self, Bucket, Key):  # noqa: N803, ARG002 — boto3 shape
        value = self.objects[Key]
        if isinstance(value, tuple):
            data, size = value
        else:
            data, size = value, len(value)
        body = _UnreadableBody() if size > MAX_INPUT_BYTES else io.BytesIO(data)
        return {"Body": body, "ContentLength": size}

    def put_object(self, Bucket, Key, Body, **kwargs):  # noqa: N803, ARG002
        self.uploads[Key] = Body
        self.content_types[Key] = kwargs.get("ContentType")


class _FakeMediaTools:
    def __init__(self, derivative):
        self.derivative = derivative
        self.calls = []

    def run(self, args, **kwargs):
        self.calls.append((args, kwargs))
        if args[0] == "ffmpeg" and args[1:] == ["-version"]:
            return subprocess.CompletedProcess(
                args, 0, stdout=b"ffmpeg version 6.1.1-test\n", stderr=b""
            )
        if args[0] == "ffprobe":
            return self._probe_result(args)
        Path(args[-1]).write_bytes(self.derivative)
        return subprocess.CompletedProcess(args, 0, stdout=b"", stderr=b"")

    @staticmethod
    def _probe_result(args):
        stream = {
            "codec_name": "h264",
            "width": 1920,
            "height": 1080,
            "nb_read_frames": "24",
            "duration": "1.5",
        }
        return subprocess.CompletedProcess(
            args, 0, stdout=json.dumps({"streams": [stream]}), stderr=""
        )


def _context(store, key="videos/source.mov"):
    return StepContext(
        s3=store,
        input_bucket="input",
        input_keys=[key],
        output_bucket="output",
    )


def _step(config=None):
    step = PlaybackDerivativeStep()
    step.setup(config or {})
    return step


def _expected_manifest(source, derivative, args):
    return {
        "original_key": "videos/source.mov",
        "original_sha256": hashlib.sha256(source).hexdigest(),
        "derivative_sha256": hashlib.sha256(derivative).hexdigest(),
        "original_bytes": len(source),
        "derivative_bytes": len(derivative),
        "width": 1920,
        "height": 1080,
        "codec": "h264",
        "frame_count": 24,
        "duration": 1.5,
        "pts_policy": "passthrough",
        "transcoder_version": "ffmpeg version 6.1.1-test",
        "args": args,
        "validation": "passed",
        "parameters": {
            "video_codec": "libx264",
            "pixel_format": "yuv420p",
            "movflags": "+faststart",
            "fps_mode": "passthrough",
            "audio_codec": "copy",
        },
    }


def test_ffmpeg_argument_builder_has_browser_playback_flags():
    step = _step({"audio_codec": "aac"})

    args = step._build_ffmpeg_args("input.mov", "output.mp4")

    assert args == [
        "ffmpeg",
        "-y",
        "-i",
        "input.mov",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-fps_mode",
        "passthrough",
        "-c:a",
        "aac",
        "output.mp4",
    ]


def test_oversized_input_is_refused_before_body_read_or_ffmpeg(monkeypatch):
    store = _FakeS3({"videos/source.mov": (b"not read", MAX_INPUT_BYTES + 1)})
    called = False

    def fail_run(*_args, **_kwargs):
        nonlocal called
        called = True
        raise AssertionError("ffmpeg must not run for an oversized input")

    monkeypatch.setattr(module.subprocess, "run", fail_run)

    with pytest.raises(ValueError, match="8 GiB"):
        _step().run(_context(store))

    assert called is False
    assert store.uploads == {}


def test_streaming_size_cap_also_applies_without_content_length(monkeypatch):
    monkeypatch.setattr(module, "MAX_INPUT_BYTES", 8)
    store = _FakeS3({"videos/source.mov": b"123456789"})
    # Replace the response's length with an unknown length after construction.
    original_get_object = store.get_object

    def get_object_without_length(**kwargs):
        response = original_get_object(**kwargs)
        response.pop("ContentLength")
        return response

    store.get_object = get_object_without_length

    with pytest.raises(ValueError, match="8 GiB"):
        _step().run(_context(store))


def test_run_writes_derivative_and_complete_manifest(monkeypatch):
    source = b"fake source video"
    derivative = b"fake h264 derivative"
    store = _FakeS3({"videos/source.mov": source})
    media_tools = _FakeMediaTools(derivative)
    monkeypatch.setattr(module.subprocess, "run", media_tools.run)

    result = _step().run(_context(store))

    derivative_key = "playback/videos/source.mp4"
    manifest_key = "playback/videos/source.manifest.json"
    assert result.output_keys == [derivative_key, manifest_key]
    assert store.uploads[derivative_key] == derivative
    assert store.content_types[derivative_key] == "video/mp4"
    manifest = json.loads(store.uploads[manifest_key])
    assert manifest == _expected_manifest(source, derivative, media_tools.calls[0][0])
    assert store.content_types[manifest_key] == "application/json"
    assert [call[1]["check"] for call in media_tools.calls] == [True, True, True]


def test_manifest_records_complete_playback_provenance(monkeypatch):
    source = b"source with provenance"
    derivative = b"derivative with provenance"
    store = _FakeS3({"videos/source.mov": source})
    media_tools = _FakeMediaTools(derivative)
    monkeypatch.setattr(module.subprocess, "run", media_tools.run)

    result = _step().run(_context(store))

    manifest = json.loads(store.uploads[result.output_keys[1]])
    assert manifest == _expected_manifest(source, derivative, media_tools.calls[0][0])


def test_distinct_source_extensions_do_not_overwrite_one_playback_derivative(monkeypatch):
    sources = {
        "videos/clip.mov": b"mov source",
        "videos/clip.mp4": b"mp4 source",
    }
    derivative = b"derivative"
    store = _FakeS3(sources)
    media_tools = _FakeMediaTools(derivative)
    monkeypatch.setattr(module.subprocess, "run", media_tools.run)

    result = _step().run(
        StepContext(
            s3=store,
            input_bucket="input",
            output_bucket="output",
            input_keys=list(sources),
            config={},
        )
    )

    derivative_keys = result.output_keys[0::2]
    manifest_keys = result.output_keys[1::2]
    assert len(set(derivative_keys)) == len(sources)
    assert len(set(manifest_keys)) == len(sources)
    for source_key, derivative_key, manifest_key in zip(
        sources, derivative_keys, manifest_keys, strict=True
    ):
        assert derivative_key.endswith(".mp4")
        assert manifest_key == derivative_key.removesuffix(".mp4") + ".manifest.json"
        manifest = json.loads(store.uploads[manifest_key])
        assert manifest["original_key"] == source_key
        assert manifest["original_sha256"] == hashlib.sha256(sources[source_key]).hexdigest()


def test_extension_disambiguation_also_resolves_secondary_collisions(monkeypatch):
    sources = {
        "videos/clip.mov": b"mov source",
        "videos/clip.mp4": b"mp4 source",
        "videos/clip.mov.mp4": b"nested source",
    }
    store = _FakeS3(sources)
    media_tools = _FakeMediaTools(b"derivative")
    monkeypatch.setattr(module.subprocess, "run", media_tools.run)

    result = _step().run(
        StepContext(
            s3=store,
            input_bucket="input",
            output_bucket="output",
            input_keys=list(sources),
            config={},
        )
    )

    derivative_keys = result.output_keys[0::2]
    manifest_keys = result.output_keys[1::2]
    assert len(set(derivative_keys)) == len(sources)
    assert len(set(manifest_keys)) == len(sources)
    for source_key, derivative_key, manifest_key in zip(
        sources, derivative_keys, manifest_keys, strict=True
    ):
        assert derivative_key.endswith(".mp4")
        assert manifest_key == derivative_key.removesuffix(".mp4") + ".manifest.json"
        manifest = json.loads(store.uploads[manifest_key])
        assert manifest["original_key"] == source_key
        assert manifest["original_sha256"] == hashlib.sha256(sources[source_key]).hexdigest()


def test_probe_falls_back_to_container_duration_and_declared_frames():
    probe = PlaybackDerivativeStep._parse_probe(
        {
            "streams": [
                {"codec_name": "h264", "width": 640, "height": 360, "nb_frames": "12"}
            ],
            "format": {"duration": "0.5"},
        }
    )

    assert probe == {
        "codec": "h264",
        "width": 640,
        "height": 360,
        "frame_count": 12,
        "duration": 0.5,
    }


def test_probe_requests_dimensions(monkeypatch):
    media_tools = _FakeMediaTools(b"derivative")
    monkeypatch.setattr(module.subprocess, "run", media_tools.run)

    probe = _step()._probe(Path("derivative.mp4"))

    assert (probe["width"], probe["height"]) == (1920, 1080)
    assert (
        "stream=codec_name,width,height,nb_read_frames,nb_frames,duration:format=duration"
        in media_tools.calls[0][0]
    )
