"""Tests for the built-in video frame extraction step."""

from __future__ import annotations

import hashlib
import io
import json
import subprocess

import pytest
from umrs.pipeline_sdk.step import StepContext
from umrs.pipeline_sdk.templates.video_step import VideoStep

_SOURCE_KEY = "videos/source.mp4"
_MANIFEST_KEY = "video_frames/videos/source/manifest.json"


class _InMemoryS3:
    def __init__(self, source: bytes) -> None:
        self.objects = {("input", _SOURCE_KEY): source}

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, io.BytesIO]:
        return {"Body": io.BytesIO(self.objects[Bucket, Key])}

    def put_object(self, *, Bucket: str, Key: str, Body: bytes, **_kwargs: object) -> None:
        self.objects[Bucket, Key] = Body


def _run_video(s3: _InMemoryS3, input_keys: list[str]):
    ctx = StepContext(
        s3=s3,
        input_bucket="input",
        input_keys=input_keys,
        output_bucket="output",
    )
    step = VideoStep()
    step.setup({})
    return step.run(ctx)


def test_frame_manifest_records_source_sha256(monkeypatch) -> None:
    monkeypatch.setattr(
        VideoStep,
        "_extract_frames",
        lambda _step, _raw, _source_key: [b"frame"],
    )

    def run(payload: bytes):
        s3 = _InMemoryS3(payload)
        ctx = StepContext(
            s3=s3,
            input_bucket="input",
            input_keys=[_SOURCE_KEY],
            output_bucket="output",
        )
        step = VideoStep()
        step.setup({})
        result = step.run(ctx)
        manifest = json.loads(s3.objects["output", _MANIFEST_KEY])
        return manifest, result

    first_manifest, first_result = run(b"first video bytes")
    second_manifest, second_result = run(b"second video bytes")

    for payload, manifest, result in (
        (b"first video bytes", first_manifest, first_result),
        (b"second video bytes", second_manifest, second_result),
    ):
        expected_digest = hashlib.sha256(payload).hexdigest()
        assert manifest["source"] == _SOURCE_KEY
        assert manifest["source_sha256"] == expected_digest
        assert result.metadata[0]["source_key"] == _SOURCE_KEY
        assert result.metadata[0]["source_sha256"] == expected_digest

    assert first_manifest["source"] == second_manifest["source"] == _SOURCE_KEY
    assert first_manifest["source_sha256"] != second_manifest["source_sha256"]
    assert first_result.metadata[0]["source_sha256"] != second_result.metadata[0]["source_sha256"]


def test_failed_video_inputs_do_not_return_success(monkeypatch) -> None:
    missing_key = "videos/missing.mp4"
    s3 = _InMemoryS3(b"readable video")

    with monkeypatch.context() as patch:
        patch.setattr(
            VideoStep,
            "_extract_frames",
            lambda _step, _raw, _source_key: [b"frame"],
        )
        with pytest.raises(RuntimeError) as missing_error:
            _run_video(s3, [_SOURCE_KEY, missing_key])

    assert missing_key in str(missing_error.value)

    def fail_ffmpeg(*_args, **_kwargs):
        raise subprocess.CalledProcessError(
            returncode=1,
            cmd=["ffmpeg"],
            stderr=b"invalid video data",
        )

    monkeypatch.delenv("UMRS_VIDEO_MOCK", raising=False)
    monkeypatch.setattr(
        "umrs.pipeline_sdk.templates.video_step.subprocess.run",
        fail_ffmpeg,
    )
    s3 = _InMemoryS3(b"unprocessable video")
    with pytest.raises(RuntimeError) as extraction_error:
        _run_video(s3, [_SOURCE_KEY])

    assert _SOURCE_KEY in str(extraction_error.value)
    assert "invalid video data" in str(extraction_error.value)
    assert ("output", _MANIFEST_KEY) not in s3.objects


def test_video_step_missing_ffmpeg_fails_instead_of_returning_mock_frames(
    monkeypatch,
) -> None:
    ffmpeg_path = "missing-ffmpeg-for-test"
    monkeypatch.delenv("UMRS_VIDEO_MOCK", raising=False)

    def missing_ffmpeg(*_args, **_kwargs):
        raise FileNotFoundError(ffmpeg_path)

    monkeypatch.setattr(
        "umrs.pipeline_sdk.templates.video_step.subprocess.run",
        missing_ffmpeg,
    )
    s3 = _InMemoryS3(b"video bytes")
    ctx = StepContext(
        s3=s3,
        input_bucket="input",
        input_keys=[_SOURCE_KEY],
        output_bucket="output",
    )
    step = VideoStep()
    step.setup({"ffmpeg_path": ffmpeg_path})

    with pytest.raises(RuntimeError) as extraction_error:
        step.run(ctx)

    assert ffmpeg_path in str(extraction_error.value)
    assert not any(bucket == "output" for bucket, _key in s3.objects)


def test_multiple_inputs_preserve_frames_manifests_and_source_digests(
    monkeypatch,
) -> None:
    second_key = "videos/second.mov"
    payloads = {
        _SOURCE_KEY: b"first video",
        second_key: b"second video",
    }
    s3 = _InMemoryS3(payloads[_SOURCE_KEY])
    s3.objects["input", second_key] = payloads[second_key]
    monkeypatch.setattr(
        VideoStep,
        "_extract_frames",
        lambda _step, raw, _source_key: [raw + b"-frame-0", raw + b"-frame-1"],
    )

    result = _run_video(s3, list(payloads))

    expected_outputs = []
    expected_metadata = []
    for source_key, payload in payloads.items():
        base = source_key.rsplit(".", 1)[0]
        frame_keys = [f"video_frames/{base}/frame_{frame_idx:05d}.jpg" for frame_idx in range(2)]
        for frame_idx, frame_key in enumerate(frame_keys):
            expected_frame = payload + f"-frame-{frame_idx}".encode()
            assert s3.objects["output", frame_key] == expected_frame

        manifest_key = f"video_frames/{base}/manifest.json"
        manifest = json.loads(s3.objects["output", manifest_key])
        source_sha256 = hashlib.sha256(payload).hexdigest()
        assert manifest == {
            "source": source_key,
            "source_sha256": source_sha256,
            "num_frames": 2,
            "fps": 1.0,
            "max_frames": 100,
        }
        expected_outputs.extend([*frame_keys, manifest_key])
        expected_metadata.append(
            {
                "source_key": source_key,
                "source_sha256": source_sha256,
                "num_frames": 2,
                "fps": 1.0,
            }
        )

    assert result.output_keys == expected_outputs
    assert result.metadata == expected_metadata
