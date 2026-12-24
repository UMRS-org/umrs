"""Create a browser-playable H.264 derivative and its JSON manifest.

``PlaybackDerivativeStep`` is a generic pipeline step: it reads each input
object, transcodes it with ffmpeg, and uploads an MP4 plus a manifest next to
the configured output prefix.  The source is streamed to disk and is refused
when it is larger than 8 GiB.  ffmpeg and ffprobe must be available in the
step image; ffmpeg must include the ``libx264`` encoder.

Example ``workflow.json`` snippet::

    {
      "name": "browser-playback",
      "entrypoint": "umrs.pipeline_sdk.templates.playback_derivative_step:PlaybackDerivativeStep",
      "config": {"audio_codec": "aac"}
    }

The manifest contains ``original_key``, ``original_sha256``,
``derivative_sha256``, ``codec``, ``frame_count``, ``duration`` (seconds),
``parameters``, and the source/output sizes, dimensions, timestamp policy,
transcoder version and arguments, and validation result.  The derivative and
manifest keys are returned in that order for every input object.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

from umrs.pipeline_sdk.step import Step, StepContext, StepResult

#: Maximum source object size accepted by this step (8 GiB, not 8 GB).
MAX_INPUT_BYTES = 8 * 1024**3
_CHUNK_BYTES = 8 * 1024**2


class PlaybackDerivativeStep(Step):
    """Transcode video inputs to H.264 MP4 files for browser playback."""

    name = "playback_derivative"

    def setup(self, config: dict[str, Any]) -> None:
        self.ffmpeg_path = str(config.get("ffmpeg_path", "ffmpeg"))
        self.ffprobe_path = str(config.get("ffprobe_path", "ffprobe"))
        self.timeout_sec = float(config.get("timeout_sec", 3600.0))
        self.audio_codec = str(
            config.get("audio_codec", config.get("audio", "copy"))
        ).lower()
        if self.audio_codec not in {"copy", "aac"}:
            raise ValueError("audio_codec must be 'copy' or 'aac'")
        self.output_prefix = str(config.get("output_prefix", "playback")).strip("/")

    # ------------------------------------------------------------------
    # Command construction and execution
    # ------------------------------------------------------------------

    def _build_ffmpeg_args(self, input_path: str, output_path: str) -> list[str]:
        """Return the deterministic, browser-compatible ffmpeg invocation."""
        return [
            self.ffmpeg_path,
            "-y",
            "-i",
            input_path,
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-fps_mode",
            "passthrough",
            "-c:a",
            self.audio_codec,
            output_path,
        ]

    def _transcode(self, input_path: Path, output_path: Path) -> list[str]:
        args = self._build_ffmpeg_args(str(input_path), str(output_path))
        subprocess.run(
            args,
            check=True,
            capture_output=True,
            timeout=self.timeout_sec,
        )
        return args

    def _transcoder_version(self) -> str:
        completed = subprocess.run(
            [self.ffmpeg_path, "-version"],
            check=True,
            capture_output=True,
            timeout=self.timeout_sec,
        )
        output = completed.stdout or ""
        if isinstance(output, bytes):
            output = output.decode("utf-8", errors="replace")
        version = str(output).splitlines()[0] if output else ""
        if not version:
            raise RuntimeError("ffmpeg -version returned no version")
        return version

    def _probe(self, path: Path) -> dict[str, Any]:
        """Read the derivative's actual codec, frame count, and duration."""
        result = subprocess.run(
            [
                self.ffprobe_path,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-count_frames",
                "-show_entries",
                "stream=codec_name,width,height,nb_read_frames,nb_frames,duration:format=duration",
                "-of",
                "json",
                str(path),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=self.timeout_sec,
        )
        return self._parse_probe(json.loads(result.stdout))

    @staticmethod
    def _int_or_none(value: Any) -> int | None:
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _float_or_none(value: Any) -> float | None:
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    @classmethod
    def _parse_probe(cls, payload: dict[str, Any]) -> dict[str, Any]:
        streams = payload.get("streams") or []
        stream = streams[0] if streams else {}
        codec = stream.get("codec_name")
        frame_count = cls._int_or_none(stream.get("nb_read_frames"))
        if frame_count is None:
            frame_count = cls._int_or_none(stream.get("nb_frames"))
        duration = cls._float_or_none(stream.get("duration"))
        if duration is None:
            duration = cls._float_or_none(payload.get("format", {}).get("duration"))
        if not codec or frame_count is None or duration is None:
            raise RuntimeError("ffprobe did not return codec, frame count, and duration")
        return {
            "codec": str(codec),
            **cls._probe_dimensions(stream),
            "frame_count": frame_count,
            "duration": duration,
        }

    @classmethod
    def _probe_dimensions(cls, stream: dict[str, Any]) -> dict[str, int]:
        width = cls._int_or_none(stream.get("width"))
        height = cls._int_or_none(stream.get("height"))
        if width is None or height is None or width <= 0 or height <= 0:
            raise RuntimeError("ffprobe did not return positive video dimensions")
        return {"width": width, "height": height}

    # ------------------------------------------------------------------
    # Input and output
    # ------------------------------------------------------------------

    @staticmethod
    def _refuse_oversize(key: str, size: int) -> None:
        if size > MAX_INPUT_BYTES:
            raise ValueError(
                f"video {key!r} is {size} bytes; the input limit is 8 GiB "
                f"({MAX_INPUT_BYTES} bytes)"
            )

    def _download_source(self, ctx: StepContext, key: str, path: Path) -> str:
        """Stream an input to *path*, returning its SHA-256 digest."""
        bucket = ctx.parent_output_bucket or ctx.input_bucket
        obj = ctx.s3.get_object(Bucket=bucket, Key=key)
        size = obj.get("ContentLength")
        if isinstance(size, int):
            self._refuse_oversize(key, size)

        digest = hashlib.sha256()
        total = 0
        with path.open("wb") as output:
            while True:
                chunk = obj["Body"].read(_CHUNK_BYTES)
                if not chunk:
                    break
                total += len(chunk)
                self._refuse_oversize(key, total)
                digest.update(chunk)
                output.write(chunk)
        return digest.hexdigest()

    @staticmethod
    def _sha256_file(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(_CHUNK_BYTES), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _source_base(source_key: str, include_source_extension: bool = False) -> str:
        if include_source_extension:
            return source_key
        return source_key.rsplit(".", 1)[0] if "." in source_key else source_key

    @staticmethod
    def _colliding_bases(bases: list[str]) -> set[str]:
        return {base for base, count in Counter(bases).items() if count > 1}

    def _source_extension_flags(self, source_keys: list[str]) -> list[bool]:
        """Promote colliding bases until distinct source keys have distinct outputs."""
        include_extensions = [False] * len(source_keys)
        while True:
            bases = [
                self._source_base(source_key, include_source_extension=include)
                for source_key, include in zip(source_keys, include_extensions, strict=True)
            ]
            collisions = self._colliding_bases(bases)
            if not collisions:
                return include_extensions
            promoted = False
            for index, base in enumerate(bases):
                if base in collisions and not include_extensions[index]:
                    include_extensions[index] = True
                    promoted = True
            if not promoted:
                # Repeated references to one key intentionally remain idempotent.
                return include_extensions

    def _derivative_key(self, source_key: str, *, include_source_extension: bool = False) -> str:
        base = self._source_base(source_key, include_source_extension)
        prefix = f"{self.output_prefix}/" if self.output_prefix else ""
        return f"{prefix}{base}.mp4"

    def _manifest_key(self, source_key: str, *, include_source_extension: bool = False) -> str:
        base = self._source_base(source_key, include_source_extension)
        prefix = f"{self.output_prefix}/" if self.output_prefix else ""
        return f"{prefix}{base}.manifest.json"

    def _parameters(self) -> dict[str, str]:
        return {
            "video_codec": "libx264",
            "pixel_format": "yuv420p",
            "movflags": "+faststart",
            "fps_mode": "passthrough",
            "audio_codec": self.audio_codec,
        }

    def _upload_derivative(self, ctx: StepContext, key: str, path: Path) -> None:
        """Use streaming S3 upload when available, with an SDK-fake fallback."""
        upload_fileobj = getattr(ctx.s3, "upload_fileobj", None)
        if callable(upload_fileobj):
            with path.open("rb") as stream:
                upload_fileobj(
                    stream,
                    ctx.output_bucket,
                    key,
                    ExtraArgs={"ContentType": "video/mp4"},
                )
            return
        # Small S3 test doubles and minimal clients may only expose put_object.
        ctx.upload_bytes(key, path.read_bytes(), content_type="video/mp4")

    def _write_manifest(
        self, ctx: StepContext, key: str, manifest: dict[str, Any]
    ) -> str:
        data = json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8")
        ctx.upload_bytes(key, data, content_type="application/json")
        return key

    def _process(
        self,
        ctx: StepContext,
        source_key: str,
        *,
        include_source_extension: bool = False,
    ) -> tuple[str, str, dict[str, Any]]:
        derivative_key = self._derivative_key(
            source_key, include_source_extension=include_source_extension
        )
        manifest_key = self._manifest_key(
            source_key, include_source_extension=include_source_extension
        )
        with tempfile.TemporaryDirectory(prefix="umrs-playback-") as workdir:
            work = Path(workdir)
            source_path = work / f"source{Path(source_key).suffix}"
            derivative_path = work / "derivative.mp4"
            original_sha256 = self._download_source(ctx, source_key, source_path)
            args = self._transcode(source_path, derivative_path)
            transcoder_version = self._transcoder_version()
            probe = self._probe(derivative_path)
            derivative_sha256 = self._sha256_file(derivative_path)
            manifest = {
                "original_key": source_key,
                "original_sha256": original_sha256,
                "original_bytes": source_path.stat().st_size,
                "derivative_sha256": derivative_sha256,
                "derivative_bytes": derivative_path.stat().st_size,
                **probe,
                "pts_policy": "passthrough",
                "transcoder_version": transcoder_version,
                "args": args,
                "validation": "passed",
                "parameters": self._parameters(),
            }
            self._upload_derivative(ctx, derivative_key, derivative_path)
            self._write_manifest(ctx, manifest_key, manifest)
        return derivative_key, manifest_key, manifest

    def run(self, ctx: StepContext) -> StepResult:
        output_keys: list[str] = []
        metadata: list[dict[str, Any]] = []
        extension_flags = self._source_extension_flags(ctx.input_keys)
        for source_key, include_source_extension in zip(
            ctx.input_keys, extension_flags, strict=True
        ):
            derivative_key, manifest_key, _ = self._process(
                ctx,
                source_key,
                include_source_extension=include_source_extension,
            )
            output_keys.extend((derivative_key, manifest_key))
            metadata.append(
                {
                    "original_key": source_key,
                    "derivative_key": derivative_key,
                    "manifest_key": manifest_key,
                }
            )
        return StepResult(output_keys=output_keys, metadata=metadata)
