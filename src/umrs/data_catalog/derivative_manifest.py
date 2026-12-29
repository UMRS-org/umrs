"""Playable-copy manifests: when a step output is a verified derivative
(ADR-115 D-8, alpha plan M-2, gap row D-80).

The generic playable-copy step
(``umrs.pipeline_sdk.templates.playback_derivative_step``) writes, for each
source video, ``<base>.mp4`` and ``<base>.manifest.json`` side by side. The
manifest is a JSON object with exactly these keys:

* ``original_key`` (str): the source key the step read, bare or
  ``s3://<bucket>/<key>``;
* ``original_sha256`` (str, 64 lowercase hex): the step's hash of the source;
* ``derivative_sha256`` (str, 64 lowercase hex): the step's hash of the copy;
* ``codec`` (str), ``width``/``height`` (positive int), ``frame_count``
  (int >= 0), ``duration`` (seconds, >= 0);
* ``parameters`` (object of str -> str): the transcoder settings.

New playback steps also write ``original_bytes`` and ``derivative_bytes``
(non-negative integers), ``pts_policy``, ``transcoder_version``, ``args``
(a bounded list of strings), and ``validation`` (``"passed"``). These
provenance keys are optional when reading a legacy manifest; when present,
each is checked just as strictly as the original fields.

UMRS records ``derivative_of`` (the source sha256, ADR-115 D-2) on the copy's
provenance row only when all of these hold:

1. the manifest is well formed: the known keys only, each of its type,
   every size bounded (:func:`parse_manifest`);
2. its ``derivative_sha256`` is the sha256 the **server** computed while it
   stored the copy (the step's claim alone is never trusted);
3. its ``codec`` is ``h264``, the browser-playable codec the step requests;
4. its ``original_sha256`` is the sha256 of a ``verified`` provenance row of
   ``original_key`` in the run's own bucket pair;
5. when declared, ``original_bytes`` and ``derivative_bytes`` equal the
   corresponding sizes recorded by provenance and collection. Manifests that
   predate these optional fields retain the legacy validation behavior.

Anything else leaves the copy a plain output, with the reason on its row
(:class:`DerivativeVerdict`). ``derivative_of`` therefore means "verified"
to the readers that rely on it (``GET /umrs/media/playable``, the outputs
route's ``playback_candidates``). The copy's own ``sha256_state`` is still
its row's: a multipart upload is ``pending`` until ``OBJECT_VERIFY``, which
keeps ``derivative_of``.

Everything above :func:`derivative_origins` is pure; that one reads the
source rows through the provenance pool.
"""

from __future__ import annotations

import json
import logging
import math
import re
from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from umrs.data_catalog.provenance import (
    OUTPUT_BUCKET_SUFFIX,
    HashedObject,
    ObjectProvenance,
    lookup_many_best_effort,
)

logger = logging.getLogger(__name__)

MANIFEST_SUFFIX = ".manifest.json"
DERIVATIVE_SUFFIX = ".mp4"
#: A manifest is a few hundred bytes; anything past this is never parsed.
MAX_MANIFEST_BYTES = 64 * 1024
MAX_KEY_BYTES = 1024
MAX_FRAME_COUNT = 10**9
#: Seconds (about 115 days): bounds a float a client wrote.
MAX_DURATION = 10**7
MAX_PARAMETERS = 32
MAX_PARAMETER_CHARS = 256
MAX_BYTE_COUNT = 2**63 - 1
MAX_DIMENSION = 100_000
MAX_TRANSCODER_VERSION_CHARS = 256
MAX_ARGS = 64
MAX_ARG_CHARS = 4096

#: The verdict of a copy that is recorded as a derivative.
VERIFIED = "verified"

_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_CODEC_RE = re.compile(r"[A-Za-z0-9_.-]{1,32}")
_PARAMETER_NAME_RE = re.compile(r"[a-z0-9_]{1,64}")
_PTS_POLICY_RE = re.compile(r"[A-Za-z0-9_.-]{1,32}")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")


class ManifestInvalid(ValueError):
    """The manifest is not one this module reads; ``reason`` names why."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class DerivativeManifest:
    """A well-formed manifest: known fields checked, nothing verified yet."""

    original_key: str
    original_sha256: str
    derivative_sha256: str
    codec: str
    frame_count: int
    duration: float
    parameters: dict[str, str] = field(default_factory=dict)
    original_bytes: int | None = None
    derivative_bytes: int | None = None
    width: int | None = None
    height: int | None = None
    pts_policy: str | None = None
    transcoder_version: str | None = None
    args: list[str] | None = None
    validation: str | None = None


@dataclass(frozen=True)
class DerivativeVerdict:
    """``derivative_of`` to record (None unless verified) and why."""

    derivative_of: str | None
    reason: str

    @property
    def verified(self) -> bool:
        return self.derivative_of is not None


def _refused(reason: str) -> DerivativeVerdict:
    return DerivativeVerdict(None, reason)


# ── field checks ────────────────────────────────────────────────────────────


def _is_key(value: Any) -> bool:
    return (
        isinstance(value, str)
        and 0 < len(value.encode("utf-8")) <= MAX_KEY_BYTES
        and not _CONTROL_RE.search(value)
    )


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and bool(_SHA256_RE.fullmatch(value))


def _is_codec(value: Any) -> bool:
    return isinstance(value, str) and bool(_CODEC_RE.fullmatch(value))


def _is_frame_count(value: Any) -> bool:
    return type(value) is int and 0 <= value <= MAX_FRAME_COUNT


def _is_duration(value: Any) -> bool:
    if type(value) not in (int, float):
        return False
    return math.isfinite(value) and 0 <= value <= MAX_DURATION


def _is_byte_count(value: Any) -> bool:
    return type(value) is int and 0 <= value <= MAX_BYTE_COUNT


def _is_dimension(value: Any) -> bool:
    return type(value) is int and 0 < value <= MAX_DIMENSION


def _is_bounded_text(value: Any, maximum: int) -> bool:
    return (
        isinstance(value, str)
        and 0 < len(value) <= maximum
        and not _CONTROL_RE.search(value)
    )


def _is_pts_policy(value: Any) -> bool:
    return isinstance(value, str) and bool(_PTS_POLICY_RE.fullmatch(value))


def _is_transcoder_version(value: Any) -> bool:
    return _is_bounded_text(value, MAX_TRANSCODER_VERSION_CHARS)


def _is_args(value: Any) -> bool:
    if not isinstance(value, list) or not value or len(value) > MAX_ARGS:
        return False
    return all(
        isinstance(item, str)
        and len(item) <= MAX_ARG_CHARS
        and not _CONTROL_RE.search(item)
        for item in value
    )


def _is_validation(value: Any) -> bool:
    return value == "passed"


def _is_parameter(name: Any, value: Any) -> bool:
    return (
        isinstance(name, str)
        and bool(_PARAMETER_NAME_RE.fullmatch(name))
        and isinstance(value, str)
        and len(value) <= MAX_PARAMETER_CHARS
    )


def _is_parameters(value: Any) -> bool:
    if not isinstance(value, dict) or len(value) > MAX_PARAMETERS:
        return False
    return all(_is_parameter(name, item) for name, item in value.items())


_FIELDS: dict[str, Callable[[Any], bool]] = {
    "original_key": _is_key,
    "original_sha256": _is_sha256,
    "derivative_sha256": _is_sha256,
    "codec": _is_codec,
    "width": _is_dimension,
    "height": _is_dimension,
    "frame_count": _is_frame_count,
    "duration": _is_duration,
    "parameters": _is_parameters,
    "original_bytes": _is_byte_count,
    "derivative_bytes": _is_byte_count,
    "pts_policy": _is_pts_policy,
    "transcoder_version": _is_transcoder_version,
    "args": _is_args,
    "validation": _is_validation,
}

# Rows written before the provenance extension contain only these fields.
_REQUIRED_FIELDS = frozenset(
    {
        "original_key",
        "original_sha256",
        "derivative_sha256",
        "codec",
        "frame_count",
        "duration",
        "parameters",
    }
)


# ── parsing ─────────────────────────────────────────────────────────────────


def _unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """A JSON object whose keys are unique: a repeated key could make two
    readers see two manifests in one file."""
    found = dict(pairs)
    if len(found) != len(pairs):
        raise ManifestInvalid("manifest_duplicate_key")
    return found


def _no_constant(_name: str) -> Any:
    raise ManifestInvalid("manifest_not_json")  # NaN, Infinity


def _load(raw: bytes) -> dict[str, Any]:
    if len(raw) > MAX_MANIFEST_BYTES:
        raise ManifestInvalid("manifest_too_large")
    try:
        payload = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_unique_pairs,
            parse_constant=_no_constant,
        )
    except ManifestInvalid:
        raise
    except (ValueError, RecursionError) as exc:  # bad UTF-8 or bad JSON
        raise ManifestInvalid("manifest_not_json") from exc
    if not isinstance(payload, dict):
        raise ManifestInvalid("manifest_not_an_object")
    return payload


def parse_manifest(raw: bytes) -> DerivativeManifest:
    """The manifest in *raw*, every field checked; :class:`ManifestInvalid`
    (with a reason code) for anything else."""
    payload = _load(raw)
    if set(payload) - set(_FIELDS):
        raise ManifestInvalid("manifest_unknown_key")
    if _REQUIRED_FIELDS - set(payload):
        raise ManifestInvalid("manifest_missing_key")
    for name, check in _FIELDS.items():
        if name in payload and not check(payload[name]):
            raise ManifestInvalid(f"manifest_{name}_invalid")
    return DerivativeManifest(**payload)


# ── the verdict ─────────────────────────────────────────────────────────────


def _byte_count_verdict(
    manifest: DerivativeManifest,
    verified_source_sha256s: Collection[str] | Mapping[str, int | None],
    derivative_size: int | None,
) -> DerivativeVerdict | None:
    if manifest.original_bytes is not None:
        if not isinstance(verified_source_sha256s, Mapping):
            return _refused("original_bytes_unavailable")
        original_size = verified_source_sha256s.get(manifest.original_sha256)
        if original_size is None:
            return _refused("original_bytes_unavailable")
        if manifest.original_bytes != original_size:
            return _refused("original_bytes_differs")
    if manifest.derivative_bytes is not None:
        if derivative_size is None:
            return _refused("derivative_bytes_unavailable")
        if manifest.derivative_bytes != derivative_size:
            return _refused("derivative_bytes_differs")
    return None


def judge(
    manifest: DerivativeManifest,
    *,
    derivative_sha256: str,
    verified_source_sha256s: Collection[str] | Mapping[str, int | None],
    derivative_size: int | None = None,
) -> DerivativeVerdict:
    """Whether *manifest* describes a verified copy of a verified source.

    *derivative_sha256* is what the server computed for the stored copy;
    *verified_source_sha256s* the hashes of the ``verified`` provenance rows
    of the manifest's source in the run's own buckets. Collection callers may
    instead pass a mapping from each verified hash to its recorded size;
    that size evidence is required when the manifest declares original_bytes.
    *derivative_size* is the byte count the server recorded while storing the
    copy."""
    if (
        not _is_sha256(derivative_sha256)
        or manifest.derivative_sha256 != derivative_sha256
    ):
        return _refused("derivative_sha256_differs")
    if manifest.codec != "h264":
        return _refused("codec_not_h264")
    if not verified_source_sha256s:
        return _refused("source_unverified")
    if manifest.original_sha256 not in verified_source_sha256s:
        return _refused("original_sha256_differs")
    byte_count_verdict = _byte_count_verdict(
        manifest, verified_source_sha256s, derivative_size
    )
    if byte_count_verdict is not None:
        return byte_count_verdict
    return DerivativeVerdict(manifest.original_sha256, VERIFIED)


def validate_derivative_manifest(
    raw: bytes,
    *,
    derivative_sha256: str,
    verified_sources: Callable[[str], Collection[str] | Mapping[str, int | None]],
    derivative_size: int | None = None,
) -> DerivativeVerdict:
    """:func:`parse_manifest` then :func:`judge`. *verified_sources* maps the
    manifest's ``original_key`` to the verified source hashes."""
    try:
        manifest = parse_manifest(raw)
    except ManifestInvalid as exc:
        return _refused(exc.reason)
    return judge(
        manifest,
        derivative_sha256=derivative_sha256,
        verified_source_sha256s=verified_sources(manifest.original_key),
        derivative_size=derivative_size,
    )


# ── pairing and source lookup ───────────────────────────────────────────────


def manifest_key_for(derivative_key: str) -> str | None:
    """The sibling manifest key of a copy (``a/b.mp4`` -> ``a/b.manifest.json``)."""
    if not derivative_key.endswith(DERIVATIVE_SUFFIX):
        return None
    return derivative_key[: -len(DERIVATIVE_SUFFIX)] + MANIFEST_SUFFIX


def run_buckets(output_bucket: str) -> tuple[str, ...]:
    """The run's own bucket pair: ``<bucket>-output`` and ``<bucket>``."""
    if (
        output_bucket.endswith(OUTPUT_BUCKET_SUFFIX)
        and output_bucket != OUTPUT_BUCKET_SUFFIX
    ):
        return output_bucket, output_bucket[: -len(OUTPUT_BUCKET_SUFFIX)]
    return (output_bucket,)


def source_refs(original_key: str, buckets: Collection[str]) -> list[tuple[str, str]]:
    """Where the source may be: *buckets* for a bare key; an
    ``s3://<bucket>/<key>`` only when the bucket is one of them."""
    if not original_key.startswith("s3://"):
        return [(bucket, original_key) for bucket in buckets]
    bucket, _, key = original_key[len("s3://") :].partition("/")
    return [(bucket, key)] if bucket in buckets and key else []


def verified_sha256s(rows: Iterable[ObjectProvenance]) -> set[str]:
    return {row.sha256 for row in rows if row.sha256_state == VERIFIED and row.sha256}


def _verified_sources(
    pool: Any, buckets: Collection[str]
) -> Callable[[str], dict[str, int | None]]:
    def lookup(original_key: str) -> dict[str, int | None]:
        refs = [(bucket, key, "") for bucket, key in source_refs(original_key, buckets)]
        rows = lookup_many_best_effort(pool, refs).values()
        return {
            row.sha256: row.size
            for row in rows
            if row.sha256_state == VERIFIED and row.sha256
        }

    return lookup


def _verdict(
    obj: HashedObject, manifest_key: str, manifests: Mapping[str, bytes], lookup: Any
) -> DerivativeVerdict:
    raw = manifests.get(manifest_key)
    if raw is None:  # stored, but too large to have been kept for reading
        return _refused("manifest_too_large")
    return validate_derivative_manifest(
        raw,
        derivative_sha256=obj.sha256,
        verified_sources=lookup,
        derivative_size=obj.size,
    )


def derivative_origins(
    stored: list[HashedObject],
    manifests: Mapping[str, bytes],
    output_bucket: str,
    pool: Any,
) -> dict[str, dict[str, Any]]:
    """Provenance origin fields for each collected copy that has a sibling
    manifest, keyed by the copy's key: ``derivative_of`` (None unless
    verified) and ``source_ref`` naming the manifest and the verdict.

    *stored* are the objects the server stored and hashed; *manifests* the
    bytes of the small manifests among them, as stored."""
    keys = {obj.key for obj in stored}
    lookup = _verified_sources(pool, run_buckets(output_bucket))
    origins: dict[str, dict[str, Any]] = {}
    for obj in stored:
        manifest_key = manifest_key_for(obj.key)
        if manifest_key is None or manifest_key not in keys:
            continue
        verdict = _verdict(obj, manifest_key, manifests, lookup)
        if not verdict.verified:
            logger.warning(
                "derivative: %s/%s kept as a plain output: %s",
                obj.bucket,
                obj.key,
                verdict.reason,
            )
        origins[obj.key] = {
            "derivative_of": verdict.derivative_of,
            "source_ref": {
                "derivative_manifest": manifest_key,
                "derivative_check": verdict.reason,
            },
        }
    return origins


__all__ = [
    "DERIVATIVE_SUFFIX",
    "MANIFEST_SUFFIX",
    "MAX_MANIFEST_BYTES",
    "VERIFIED",
    "DerivativeManifest",
    "DerivativeVerdict",
    "ManifestInvalid",
    "derivative_origins",
    "judge",
    "manifest_key_for",
    "parse_manifest",
    "run_buckets",
    "source_refs",
    "validate_derivative_manifest",
    "verified_sha256s",
]
