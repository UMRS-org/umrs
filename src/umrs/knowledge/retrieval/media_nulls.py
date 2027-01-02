"""Load calibrated media nulls in the caller's exact scope (ADR-083 D-60.4).

The media lane and the verdict lane are deliberately separate: this module only
resolves the selected embedding space and loads one null for each non-text
modality that space serves.  It never reads text chunks and never marks a hit
sufficient.  The returned signatures let a later lane attach verdicts without
repeating the scope-count statements.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field, replace
from typing import Any

from umrs.knowledge import media_embedding
from umrs.knowledge.embedding_spaces import (
    EmbeddingSpace,
    EmbeddingSpaceError,
    UnregisteredEmbeddingModel,
    matches,
    space_to_row,
)

from . import ann, calibrate
from .types import RetrieveSpec

REASON_EMPTY_SCOPE = "empty_scope"
REASON_TOO_FEW_VECTORS = "too_few_vectors"
REASON_UNTRUSTWORTHY_SPACE = "untrustworthy_space"
REASON_ENCODER_UNAVAILABLE = "encoder_unavailable"
REASON_PROBE_ENCODER_FAILURE = "probe_encoder_failure"
REASON_NULL_UNAVAILABLE = "null_unavailable"
REASON_NO_MEDIA_MODALITIES = "no_media_modalities"


@dataclass(frozen=True)
class MediaNulls:
    """The null-loading result, keyed by the modalities actually served.

    ``nulls`` contains every served modality, using ``None`` when its null is
    unavailable.  ``reasons`` contains only those unavailable modalities;
    ``reason`` is reserved for a failure before a modality could be scoped.
    A signature is the exact ``(count, stamp)`` pair returned by
    :func:`calibrate.scope_signature`.
    """

    counts: dict[str, int] = field(default_factory=dict)
    nulls: dict[str, calibrate.NullStats | None] = field(default_factory=dict)
    reasons: dict[str, str] = field(default_factory=dict)
    signatures: dict[str, tuple[int, str | None]] = field(default_factory=dict)
    reason: str = ""

    @property
    def scope_signatures(self) -> dict[str, tuple[int, str | None]]:
        """The per-modality scope signatures, under their descriptive name."""
        return self.signatures

    @property
    def null_stats(self) -> dict[str, calibrate.NullStats | None]:
        """Alias for callers that name the values after their type."""
        return self.nulls

    @property
    def unavailable_reason(self) -> str:
        """A global reason, or the first per-modality reason when there is one."""
        return self.reason or next(iter(self.reasons.values()), "")


def _unavailable(reason: str) -> MediaNulls:
    return MediaNulls(reason=reason)


def _modalities(space: EmbeddingSpace) -> tuple[str, ...]:
    """Only media modalities are eligible; text calibration is another lane."""
    return tuple(modality for modality in space.modalities if modality != "text")


def _probe_batch(
    encoder: Any,
    space: EmbeddingSpace,
    model: str,
    failures: list[str],
    reported_models: list[str],
) -> calibrate.FingerprintedEncoder:
    """Adapt the media encoder to ``BatchEncoder`` and retain probe failures."""

    def encode_with_prefix(texts: Any) -> tuple[str, list[list[float]] | None, str]:
        if hasattr(encoder, "encode_queries"):
            vectors = encoder.encode_queries(texts, prefix=space.query_prefix)
            return model, vectors, ""
        # A BatchEncoder already owns its query-prefix policy.
        return encoder(texts)

    def encode(texts: Any) -> tuple[str, list[list[float]] | None, str]:
        try:
            reported_model, vectors, reason = encode_with_prefix(texts)
        except Exception as exc:  # noqa: BLE001 - an unavailable probe is data
            failures.append(str(exc))
            return model, None, "media probe encoder unavailable"
        if not vectors or len(vectors) != len(texts):
            failures.append("media probe encoder returned an incomplete batch")
            return model, None, "media probe encoder returned an incomplete batch"
        reported_models.append(str(reported_model))
        return reported_model, vectors, reason

    return calibrate.FingerprintedEncoder(encode)


def _null_reason(
    count: int,
    failures_before: int,
    models_before: int,
    failures: list[str],
    reported_models: list[str],
    model: str,
) -> str:
    if len(failures) > failures_before:
        return REASON_PROBE_ENCODER_FAILURE
    if count == 0:
        return REASON_EMPTY_SCOPE
    if count < calibrate.MIN_VECTORS:
        return REASON_TOO_FEW_VECTORS
    if any(reported != model for reported in reported_models[models_before:]):
        return REASON_UNTRUSTWORTHY_SPACE
    return REASON_NULL_UNAVAILABLE


def _load_one(
    pool: Any,
    spec: RetrieveSpec,
    batch: calibrate.FingerprintedEncoder,
    model: str,
    space: EmbeddingSpace,
    count: int,
    stamp: str | None,
    failures: list[str],
    reported_models: list[str],
) -> tuple[calibrate.NullStats | None, str]:
    """Load one modality while preserving the reason a null is absent."""
    if count < calibrate.MIN_VECTORS:
        return None, REASON_EMPTY_SCOPE if count == 0 else REASON_TOO_FEW_VECTORS
    failures_before = len(failures)
    models_before = len(reported_models)
    try:
        stats = _null_for_selected_space(
            pool, spec, batch, model, space, count, stamp
        )
    except (EmbeddingSpaceError, UnregisteredEmbeddingModel):
        return None, REASON_UNTRUSTWORTHY_SPACE
    except media_embedding.MediaEncoderError:
        return None, REASON_PROBE_ENCODER_FAILURE
    if stats is not None:
        return stats, ""
    return None, _null_reason(
        count, failures_before, models_before, failures, reported_models, model
    )


class _SelectedSpaceCursor:
    """Delegate vector reads, but pin the registry read used by ``null_for``."""

    def __init__(self, cursor: Any, space: EmbeddingSpace) -> None:
        self._cursor = cursor
        self._space = space
        self._registry_rows: list[tuple[Any, ...]] | None = None

    def __enter__(self):
        self._cursor.__enter__()
        return self

    def __exit__(self, *args: object):
        return self._cursor.__exit__(*args)

    def execute(self, sql: str, params: Any = ()) -> Any:
        if sql == ann.SELECT_SPACES_SQL:
            self._registry_rows = [space_to_row(self._space)]
            return None
        self._registry_rows = None
        return self._cursor.execute(sql, params)

    def fetchall(self) -> Any:
        if self._registry_rows is not None:
            return self._registry_rows
        return self._cursor.fetchall()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._cursor, name)


class _SelectedSpaceConnection:
    def __init__(self, connection: Any, space: EmbeddingSpace) -> None:
        self._connection = connection
        self._space = space

    def __enter__(self):
        self._connection.__enter__()
        return self

    def __exit__(self, *args: object):
        return self._connection.__exit__(*args)

    def cursor(self, *args: Any, **kwargs: Any) -> _SelectedSpaceCursor:
        return _SelectedSpaceCursor(self._connection.cursor(*args, **kwargs), self._space)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._connection, name)


class _SelectedSpacePool:
    """A pool view for calibrators predating the explicit ``space`` argument."""

    def __init__(self, pool: Any, space: EmbeddingSpace) -> None:
        self._pool = pool
        self._space = space

    def getconn(self, *args: Any, **kwargs: Any) -> _SelectedSpaceConnection:
        return _SelectedSpaceConnection(self._pool.getconn(*args, **kwargs), self._space)

    def putconn(self, connection: Any, *args: Any, **kwargs: Any) -> Any:
        return self._pool.putconn(connection._connection, *args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._pool, name)


def _null_for_selected_space(
    pool: Any,
    spec: RetrieveSpec,
    batch: calibrate.FingerprintedEncoder,
    model: str,
    space: EmbeddingSpace,
    count: int,
    stamp: str | None,
) -> calibrate.NullStats | None:
    """Keep the selected space across both old and new calibrator APIs."""
    parameters = inspect.signature(calibrate.null_for).parameters
    accepts_space = "space" in parameters or any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    )
    if accepts_space:
        return calibrate.null_for(
            pool, spec, batch, model, vectors=count, stamp=stamp, space=space
        )
    selected_pool = _SelectedSpacePool(pool, space)
    return calibrate.null_for(
        selected_pool, spec, batch, model, vectors=count, stamp=stamp
    )


def _load_modality(
    pool: Any,
    spec: RetrieveSpec,
    space: EmbeddingSpace,
    model: str,
    modality: str,
    batch: calibrate.FingerprintedEncoder,
    result: MediaNulls,
    failures: list[str],
    reported_models: list[str],
) -> None:
    scoped = replace(spec, modality=modality)
    try:
        count, stamp = calibrate.scope_signature(pool, scoped, model, space=space)
    except (EmbeddingSpaceError, UnregisteredEmbeddingModel):
        result.counts[modality] = 0
        result.signatures[modality] = (0, None)
        result.nulls[modality] = None
        result.reasons[modality] = REASON_UNTRUSTWORTHY_SPACE
        return
    count = int(count)
    result.counts[modality] = count
    result.signatures[modality] = (count, stamp)
    stats, reason = _load_one(
        pool, scoped, batch, model, space, count, stamp, failures, reported_models
    )
    result.nulls[modality] = stats
    if reason:
        result.reasons[modality] = reason


def _resolve_encoder(spec: RetrieveSpec, encoder: Any) -> tuple[Any, str | None]:
    if encoder is not None:
        return encoder, None
    try:
        return media_embedding.media_encoder(spec.project_id), None
    except Exception:  # noqa: BLE001 - report an unavailable encoder
        return None, REASON_ENCODER_UNAVAILABLE


def _resolve_space(
    pool: Any, model: str, space: EmbeddingSpace | None
) -> tuple[EmbeddingSpace | None, str | None]:
    if space is not None:
        return space, None
    try:
        return ann.query_space(pool, model), None
    except Exception:  # noqa: BLE001 - no unregistered/ambiguous space is trusted
        return None, REASON_UNTRUSTWORTHY_SPACE


def _trusted_space(space: EmbeddingSpace, model: str) -> bool:
    return bool(getattr(space, "active", True)) and matches(space, model)


def _space_unavailable(space: EmbeddingSpace, reason: str) -> MediaNulls:
    result = MediaNulls(reason=reason)
    for modality in _modalities(space):
        result.counts[modality] = 0
        result.signatures[modality] = (0, None)
        result.nulls[modality] = None
        result.reasons[modality] = reason
    return result


def load_media_nulls(
    pool: Any,
    spec: RetrieveSpec,
    encoder: Any = None,
    *,
    space: EmbeddingSpace | None = None,
) -> MediaNulls:
    """Load one scoped null per non-text modality in the selected space.

    ``encoder`` and ``space`` are injectable for the media lane and tests.  If
    omitted, they are resolved through the same media encoder and ANN registry
    seams used by retrieval.  A scope signature is read exactly once per served
    modality, and its count and stamp are passed unchanged to ``null_for``.
    """
    encoder, unavailable = _resolve_encoder(spec, encoder)
    if unavailable:
        return _unavailable(unavailable)
    model = str(getattr(encoder, "model", "") or "")
    space, unavailable = _resolve_space(pool, model, space)
    if unavailable:
        return _unavailable(unavailable)
    if not model:
        model = str(getattr(space, "model_name", "") or "")
    if not _trusted_space(space, model):
        return _space_unavailable(space, REASON_UNTRUSTWORTHY_SPACE)

    modalities = _modalities(space)
    if not modalities:
        return _unavailable(REASON_NO_MEDIA_MODALITIES)
    failures: list[str] = []
    reported_models: list[str] = []
    batch = _probe_batch(encoder, space, model, failures, reported_models)
    result = MediaNulls()
    for modality in modalities:
        _load_modality(
            pool, spec, space, model, modality, batch, result, failures, reported_models
        )
    return result


# A short name for graph nodes that already operate in the media namespace.
media_nulls = load_media_nulls

__all__ = [
    "REASON_EMPTY_SCOPE",
    "REASON_ENCODER_UNAVAILABLE",
    "REASON_NO_MEDIA_MODALITIES",
    "REASON_NULL_UNAVAILABLE",
    "REASON_PROBE_ENCODER_FAILURE",
    "REASON_TOO_FEW_VECTORS",
    "REASON_UNTRUSTWORTHY_SPACE",
    "MediaNulls",
    "load_media_nulls",
    "media_nulls",
]
