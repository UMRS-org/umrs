"""The media-null adapter scopes each served modality independently (D-60.4)."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
from umrs.knowledge.embedding_spaces import (
    EmbeddingSpace,
    EmbeddingSpaceError,
    UnregisteredEmbeddingModel,
    space_to_row,
)
from umrs.knowledge.retrieval import media_nulls
from umrs.knowledge.retrieval.calibrate import ENCODING_PROBE, NullStats
from umrs.knowledge.retrieval.types import RetrieveSpec

_MODEL = "omni-encoder"
_SPACE = EmbeddingSpace(
    space_id="omni",
    model_name=_MODEL,
    model_ref="org/omni",
    revision="r1",
    dimension=2,
    modalities=("image", "audio", "text"),
    query_prefix="media query: ",
)


class _Pool:
    def __init__(self) -> None:
        self.calls: list[tuple[Any, ...]] = []


class _RegistryCursor:
    def __init__(self, pool: Any) -> None:
        self.pool = pool

    def __enter__(self):
        return self

    def __exit__(self, *_args: Any) -> None:
        return None

    def execute(self, sql: str, params: tuple[Any, ...]) -> None:
        self.pool.calls.append((sql, params))

    def fetchall(self) -> list[tuple[Any, ...]]:
        return [space_to_row(space) for space in self.pool.spaces]


class _RegistryConnection:
    def __init__(self, pool: Any) -> None:
        self.pool = pool

    def __enter__(self):
        return self

    def __exit__(self, *_args: Any) -> None:
        return None

    def cursor(self) -> _RegistryCursor:
        return _RegistryCursor(self.pool)


class _RegistryPool:
    def __init__(self, spaces: list[EmbeddingSpace]) -> None:
        self.spaces = spaces
        self.calls: list[tuple[Any, ...]] = []

    def getconn(self) -> _RegistryConnection:
        return _RegistryConnection(self)

    def putconn(self, _conn: Any) -> None:
        return None


class _Encoder:
    model = _MODEL

    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.prefixes: list[str] = []

    def encode_queries(self, texts: Any, prefix: str = "") -> list[list[float]]:
        self.prefixes.append(prefix)
        if self.fail:
            raise RuntimeError("probe endpoint is down")
        return [[1.0, 0.0] for _text in texts]


def _spec() -> RetrieveSpec:
    return RetrieveSpec(
        queries=("find the figure",),
        project_id="project",
        graph_ids=("graph-b", "graph-a"),
        exclude_graph_ids=("graph-excluded",),
    )


def _patch_space(monkeypatch: pytest.MonkeyPatch, space: EmbeddingSpace = _SPACE) -> None:
    monkeypatch.setattr(media_nulls.ann, "query_space", lambda _pool, _model: space)


def test_media_nulls_are_scoped_per_modality(monkeypatch: pytest.MonkeyPatch):
    pool = _Pool()
    encoder = _Encoder()
    _patch_space(monkeypatch)
    signatures = {"image": (40, "stamp-image"), "audio": (41, "stamp-audio")}
    stats = {
        modality: NullStats(0.4 + index * 0.01, 0.02, 30, _MODEL)
        for index, modality in enumerate(signatures)
    }

    def scope_signature(_pool: Any, spec: RetrieveSpec, model: str, *, space: Any):
        pool.calls.append(("signature", spec.modality, model, space))
        return signatures[spec.modality]

    def null_for(
        _pool: Any,
        spec: RetrieveSpec,
        batch: Any,
        model: str,
        *,
        vectors: int,
        stamp: str | None,
    ):
        # Consume the same fingerprinted probe path as the real calibrator.
        probe_model, vectors_out, _reason = batch([ENCODING_PROBE])
        assert probe_model == model
        assert vectors_out is not None
        pool.calls.append(("null", spec.modality, vectors, stamp))
        return stats[spec.modality]

    monkeypatch.setattr(media_nulls.calibrate, "scope_signature", scope_signature)
    monkeypatch.setattr(media_nulls.calibrate, "null_for", null_for)

    result = media_nulls.load_media_nulls(pool, _spec(), encoder)

    assert (
        result.counts,
        result.signatures,
        result.scope_signatures,
        result.nulls,
        result.reasons,
        pool.calls,
        encoder.prefixes,
        result.nulls["image"] is stats["image"],
        result.nulls["audio"] is stats["audio"],
    ) == (
        {"image": 40, "audio": 41},
        signatures,
        signatures,
        stats,
        {},
        [
            ("signature", "image", _MODEL, _SPACE),
            ("null", "image", 40, "stamp-image"),
            ("signature", "audio", _MODEL, _SPACE),
            ("null", "audio", 41, "stamp-audio"),
        ],
        [_SPACE.query_prefix, _SPACE.query_prefix],
        True,
        True,
    )


def test_small_and_empty_scopes_keep_distinct_reasons(monkeypatch: pytest.MonkeyPatch):
    pool = _Pool()
    _patch_space(monkeypatch, replace(_SPACE, modalities=("image", "audio")))
    counts = {"image": (0, None), "audio": (29, "small-stamp")}
    monkeypatch.setattr(
        media_nulls.calibrate,
        "scope_signature",
        lambda _pool, spec, _model, **_kwargs: counts[spec.modality],
    )
    monkeypatch.setattr(media_nulls.calibrate, "null_for", lambda *_args, **_kwargs: None)

    result = media_nulls.load_media_nulls(pool, _spec(), _Encoder())

    assert result.nulls == {"image": None, "audio": None}
    assert result.reasons == {
        "image": media_nulls.REASON_EMPTY_SCOPE,
        "audio": media_nulls.REASON_TOO_FEW_VECTORS,
    }
    assert result.signatures == counts


def test_untrustworthy_space_is_not_replaced_by_a_fabricated_null(
    monkeypatch: pytest.MonkeyPatch,
):
    pool = _Pool()
    monkeypatch.setattr(
        media_nulls.ann,
        "query_space",
        lambda _pool, _model: (_ for _ in ()).throw(UnregisteredEmbeddingModel(_MODEL)),
    )
    called = False

    def null_for(*_args: Any, **_kwargs: Any):
        nonlocal called
        called = True
        return NullStats(0.4, 0.02, 30, _MODEL)

    monkeypatch.setattr(media_nulls.calibrate, "null_for", null_for)
    result = media_nulls.load_media_nulls(pool, _spec(), _Encoder())

    assert result.nulls == {}
    assert result.reason == media_nulls.REASON_UNTRUSTWORTHY_SPACE
    assert not called


def test_probe_encoder_failure_has_its_own_reason(monkeypatch: pytest.MonkeyPatch):
    pool = _Pool()
    _patch_space(monkeypatch, replace(_SPACE, modalities=("image",)))
    monkeypatch.setattr(
        media_nulls.calibrate,
        "scope_signature",
        lambda *_args, **_kwargs: (40, "stamp"),
    )

    def null_for(_pool: Any, _spec: Any, batch: Any, _model: str, **_kwargs: Any):
        batch([ENCODING_PROBE])
        return None

    monkeypatch.setattr(media_nulls.calibrate, "null_for", null_for)
    result = media_nulls.load_media_nulls(pool, _spec(), _Encoder(fail=True))

    assert result.nulls == {"image": None}
    assert result.reasons == {"image": media_nulls.REASON_PROBE_ENCODER_FAILURE}


def test_ambiguous_space_is_named_untrustworthy(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        media_nulls.ann,
        "query_space",
        lambda _pool, _model: (_ for _ in ()).throw(
            EmbeddingSpaceError("knowledge.embedding_space_ambiguous", "two spaces")
        ),
    )
    result = media_nulls.load_media_nulls(_Pool(), _spec(), _Encoder())
    assert result.unavailable_reason == media_nulls.REASON_UNTRUSTWORTHY_SPACE


def test_null_for_uses_the_selected_space_not_a_reresolved_registry_row(
    monkeypatch: pytest.MonkeyPatch,
):
    selected = replace(
        _SPACE, space_id="selected", revision="selected-r1", modalities=("image",)
    )
    other = replace(_SPACE, space_id="other", revision="other-r1")
    pool = _RegistryPool([other])
    seen: list[EmbeddingSpace] = []
    stats = NullStats(0.4, 0.02, 30, _MODEL)
    media_nulls.calibrate.clear_cache()
    monkeypatch.setattr(
        media_nulls.calibrate,
        "scope_signature",
        lambda *_args, **_kwargs: (40, "selected-stamp"),
    )

    def compute(_pool: Any, _spec: Any, _batch: Any, _model: str, *, space: Any):
        seen.append(space)
        return stats, (0.1, 0.2)

    monkeypatch.setattr(media_nulls.calibrate, "_compute", compute)
    try:
        result = media_nulls.load_media_nulls(
            pool, replace(_spec(), modality="image"), _Encoder(), space=selected
        )
    finally:
        media_nulls.calibrate.clear_cache()

    assert result.nulls["image"] is stats
    assert seen == [selected]
    assert not any("SELECT count(*)" in sql for sql, _params in pool.calls)
