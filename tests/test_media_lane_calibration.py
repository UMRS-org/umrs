"""The media lane wires scoped nulls to calibrated verdicts (D-60.4)."""

from __future__ import annotations

import json
from typing import Any

import pytest
from umrs.knowledge.embedding_spaces import EmbeddingSpace
from umrs.knowledge.retrieval import cutoff, media
from umrs.knowledge.retrieval.calibrate import NullStats
from umrs.knowledge.retrieval.media_nulls import MediaNulls
from umrs.knowledge.retrieval.types import RetrieveSpec

NULL = NullStats(mu=0.40, sigma=0.02, n=30, model="omni-encoder")
SPACE = EmbeddingSpace(
    space_id="omni",
    model_name="omni-encoder",
    dimension=2,
    modalities=("image",),
    query_prefix="media query: ",
)


@pytest.fixture(autouse=True)
def _defaults(monkeypatch: pytest.MonkeyPatch):
    for name in cutoff._DEFAULTS:
        monkeypatch.delenv(name, raising=False)


class _Encoder:
    model = "omni-encoder"

    def __init__(self) -> None:
        self.prefixes: list[str] = []

    def encode_queries(self, texts: Any, prefix: str = "") -> list[list[float]]:
        self.prefixes.append(prefix)
        return [[1.0, 0.0] for _text in texts]


class _Cursor:
    def __init__(self, pool: _Pool) -> None:
        self.pool = pool
        self.rows: list[tuple] = []

    def __enter__(self) -> _Cursor:
        return self

    def __exit__(self, *_args: Any) -> None:
        return None

    def execute(self, sql: str, params: tuple[Any, ...]) -> None:
        self.pool.calls.append((sql, params))
        if sql.startswith("SELECT n.node_id, a.metadata"):
            ids = params[0]
            self.rows = [row for row in self.pool.sources if row[0] in ids]
        elif "<=> %s::vector" in sql:
            self.rows = list(self.pool.nearest)
        else:
            raise AssertionError(f"unexpected media query: {sql}")

    def fetchall(self) -> list[tuple]:
        return self.rows


class _Connection:
    def __init__(self, pool: _Pool) -> None:
        self.pool = pool

    def __enter__(self) -> _Connection:
        return self

    def __exit__(self, *_args: Any) -> None:
        return None

    def cursor(self) -> _Cursor:
        return _Cursor(self.pool)


class _Pool:
    def __init__(
        self, nearest: list[tuple] | None = None, sources: list[tuple] | None = None
    ) -> None:
        self.nearest = nearest or []
        self.sources = sources or []
        self.calls: list[tuple[str, tuple[Any, ...]]] = []
        self.connection = _Connection(self)

    def getconn(self) -> _Connection:
        return self.connection

    def putconn(self, _connection: _Connection) -> None:
        return None


def _spec(query: str = "find the figure") -> RetrieveSpec:
    return RetrieveSpec(queries=(query,), project_id="project", graph_ids=("graph",))


def _content() -> str:
    return json.dumps(
        {
            "artifact_id": "artifact-1",
            "modality": "image",
            "t_start": 1.25,
            "t_end": 2.5,
        }
    )


def _patch_lane(
    monkeypatch: pytest.MonkeyPatch, pool: _Pool, loaded: MediaNulls
) -> tuple[_Encoder, dict[str, Any]]:
    encoder = _Encoder()
    calls: dict[str, Any] = {"encoder": 0, "space": 0, "nulls": []}

    def media_encoder(project_id: str) -> _Encoder:
        assert project_id == "project"
        calls["encoder"] += 1
        return encoder

    def query_space(actual_pool: Any, model: str) -> EmbeddingSpace:
        assert actual_pool is pool
        assert model == encoder.model
        calls["space"] += 1
        return SPACE

    def load_nulls(
        actual_pool: Any,
        spec: RetrieveSpec,
        actual_encoder: Any,
        *,
        space: EmbeddingSpace | None = None,
    ) -> MediaNulls:
        calls["nulls"].append((actual_pool, spec, actual_encoder, space))
        return loaded

    monkeypatch.setattr(media.media_embedding, "media_encoder", media_encoder)
    monkeypatch.setattr(media.ann, "query_space", query_space)
    monkeypatch.setattr(media.media_nulls, "load_media_nulls", load_nulls)
    return encoder, calls


def test_media_lane_reports_calibrated_hits(monkeypatch: pytest.MonkeyPatch):
    pool = _Pool(
        nearest=[("node-1", _content(), 0.54)],
        sources=[("node-1", "paper.pdf", "paper.pdf#page=7")],
    )
    encoder, calls = _patch_lane(
        monkeypatch, pool, MediaNulls(counts={"image": 30}, nulls={"image": NULL})
    )
    spec = _spec()

    hits, report = media.media_lane(pool, spec)

    (hit,) = hits
    assert (
        hit["source_id"],
        hit["source_name"],
        hit["source_ref"],
        hit["score"],
    ) == ("node-1", "paper.pdf", "paper.pdf#page=7", 0.46)
    assert hit["sufficiency"] == {
        "status": "sufficient",
        "basis": "z_null",
        "value": 3.0,
        "threshold": 3.0,
        "detail": "z_null 3.0000 vs 3",
    }
    assert {key: report[key] for key in ("status", "calibrated", "sufficiency", "n")} == {
        "status": "ok",
        "calibrated": True,
        "sufficiency": hit["sufficiency"],
        "n": 1,
    }
    assert isinstance(report["ms"], float) and "reason" not in report

    assert (calls["encoder"], calls["space"], calls["nulls"], encoder.prefixes) == (
        1,
        1,
        [(pool, spec, encoder, SPACE)],
        [SPACE.query_prefix],
    )


def test_nonsense_query_has_no_sufficient_media_hit(
    monkeypatch: pytest.MonkeyPatch,
):
    pool = _Pool(
        nearest=[
            ("node-1", _content(), 0.599),
            ("node-2", _content(), 0.601),
            ("node-3", _content(), 0.600),
        ]
    )
    _patch_lane(monkeypatch, pool, MediaNulls(counts={"image": 30}, nulls={"image": NULL}))

    hits, report = media.media_lane(pool, _spec("unrelated nonsense"))

    assert len(hits) == 3
    assert {(hit["sufficiency"]["status"], hit["sufficiency"]["basis"]) for hit in hits} == {
        ("insufficient", "z_null")
    }
    assert (
        report["sufficiency"]["status"],
        report["sufficiency"]["basis"],
        report["n"],
    ) == ("insufficient", "z_null", 3)
    assert "no sufficient media hit" in report["reason"]


@pytest.mark.parametrize("count", [30, 29])
def test_missing_or_small_null_never_promotes_a_hit(monkeypatch: pytest.MonkeyPatch, count: int):
    pool = _Pool(nearest=[("node-1", _content(), 0.01)])
    _patch_lane(
        monkeypatch,
        pool,
        MediaNulls(counts={"image": count}, nulls={"image": None}),
    )

    hits, report = media.media_lane(pool, _spec())

    assert hits[0]["score"] == 0.99
    assert hits[0]["sufficiency"]["status"] == "insufficient"
    assert hits[0]["sufficiency"]["basis"] == "no_null"
    assert report["sufficiency"]["status"] == "insufficient"
    assert report["calibrated"] is False
    assert report["reason"] == hits[0]["sufficiency"]["detail"]


def test_empty_media_scope_has_an_explicit_reason(monkeypatch: pytest.MonkeyPatch):
    pool = _Pool()
    _patch_lane(
        monkeypatch,
        pool,
        MediaNulls(counts={"image": 0}, nulls={"image": None}),
    )

    hits, report = media.media_lane(pool, _spec())

    assert hits == []
    assert report["status"] == "ok"
    assert report["n"] == 0
    assert report["sufficiency"]["status"] == "insufficient"
    assert report["sufficiency"]["basis"] == "no_vectors"
    assert "empty media scope" in report["reason"]


def test_encoder_failure_remains_a_bounded_lane_failure(
    monkeypatch: pytest.MonkeyPatch,
):
    def fail(_project_id: str) -> Any:
        raise RuntimeError("encoder unavailable " + "x" * 400)

    monkeypatch.setattr(media.media_embedding, "media_encoder", fail)

    hits, report = media.media_lane(_Pool(), _spec())

    assert hits == []
    assert report["status"] == "unavailable"
    assert report["reason"].startswith("encoder unavailable")
    assert len(report["reason"]) == 300
    assert report["n"] == 0
    assert isinstance(report["ms"], float)


def test_space_failure_remains_a_lane_failure(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(media.media_embedding, "media_encoder", lambda _project: _Encoder())

    def fail(_pool: Any, _model: str) -> Any:
        raise RuntimeError("space unavailable")

    monkeypatch.setattr(media.ann, "query_space", fail)

    hits, report = media.media_lane(_Pool(), _spec())

    assert hits == []
    assert report["status"] == "unavailable"
    assert report["reason"] == "space unavailable"
    assert report["n"] == 0
    assert isinstance(report["ms"], float)


@pytest.mark.parametrize(
    ("nulls", "reason"),
    [
        (MediaNulls(reason="encoder_unavailable"), "encoder_unavailable"),
        (MediaNulls(reason="untrustworthy_space"), "untrustworthy_space"),
        (
            MediaNulls(
                counts={"image": 30},
                nulls={"image": None},
                reasons={"image": "probe_encoder_failure"},
            ),
            "probe_encoder_failure",
        ),
    ],
)
def test_null_loader_encoder_and_space_failures_remain_lane_failures(
    monkeypatch: pytest.MonkeyPatch, nulls: MediaNulls, reason: str
):
    pool = _Pool(nearest=[("node-1", _content(), 0.01)])
    _patch_lane(monkeypatch, pool, nulls)

    hits, report = media.media_lane(pool, _spec())

    assert hits == []
    assert report["status"] == "unavailable"
    assert report["reason"] == reason
    assert report["n"] == 0
