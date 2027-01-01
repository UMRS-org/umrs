"""Media nulls use media nodes in their resolved embedding space (D-60.4)."""

from __future__ import annotations

import statistics
from dataclasses import replace
from typing import Any

import pytest
from umrs.knowledge.embedding_spaces import (
    EmbeddingSpace,
    EmbeddingSpaceError,
    UnregisteredEmbeddingModel,
    space_to_row,
)
from umrs.knowledge.retrieval.calibrate import NULL_PROBES_V1, null_for
from umrs.knowledge.retrieval.types import RetrieveSpec

_MODEL = "omni-encoder"
_SPACE = EmbeddingSpace(
    space_id="omni",
    model_name=_MODEL,
    model_ref="org/omni",
    revision="r1",
    dimension=3,
    modalities=("image", "audio"),
)
_COSINES = [0.4 + 0.005 * i for i in range(30)]


class _Pool:
    def __init__(
        self,
        *,
        spaces: list[EmbeddingSpace] | None = None,
        count: int = 30,
        cosines: list[float] | None = None,
    ) -> None:
        self.spaces = [_SPACE] if spaces is None else spaces
        self.count = count
        self.cosines = _COSINES if cosines is None else cosines
        self.calls: list[tuple[str, tuple[Any, ...]]] = []

    def getconn(self):
        return self.connection()

    def connection(self):
        pool = self

        class _Connection:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def cursor(self):
                return self

            def execute(self, sql, params=()):
                pool.calls.append((sql, tuple(params)))
                if "FROM knowledge_embedding_spaces" in sql:
                    self.rows = [space_to_row(space) for space in pool.spaces]
                elif sql.startswith("SELECT count(*)"):
                    self.rows = [(pool.count, "2027-01-02T00:00:00Z")]
                else:
                    self.rows = [(i, 1.0 - cosine) for i, cosine in enumerate(pool.cosines)]

            def fetchall(self):
                return self.rows

        return _Connection()

    def putconn(self, _conn):
        pass


class _Encoder:
    def __init__(self, offset: float = 0.0, model: str = _MODEL) -> None:
        self.offset = offset
        self.model = model
        self.computed = 0

    def __call__(self, texts):
        self.computed += 1
        return self.model, [[1.0, float(i) + self.offset, 0.0] for i in range(len(texts))], ""


def _spec(**changes) -> RetrieveSpec:
    values = {
        "queries": ("unrelated",),
        "project_id": "project-media",
        "graph_ids": ("graph-b", "graph-a"),
        "exclude_graph_ids": ("graph-excluded",),
        "modality": "image",
    }
    values.update(changes)
    return RetrieveSpec(**values)


def _probe_call(pool: _Pool) -> tuple[str, tuple[Any, ...]]:
    return next(call for call in pool.calls if "unnest(" in call[0])


def _assert_media_scope_sql(sql: str) -> None:
    assert "n.content->>'kind' = 'media'" in sql
    assert "n.content->>'kind' = 'chunk'" not in sql
    assert "n.graph_id = ANY(%s)" in sql
    assert "n.graph_id <> ALL(%s)" in sql
    assert "n.visibility" in sql
    assert "knowledge_artifacts alive" in sql
    assert "e.model_name IN ('omni-encoder')" in sql


def _probe_count(pool: _Pool) -> int:
    return len([call for call in pool.calls if "unnest(" in call[0]])


def _assert_media_probe_params(params: tuple[Any, ...]) -> None:
    scope_params = (
        ["graph-b", "graph-a"],
        ["graph-b", "graph-a"],
        "",
        [],
        ["graph-excluded"],
    )
    assert params[:6] == ("image", *scope_params)
    assert params[-2] == list(range(len(NULL_PROBES_V1)))
    assert len(params[-1]) == len(NULL_PROBES_V1)


def test_media_null_uses_media_nodes_and_scope():
    pool = _Pool()
    stats = null_for(pool, _spec(), _Encoder(), _MODEL)

    assert stats is not None
    assert stats.n == 30
    assert stats.mu == pytest.approx(statistics.fmean(_COSINES))
    assert stats.sigma == pytest.approx(statistics.stdev(_COSINES))
    count_sql, count_params = next(call for call in pool.calls if call[0].startswith("SELECT count(*)"))
    probe_sql, probe_params = _probe_call(pool)
    _assert_media_scope_sql(count_sql)
    _assert_media_scope_sql(probe_sql)
    assert count_params == probe_params[:6]
    _assert_media_probe_params(probe_params[:6] + probe_params[-2:])


def test_fewer_than_thirty_media_vectors_have_no_null():
    pool = _Pool(count=29)
    assert null_for(pool, _spec(), _Encoder(), _MODEL) is None
    assert not any("unnest(" in sql for sql, _params in pool.calls)


def test_changed_encoder_fingerprint_does_not_reuse_media_null():
    pool = _Pool()
    first = null_for(pool, _spec(), _Encoder(), _MODEL)
    second = null_for(pool, _spec(), _Encoder(offset=0.25), _MODEL)
    assert first is not None and second is not None
    assert second is not first


@pytest.mark.parametrize(
    "spaces",
    [
        [],
        [replace(_SPACE, status="retired")],
        [_SPACE, replace(_SPACE, space_id="omni_other")],
    ],
    ids=["unregistered", "inactive", "ambiguous"],
)
def test_untrustworthy_media_space_has_no_null(spaces):
    pool = _Pool(spaces=spaces)
    assert null_for(pool, _spec(), _Encoder(), _MODEL) is None
    assert not any("unnest(" in sql for sql, _params in pool.calls)


@pytest.mark.parametrize(
    ("spaces", "error"),
    [
        ([], UnregisteredEmbeddingModel),
        ([_SPACE, replace(_SPACE, space_id="omni_copy")], EmbeddingSpaceError),
    ],
)
def test_text_registry_errors_still_propagate(spaces, error):
    with pytest.raises(error):
        null_for(_Pool(spaces=spaces), _spec(modality="text"), _Encoder(), _MODEL)


def test_ambiguous_probe_encoder_space_has_no_media_null():
    probe = replace(_SPACE, space_id="probe", model_name="probe-encoder")
    pool = _Pool(spaces=[_SPACE, probe, replace(probe, space_id="probe_copy")])

    assert null_for(pool, _spec(), _Encoder(model="probe-encoder"), _MODEL) is None
    assert not any("unnest(" in sql for sql, _params in pool.calls)


def test_modality_and_space_changes_do_not_reuse_media_null():
    pool = _Pool()
    image = null_for(pool, _spec(), _Encoder(), _MODEL)
    audio = null_for(pool, _spec(modality="audio"), _Encoder(), _MODEL)
    other_space = replace(_SPACE, space_id="omni_other", model_name="other-omni")
    other_pool = _Pool(spaces=[other_space])
    other = null_for(other_pool, _spec(), _Encoder(model="other-omni"), "other-omni")
    assert image is not None
    assert audio is not None
    assert other is not None
    assert len({id(image), id(audio), id(other)}) == 3
    assert _probe_count(pool) == 2
    assert _probe_count(other_pool) == 1


def test_media_and_text_caches_are_separate():
    text_space = replace(_SPACE, modalities=("text", "image"))
    pool = _Pool(spaces=[text_space])
    media = null_for(pool, _spec(), _Encoder(), _MODEL)
    text = null_for(pool, _spec(modality="text"), _Encoder(), _MODEL)
    assert media is not None and text is not None and text is not media
    # The first probe is media; the most recent probe is text.
    text_sql, _params = [call for call in pool.calls if "unnest(" in call[0]][-1]
    assert "n.content->>'kind' = 'chunk'" in text_sql
    assert "n.content->>'kind' = 'media'" not in text_sql
