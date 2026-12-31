"""The dense null, calibrated in process (ADR-093 D-3, C2; ADR-083 D-5).

Thirty fixed probes, about nothing a project holds, give the mean and spread
of an unrelated query's best cosine in a scope. The values are cached by
(project, graph set, space, vector count), so a re-embed invalidates them,
and no table is written.
"""

from __future__ import annotations

import json
import statistics
import zlib
from dataclasses import replace

import pytest
from umrs.knowledge.embedding_spaces import BUNDLED_SPACE, EmbeddingSpace, space_to_row
from umrs.knowledge.retrieval import calibrate
from umrs.knowledge.retrieval.calibrate import NULL_PROBES_V1, NullStats, null_for
from umrs.knowledge.retrieval.nonsense_eval import NONSENSE_EVAL_V1
from umrs.knowledge.retrieval.types import RetrieveSpec

_COSINES = [0.66 + 0.002 * i for i in range(30)]
_DUMMY_SPACE = EmbeddingSpace(space_id="test_dummy", model_name="m", dimension=2)


class _Pool:
    """Answers the count and the probe statement; records every call."""

    def __init__(self, count=500, cosines=_COSINES, spaces=None):
        self.count, self.cosines, self.calls = count, cosines, []
        self.spaces = list(spaces) if spaces is not None else [BUNDLED_SPACE, _DUMMY_SPACE]

    def getconn(self):
        return self

    def putconn(self, _conn):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def cursor(self):
        return self

    def execute(self, sql, params=None):
        self.calls.append((sql, tuple(params or ())))
        if "FROM knowledge_embedding_spaces" in sql:
            self.rows = [space_to_row(space) for space in self.spaces]
        elif "unnest(" in sql:
            self.rows = [(i, 1.0 - c) for i, c in enumerate(self.cosines)]
        else:
            self.rows = [(self.count,)]

    def fetchall(self):
        return self.rows


class _Encoder:
    def __init__(self, model="/models/e5-base-v2", fail=False):
        self.model, self.fail, self.calls, self.batches = model, fail, 0, []

    def __call__(self, texts):
        self.calls += 1
        self.batches.append(list(texts))
        if self.fail:
            return "", None, "query encoder unavailable (ConnectError)"
        return self.model, [[1.0, float(i)] for i in range(len(texts))], ""

    @property
    def computed(self) -> int:
        """How many times the 30 probes were encoded (a null computed)."""
        return sum(1 for batch in self.batches if len(batch) == len(NULL_PROBES_V1))


@pytest.fixture(autouse=True)
def _empty_cache():
    calibrate.clear_cache()
    yield
    calibrate.clear_cache()


def _spec(**overrides):
    return RetrieveSpec(**{"queries": ("q",), "project_id": "p1", **overrides})


def _normalized(probes: tuple[str, ...]) -> set[str]:
    return {probe.strip().lower() for probe in probes}


# ── the probe set ───────────────────────────────────────────────────────────


def test_thirty_distinct_probes():
    assert len(NULL_PROBES_V1) == 30 and len(set(NULL_PROBES_V1)) == 30
    assert calibrate.PROBES_VERSION == "null-v1"


def test_the_probes_are_disjoint_from_the_eval_nonsense_set():
    """Calibrating on the probes the gate scores would be circular."""
    assert NONSENSE_EVAL_V1
    assert not _normalized(NONSENSE_EVAL_V1) & _normalized(NULL_PROBES_V1)


# ── null_for ────────────────────────────────────────────────────────────────


def test_mu_and_sigma_are_the_probes_top_one_cosines():
    pool, encode = _Pool(), _Encoder()
    stats = null_for(pool, _spec(), encode, "/models/e5-base-v2", vectors=500)
    assert stats == NullStats(
        mu=pytest.approx(statistics.fmean(_COSINES)),
        sigma=pytest.approx(statistics.stdev(_COSINES)),
        n=30,
        model="e5-base-v2",
        probes_version="null-v1",
    )
    [(sql, params)] = [call for call in pool.calls if "unnest(" in call[0]]
    assert "unnest(%s::int[], %s::text[])" in sql and "n.content->>'kind' = 'chunk'" in sql
    assert params[-2] == list(range(30)) and len(params[-1]) == 30


def test_fewer_than_thirty_vectors_have_no_null():
    encode = _Encoder()
    assert null_for(_Pool(count=29), _spec(), encode, "m") is None
    assert encode.calls == 0


def test_the_null_is_cached_per_scope_and_a_re_embed_invalidates_it():
    pool, encode = _Pool(), _Encoder()
    first = null_for(pool, _spec(), encode, "/models/e5-base-v2", vectors=500)
    again = null_for(pool, _spec(), encode, "/opt/umrs/models/e5-base-v2", vectors=500)
    assert again is first and encode.computed == 1  # same space, same count
    null_for(pool, _spec(), encode, "/models/e5-base-v2", vectors=501)
    assert encode.computed == 2  # the vector count changed: recomputed
    null_for(pool, _spec(graph_ids=("g-1",)), encode, "/models/e5-base-v2", vectors=500)
    assert encode.computed == 3  # another graph set is another scope


def test_the_key_separates_projects_graph_sets_and_spaces():
    base = calibrate.scope_key(_spec(), "/models/e5-base-v2", 10)
    assert base[0] == "p1" and base[2:] == ("e5-base-v2", 10, None)
    assert calibrate.scope_key(_spec(), "/models/e5-base-v2", 10, "t2") != base
    assert (
        calibrate.scope_key(_spec(graph_ids=("b", "a")), "m", 10)[1]
        == calibrate.scope_key(_spec(graph_ids=("a", "b")), "m", 10)[1]
    )
    assert (
        calibrate.scope_key(_spec(graph_ids=()), "m", 10)[1]
        != calibrate.scope_key(_spec(), "m", 10)[1]
    )
    assert calibrate.scope_key(_spec(project_id="p2"), "/models/e5-base-v2", 10) != base


def test_an_encoder_outage_is_no_null_and_is_not_cached():
    pool = _Pool()
    assert null_for(pool, _spec(), _Encoder(fail=True), "/models/e5-base-v2", vectors=500) is None
    assert null_for(pool, _spec(), _Encoder(), "/models/e5-base-v2", vectors=500) is not None


def test_probes_from_another_space_are_refused():
    assert (
        null_for(
            _Pool(), _spec(), _Encoder(model="/models/bge-m3"), "/models/e5-base-v2", vectors=500
        )
        is None
    )


def test_probes_from_a_different_registered_space_with_the_same_basename_are_refused():
    query = EmbeddingSpace(space_id="query_space", model_name="/models/query/shared", dimension=2)
    probe = EmbeddingSpace(space_id="probe_space", model_name="/models/probe/shared", dimension=2)
    pool = _Pool(spaces=[query, probe])

    assert (
        null_for(pool, _spec(), _Encoder(model=probe.model_name), query.model_name, vectors=500)
        is None
    )
    assert not any("unnest(" in sql for sql, _params in pool.calls)


def test_the_count_is_read_when_the_caller_has_none():
    pool = _Pool(count=42)
    assert null_for(pool, _spec(), _Encoder(), "/models/e5-base-v2") is not None
    assert any(sql.startswith("SELECT count(*)") for sql, _params in pool.calls)


def _registered_space_calls(pool):
    registry = [call for call in pool.calls if "FROM knowledge_embedding_spaces" in call[0]]
    count = next(call for call in pool.calls if call[0].startswith("SELECT count(*)"))
    probe = next(call for call in pool.calls if "unnest(" in call[0])
    return registry, count, probe


def test_null_reads_use_registered_space_predicate():
    space = EmbeddingSpace(
        space_id="bge_m3",
        model_name="/models/bge-m3",
        dimension=3,
        legacy_names=("bge-legacy",),
    )
    pool = _Pool(spaces=[space])
    stats = null_for(pool, _spec(), _Encoder(model=space.model_name), space.model_name)

    assert stats is not None
    registry, count, probe = _registered_space_calls(pool)
    assert len(registry) == 1
    predicate = "e.model_name IN ('/models/bge-m3', 'bge-legacy')"
    assert (predicate in count[0], predicate in probe[0]) == (True, True)
    assert "e.model_name = %s" not in count[0] + probe[0]
    assert "(e.embedding)::vector(3)" in probe[0]
    assert "(t.v::vector)::vector(3)" in probe[0]
    assert count[1] == probe[1][1:-2]
    assert (probe[1][-2], len(probe[1][-1])) == (list(range(30)), 30)


def _assert_modality_count_reads(pools):
    calls = [
        (sql, params)
        for pool in pools
        for sql, params in pool.calls
        if sql.startswith("SELECT count(*)")
    ]
    scope_params = ("p1", "", [])
    assert [params for _sql, params in calls] == [
        scope_params,
        scope_params,
        ("image", *scope_params),
    ]
    assert ["e.modality = %s" in sql for sql, _params in calls] == [False, False, True]


def _assert_modality_probe_reads(pools):
    calls = [(sql, params) for pool in pools for sql, params in pool.calls if "unnest(" in sql]
    assert len(calls) == 2
    literals = ["[1.0," + repr(float(i)) + "]" for i in range(30)]
    scope_params = ("p1", "", [])
    for (sql, params), modality in zip(calls, ("text", "image"), strict=True):
        assert "e.modality = %s" in sql
        assert params == (modality, *scope_params, list(range(30)), literals)


def test_modality_scopes_null_calibration():
    model = "/models/e5-base-v2"
    text_spec, image_spec = _spec(modality="text"), _spec(modality="image")
    text_pool = _Pool()
    image_pool = _Pool(
        spaces=[replace(BUNDLED_SPACE, modalities=("text", "image"))],
        cosines=_other_cosines(),
    )
    encode = _Encoder(model=model)

    text_null = null_for(text_pool, text_spec, encode, model)
    assert null_for(text_pool, text_spec, encode, model) is text_null
    image_null = null_for(image_pool, image_spec, encode, model)

    assert (text_null is not None, image_null is not None) == (True, True)
    assert image_null is not text_null
    assert image_null.mu > text_null.mu
    assert encode.computed == 2  # the cached text null was not reused for image
    text_key = calibrate.scope_key(text_spec, model, 500)
    image_key = calibrate.scope_key(image_spec, model, 500)
    assert image_key != text_key
    assert image_key == (*text_key, "image")
    _assert_modality_count_reads((text_pool, image_pool))
    _assert_modality_probe_reads((text_pool, image_pool))


def test_null_cache_separates_ambient_visibility():
    encode = _Encoder()
    excluded_spec = _spec(include_ambient=False)
    included_spec = replace(excluded_spec, include_ambient=True)
    assert calibrate.scope_key(excluded_spec, E5, 500) != calibrate.scope_key(
        included_spec, E5, 500
    )

    excluded = null_for(_Pool(), excluded_spec, encode, E5, vectors=500, stamp="t1")
    included = null_for(
        _Pool(cosines=_other_cosines()), included_spec, encode, E5, vectors=500, stamp="t1"
    )
    assert encode.computed == 2
    assert included is not excluded
    assert included.mu == pytest.approx(statistics.fmean(_other_cosines()))

    # Once both entries exist, either visibility scope still hits its own null.
    assert (
        null_for(
            _Pool(cosines=_other_cosines()),
            excluded_spec,
            encode,
            E5,
            vectors=500,
            stamp="t1",
        )
        is excluded
    )
    assert null_for(_Pool(), included_spec, encode, E5, vectors=500, stamp="t1") is included
    assert encode.computed == 2


def test_the_cache_separates_resolved_spaces_with_the_same_model_basename():
    first_space = EmbeddingSpace(space_id="space_a", model_name="/models/a/shared", dimension=2)
    second_space = EmbeddingSpace(space_id="space_b", model_name="/models/b/shared", dimension=2)
    first_pool = _Pool(spaces=[first_space])
    second_pool = _Pool(spaces=[second_space], cosines=[value + 0.01 for value in _COSINES])

    first = null_for(
        first_pool,
        _spec(),
        _Encoder(model=first_space.model_name),
        first_space.model_name,
        vectors=500,
    )
    second = null_for(
        second_pool,
        _spec(),
        _Encoder(model=second_space.model_name),
        second_space.model_name,
        vectors=500,
    )

    assert first is not None and second is not None and second.mu > first.mu
    assert any("unnest(" in sql for sql, _params in second_pool.calls)


def test_a_changed_encoder_revision_recomputes_the_null():
    first_space = replace(BUNDLED_SPACE, revision="revision-a")
    second_space = replace(first_space, revision="revision-b")
    encode = _Encoder(model=first_space.model_name)

    first = null_for(
        _Pool(spaces=[first_space]),
        _spec(),
        encode,
        first_space.model_name,
        vectors=500,
        stamp="t1",
    )
    changed_cosines = [value + 0.01 for value in _COSINES]
    second = null_for(
        _Pool(spaces=[second_space], cosines=changed_cosines),
        _spec(),
        encode,
        second_space.model_name,
        vectors=500,
        stamp="t1",
    )

    assert second is not first and encode.computed == 2
    assert second.mu == pytest.approx(statistics.fmean(changed_cosines))
    again = null_for(
        _Pool(spaces=[second_space]),
        _spec(),
        encode,
        second_space.model_name,
        vectors=500,
        stamp="t1",
    )
    assert again is second and encode.computed == 2


@pytest.mark.parametrize(
    ("field", "changed"),
    [
        ("model_ref", "org/another-encoder"),
        ("dimension", BUNDLED_SPACE.dimension + 1),
        ("query_prefix", "another query: "),
        ("document_prefix", "another passage: "),
    ],
)
def test_a_changed_registry_encoder_identity_recomputes_the_null(field, changed):
    changed_space = replace(BUNDLED_SPACE, **{field: changed})
    encode = _Encoder(model=BUNDLED_SPACE.model_name)

    first = null_for(
        _Pool(), _spec(), encode, BUNDLED_SPACE.model_name, vectors=500, stamp="t1"
    )
    changed_cosines = [value + 0.01 for value in _COSINES]
    second = null_for(
        _Pool(spaces=[changed_space], cosines=changed_cosines),
        _spec(),
        encode,
        changed_space.model_name,
        vectors=500,
        stamp="t1",
    )

    assert second is not first and encode.computed == 2
    assert second.mu == pytest.approx(statistics.fmean(changed_cosines))


def test_the_lru_holds_at_most_its_size(monkeypatch):
    monkeypatch.setattr(calibrate, "CACHE_SIZE", 2)
    pool, encode = _Pool(), _Encoder()
    for count in (100, 101, 102):
        null_for(pool, _spec(), encode, "/models/e5-base-v2", vectors=count)
    assert len(calibrate._CACHE) == 2
    null_for(pool, _spec(), encode, "/models/e5-base-v2", vectors=100)
    assert encode.calls == 4  # the oldest was evicted


# ── the report CLI ──────────────────────────────────────────────────────────


def test_the_cli_prints_the_null_of_a_project(capsys):
    code = calibrate.main(["--project", "p1"], pool=_Pool(), encode=_Encoder())
    out = json.loads(capsys.readouterr().out)
    assert code == 0 and out["project"] == "p1" and out["vectors"] == 500
    assert out["null"]["n"] == 30 and out["space"] == "e5-base-v2"
    assert out["modality"] == "text"


def test_cli_forwards_requested_modality(capsys):
    pool = _Pool(spaces=[replace(BUNDLED_SPACE, modalities=("text", "image"))])
    code = calibrate.main(["--project", "p1", "--modality", "image"], pool=pool, encode=_Encoder())
    out = json.loads(capsys.readouterr().out)

    assert code == 0 and out["modality"] == "image"
    count = next(call for call in pool.calls if call[0].startswith("SELECT count(*)"))
    probe = next(call for call in pool.calls if "unnest(" in call[0])
    assert count[1][0] == "image"
    assert probe[1][0] == "image"


def test_the_cli_says_why_there_is_no_null(capsys):
    code = calibrate.main(["--project", "p1"], pool=_Pool(count=3), encode=_Encoder())
    out = json.loads(capsys.readouterr().out)
    assert code == 1 and out["null"] is None and "fewer than 30" in out["reason"]


# ── review fix (2026-10-10): a same-count re-embed invalidates the null ─────


class _StampedPool(_Pool):
    """The count statement also returns the scope's last re-embed time."""

    def __init__(self, stamps):
        super().__init__()
        self.stamps = list(stamps)

    def execute(self, sql, params=None):
        super().execute(sql, params)
        if sql.startswith("SELECT count(*)"):
            self.rows = [(self.count, self.stamps.pop(0))]


def test_a_same_count_re_embed_recomputes_the_null():
    """core-11: re-embedding keeps the count; updated_at moves (store upsert)."""
    pool, encode = _StampedPool(["2026-10-10 01:00", "2026-10-10 02:00"]), _Encoder()
    null_for(pool, _spec(), encode, "/models/e5-base-v2")
    null_for(pool, _spec(), encode, "/models/e5-base-v2")
    assert encode.calls == 2
    count_sql = next(sql for sql, _params in pool.calls if sql.startswith("SELECT count(*)"))
    assert count_sql.startswith("SELECT count(*), max(e.updated_at) FROM")


def test_the_dense_lanes_stamp_keys_the_null_too():
    pool, encode = _Pool(), _Encoder()
    first = null_for(pool, _spec(), encode, "/models/e5-base-v2", vectors=500, stamp="t1")
    again = null_for(pool, _spec(), encode, "/models/e5-base-v2", vectors=500, stamp="t1")
    assert again is first and encode.computed == 1
    null_for(pool, _spec(), encode, "/models/e5-base-v2", vectors=500, stamp="t2")
    assert encode.computed == 2


# ── review fix (2026-10-10, fix-regressions-7): the query encoding ──────────
#
# UMRS_RAG_QUERY_PREFIX=fixed|b0 changes how the rag service encodes queries;
# `standalone.sh up` recreates only the rag container, so the umrs process
# kept a null computed under the other encoding (same project, graphs,
# space, count and stamp): 3 of 30 nonsense probes rose to partial.

E5 = "/opt/umrs/models/e5-base-v2"


class _TextEncoder:
    """Vectors from the text and the encoding (``shift``), like a prefix switch."""

    def __init__(self, shift=0.0, noise=0.0):
        self.shift, self.noise, self.batches = shift, noise, []

    def __call__(self, texts):
        self.batches.append(list(texts))
        return E5, [self.vector(t) for t in texts], ""

    def vector(self, text):
        return [1.0, self.shift + (zlib.crc32(text.encode()) % 100) / 100 + self.noise]

    @property
    def computed(self) -> int:
        return sum(1 for batch in self.batches if len(batch) == len(NULL_PROBES_V1))


def _other_cosines():
    return [0.70 + 0.001 * i for i in range(30)]


def test_a_changed_query_encoding_recomputes_the_null():
    fixed, b0 = _TextEncoder(shift=0.0), _TextEncoder(shift=0.5)
    first = null_for(_Pool(), _spec(), b0, E5, vectors=500, stamp="t1")
    again = null_for(_Pool(cosines=_other_cosines()), _spec(), fixed, E5, vectors=500, stamp="t1")
    assert fixed.computed == 1 and again != first
    assert again.mu == pytest.approx(statistics.fmean(_other_cosines()))
    # ... and the new encoding's null is the one cached now.
    assert null_for(_Pool(), _spec(), _TextEncoder(shift=0.0), E5, vectors=500, stamp="t1") is again


def test_the_same_encoding_keeps_the_cached_null_despite_float_noise():
    first = null_for(_Pool(), _spec(), _TextEncoder(), E5, vectors=500, stamp="t1")
    noisy = _TextEncoder(noise=1e-7)
    assert null_for(_Pool(), _spec(), noisy, E5, vectors=500, stamp="t1") is first
    assert noisy.computed == 0 and noisy.batches == [[calibrate.ENCODING_PROBE]]


def test_no_fingerprint_means_no_cached_null_is_trusted():
    null_for(_Pool(), _spec(), _Encoder(), "/models/e5-base-v2", vectors=500)
    down = _Encoder(fail=True)
    assert null_for(_Pool(), _spec(), down, "/models/e5-base-v2", vectors=500) is None


def test_a_fingerprinted_encoder_carries_the_probe_in_the_query_batch():
    inner = _TextEncoder()
    encode = calibrate.FingerprintedEncoder(inner)
    model, vectors, reason = encode(["q1", "q2"])
    assert inner.batches == [["q1", "q2", calibrate.ENCODING_PROBE]]
    assert (model, vectors, reason) == (E5, [inner.vector("q1"), inner.vector("q2")], "")
    assert encode.encoding_probe == inner.vector(calibrate.ENCODING_PROBE)
    first = null_for(_Pool(), _spec(), encode, E5, vectors=500, stamp="t1")
    assert inner.computed == 1 and inner.batches[-1] == list(NULL_PROBES_V1)  # never 31
    encode(["q3"])
    calls = len(inner.batches)
    assert null_for(_Pool(), _spec(), encode, E5, vectors=500, stamp="t1") is first
    assert len(inner.batches) == calls  # the hit needed no call of its own


def test_a_fingerprinted_encoder_passes_an_outage_or_a_short_answer_through():
    outage = calibrate.FingerprintedEncoder(_Encoder(fail=True))
    assert outage(["q"]) == ("", None, "query encoder unavailable (ConnectError)")
    assert outage.encoding_probe is None
    short = calibrate.FingerprintedEncoder(lambda _texts: (E5, [[1.0, 0.0]], ""))
    assert short(["q"]) == (E5, None, "query encoder returned 1 vectors for 2 texts")
