"""Embedding batching and I/O-compute pipelining (plan U1 A4).

Port of upstream c321d4f3, 898aac2d, 5894c924, e7b09f59, 384be72f and the
core part of 30ad54f4: the backend's one entry point is the batch path,
``UMRS_INFERENCE_BATCH_SIZE`` caps each forward pass, the S3 load of batch
N+1 overlaps the compute of batch N, an object that cannot be read fails its bucket
only and no prefetch thread outlives the call. Hermetic: S3 loads and the model are
fakes; nothing touches the network or a database.
"""

from __future__ import annotations

import io
import logging
import math
import threading
import time
from concurrent.futures import Future

import pytest
from PIL import Image
from umrs.inference import embedding_backend, embeddings

_PREFETCH_THREAD = "umrs-embed-prefetch"


class _FakeModel:
    model_name = "fake-model"
    type = None
    return_type = "embedding"

    def __init__(self, on_call=None):
        self.calls: list[list] = []
        self._on_call = on_call

    def compute_embeddings(self, objects):
        self.calls.append(list(objects))
        if self._on_call is not None:
            self._on_call(len(self.calls))
        return [f"emb:{obj}" for obj in objects]


class _DirectFakeModel:
    model_name = "direct-model"
    type = "user_script"
    return_type = "embedding"

    def compute_embeddings(self, _s3_connection, s3_keys, _path_to_bucket,
                           _output_bucket, skip_existing=True):
        self.skip_existing = skip_existing
        return (
            [[float(index), float(len(key))] for index, key in enumerate(s3_keys)],
            [f"checksum-{key}" for key in s3_keys],
            [{"source_key": key} for key in s3_keys],
            [None] * len(s3_keys),
        )


class _Loader:
    """Stands in for ``load_data_from_s3``: one object per key, in order."""

    def __init__(self, on_load=None):
        self.calls: list[tuple[str, list]] = []
        self._on_load = on_load

    def __call__(self, _s3, bucket, keys, _modality):
        self.calls.append((bucket, list(keys)))
        if self._on_load is not None:
            self._on_load(len(self.calls), bucket, keys)
        objects = [f"{bucket}/{key}" for key in keys]
        return objects, [{} for _ in keys], [f"etag-{k}" for k in keys], [1] * len(keys), False


class _Store:
    def __init__(self):
        self.calls: list[dict] = []

    def __call__(
        self,
        _data_base,
        embeddings,
        _table_name,
        bucket,
        keys,
        saved,
        _modality,
        checksums,
        _model_name,
        **_kwargs,
    ):
        self.calls.append(
            {
                "bucket": bucket,
                "keys": list(keys),
                "embeddings": list(embeddings),
                "checksums": list(checksums),
                "saved": list(saved),
            }
        )


class _MetadataStore:
    def __init__(self):
        self.rows = []

    def __call__(self, *_args, metadata_list, **_kwargs):
        self.rows.extend(metadata_list)


def _item(bucket, n_keys, model):
    return {
        "path_to_bucket": bucket,
        "s3_keys": [f"k{i}" for i in range(n_keys)],
        "data_base": None,
        "table_name": f"t_{bucket}",
        "model": model,
        "device": "cpu",
        "modality_name": "image",
        "s3_connection": object(),
        "output_bucket": None,
        "task": None,
        "skip_existing": True,
    }


@pytest.fixture
def loader(monkeypatch):
    fake = _Loader()
    monkeypatch.setattr(embeddings, "load_data_from_s3", fake)
    return fake


def test_direct_compute_batch_preserves_lineage_metadata():
    store = _MetadataStore()
    item = _item("direct", 2, _DirectFakeModel())
    item.update(
        indexing_job_id="indexing-job-1",
        model_version="model-version-1",
        model_path="models/direct-model",
    )

    assert embeddings.compute_and_store_embedding_batch([item], store_fn=store) == [True]

    assert store.rows == [
        {
            "source_key": key,
            "indexing_job_id": "indexing-job-1",
            "model_version": "model-version-1",
            "model_path": "models/direct-model",
            "embedding_dimension": 2,
        }
        for key in ("k0", "k1")
    ]


def test_direct_compute_batch_omits_unsupplied_lineage_metadata():
    store = _MetadataStore()

    assert embeddings.compute_and_store_embedding_batch(
        [_item("direct", 1, _DirectFakeModel())], store_fn=store,
    ) == [True]

    assert store.rows == [{"source_key": "k0"}]


def _prefetch_threads():
    return [t for t in threading.enumerate() if t.name == _PREFETCH_THREAD]


def test_batch_size_caps_each_forward_pass(monkeypatch, loader):
    monkeypatch.setenv("UMRS_INFERENCE_BATCH_SIZE", "4")
    model, store = _FakeModel(), _Store()
    items = [_item("a", 3, model), _item("b", 4, model), _item("c", 3, model)]

    results = embeddings.compute_and_store_embedding_batch(items, store_fn=store)

    assert results == [True, True, True]
    assert len(model.calls) == math.ceil(10 / 4)
    assert [len(call) for call in model.calls] == [4, 4, 2]
    # Each slice is stored after its forward pass: "b" and "c" span two slices.
    assert [(c["bucket"], c["keys"]) for c in store.calls] == [
        ("a", ["k0", "k1", "k2"]), ("b", ["k0"]),
        ("b", ["k1", "k2", "k3"]), ("c", ["k0"]),
        ("c", ["k1", "k2"]),
    ]
    # Put together, each item's embeddings are stored in key order.
    assert _stored_per_bucket(store) == [_expected_store(i) for i in items]


def _stored_per_bucket(store):
    """Store calls merged per bucket (in order): (bucket, embeddings, checksums, saved)."""
    merged: dict[str, list] = {}
    for call in store.calls:
        rows = merged.setdefault(call["bucket"], [[], [], []])
        rows[0] += call["embeddings"]
        rows[1] += call["checksums"]
        rows[2] += call["saved"]
    return [(bucket, *rows) for bucket, rows in merged.items()]


def _expected_store(item):
    keys = item["s3_keys"]
    bucket = item["path_to_bucket"]
    return (
        bucket,
        [f"emb:{bucket}/{k}" for k in keys],
        [f"etag-{k}" for k in keys],
        [None] * len(keys),
    )


def _forward_sizes(monkeypatch, raw):
    """Forward-pass sizes for 65 objects spread over three items."""
    if raw is None:
        monkeypatch.delenv("UMRS_INFERENCE_BATCH_SIZE", raising=False)
    else:
        monkeypatch.setenv("UMRS_INFERENCE_BATCH_SIZE", raw)
    model, store = _FakeModel(), _Store()
    items = [_item("a", 30, model), _item("b", 30, model), _item("c", 5, model)]
    results = embeddings.compute_and_store_embedding_batch(items, store_fn=store)
    assert results == [True, True, True]
    assert _stored_per_bucket(store) == [_expected_store(i) for i in items]
    return [len(call) for call in model.calls]


@pytest.mark.parametrize("raw", [None, "", "  "])
def test_unset_knob_caps_at_the_default(monkeypatch, loader, raw):
    """UMRS-org/umrs#168: several clients' requests are grouped by model, so
    an unset (or blank) knob must not mean one unbounded forward pass."""
    assert embeddings.DEFAULT_INFERENCE_BATCH_SIZE == 64
    assert _forward_sizes(monkeypatch, raw) == [64, 1]


def test_explicit_zero_keeps_one_forward_pass(monkeypatch, loader):
    assert _forward_sizes(monkeypatch, "0") == [65]


@pytest.mark.parametrize("raw", ["abc", "-3", "2.5"])
def test_invalid_knob_falls_back_with_warning(monkeypatch, caplog, raw):
    monkeypatch.setenv("UMRS_INFERENCE_BATCH_SIZE", raw)
    with caplog.at_level(logging.WARNING, logger=embeddings.logger.name):
        assert embeddings.inference_batch_size() == 64
        assert embeddings.inference_batch_size(32) == 32
    assert any("UMRS_INFERENCE_BATCH_SIZE" in r.getMessage() for r in caplog.records)


def test_valid_knob_values(monkeypatch):
    monkeypatch.setenv("UMRS_INFERENCE_BATCH_SIZE", " 64 ")
    assert embeddings.inference_batch_size() == 64
    monkeypatch.setenv("UMRS_INFERENCE_BATCH_SIZE", "0")
    assert embeddings.inference_batch_size() == 0


def test_environment_wins_over_the_fallback(monkeypatch):
    """The server passes ``--batch-size`` as the fallback (#168)."""
    monkeypatch.setenv("UMRS_INFERENCE_BATCH_SIZE", "7")
    assert embeddings.inference_batch_size(32) == 7
    monkeypatch.setenv("UMRS_INFERENCE_BATCH_SIZE", "0")
    assert embeddings.inference_batch_size(32) == 0
    monkeypatch.delenv("UMRS_INFERENCE_BATCH_SIZE")
    assert embeddings.inference_batch_size(32) == 32
    assert embeddings.inference_batch_size(0) == 0


def test_backend_batches_by_the_knob(monkeypatch, loader):
    monkeypatch.setenv("UMRS_INFERENCE_BATCH_SIZE", "2")
    model, store = _FakeModel(), _Store()
    monkeypatch.setattr(embeddings, "_resolve_store_fn", lambda _fn: store)
    backend = embedding_backend.LocalEmbeddingBackend()

    assert backend.compute_and_store_batch([_item("bucket", 5, model)]) == [True]
    assert [len(c) for c in model.calls] == [2, 2, 1]
    assert _stored_per_bucket(store)[0][1] == [f"emb:bucket/k{i}" for i in range(5)]


def test_backend_has_only_the_batch_entry_point():
    """The single-item compute_and_store had no caller and was removed (review U1)."""
    assert not hasattr(embedding_backend.LocalEmbeddingBackend, "compute_and_store")


def test_pipeline_loads_next_batch_while_computing(monkeypatch):
    """Batch 2 is loaded while batch 1 is still in the forward pass."""
    monkeypatch.setenv("UMRS_INFERENCE_BATCH_SIZE", "2")
    second_loaded = threading.Event()
    overlapped: list[bool] = []

    def on_load(n, bucket, keys):
        if n == 2:
            second_loaded.set()

    def on_call(n):
        if n == 1:
            overlapped.append(second_loaded.wait(timeout=5))

    monkeypatch.setattr(embeddings, "load_data_from_s3", _Loader(on_load))
    model, store = _FakeModel(on_call), _Store()

    embeddings.compute_and_store_embedding_batch([_item("a", 6, model)], store_fn=store)

    assert overlapped == [True]


def test_pipeline_preserves_order_under_jittery_io(monkeypatch):
    monkeypatch.setenv("UMRS_INFERENCE_BATCH_SIZE", "3")

    def on_load(n, bucket, keys):
        time.sleep(0.002 * (n % 3))

    monkeypatch.setattr(embeddings, "load_data_from_s3", _Loader(on_load))
    model, store = _FakeModel(), _Store()
    items = [_item("a", 5, model), _item("b", 1, model), _item("c", 7, model)]

    embeddings.compute_and_store_embedding_batch(items, store_fn=store)

    flat = [obj for call in model.calls for obj in call]
    assert flat == [f"{i['path_to_bucket']}/{k}" for i in items for k in i["s3_keys"]]
    assert _stored_per_bucket(store) == [_expected_store(i) for i in items]


def test_a_store_that_fails_gives_up_its_bucket_only(monkeypatch):
    """The failure used to end the whole job, the buckets of other users too."""
    monkeypatch.setenv("UMRS_INFERENCE_BATCH_SIZE", "2")

    def on_load(n, bucket, keys):
        if bucket == "a" and n >= 2:
            raise ConnectionError("s3 down")

    loader = _Loader(on_load)
    monkeypatch.setattr(embeddings, "load_data_from_s3", loader)
    model, store, done = _FakeModel(), _Store(), []

    results = embeddings.compute_and_store_embedding_batch(
        [_item("a", 8, model), _item("b", 2, model)], store_fn=store,
        on_bucket_done=lambda i, ok: done.append((i, ok)),
    )

    assert results == [False, True]
    assert done == [(0, False), (1, True)]
    # Slices are stored as they are computed: the first one of "a" is kept.
    assert [(c["bucket"], c["keys"]) for c in store.calls] == [
        ("a", ["k0", "k1"]), ("b", ["k0", "k1"]),
    ]
    assert [bucket for bucket, _keys in loader.calls] == ["a", "a", "b"]  # asked once more only
    assert _prefetch_threads() == []


def test_an_unreadable_object_fails_its_bucket_and_the_rest_is_stored(monkeypatch):
    monkeypatch.setenv("UMRS_INFERENCE_BATCH_SIZE", "0")

    def on_load(_n, bucket, keys):
        if bucket == "a" and "k1" in keys:
            raise ValueError("not an image")

    monkeypatch.setattr(embeddings, "load_data_from_s3", _Loader(on_load))
    model, store = _FakeModel(), _Store()

    results = embeddings.compute_and_store_embedding_batch(
        [_item("a", 3, model), _item("b", 2, model)], store_fn=store
    )

    assert results == [False, True]
    assert len(model.calls) == 1
    assert [(c["bucket"], c["keys"], c["embeddings"], c["checksums"]) for c in store.calls] == [
        ("a", ["k0", "k2"], ["emb:a/k0", "emb:a/k2"], ["etag-k0", "etag-k2"]),
        ("b", ["k0", "k1"], ["emb:b/k0", "emb:b/k1"], ["etag-k0", "etag-k1"]),
    ]


def test_images_are_decoded_once_and_not_ahead_of_their_slice(monkeypatch):
    """The slices loaded ahead hold compressed files: decoded images are many
    times larger."""
    monkeypatch.setenv("UMRS_INFERENCE_BATCH_SIZE", "2")
    buffer = io.BytesIO()
    Image.new("RGB", (16, 16)).save(buffer, "JPEG")
    decoded, seen, second_loaded = [], [], threading.Event()
    get_decoder = Image._getdecoder

    def _counted(*args, **kwargs):
        decoded.append(1)
        return get_decoder(*args, **kwargs)

    def _load(_s3, _bucket, keys, _modality):
        images = [Image.open(io.BytesIO(buffer.getvalue())) for _ in keys]
        if "k2" in keys:
            second_loaded.set()
        return images, [{} for _ in keys], list(keys), [1] * len(keys), False

    class _ImageModel(_FakeModel):
        def compute_embeddings(self, objects):
            assert second_loaded.wait(timeout=5)
            seen.append(len(decoded))
            return [image.convert("RGB").size for image in objects]

    monkeypatch.setattr(Image, "_getdecoder", _counted)
    monkeypatch.setattr(embeddings, "load_data_from_s3", _load)
    items = [_item("a", 4, _ImageModel())]

    assert embeddings.compute_and_store_embedding_batch(items, store_fn=_Store()) == [True]
    assert seen == [2, 4]
    assert len(decoded) == 4


def test_model_failure_stops_a_blocked_loader(monkeypatch):
    """The loader is parked on a full queue when compute fails: it must exit."""
    monkeypatch.setenv("UMRS_INFERENCE_BATCH_SIZE", "1")
    monkeypatch.setattr(embeddings, "load_data_from_s3", _Loader())

    def on_call(n):
        time.sleep(0.05)  # let the loader fill the bounded queue
        raise RuntimeError("cuda oom")

    model = _FakeModel(on_call)
    with pytest.raises(RuntimeError, match="cuda oom"):
        embeddings.compute_and_store_embedding_batch([_item("a", 50, model)], store_fn=_Store())
    assert _prefetch_threads() == []


@pytest.mark.parametrize("output_count", [1, 3], ids=["fewer", "more"])
def test_model_output_cardinality_mismatch_fails_before_store(
    monkeypatch, loader, output_count,
):
    monkeypatch.setenv("UMRS_INFERENCE_BATCH_SIZE", "0")

    class _MalformedModel(_FakeModel):
        def compute_embeddings(self, objects):
            self.calls.append(list(objects))
            return [f"emb:{n}" for n in range(output_count)]

    model, store, done = _MalformedModel(), _Store(), []
    with pytest.raises(
        ValueError, match=rf"returned {output_count} embeddings for 2 loaded objects",
    ):
        embeddings.compute_and_store_embedding_batch(
            [_item("a", 1, model), _item("b", 1, model)], store_fn=store,
            on_bucket_done=lambda i, ok: done.append((i, ok)),
        )

    assert store.calls == []
    assert done == []
    assert _prefetch_threads() == []


def test_loader_starts_no_batch_after_the_consumer_left():
    """Review U1: a put racing the consumer's drain could succeed after the
    stop, and the loader went on to a full S3 load of the next batch while
    the bucket locks were still held."""
    loads: list[int] = []
    prefetch = embeddings._Prefetcher(lambda batch: loads.append(batch) or batch, [1, 2, 3])

    def _racing_put(_loaded):
        prefetch._stop.set()  # the consumer leaves while this put is in flight
        return True  # ...and the put still lands in the slot the drain freed

    prefetch._put = _racing_put
    prefetch._run()
    assert loads == [1]


def test_exit_drains_an_item_put_after_the_first_drain():
    prefetch = embeddings._Prefetcher(lambda batch: batch, [])

    class _LateThread:
        def join(self):
            prefetch._queue.put_nowait("late")  # a put that raced the first drain

    prefetch._thread = _LateThread()
    prefetch.__exit__(None, None, None)
    assert prefetch._queue.empty()


def test_timing_is_logged_at_info(monkeypatch, loader, caplog):
    """Per-batch timing shows at the server's default INFO level, as
    upstream 5894c924/e7b09f59/30ad54f4 log it (review U1)."""
    monkeypatch.setenv("UMRS_INFERENCE_BATCH_SIZE", "2")
    model = _FakeModel()
    with caplog.at_level(logging.INFO, logger=embeddings.logger.name):
        embeddings.compute_and_store_embedding_batch([_item("a", 3, model)], store_fn=_Store())
    timing = [r for r in caplog.records if hasattr(r, "umrs_embed_timing")]
    assert len(timing) == 1
    assert timing[0].levelno == logging.INFO
    assert "[embed] n=3" in timing[0].getMessage()
    assert timing[0].umrs_embed_timing["n_objects"] == 3
    assert timing[0].umrs_embed_timing["batch_size"] == 2


def test_no_objects_reports_failure(monkeypatch, loader):
    model = _FakeModel()
    assert embeddings.compute_and_store_embedding_batch(
        [_item("a", 0, model)], store_fn=_Store()
    ) == [False]
    assert model.calls == []


def test_pool_task_failure_logs_traceback(tmp_path, caplog):
    from umrs.core.ephemeral_store import EphemeralStore
    from umrs.core.UMRSThreads import UMRSThreads

    threads = UMRSThreads(
        EphemeralStore(size_limit=10 * 1024 * 1024),
        EphemeralStore(size_limit=10 * 1024 * 1024),
    )
    try:
        failed: Future = Future()
        try:
            raise ValueError("boom")
        except ValueError as exc:
            failed.set_exception(exc)
        threads.thread_list.append(failed)
        with caplog.at_level(logging.ERROR, logger="umrs.core.UMRSThreads"):
            threads.clean_finished_threads()
    finally:
        threads.close()
    records = [r for r in caplog.records if "Pool task raised" in r.getMessage()]
    assert records and records[0].exc_info is not None


# --- per-slice store and per-item progress callbacks ----------------------------


def test_each_slice_is_stored_before_the_next_forward_pass(monkeypatch, loader):
    monkeypatch.setenv("UMRS_INFERENCE_BATCH_SIZE", "2")
    events: list[str] = []
    model = _FakeModel(on_call=lambda n: events.append(f"forward{n}"))

    class _LoggingStore(_Store):
        def __call__(self, *args, **kwargs):
            super().__call__(*args, **kwargs)
            events.append(f"store{len(self.calls)}")

    embeddings.compute_and_store_embedding_batch([_item("a", 5, model)], store_fn=_LoggingStore())

    assert events == ["forward1", "store1", "forward2", "store2", "forward3", "store3"]


def test_items_are_reported_as_they_start_and_finish(monkeypatch, loader):
    """Batch of 4 over a(3) b(4) c(3): slices [a a a b] [b b b c] [c c]."""
    monkeypatch.setenv("UMRS_INFERENCE_BATCH_SIZE", "4")
    events: list = []
    model = _FakeModel(on_call=lambda n: events.append(("forward", n)))
    items = [_item("a", 3, model), _item("b", 4, model), _item("c", 3, model)]

    results = embeddings.compute_and_store_embedding_batch(
        items, store_fn=_Store(),
        on_bucket_start=lambda i: events.append(("start", i)),
        on_bucket_done=lambda i, ok: events.append(("done", i, ok)),
    )

    assert results == [True, True, True]
    assert events == [
        ("start", 0), ("start", 1), ("forward", 1), ("done", 0, True),
        ("start", 2), ("forward", 2), ("done", 1, True),
        ("forward", 3), ("done", 2, True),
    ]


def test_a_failed_slice_store_fails_its_item_only(monkeypatch, loader):
    monkeypatch.setenv("UMRS_INFERENCE_BATCH_SIZE", "2")
    model = _FakeModel()

    class _FailingStore(_Store):
        def __call__(self, _db, _emb, _table, bucket, keys, *args, **kwargs):
            if bucket == "a" and keys == ["k2"]:
                raise OSError("pgvector down")
            super().__call__(_db, _emb, _table, bucket, keys, *args, **kwargs)

    done: list = []
    results = embeddings.compute_and_store_embedding_batch(
        [_item("a", 3, model), _item("b", 3, model)], store_fn=_FailingStore(),
        on_bucket_done=lambda i, ok: done.append((i, ok)),
    )

    assert results == [False, True]
    assert done == [(0, False), (1, True)]


def test_a_bucket_without_keys_is_in_no_slice(monkeypatch, loader):
    """No slice holds it, hence no report: process_model_group closes it at
    the end (_GroupStatus.finish); it still counts as a success."""
    monkeypatch.setenv("UMRS_INFERENCE_BATCH_SIZE", "4")
    model = _FakeModel()
    done: list = []
    results = embeddings.compute_and_store_embedding_batch(
        [_item("a", 0, model), _item("b", 2, model)], store_fn=_Store(),
        on_bucket_done=lambda i, ok: done.append((i, ok)),
    )
    assert results == [True, True]
    assert done == [(1, True)]


def test_one_forward_pass_reports_every_item(monkeypatch, loader):
    monkeypatch.setenv("UMRS_INFERENCE_BATCH_SIZE", "0")
    model = _FakeModel()
    events: list = []
    embeddings.compute_and_store_embedding_batch(
        [_item("a", 2, model), _item("b", 3, model)], store_fn=_Store(),
        on_bucket_start=lambda i: events.append(("start", i)),
        on_bucket_done=lambda i, ok: events.append(("done", i, ok)),
    )
    assert events == [("start", 0), ("start", 1), ("done", 0, True), ("done", 1, True)]
    assert len(model.calls) == 1


def test_buckets_starting_and_ending_per_slice():
    """The docstring example: A, B, C of 40 objects, slices of 64."""
    model = _FakeModel()
    items = [_item("a", 40, model), _item("b", 40, model), _item("c", 40, model)]
    batches = list(embeddings._iter_key_batches(items, 64))
    starting, ending = embeddings._buckets_starting_and_ending(batches)
    assert [len(b) for b in batches] == [64, 56]
    assert dict(starting) == {0: [0, 1], 1: [2]}
    assert dict(ending) == {0: [0], 1: [1, 2]}
