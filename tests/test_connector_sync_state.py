"""P2 conformance tests: connector sync state store + sync runner.

Dual-backend (memory + PG migration 0063) store conformance plus runner
behavior: cursor durability, content-hash dedup, DLQ isolation.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest
from umrs.connectors import (
    ConnectorConfig,
    ConnectorType,
    Document,
    DocumentStatus,
)
from umrs.connectors.intake_gate import IntakePolicy
from umrs.connectors.sync_runner import ConnectorSyncRunner, _doc_hash
from umrs.connectors.sync_state import (
    InMemorySyncStateStore,
    SyncStateRecord,
)

# Interface-parity signatures: pytest fakes intentionally ignore args.

_MIGRATION = (
    Path(__file__).resolve().parents[1] / "src/umrs/migrations/0063_connector_sync_state.sql"
)


def _pg_pool_or_skip():
    pytest.importorskip("psycopg2")
    from umrs.shared.pg import build_sync_pool_from_env

    try:
        pool = build_sync_pool_from_env(min_conn=1, max_conn=2)
    except Exception as exc:
        pytest.skip(f"Postgres unavailable: {exc}")
    conn = pool.getconn()
    try:
        with conn, conn.cursor() as cur:
            cur.execute(_MIGRATION.read_text())
            cur.execute("TRUNCATE connector_seen_hashes")
            cur.execute("TRUNCATE connector_sync_state CASCADE")
    finally:
        pool.putconn(conn)
    return pool


@pytest.fixture(params=["memory", "pg"])
def store(request):
    if request.param == "memory":
        return InMemorySyncStateStore()
    pool = _pg_pool_or_skip()
    request.addfinalizer(pool.closeall)
    from umrs.connectors.sync_state import PgSyncStateStore

    return PgSyncStateStore(pool)


# ── store conformance ────────────────────────────────────────────────────


def test_put_get_round_trip(store):
    rec = SyncStateRecord(
        name="gh-main",
        connector_type="github",
        cursor="page:3",
        last_sync_at="2026-08-01T00:00:00+00:00",
        last_status="ok",
        docs_synced=40,
        errors_count=1,
        dlq=[{"source_id": "repo/x", "error": "boom"}],
        checkpoint_json={"etag": "abc"},
    )
    store.put(rec)
    loaded = store.get("gh-main")
    assert loaded is not None
    assert loaded.cursor == "page:3"
    assert loaded.docs_synced == 40
    assert loaded.dlq == [{"source_id": "repo/x", "error": "boom"}]
    assert loaded.checkpoint_json == {"etag": "abc"}
    assert loaded.updated_at
    assert store.get("missing") is None


def test_put_upserts_latest(store):
    store.put(SyncStateRecord(name="c1", connector_type="gdrive", docs_synced=1))
    store.put(SyncStateRecord(name="c1", connector_type="gdrive", docs_synced=10, cursor="t"))
    loaded = store.get("c1")
    assert loaded.docs_synced == 10
    assert loaded.cursor == "t"


def test_list_sorted(store):
    store.put(SyncStateRecord(name="zz", connector_type="slack"))
    store.put(SyncStateRecord(name="aa", connector_type="gdrive"))
    assert [r.name for r in store.list()] == ["aa", "zz"]


def test_seen_hash_partition_and_clear(store):
    store.put(SyncStateRecord(name="c1", connector_type="gdrive"))
    assert store.seen("c1", "h1") is False
    store.mark_seen("c1", "h1")
    assert store.seen("c1", "h1") is True
    assert store.seen("c2", "h1") is False
    store.clear_seen("c1")
    assert store.seen("c1", "h1") is False


# ── runner behavior ──────────────────────────────────────────────────────


def _config(name="demo"):
    return ConnectorConfig(connector_type=ConnectorType.CUSTOM, name=name)


def _doc(source_id, content):
    return Document(
        source_id=source_id,
        content=content,
        status=DocumentStatus.PENDING,
    )


class _DummyConnector:
    name = "dummy"

    @property
    def connector_type(self):
        return ConnectorType.CUSTOM

    def validate_config(self, config):
        return []

    def fetch(self, config, checkpoint=None):
        return iter([])


class _CursorConnector(_DummyConnector):
    def document_checkpoint_cursor(self, document):
        return document.metadata.get("cursor")


def _cursor_doc(source_id, content, cursor):
    doc = _doc(source_id, content)
    doc.metadata["cursor"] = cursor
    return doc


def _runner(store):
    return ConnectorSyncRunner(store)


def test_runner_full_sync_persists_cursor_and_stats(store):
    cfg = _config()
    ingested = []
    report = _runner(store).run(
        _DummyConnector(),
        cfg,
        ingest=ingested.append,
        docs_iter=iter([_doc("a", "alpha"), _doc("b", "beta")]),
    )
    assert report.status == "ok"
    assert report.docs_synced == 2
    assert len(ingested) == 2
    state = store.get("demo")
    assert state.docs_synced == 2
    assert state.last_status == "ok"
    assert state.last_sync_at


def test_runner_persists_document_checkpoint_cursor(store):
    cfg = _config()
    runner = _runner(store)
    report = runner.run(
        _CursorConnector(),
        cfg,
        docs_iter=iter(
            [
                _cursor_doc("a", "alpha", "1700000001.000001"),
                _cursor_doc("b", "beta", "1700000003.000003"),
                _cursor_doc("c", "gamma", "1700000002.000002"),
            ]
        ),
    )

    assert report.status == "ok"
    assert report.new_cursor == "1700000003.000003"
    assert store.get("demo").cursor == "1700000003.000003"

    # A duplicate still contributes its cursor, even though it is not ingested.
    duplicate = _cursor_doc("a", "alpha", "1700000004.000004")
    second = runner.run(_CursorConnector(), cfg, docs_iter=iter([duplicate]))
    assert second.docs_skipped_dup == 1
    assert second.docs_synced == 0
    assert store.get("demo").cursor == "1700000004.000004"


def test_blocked_document_does_not_advance_cursor(store):
    ingested = []
    report = _runner(store).run(
        _CursorConnector(),
        _config(),
        ingest=lambda doc: ingested.append(doc.source_id),
        docs_iter=iter(
            [
                _cursor_doc("a.txt", "alpha", "1"),
                _cursor_doc("blocked.exe", "blocked", "2"),
                _cursor_doc("c.txt", "gamma", "3"),
            ]
        ),
    )

    assert ingested == ["a.txt", "c.txt"]
    assert report.docs_blocked == 1
    assert report.dead_letters == [
        {
            "source_id": "blocked.exe",
            "reason": "unsupported document format .exe",
            "blocked_by": "unsupported_format",
        }
    ]
    assert report.new_cursor == "1"
    assert store.get("demo").cursor == "1"


def test_runner_compares_iso_cursors_by_instant():
    previous = "2024-01-02T04:04:05+01:00"
    candidate = "2024-01-02T03:30:00+00:00"
    store = InMemorySyncStateStore()
    store.put(
        SyncStateRecord(name="demo", connector_type="custom", cursor=previous)
    )

    report = _runner(store).run(
        _CursorConnector(),
        _config(),
        docs_iter=iter([_cursor_doc("a", "alpha", candidate)]),
    )

    assert report.status == "ok"
    assert report.new_cursor == candidate
    assert store.get("demo").cursor == candidate


def test_runner_does_not_advance_equal_iso_cursor():
    previous = "2024-01-02T03:04:05+00:00"
    equivalent = "2024-01-02T04:04:05+01:00"
    store = InMemorySyncStateStore()
    store.put(
        SyncStateRecord(name="demo", connector_type="custom", cursor=previous)
    )

    report = _runner(store).run(
        _CursorConnector(),
        _config(),
        docs_iter=iter([_cursor_doc("a", "alpha", equivalent)]),
    )

    assert report.status == "ok"
    assert store.get("demo").cursor == previous


@pytest.mark.parametrize("non_finite_cursor", ["NaN", "Infinity", "-Infinity"])
def test_runner_ignores_non_finite_cursor_without_advancing(store, non_finite_cursor):
    store.put(SyncStateRecord(name="demo", connector_type="custom", cursor="5"))

    report = _runner(store).run(
        _CursorConnector(),
        _config(),
        docs_iter=iter([_cursor_doc("a", "alpha", non_finite_cursor)]),
    )

    assert report.status == "ok"
    assert report.docs_synced == 1
    assert report.new_cursor is None
    assert store.get("demo").cursor == "5"


def test_runner_without_document_cursor_keeps_checkpoint_fallback(store):
    store.put(SyncStateRecord(name="demo", connector_type="custom", cursor="p:9"))
    report = _runner(store).run(
        _DummyConnector(), _config(), docs_iter=iter([_doc("a", "alpha")])
    )
    assert report.status == "ok"
    assert report.new_cursor is None
    assert store.get("demo").cursor == "p:9"


def test_runner_does_not_persist_cursor_after_ingest_failure(store):
    store.put(SyncStateRecord(name="demo", connector_type="custom", cursor="p:9"))

    def _fail_second(doc):
        if doc.source_id == "b":
            raise ValueError("bad payload")

    report = _runner(store).run(
        _CursorConnector(),
        _config(),
        ingest=_fail_second,
        docs_iter=iter(
            [
                _cursor_doc("a", "alpha", "1700000001.000001"),
                _cursor_doc("b", "beta", "1700000003.000003"),
            ]
        ),
    )

    assert report.status == "ok"  # document failures use the existing DLQ path
    assert report.docs_failed == 1
    assert report.new_cursor == "1700000003.000003"
    assert store.get("demo").cursor == "p:9"
    assert [entry["source_id"] for entry in store.get("demo").dlq] == ["b"]


def test_ingest_failure_preserves_prior_checkpoint_metadata():
    store = InMemorySyncStateStore()
    store.put(
        SyncStateRecord(
            name="demo",
            connector_type="custom",
            cursor="page:1",
            checkpoint_json={
                "pending_page": "page-2",
                "traversal": {"pending": ["doc-b"], "visited": ["doc-a"]},
            },
        )
    )

    class _PendingConnector(_DummyConnector):
        def __init__(self):
            self.resume_states = []

        def fetch(self, _config, checkpoint=None):
            self.resume_states.append(
                (
                    checkpoint.cursor,
                    checkpoint.metadata["pending_page"],
                    list(checkpoint.metadata["traversal"]["pending"]),
                )
            )
            checkpoint.cursor = "page:2"
            checkpoint.metadata["pending_page"] = "page-3"
            checkpoint.metadata["traversal"]["pending"] = ["doc-c"]
            yield _doc("b", "beta")

    connector = _PendingConnector()
    runner = _runner(store)

    def fail_ingest(_doc):
        raise RuntimeError("ingest unavailable")

    report = runner.run(connector, _config(), ingest=fail_ingest)

    state = store.get("demo")
    assert (
        report.docs_failed,
        report.dead_letters,
        state.cursor,
        state.checkpoint_json,
        state.errors_count,
    ) == (
        1,
        [{"source_id": "b", "error": "RuntimeError: ingest unavailable"}],
        "page:1",
        {
            "pending_page": "page-2",
            "traversal": {"pending": ["doc-b"], "visited": ["doc-a"]},
        },
        1,
    )

    ingested = []
    retry = runner.run(connector, _config(), ingest=ingested.append)

    state = store.get("demo")
    assert (
        connector.resume_states,
        [doc.source_id for doc in ingested],
        retry.docs_failed,
        state.cursor,
        state.checkpoint_json["pending_page"],
        state.checkpoint_json["traversal"]["pending"],
    ) == (
        [
            ("page:1", "page-2", ["doc-b"]),
            ("page:1", "page-2", ["doc-b"]),
        ],
        ["b"],
        0,
        "page:2",
        "page-3",
        ["doc-c"],
    )


def test_slack_ingest_failure_preserves_prior_checkpoint_metadata():
    prior_metadata = {
        "pending_page": "page-2",
        "traversal": {"pending": ["doc-b"], "visited": ["doc-a"]},
        "history_retry": {"C1": {"errors": 0, "position": {}}},
    }
    retry_bookmark = {
        "C1": {"errors": 0, "position": {"history_offset": 1}}
    }
    store = InMemorySyncStateStore()
    store.put(
        SyncStateRecord(
            name="slack-retry",
            connector_type="slack",
            cursor="page:1",
            checkpoint_json=prior_metadata,
        )
    )

    class _SlackRetryConnector(_DummyConnector):
        @property
        def connector_type(self):
            return ConnectorType.SLACK

        def __init__(self):
            self.resume_states = []

        def fetch(self, _config, checkpoint=None):
            self.resume_states.append(
                (
                    checkpoint.cursor,
                    checkpoint.metadata["pending_page"],
                    list(checkpoint.metadata["traversal"]["pending"]),
                )
            )
            checkpoint.cursor = "page:2"
            checkpoint.metadata["pending_page"] = "page-3"
            checkpoint.metadata["traversal"]["pending"] = ["doc-c"]
            checkpoint.metadata["history_retry"] = retry_bookmark
            checkpoint.metadata["history_cursor"] = {"C2": "next-page"}
            yield _doc("b", "beta")

    connector = _SlackRetryConnector()
    config = ConnectorConfig(connector_type=ConnectorType.SLACK, name="slack-retry")
    runner = _runner(store)

    def _fail_ingest(_document):
        raise RuntimeError("ingest refused")

    failed = runner.run(connector, config, ingest=_fail_ingest)
    state = store.get(config.name)

    assert (
        failed.docs_failed,
        state.cursor,
        state.checkpoint_json,
        state.dlq[0]["source_id"],
    ) == (1, "page:1", prior_metadata, "b")

    ingested = []
    succeeded = runner.run(connector, config, ingest=ingested.append)
    state = store.get(config.name)

    assert (
        succeeded.docs_failed,
        [doc.source_id for doc in ingested],
        connector.resume_states,
        state.cursor,
        state.checkpoint_json["pending_page"],
        state.checkpoint_json["traversal"]["pending"],
        state.checkpoint_json["history_cursor"],
    ) == (
        0,
        ["b"],
        [
            ("page:1", "page-2", ["doc-b"]),
            ("page:1", "page-2", ["doc-b"]),
        ],
        "page:2",
        "page-3",
        ["doc-c"],
        {"C2": "next-page"},
    )


def test_runner_does_not_persist_cursor_after_stream_failure(store):
    store.put(SyncStateRecord(name="demo", connector_type="custom", cursor="p:9"))

    def _documents():
        yield _cursor_doc("a", "alpha", "1700000001.000001")
        raise RuntimeError("source offline")

    report = _runner(store).run(
        _CursorConnector(), _config(), docs_iter=_documents()
    )

    assert report.status == "error"
    assert report.new_cursor == "1700000001.000001"
    assert store.get("demo").cursor == "p:9"


def test_runner_preserves_last_sync_after_document_failure():
    previous = "2026-08-01T00:00:00+00:00"
    store = InMemorySyncStateStore()
    store.put(
        SyncStateRecord(
            name="demo",
            connector_type="custom",
            cursor="p:9",
            last_sync_at=previous,
        )
    )

    def _fail_second(doc):
        if doc.source_id == "b":
            raise ValueError("bad payload")

    report = _runner(store).run(
        _CursorConnector(),
        _config(),
        ingest=_fail_second,
        docs_iter=iter(
            [
                _cursor_doc("a", "alpha", "1700000001.000001"),
                _cursor_doc("b", "beta", "1700000003.000003"),
            ]
        ),
    )

    state = store.get("demo")
    assert report.status == "ok"
    assert report.docs_failed == 1
    assert state.last_sync_at == previous
    assert state.cursor == "p:9"
    assert state.errors_count == 1
    assert [entry["source_id"] for entry in state.dlq] == ["b"]


@pytest.mark.parametrize("previous", ["2026-08-01T00:00:00+00:00", None])
def test_runner_preserves_last_sync_after_stream_failure(previous):
    store = InMemorySyncStateStore()
    if previous is not None:
        store.put(
            SyncStateRecord(
                name="demo",
                connector_type="custom",
                last_sync_at=previous,
            )
        )

    def _documents():
        yield _doc("a", "alpha")
        raise RuntimeError("source offline")

    report = _runner(store).run(_DummyConnector(), _config(), docs_iter=_documents())

    assert report.status == "error"
    assert store.get("demo").last_sync_at == previous


def test_runner_advances_last_sync_after_successful_run():
    previous = "2000-01-01T00:00:00+00:00"
    store = InMemorySyncStateStore()
    store.put(
        SyncStateRecord(
            name="demo",
            connector_type="custom",
            cursor="1",
            last_sync_at=previous,
        )
    )

    report = _runner(store).run(
        _CursorConnector(),
        _config(),
        docs_iter=iter([_cursor_doc("a", "alpha", "2")]),
    )

    state = store.get("demo")
    assert report.status == "ok"
    assert report.docs_failed == 0
    assert datetime.fromisoformat(state.last_sync_at) > datetime.fromisoformat(previous)
    assert state.cursor == "2"


def test_dedup_key_distinguishes_source_id_content_boundary():
    first = _doc("a:b", "c")
    second = _doc("a", "b:c")

    assert _doc_hash(first) != _doc_hash(second)
    assert _doc_hash(first) == _doc_hash(_doc("a:b", "c"))

    ingested = []
    report = _runner(InMemorySyncStateStore()).run(
        _DummyConnector(),
        _config(),
        ingest=ingested.append,
        docs_iter=iter([first, second]),
    )

    assert [doc.source_id for doc in ingested] == ["a:b", "a"]
    assert report.docs_seen == 2
    assert report.docs_synced == 2
    assert report.docs_skipped_dup == 0


def test_runner_dedup_skips_seen_documents(store):
    cfg = _config()
    runner = _runner(store)
    runner.run(_DummyConnector(), cfg, docs_iter=iter([_doc("a", "alpha")]))
    report = runner.run(
        _DummyConnector(), cfg, docs_iter=iter([_doc("a", "alpha"), _doc("b", "beta")])
    )
    assert report.docs_skipped_dup == 1
    assert report.docs_synced == 1
    assert store.get("demo").docs_synced == 2


def test_runner_dedup_read_failure_is_dead_lettered_and_continues():
    class _ReadFailureStore(InMemorySyncStateStore):
        def __init__(self):
            super().__init__()
            self.reads = 0

        def seen(self, name, digest):
            self.reads += 1
            if self.reads == 1:
                raise RuntimeError("dedup read failed")
            return super().seen(name, digest)

    ingested = []
    report = ConnectorSyncRunner(_ReadFailureStore()).run(
        _DummyConnector(),
        _config(),
        ingest=ingested.append,
        docs_iter=iter([_doc("a", "alpha"), _doc("b", "beta"), _doc("c", "gamma")]),
    )

    assert report.status == "ok"
    assert report.docs_seen == 3
    assert report.docs_synced == 2
    assert report.docs_failed == 1
    assert [doc.source_id for doc in ingested] == ["b", "c"]
    assert report.dead_letters == [
        {"source_id": "a", "error": "RuntimeError: dedup read failed"}
    ]


def test_duplicates_do_not_consume_unseen_document_allowance(store):
    ingested = []
    policy = IntakePolicy(max_docs_per_run=1)
    runner = ConnectorSyncRunner(store=store, policy=policy)
    cfg = _config()

    first = runner.run(
        _DummyConnector(), cfg, ingest=ingested.append, docs_iter=iter([_doc("a", "alpha")])
    )
    second = runner.run(
        _DummyConnector(),
        cfg,
        ingest=ingested.append,
        docs_iter=iter([_doc("a", "alpha"), _doc("b", "beta")]),
    )

    assert first.docs_synced == 1
    assert [doc.source_id for doc in ingested] == ["a", "b"]
    assert second.docs_seen == 2
    assert second.docs_synced == 1
    assert second.docs_skipped_dup == 1
    assert second.docs_blocked == 0
    assert second.dead_letters == []


def test_runner_dead_letters_replayable(store):
    cfg = _config()

    def _boom(doc):
        raise ValueError("bad payload")

    report = _runner(store).run(
        _DummyConnector(),
        cfg,
        ingest=_boom,
        docs_iter=iter([_doc("bad", "x"), _doc("ugly", "y")]),
    )
    assert report.docs_failed == 2
    state = store.get("demo")
    assert state.errors_count == 2
    assert {d["source_id"] for d in state.dlq} == {"bad", "ugly"}
    assert state.last_status == "ok"  # doc-level failures ≠ run failure


def test_runner_bounds_dead_letters_without_losing_failure_counts(store):
    total = 505
    documents = [_doc(f"doc-{index}", "content") for index in range(total)]
    attempted = []

    def _fail_ingest(doc):
        attempted.append(doc.source_id)
        raise ValueError("bad payload")

    report = _runner(store).run(
        _DummyConnector(),
        _config(),
        ingest=_fail_ingest,
        docs_iter=iter(documents),
    )

    expected_dead_letters = [
        {"source_id": doc.source_id, "error": "ValueError: bad payload"}
        for doc in documents[-500:]
    ]
    assert attempted == [doc.source_id for doc in documents]
    assert (
        report.docs_seen,
        report.docs_failed,
        len(report.dead_letters),
        report.dead_letters,
    ) == (total, total, 500, expected_dead_letters)

    state = store.get("demo")
    assert (state.last_status, state.errors_count, len(state.dlq), state.dlq) == (
        "ok",
        total,
        500,
        expected_dead_letters,
    )


def test_runner_connector_crash_isolated_and_reported(store):
    class _Crash(_DummyConnector):
        def fetch(self, config, checkpoint=None):
            raise RuntimeError("offline")

    cfg = _config()
    runner = _runner(store)
    report = runner.run(_Crash(), cfg)
    assert report.status == "error"
    assert "offline" in report.error
    state = store.get("demo")
    assert state.last_status == "error"
    assert "offline" in state.last_error
    # Other connector unaffected
    report2 = runner.run(_DummyConnector(), _config("other"), docs_iter=iter([_doc("z", "z")]))
    assert report2.status == "ok"


def test_runner_checkpoint_rounds_to_fetch(store):
    seen = {}

    class _Echo(_DummyConnector):
        def fetch(self, config, checkpoint=None):
            seen["cursor"] = checkpoint.cursor if checkpoint else None
            seen["docs_synced"] = checkpoint.docs_synced if checkpoint else 0
            return iter([])

    store.put(
        SyncStateRecord(
            name="demo",
            connector_type="custom",
            cursor="p:9",
            docs_synced=9,
            errors_count=1,
            checkpoint_json={"etag": "x"},
        )
    )
    cfg = _config()
    _runner(store).run(_Echo(), cfg)
    assert seen["cursor"] == "p:9"
    assert seen["docs_synced"] == 9


def test_runner_disabled_config_skipped(store):
    cfg = _config()
    cfg.enabled = False
    report = _runner(store).run(_DummyConnector(), cfg, docs_iter=iter([_doc("a", "a")]))
    assert report.status == "skipped_disabled"
    assert store.get("demo") is None
