"""ADR-118 D-6: an erasure request is carried out by one audited operation.

Before, no route and no job replaced stored knowledge with a marker: an
erasure needed hand-written SQL, and the next ingest, understand, embed or
import of the same document wrote it again. Needs a migrated test database
(``UMRS_TEST_DB_URL``).
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import os
import uuid
from types import SimpleNamespace
from typing import Any

import pytest
from umrs.knowledge.redaction import (
    MARKER,
    NOT_REACHED,
    REACHED,
    PlanChanged,
    Redactor,
    Target,
    check_identifier,
    person_pattern,
)

_URL = os.environ.get("UMRS_TEST_DB_URL")
pytestmark = pytest.mark.skipif(not _URL, reason="needs UMRS_TEST_DB_URL")
_SECRET_KEY = "redaction-test-secret"
_VECTOR = [0.7311] + [0.0] * 767
_BUCKET = "site-a"
_MODEL = "e5-base-v2"  # the bundled embedding space (migration 0145)
_LAST = ("knowledge_artifacts", "knowledge_graphs")  # other rows refer to these


class _Acquired:
    async def __aenter__(self) -> Any:
        import asyncpg

        self.conn = await asyncpg.connect(_URL)
        for name in ("json", "jsonb"):
            await self.conn.set_type_codec(
                name, encoder=json.dumps, decoder=json.loads, schema="pg_catalog"
            )
        return self.conn

    async def __aexit__(self, *_exc: object) -> None:
        await self.conn.close()


class _Pool:
    """One connection per acquire: safe across event loops."""

    def acquire(self) -> _Acquired:
        return _Acquired()

    async def fetch(self, sql: str, *args: Any) -> list[Any]:
        async with _Acquired() as conn:
            return await conn.fetch(sql, *args)


def sql(statement: str, *args: Any) -> list[Any]:
    return asyncio.run(_Pool().fetch(statement, *args))


class _Files:
    """The object store: a dict behind the S3 calls the platform makes."""

    content_bucket = _BUCKET
    buckets = frozenset({_BUCKET})

    exceptions = SimpleNamespace(ClientError=KeyError)

    def __init__(self) -> None:
        self.held: dict[str, bytes] = {}

    def head_object(self, Key: str, **_where: Any) -> dict:  # noqa: N803
        return {"ContentLength": len(self.held[Key])}

    def holds(self, _bucket: str, key: str) -> bool:
        return key in self.held

    def delete(self, _bucket: str, key: str) -> None:
        self.held.pop(key, None)

    def delete_object(self, Key: str, **_where: Any) -> None:  # noqa: N803
        self.held.pop(Key, None)

    def put_object(self, Key: str, Body: Any, **_kw: Any) -> dict:  # noqa: N803
        self.held[Key] = Body if isinstance(Body, bytes) else Body.read()
        return {}

    def get_paginator(self, _name: str) -> _Files:
        return self

    def paginate(self, Prefix: str, **_where: Any) -> list[dict]:  # noqa: N803
        return [{"Contents": [{"Key": k} for k in self.held if k.startswith(Prefix)]}]


class _Bundles:
    """The export bundles, in the same store."""

    def __init__(self, files: _Files) -> None:
        self._files = files

    def stored(self, project_id: str) -> list[str]:
        prefix = f"{project_id}/knowledge-exports/"
        return sorted(k for k in self._files.held if k.startswith(prefix))

    def delete(self, _project_id: str, names: list[str]) -> None:
        for name in names:
            self._files.held.pop(name)


def _insert(table: str, **row: Any) -> None:
    names = ", ".join(row)
    values = ", ".join(f"${i}" for i in range(1, len(row) + 1))
    casts = (
        values.replace(
            f"${list(row).index('embedding') + 1}",
            f"${list(row).index('embedding') + 1}::text::vector",
        )
        if "embedding" in row
        else values
    )
    sql(f"INSERT INTO {table} ({names}) VALUES ({casts})", *row.values())


class World:
    """One project with a document, and every kind of row that copies it."""

    def __init__(self, files: _Files) -> None:
        tag = uuid.uuid4().hex[:8]
        self.files = files
        self.tag = tag
        self.project = f"red-{tag}"
        self.phrase = f"velvet{tag}"
        self.person = f"carol-{tag}"
        self.graph = f"g-{tag}"
        self.text = f"The {self.phrase} alloy was measured by {self.person} at site-a."
        self.hash = hashlib.sha256(self.text.encode()).hexdigest()
        self.art = f"art-{tag}"
        self.key = f"projects/{self.project}/knowledge/artifacts/{self.hash}"
        self.file = f"node-file-{self.art}"
        self.chunk = f"node-chunk-{self.art}-0"
        self.sem = f"node-sem-{self.phrase}-{self.art}"

    # ── seeding ──

    def seed(self) -> World:
        self._document()
        self._nodes()
        self._records()
        self._memory()
        self._people()
        return self

    def _document(self) -> None:
        self.files.held[self.key] = self.text.encode()
        self.files.held[f"{self.project}/knowledge-exports/j.kb.tar.gz"] = self.text.encode()
        _insert("projects", project_id=self.project, owner_id="redaction-test-owner")
        _insert(
            "knowledge_graphs", graph_id=self.graph, name=f"notes of {self.person}",
            owner_id=self.person, project_id=self.project, kind="project",
            provenance={"by": self.person}, access={"users": [self.person]},
        )  # fmt: skip
        _insert(
            "knowledge_artifacts", artifact_id=self.art, project_id=self.project,
            kind="document", status="active", title=f"{self.phrase}.md",
            source_uri=f"file:///{self.phrase}.md", content=self.text,
            content_hash=self.hash, source_ref=self.key,
            metadata={"filename": f"{self.phrase}.md", "author": self.person},
        )  # fmt: skip
        _insert(
            "knowledge_ir", ir_id=f"ir-{self.tag}", artifact_id=self.art,
            ir_type="document", content={"summary": self.text}, content_hash="h",
        )  # fmt: skip
        _insert(
            "knowledge_artifact_contributions", artifact_id=self.art, graph_id=self.graph,
            project_id=self.project, user_id=self.person, origin_actor="user",
            title=f"{self.phrase}.md",
        )  # fmt: skip
        _insert(
            "knowledge_events", event_id=f"ev-{self.tag}", event_type="parsed",
            job_id="j1", attempt_id="a1", artifact_id=self.art, source_ref=self.key,
            details={"line": self.text, "project_id": self.project},
        )  # fmt: skip

    def _node(self, node_id: str, label: str, kind: str, content: dict, **more: Any) -> None:
        _insert(
            "knowledge_nodes", node_id=node_id, project_id=self.project, label=label,
            node_type=kind, content={"artifact_id": self.art, **content},
            content_hash="h", graph_id=self.graph, **more,
        )  # fmt: skip

    def _nodes(self) -> None:
        header = f"{self.phrase}.md\n"
        self._node(self.file, f"{self.phrase}.md", "file", {"path": f"{self.phrase}.md"})
        self._node(
            self.chunk, "chunk 0", "entity",
            {
                "kind": "chunk", "chunk_index": 0, "chunk_start": 0,
                "chunk_end": len(self.text), "excerpt": self.text[:40],
                "chunk_md5": hashlib.md5(self.text.encode(), usedforsecurity=False).hexdigest(),
                "header_chars": len(header),
            },
            search_text=header + self.text, attrs={"by": self.person},
        )  # fmt: skip
        self._node(
            self.sem,
            self.phrase,
            "concept",
            {"source": self.phrase},
            source_ir=f"ir-{self.tag}",
            natural_key=f"{self.phrase} {self.person}",
        )
        self._node(
            f"node-other-{self.tag}",
            "alloy",
            "concept",
            {"artifact_id": "", "aliases_reviewed": [self.phrase, "metal"]},
        )
        for node in (self.chunk, self.sem):
            _insert(
                "knowledge_node_embeddings",
                node_id=node,
                model_name=_MODEL,
                dimension=768,
                embedding=str(_VECTOR),
                content_hash="h",
            )
        for name, source, relation in (
            ("part", self.chunk, "part_of"),
            ("sem", self.sem, f"alloy of {self.phrase}"),
        ):
            _insert(
                "knowledge_edges", edge_id=f"e-{name}-{self.tag}", project_id=self.project,
                source_id=source, target_id=self.file, relation_type=relation,
                content={"evidence": self.text}, graph_id=self.graph,
            )  # fmt: skip

    def _records(self) -> None:
        t, project = self.tag, self.project
        _insert(
            "knowledge_claims", claim_id=f"claim-{t}", project_id=project,
            graph_id=self.graph, node_id=self.sem, kind="hypothesis",
            subject=self.sem, property="r4:states", qualifier="",
            value={"text": self.text}, unit=None, polarity="positive",
            statement=self.text, stated_at=_later(),
            source_section=self.phrase, source_span={"text": self.text},
            method=self.person, lifecycle="current", superseded_by=None,
            revision_of=None, evidence_refs=[self.sem, self.art],
            created_by=self.person,
        )  # fmt: skip
        _insert(
            "knowledge_graph_proposals", proposal_id=f"prop-{t}", target_graph_id=self.graph,
            reason=f"add {self.phrase}", source_artifacts=[self.art],
            proposed_operations=[{"node_id": self.sem, "label": self.phrase}],
            missing_information=[self.phrase], created_by=self.person, status="pending",
        )  # fmt: skip
        _insert(
            "evidence_items", evidence_id=f"evi-{t}", project_id=project,
            source_id=self.chunk, content=self.text, content_uri=self.key,
            citation=f"{self.phrase}, {self.person}", metadata={"quote": self.text},
        )  # fmt: skip
        _insert(
            "scientific_memory_entries", entry_id=f"sm-{t}", project_id=project,
            content=self.text, summary=self.phrase, metadata={"artifact": self.art},
            tags=[self.phrase], refs=[self.chunk], created_by=self.person,
        )  # fmt: skip
        _insert(
            "verification_reports", report_id=f"r-{t}", project_id=project, version=1, spec_name="s"
        )
        _insert(
            "verification_findings", finding_key=f"f-{t}", report_id=f"r-{t}",
            artifact_id=self.art, category="c", severity="info", title=self.phrase,
            description=self.text, evidence=self.text,
        )  # fmt: skip
        _insert(
            "verification_sessions", session_id=f"vs-{t}", project_id=project,
            question=f"is {self.phrase} by {self.person}?", evidence_ids=[self.chunk],
            graph_traversal=self.text,
        )  # fmt: skip
        _insert(
            "knowledge_vocab_gaps",
            graph_id=self.graph,
            kind="class",
            value=self.phrase,
            writer="w",
            sample_id=self.sem,
        )
        _insert(
            "knowledge_write_batches", batch_id=f"wb-{t}", graph_id=self.graph,
            project_id=project, writer="understand", origin_actor="user",
            violations=[{"node": self.sem, "by": self.person}],
        )  # fmt: skip
        _insert(
            "skills", skill_id=f"sk-{t}", name=f"use {self.phrase}", scope="project",
            owner_id=self.person, project_id=project, skill_md=self.text,
            manifest={"source_artifact_ids": [self.art], "text": self.text},
        )  # fmt: skip
        _insert(
            "compiled_skills", skill_id=f"cs-{t}", project_id=project,
            skill_name=self.phrase, compiled_from=[f"ir-{t}"],
            skill_content={"text": self.text}, content_hash="h",
        )  # fmt: skip

    def _memory(self) -> None:
        t, project = self.tag, self.project
        memory = uuid.uuid4()
        _insert(
            "memory_items",
            memory_id=memory,
            user_id=self.person,
            project_id=project,
            content=self.text,
            metadata={"artifact_id": self.art},
        )
        width = sql(
            "SELECT atttypmod FROM pg_attribute WHERE attrelid = "
            "'memory_vectors'::regclass AND attname = 'embedding'"
        )[0][0]
        vector = [0.7311] + [0.0] * ((width if width > 0 else 768) - 1)
        _insert("memory_vectors", memory_id=memory, embedding=str(vector), model="m")
        _insert(
            "tool_output_cache", entry_id=f"tc-{t}", session_id="s", tool_name="find",
            inputs_hash=f"h-{t}", inputs_summary={"id": self.art}, output={"text": self.text},
            output_size_bytes=9, ttl_seconds=60, expires_at=_later(),
        )  # fmt: skip
        _insert(
            "object_provenance", bucket=_BUCKET, key=self.key, etag="e", size=9,
            source_kind="local_upload", source_ref={"name": self.phrase}, uploader=self.person,
            project_id=project,
        )  # fmt: skip
        for key, node in ((self.key, ""), (f"data/{t}.csv", self.file)):
            _insert(
                "catalog_objects", project_id=project, s3_key=key, owner=self.person,
                summary=self.text, deterministic_summary=self.text, tags=[self.phrase],
                filename_signals=[self.phrase], facets={"by": self.person}, node_id=node,
            )  # fmt: skip
            _insert(
                "catalog_regions",
                region_id=f"region-{t}-{node or 'file'}",
                project_id=project,
                node_id=node or None,
                content_sha256=self.hash,
                region_kind=f"media {self.phrase}",
                region_index=0,
                time_origin=self.person,
                extractor="test",
                derived_from_key=key,
                attrs={"text": self.text, "speaker": self.person},
            )
            if node:
                _insert(
                    "catalog_regions",
                    region_id=f"region-{t}-linked",
                    project_id=project,
                    node_id=None,
                    content_sha256=self.hash,
                    region_kind=f"media {self.phrase}",
                    region_index=1,
                    time_origin=self.person,
                    extractor="test",
                    derived_from_key=key,
                    attrs={"text": self.text, "speaker": self.person},
                )

    def _people(self) -> None:
        """Rows that name the person and not the document."""
        t, project, who = self.tag, self.project, self.person
        said = f"asked by {who}"
        _insert(
            "knowledge_ontologies",
            record_id=f"on-{t}",
            ontology_id=f"o-{t}",
            version="1",
            entity_types=[],
            relation_types=[],
            description=said,
            owner_id=who,
            project_id=project,
        )
        _insert(
            "knowledge_namespaces",
            namespace_id=f"ns-{t}",
            name=said,
            scope="project",
            project_id=project,
            owner_id=who,
            description=said,
        )
        _insert("rag_corpus_access", project_id=project, access={"users": [who]}, set_by=who)
        _insert(
            "readiness_approvals",
            approval_id=f"ra-{t}",
            project_id=project,
            threshold=1,
            approved_by=who,
            expires_at=_later(),
            reason=said,
        )
        _insert(
            "scientific_catalogs", catalog_id=f"sc-{t}", project_id=project, name=said,
            version="1", description=said, owner_id=who, contributors=[who],
            provenance={"by": who}, access={"users": [who]}, change_note=said,
        )  # fmt: skip
        _insert(
            "sat_knowledge_objects",
            object_id=f"so-{t}",
            project_id=project,
            object_type="note",
            content={"text": said},
            metadata={"by": who},
            version=1,
            created_by=who,
        )
        _insert(
            "sat_knowledge_object_versions",
            version_id=f"sv-{t}",
            object_id=f"so-{t}",
            version=1,
            content={"text": said},
            metadata={},
            created_by=who,
        )
        _insert(
            "sat_knowledge_tombstones", object_id=f"so-{t}", deleted_by=who, deletion_reason=said
        )
        _insert(
            "sat_embeddings",
            embedding_id=f"se-{t}",
            project_id=project,
            object_id=f"so-{t}",
            text=said,
            metadata={"by": who},
        )

    # ── asking ──

    def redactor(self, **limits: int) -> Redactor:
        return Redactor(_Pool(), lambda _project: [self.files], _Bundles(self.files), **limits)

    def target(self, kind: str) -> Target:
        named = {"artifact": self.art, "node": self.sem, "person": self.person}
        return Target(kind, named[kind], self.project)

    def plan(self, kind: str) -> Any:
        return asyncio.run(self.redactor().plan(self.target(kind)))

    def redact(self, kind: str, target_id: str = "", **limits: int) -> Any:
        target = Target(kind, target_id, self.project) if target_id else self.target(kind)
        shown = asyncio.run(self.redactor().plan(target))
        return asyncio.run(
            self.redactor(**limits).run(target, confirm=shown.digest, actor="dana", reason="case 7")
        )

    def value(self, statement: str) -> Any:
        rows = sql(statement, self.art)
        return rows[0][0] if rows else None


def _later() -> Any:
    from datetime import datetime, timedelta, timezone

    return datetime.now(timezone.utc) + timedelta(days=1)


def _each(statements: dict[str, str], *args: Any) -> dict[str, list[Any]]:
    """Several reads over one connection."""

    async def go() -> dict[str, list[Any]]:
        async with _Acquired() as conn:
            return {name: await conn.fetch(s, *args) for name, s in statements.items()}

    return asyncio.run(go())


def _columns() -> dict[str, list[str]]:
    """Every column of the schema that can hold a text, a JSON value or a
    vector, by table."""
    rows = sql(
        "SELECT c.relname, a.attname FROM pg_class c "
        "JOIN pg_attribute a ON a.attrelid = c.oid AND a.attnum > 0 AND NOT a.attisdropped "
        "JOIN pg_type t ON t.oid = a.atttypid LEFT JOIN pg_type e ON e.oid = t.typelem "
        "WHERE c.relnamespace = 'public'::regnamespace AND c.relkind IN ('r', 'p') "
        "AND NOT c.relispartition AND (t.typname IN ('text', 'varchar', 'bpchar', 'json', "
        "'jsonb', 'vector', 'halfvec', 'tsvector', 'bytea') OR e.typname IN ('text', 'varchar'))"
    )
    found: dict[str, list[str]] = {}
    for table, column in rows:
        found.setdefault(str(table), []).append(str(column))
    return found


def _where(word: str) -> set[str]:
    """The columns of the whole schema that hold the word."""
    reads = {}
    for table, columns in _columns().items():
        tests = ", ".join(f'bool_or(strpos("{c}"::text, $1) > 0) AS "{c}"' for c in columns)
        reads[table] = f'SELECT {tests} FROM "{table}"'  # noqa: S608
    return {
        f"{table}.{column}"
        for table, rows in _each(reads, word).items()
        for column, hit in rows[0].items()
        if hit
    }


def _contents(project: str) -> dict[str, list[str]]:
    """Every row of the schema that names the project, or a row of it."""
    read = 'SELECT t::text FROM "{}" t WHERE strpos(t::text, $1) > 0 ORDER BY 1'
    found = _each({table: read.format(table) for table in _columns()}, project)
    return {table: [r[0] for r in rows] for table, rows in found.items()}


@pytest.fixture
def world() -> Any:
    made: list[World] = []

    def make(files: _Files | None = None) -> World:
        made.append(World(files or _Files()).seed())
        return made[-1]

    yield make
    _clean(made)


def _clean(made: list[World]) -> None:
    if not made:
        return  # an empty pattern matches every row of the database
    tags = "|".join(w.tag for w in made)
    projects = [w.project for w in made]

    async def go() -> None:
        async with _Acquired() as conn, conn.transaction():
            await conn.execute("SELECT set_config('umrs.redacting', 'on', true)")
            # Claims retain their node linkage until the dependent rows are
            # removed; the remaining tables keep the established ordering.
            for table in sorted(
                REACHED, key=lambda table: (table != "knowledge_claims", _LAST.__contains__(table))
            ):
                await conn.execute(
                    f"DELETE FROM {table} t WHERE t::text ~ $1",  # noqa: S608
                    tags,
                )
            await conn.execute(
                "DELETE FROM verification_reports WHERE project_id = ANY($1)", projects
            )
            await conn.execute(
                "DELETE FROM knowledge_events WHERE details->>'project_id' = ANY($1)", projects
            )
            await conn.execute("DELETE FROM projects WHERE project_id = ANY($1)", projects)

    asyncio.run(go())


def test_a_cleanup_without_a_world_deletes_nothing() -> None:
    before = sql("SELECT count(*) AS n FROM knowledge_terms")[0]["n"]
    _clean([])
    assert before and sql("SELECT count(*) AS n FROM knowledge_terms")[0]["n"] == before


# ── the inventory ────────────────────────────────────────────────────────────


def test_every_table_of_the_schema_is_in_the_inventory() -> None:
    """A new table must be reached, or listed with the reason why not."""
    listed = [table for tables in NOT_REACHED.values() for table in tables]
    assert len(listed) == len(set(listed)) and not REACHED & set(listed)
    assert set(_columns()) <= REACHED | set(listed)


def test_the_seed_puts_the_text_into_every_reached_table(world) -> None:
    """Else the scans below prove nothing about a table."""
    w = world()
    held = {c.split(".")[0] for c in _where(w.phrase) | _where(w.person) | _where("[0.7311,")}
    assert held == REACHED


# ── a document ───────────────────────────────────────────────────────────────


def test_a_redacted_document_is_gone_from_every_table(world) -> None:
    w = world()
    outcome = w.redact("artifact")
    assert outcome.error == "" and outcome.remaining is None
    assert _where(w.phrase) == set()
    assert _where("[0.7311,") == set()
    assert w.files.held == {}


def test_tombstones_and_events_stay(world) -> None:
    w = world()
    w.redact("artifact")
    row = sql(
        "SELECT status, title, content_hash FROM knowledge_artifacts WHERE artifact_id = $1", w.art
    )[0]
    assert tuple(row) == ("redacted", MARKER, w.hash)
    nodes = sql(
        "SELECT node_id, label, invalid_reason FROM knowledge_nodes "
        "WHERE content->>'artifact_id' = $1 ORDER BY 1",
        w.art,
    )
    assert [tuple(n)[1:] for n in nodes] == [(MARKER, "redacted")] * 3
    assert {w.file, w.chunk} < {n[0] for n in nodes}
    events = sql(
        "SELECT event_type, details FROM knowledge_events WHERE artifact_id = $1 "
        "ORDER BY event_type",
        w.art,
    )
    assert [e[0] for e in events] == ["parsed", "redacted"]
    assert (events[1][1]["actor"], events[1][1]["reason"]) == ("dana", "case 7")


def test_an_open_proposal_is_declined_and_never_executes(world, sync_pool) -> None:
    from umrs.knowledge.graph_registry import ProposalStore

    w = world()
    w.redact("artifact")
    store = ProposalStore(sync_pool)
    proposal = store.get_proposal(f"prop-{w.tag}")
    assert (proposal.status, proposal.reason) == ("declined", MARKER)
    with contextlib.suppress(Exception):  # refused by name is as good
        store.decide(f"prop-{w.tag}", approved=True, decided_by="dana")
    assert store.get_proposal(f"prop-{w.tag}").status == "declined"


def test_the_dry_run_changes_nothing_and_counts_what_the_run_does(world) -> None:
    w = world()
    before, files = _contents(w.project), dict(w.files.held)
    plan = w.plan("artifact")
    assert _contents(w.project) == before and w.files.held == files
    assert plan.counts["files"] == 1 and plan.counts["export_bundles"] == 1
    outcome = w.redact("artifact")
    assert outcome.counts == plan.counts


@pytest.mark.parametrize("kind", ["artifact", "node", "person"])
def test_a_second_run_is_a_no_op(world, kind) -> None:
    w = world()
    w.redact(kind)
    before = _contents(w.project)
    again = w.redact(kind)
    assert (again.plan.total, again.remaining) == (0, None)
    assert _contents(w.project) == before


def test_nothing_larger_than_the_shown_dry_run_is_erased(world) -> None:
    w = world()
    shown = w.plan("artifact").digest
    w._node(f"node-chunk-{w.art}-1", "late", "entity", {"kind": "chunk"})
    before = _contents(w.project)
    for confirm in (shown, "", w.plan("node").digest):
        with pytest.raises(PlanChanged):
            asyncio.run(
                w.redactor().run(
                    w.target("artifact"), confirm=confirm, actor="dana", reason="case 7"
                )
            )
    assert _contents(w.project) == before


def test_a_large_target_goes_in_parts(world) -> None:
    w = world()
    for index in range(1, 8):
        w._node(f"node-chunk-{w.art}-{index}", w.phrase, "entity", {"kind": "chunk"})
    first = w.redact("artifact", batch=2, max_rows=6)
    assert first.remaining is not None and first.to_dict()["done"] is False
    # Halfway, the document is already closed for every writer.
    assert w.value("SELECT status FROM knowledge_artifacts WHERE artifact_id = $1") == "redacted"
    for _ in range(20):
        if w.redact("artifact", batch=2, max_rows=6).remaining is None:
            break
    assert _where(w.phrase) == set()


def test_a_file_that_cannot_be_deleted_is_named_as_left(world) -> None:
    w = world()

    def broken(_bucket: str, _key: str) -> None:
        raise OSError("no answer")

    w.files.delete = broken  # type: ignore[method-assign]
    outcome = w.redact("artifact")
    assert "OSError" in outcome.error and outcome.remaining.counts["files"] == 1
    del w.files.delete
    assert w.redact("artifact").remaining is None and w.files.held == {}


@pytest.mark.parametrize("kind", ["artifact", "node", "person"])
def test_another_projects_rows_stay(world, kind) -> None:
    w, other = world(), world()
    # The other project holds the same bytes, and names the same person.
    sql(
        "UPDATE knowledge_artifacts SET content_hash = $1, content = $2, title = $3 "
        "WHERE artifact_id = $4",
        w.hash,
        w.text,
        w.person,
        other.art,
    )
    before, files = _contents(other.project), dict(other.files.held)
    assert w.redact(kind).remaining is None
    assert _contents(other.project) == before and other.files.held == files


# ── it does not come back ────────────────────────────────────────────────────


def _ingest_job(w: World) -> Any:
    spec = {"graph_id": w.graph, "origin_actor": "user"}
    return SimpleNamespace(job_id="j2", project_id=w.project, spec=spec, user_id="erin")


def _ingest_again(w: World, monkeypatch: Any) -> dict[str, Any]:
    from umrs.jobs import knowledge_adapters as ka

    monkeypatch.setattr(ka, "_resolve_knowledge_dsn", lambda: _URL)
    attempt = SimpleNamespace(attempt_id="a2", metrics={})
    source = {"kind": "inline_text", "uri": "again.md", "content": w.text}
    _ref, sent = ka._run_ingest_sync(
        _ingest_job(w), attempt, w.files, _BUCKET, [source], w.project, []
    )
    return {"sent": sent, "result": json.loads(attempt.metrics["result"])}


def test_the_same_bytes_are_not_stored_again(world, monkeypatch) -> None:
    w = world()
    w.redact("artifact")
    before = _contents(w.project)
    again = _ingest_again(w, monkeypatch)
    assert again["sent"] == []
    assert "knowledge redacted" in json.dumps(again["result"]["failed_items"])
    assert (
        w.files.held == {}
        and _contents(w.project)["knowledge_artifacts"] == (before["knowledge_artifacts"])
    )


def test_the_bytes_under_a_rag_document_id_are_refused_too(world) -> None:
    import asyncpg

    w = world()
    w.redact("artifact")
    with pytest.raises(asyncpg.PostgresError, match="knowledge redacted"):
        _insert(
            "knowledge_artifacts",
            artifact_id=f"artifact-rag-doc-{w.hash[:12]}-ab12cd34",
            project_id=w.project,
            content_hash="of the name",
            status="active",
        )


@pytest.mark.parametrize("named", ["scan", "text"])
def test_a_scan_and_its_ocr_text_go_together(world, named) -> None:
    import asyncpg

    w = world()
    text = f"art-text-{w.tag}"
    ocr = {
        "artifact_id": text,
        "project_id": w.project,
        "content_hash": hashlib.sha256(text.encode()).hexdigest(),
        "content": w.text,
        "title": f"{w.phrase}.ocr.md",
        "status": "active",
        "metadata": {"ocr": {"artifact_id": w.art, "model": "m"}},
    }
    _insert("knowledge_artifacts", **ocr)
    target = Target("artifact", {"scan": w.art, "text": text}[named], w.project)
    plan = asyncio.run(w.redactor().plan(target))
    assert plan.documents == sorted([w.art, text])
    asyncio.run(w.redactor().run(target, confirm=plan.digest, actor="dana", reason="case 7"))
    assert _where(w.phrase) == set()
    # An OCR job that was running reads the scan again: other text, same scan.
    late = {**ocr, "artifact_id": f"{text}-2", "content_hash": "f" * 64}
    with pytest.raises(asyncpg.PostgresError, match="knowledge redacted"):
        _insert("knowledge_artifacts", **late)


def test_the_scan_of_a_text_that_names_a_person_is_listed(world) -> None:
    w = world()
    scan = f"art-scan-{w.tag}"
    _insert(
        "knowledge_artifacts",
        artifact_id=scan,
        project_id=w.project,
        content_hash="e" * 64,
        status="active",
    )
    sql(
        "UPDATE knowledge_artifacts SET metadata = $2 WHERE artifact_id = $1",
        w.art,
        {"ocr": {"artifact_id": scan}},
    )
    assert w.redact("person").plan.documents == sorted([w.art, scan])


def test_the_store_names_the_refusal(world) -> None:
    from umrs.knowledge.store import ArtifactRedacted, KnowledgeStore

    w = world()
    w.redact("artifact")
    store = KnowledgeStore(_Pool())
    with pytest.raises(ArtifactRedacted, match="erased"):
        asyncio.run(
            store.insert_artifact(
                artifact_id=f"art-new-{w.tag}",
                content_hash=w.hash,
                kind="document",
                project_id=w.project,
            )
        )


@pytest.mark.parametrize("kind", ["artifact", "person"])
def test_understand_and_embed_write_nothing_more(world, kind) -> None:
    from umrs.jobs import knowledge_adapters as ka

    w = world()
    w.redact(kind)
    job = SimpleNamespace(project_id=w.project, spec={"graph_id": w.graph}, job_id="j3")
    store = SimpleNamespace(_pool=_FetchPool())
    assert "knowledge redacted" in asyncio.run(ka._artifact_row_absent(store, job, w.art))
    before = _contents(w.project)
    chunk = f"node-chunk-{w.art}-9"
    w._node(chunk, w.phrase, "entity", {"kind": "chunk", "text": w.text})
    w._node(w.sem + "-2", w.phrase, "concept", {"source": w.text})
    _insert(
        "knowledge_ir",
        ir_id=f"ir2-{w.tag}",
        artifact_id=w.art,
        ir_type="document",
        content={"summary": w.text},
        content_hash="h2",
        version=2,
    )
    _insert(
        "knowledge_node_embeddings",
        node_id=w.chunk,
        model_name="m2",
        dimension=768,
        embedding=str(_VECTOR),
        content_hash="h",
    )
    sql(
        "UPDATE knowledge_nodes SET search_text = $2, label = $2 WHERE node_id = $1",
        w.chunk,
        w.text,
    )
    assert _contents(w.project) == before


class _FetchPool(_Pool):
    async def fetchrow(self, statement: str, *args: Any) -> Any:
        async with _Acquired() as conn:
            return await conn.fetchrow(statement, *args)

    async def fetchval(self, statement: str, *args: Any) -> Any:
        async with _Acquired() as conn:
            return await conn.fetchval(statement, *args)


def test_a_tombstone_is_not_deleted(world) -> None:
    import asyncpg

    w = world()
    w.redact("artifact")
    # The durable claim fixture references its replacement node; remove that
    # dependent fixture row before testing the node tombstone itself.
    sql("DELETE FROM knowledge_claims WHERE project_id = $1", w.project)
    sql("DELETE FROM knowledge_nodes WHERE project_id = $1", w.project)
    assert w.value("SELECT count(*) FROM knowledge_nodes WHERE content->>'artifact_id' = $1") == 3
    with pytest.raises(asyncpg.PostgresError, match="knowledge redacted"):
        sql("DELETE FROM knowledge_artifacts WHERE artifact_id = $1", w.art)


def test_the_stale_vector_sweep_leaves_redacted_documents(world) -> None:
    from umrs.knowledge.embedding_metadata import _stale_where

    w = world()
    w.redact("person")
    clause, params = _stale_where("m", None, w.project)
    for index in range(1, len(params) + 1):
        clause = clause.replace("%s", f"${index}", 1)
    stale = "SELECT artifact_id FROM knowledge_artifacts WHERE "
    assert w.art not in {r[0] for r in sql(stale + clause, *params)}
    sql("UPDATE knowledge_artifacts SET metadata = '{}' WHERE artifact_id = $1", w.art)
    assert w.art not in {r[0] for r in sql(stale + clause, *params)}  # the mark stays


# ── retrieval and export ─────────────────────────────────────────────────────


def _lanes(w: World, pool: Any, query: str) -> dict[str, list[str]]:
    from umrs.knowledge.retrieval.dense import dense_lane
    from umrs.knowledge.retrieval.graph_lane import bridge_lane
    from umrs.knowledge.retrieval.lexical import clear_caches, ident_lane, lexical_lane
    from umrs.knowledge.retrieval.types import RetrieveSpec

    clear_caches()
    spec = RetrieveSpec((query,), w.project, graph_lane="on")
    found = {
        "dense": dense_lane(pool, [_VECTOR], _MODEL, spec, limit=10),
        "lexical": lexical_lane(pool, query, spec, limit=10),
        "ident": ident_lane(pool, query, spec, limit=10),
        "graph": bridge_lane(pool, spec, vector=_VECTOR, model=_MODEL, kept=[]),
    }
    return {name: [c.node_id for c in lane.candidates] for name, lane in found.items()}


def test_no_retrieval_lane_finds_the_document(world, sync_pool) -> None:
    w = world()
    before = _lanes(w, sync_pool, w.phrase)
    assert w.chunk in before["dense"] and w.chunk in before["lexical"]
    w.redact("artifact")
    assert not any(_lanes(w, sync_pool, w.phrase).values())


def _export(w: World, folder: Any) -> str:
    from umrs.knowledge.bundle_export import KnowledgeExportEngine
    from umrs.knowledge.store import KnowledgeStore

    exporter = KnowledgeExportEngine(
        KnowledgeStore(_FetchPool()), folder, secret_key="k" * 32,
        artifact_reader=w.files.held.get, include_raw=True,
        raw_acknowledgement={"acknowledged_by": "dana"},
    )  # fmt: skip
    asyncio.run(exporter.export_project(w.project))
    return "\n".join(
        p.read_bytes().decode("utf-8", "replace") for p in folder.rglob("*") if p.is_file()
    )


def test_no_export_carries_the_document(world, tmp_path) -> None:
    w = world()
    assert w.phrase in _export(w, tmp_path / "before")
    w.redact("artifact")
    after = _export(w, tmp_path / "after")
    assert w.phrase not in after and w.chunk not in after


def test_no_export_carries_the_person(world, tmp_path) -> None:
    w = world()
    assert w.person in _export(w, tmp_path / "before")
    w.redact("person")
    after = _export(w, tmp_path / "after")
    assert w.person not in after and w.phrase in after


# ── a node ───────────────────────────────────────────────────────────────────


def test_a_node_is_erased_and_its_document_named(world) -> None:
    w = world()
    outcome = w.redact("node")
    assert outcome.remaining is None and outcome.plan.documents == [w.art]
    assert sql("SELECT 1 FROM knowledge_nodes WHERE node_id = $1", w.sem) == []
    assert not {c for c in _where(w.sem) if c.split(".")[0] in REACHED}
    before = _contents(w.project)
    w._node(w.sem, w.phrase, "concept", {"source": w.phrase})  # understand again
    assert _contents(w.project) == before
    assert w.value("SELECT status FROM knowledge_artifacts WHERE artifact_id = $1") == "active"


def test_regions_derived_from_an_erased_node_are_deleted(world) -> None:
    w = world()
    outcome = w.redact("node", w.file)
    assert outcome.error == "" and outcome.remaining is None
    assert (
        sql("SELECT 1 FROM catalog_regions WHERE derived_from_key = $1", f"data/{w.tag}.csv") == []
    )


def test_an_unknown_target_is_not_found(world) -> None:
    from umrs.knowledge.redaction import TargetNotFound

    w, other = world(), world()
    for kind, target_id in (("artifact", other.art), ("node", other.chunk)):
        with pytest.raises(TargetNotFound):
            asyncio.run(w.redactor().plan(Target(kind, target_id, w.project)))


# ── a person ─────────────────────────────────────────────────────────────────


def test_a_person_is_gone_from_every_table(world) -> None:
    w = world()
    outcome = w.redact("person")
    assert outcome.error == "" and outcome.remaining is None
    assert _where(w.person) == set()
    assert outcome.plan.documents == [w.art]  # its file still names them
    assert w.phrase in w.value("SELECT content FROM knowledge_artifacts WHERE artifact_id = $1")


def test_a_changed_chunk_is_read_from_its_own_text(world, sync_pool) -> None:
    """Its offsets into the stored file would bring the name back."""
    from umrs.knowledge.retrieval.hydrate import hydrate
    from umrs.knowledge.retrieval.types import Candidate

    w = world()
    w.redact("person")
    found = [Candidate(w.chunk)]
    hydrate(sync_pool, found, w.files.held.get)
    assert found[0].text == w.text.replace(w.person, MARKER)
    assert w.person not in repr(found[0])


def test_a_person_in_a_node_id_is_replaced(world) -> None:
    w = world()
    named = f"node-sem-{w.person}-{w.art}"
    w._node(named, w.person, "entity", {"source": w.person})
    w.redact("person")
    assert _where(w.person) == set()
    w._node(named, w.person, "entity", {"source": w.person})
    assert _where(w.person) == set()


def test_the_contribution_backfill_does_not_bring_a_person_back(world) -> None:
    from umrs.knowledge.contribution_backfill import Contribution, _without_erased

    kept = Contribution(
        artifact_id="a",
        graph_id="g2",
        project_id="p",
        user_id="erin",
        origin_actor="user",
        title="",
    )
    erased = Contribution(
        artifact_id="a",
        graph_id="g",
        project_id="p",
        user_id="carol-01",
        origin_actor="user",
        title="",
    )
    assert _without_erased([kept, erased], {("a", "g", MARKER)}) == [kept]


@pytest.mark.parametrize(
    ("text", "hit"),
    [("carol", True), ("by carol.", True), ("(carol)", True), ("carolの測定", True),
     ("carol-b", False), ("carol.b", False), ("a.carol", False), ("carol@site-a", False),
     ("caroline", False), ("Carol", False), ("ask @carol", True), ("a@carol", False),
     ("carol.pdf", True), ("carol.txt.", True), ("carol.pdfs", False), ("carol's", True)],
)  # fmt: skip
def test_an_identifier_is_a_whole_word(text, hit) -> None:
    assert sql("SELECT $1::text ~ $2", text, person_pattern("carol"))[0][0] is hit


@pytest.mark.parametrize("word", ["a", " carol", "user", "Agent", "p-1", "a\nb", "--"])
def test_a_word_of_the_structure_is_no_person(word) -> None:
    with pytest.raises(ValueError):
        check_identifier(word, "p-1")


# ── found by the review ──────────────────────────────────────────────────────


def _staged(w: World, name: str, **metadata: Any) -> str:
    """The document came from an upload of that name; its staged key."""
    key = f"knowledge-uploads/{w.project}/u1/{name}"
    w.files.held[key] = w.text.encode()
    meta = {"staged_from": f"s3://{_BUCKET}/{key}", "source_name": name, **metadata}
    sql("UPDATE knowledge_artifacts SET metadata = $2 WHERE artifact_id = $1", w.art, meta)
    return key


def _metadata(w: World) -> dict[str, Any]:
    return w.value("SELECT metadata FROM knowledge_artifacts WHERE artifact_id = $1")


def test_a_staged_upload_named_after_the_person_is_deleted(world) -> None:
    """Its reference was rewritten first, and no later run found the file."""
    w = world()
    key = _staged(w, "Carol Smith CV.pdf")
    first = w.redact("person", "Carol Smith")
    assert first.remaining is None and first.counts["files"] == 1
    assert first.plan.documents == [w.art] and key not in w.files.held
    assert w.key in w.files.held  # the document itself stays, and is listed
    assert _metadata(w) == {"source_name": f"{MARKER} CV.pdf", "redacted": "identifiers"}
    second = w.redact("artifact")
    assert second.counts["files"] == 1 and w.files.held == {}


def test_the_only_copy_of_a_document_keeps_its_reference(world) -> None:
    w = world()
    key = _staged(w, "Carol Smith CV.pdf")
    del w.files.held[w.key]
    sql(
        "UPDATE knowledge_artifacts SET source_ref = $2 WHERE artifact_id = $1",
        w.art,
        f"s3://{_BUCKET}/{key}",
    )
    outcome = w.redact("person", "Carol Smith")
    assert outcome.remaining is None and key in w.files.held
    assert _metadata(w)["staged_from"].endswith(key)
    assert any("are kept" in note for note in outcome.to_dict()["notes"])
    w.redact("artifact")
    assert w.files.held == {}


def test_a_document_that_only_records_the_person_is_listed_and_not_held(world) -> None:
    w = world()
    meta = {"provenance": {"path": "/home/zed99/notes.md"}}
    sql("UPDATE knowledge_artifacts SET metadata = $2 WHERE artifact_id = $1", w.art, meta)
    assert w.redact("person", "zed99").plan.documents == [w.art]
    assert "redacted" not in _metadata(w)


def _named_node(w: World, slug: str, label: str, **content: Any) -> str:
    node_id = f"node-sem-{slug}-{w.art}"
    w._node(node_id, label, "entity", {"source": label, **content})
    return node_id


@pytest.mark.parametrize(
    ("person", "slug", "label"),
    [("alice", "alice-b", "alice-b"), ("li", "li-ion-battery", "Li-ion battery"),
     ("li", "li", "Li")],
)  # fmt: skip
def test_a_node_of_another_name_is_not_replaced(world, person, slug, label) -> None:
    w = world()
    other = _named_node(w, slug, label)
    edge = f"e-x-{w.tag}"
    _insert(
        "knowledge_edges", edge_id=edge, project_id=w.project, source_id=other,
        target_id=w.file, relation_type="mentions", content={}, graph_id=w.graph,
    )  # fmt: skip
    outcome = w.redact("person", person)
    assert outcome.plan.documents == [] and outcome.plan.replaced_nodes == []
    assert sql("SELECT label FROM knowledge_nodes WHERE node_id = $1", other)[0][0] == label
    assert sql("SELECT 1 FROM knowledge_edges WHERE edge_id = $1", edge)
    # ... but what another node says about the person is replaced in place.
    friend = _named_node(w, f"{person}-friend", "someone else", note=f"knows {person}")
    w.redact("person", person)
    content = sql("SELECT content FROM knowledge_nodes WHERE node_id = $1", friend)[0][0]
    assert content["note"] == f"knows {MARKER}"


def test_the_dry_run_names_the_nodes_it_will_replace(world) -> None:
    w = world()
    node = _named_node(w, "alice-doe", "alice Doe")
    by_id = _named_node(w, "alice", "A. D.", note="this is alice")
    outcome = w.redact("person", "alice")
    shown = outcome.plan.to_dict()["replaced_nodes"]
    assert shown == [{"id": by_id, "label": "A. D."}, {"id": node, "label": "alice Doe"}]
    assert "replaced_nodes" not in outcome.to_dict()
    assert sql("SELECT 1 FROM knowledge_nodes WHERE node_id = ANY($1)", [node, by_id]) == []


def test_other_spellings_are_counted_and_left(world) -> None:
    w = world()
    chunk = f"node-chunk-{w.art}-5"
    text = (
        "Carol01 wrote.\nCarol01, mail carol01@site-a.org, ask @carol01, see carol01.pdf "
        "and carol01's; carol01-notes, carol012"
    )
    w._node(chunk, "c5", "entity", {"kind": "chunk", "text": "x"}, search_text=text)
    sql(
        "UPDATE knowledge_graphs SET provenance = $2 WHERE graph_id = $1",
        w.graph,
        {"note for carol01": 1},
    )
    shown = asyncio.run(w.redactor().plan(Target("person", "carol01", w.project))).to_dict()
    left = {"rows": 1, "spellings": ["Carol01", "carol01-notes", "carol01@site-a.org"]}
    assert shown["similar"] == {"knowledge_nodes": left}
    assert any("other spellings" in note for note in shown["notes"])
    done = w.redact("person", "carol01").to_dict()
    assert done["done"] is True and done["similar"] == shown["similar"]
    now = sql("SELECT search_text FROM knowledge_nodes WHERE node_id = $1", chunk)[0][0]
    assert f"ask @{MARKER}, see {MARKER}.pdf and {MARKER}'s; carol01-notes" in now
    provenance = "SELECT provenance FROM knowledge_graphs WHERE graph_id = $1"
    assert sql(provenance, w.graph)[0][0] == {f"note for {MARKER}": 1}


def test_a_column_that_is_not_replaced_is_reported(world) -> None:
    """The object key of a data file, for example."""
    w = world()
    # This focused check renames the parent key; the region fixture's
    # cross-row erasure behaviour is covered by the document/node/person scans.
    sql("DELETE FROM catalog_regions WHERE project_id = $1", w.project)
    sql(
        "UPDATE catalog_objects SET s3_key = $2 WHERE s3_key = $1",
        f"data/{w.tag}.csv",
        f"data/{w.person}/x.csv",
    )
    done = w.redact("person").to_dict()
    assert done["similar"] == {"catalog_objects": {"rows": 1, "spellings": [w.person]}}


def test_a_full_person_run_leaves_no_other_spelling(world) -> None:
    assert world().redact("person").plan.similar == {}


def _dies_after(calls: int, files: _Files) -> _Bundles:
    """A bundle shelf that answers so many times, then never again."""
    left = [calls]

    class Dying(_Bundles):
        def stored(self, project_id: str) -> list[str]:
            left[0] -= 1
            if left[0] < 0:
                raise OSError("no answer")
            return super().stored(project_id)

        def delete(self, _project_id: str, _names: list[str]) -> None:
            raise OSError("no answer")

    return Dying(files)


@pytest.fixture
def rag(world, sync_pool) -> Any:
    """A document as the rag upload writes it, then its text."""
    from umrs.knowledge.rag_upload_mint import mint_rag_upload

    w = world()
    document = f"doc-{w.hash[:12]}-aa11bb22"
    minted = mint_rag_upload(
        sync_pool, project_id=w.project, document_id=document, filename="notes.md",
        mime_type="text/markdown", chunks=[{"md5": "m", "start": 0, "end": 9}],
        embeddings=[_VECTOR], model_name=_MODEL,
    )  # fmt: skip
    chunk = f"ragdoc-{document}-chunk0"
    assert minted == 1
    sql("UPDATE knowledge_nodes SET search_text = 'zed99 said so' WHERE node_id = $1", chunk)
    yield SimpleNamespace(world=w, artifact=f"artifact-rag-{document}", chunk=chunk)
    sql_redacting("DELETE FROM knowledge_edges WHERE source_id = $1", chunk)
    sql_redacting("DELETE FROM knowledge_claims WHERE project_id = $1", w.project)
    sql_redacting("DELETE FROM knowledge_nodes WHERE project_id = $1", w.project)


def sql_redacting(statement: str, *args: Any) -> None:
    async def go() -> None:
        async with _Acquired() as conn, conn.transaction():
            await conn.execute("SELECT set_config('umrs.redacting', 'on', true)")
            await conn.execute(statement, *args)

    asyncio.run(go())


def test_a_rag_document_that_names_the_person_is_listed_and_held(rag) -> None:
    w = rag.world
    outcome = w.redact("person", "zed99")
    assert outcome.plan.documents == [rag.artifact]
    sql("UPDATE knowledge_nodes SET search_text = 'zed99 again' WHERE node_id = $1", rag.chunk)
    text = sql("SELECT search_text FROM knowledge_nodes WHERE node_id = $1", rag.chunk)[0][0]
    assert text == f"{MARKER} said so"


def test_the_document_of_a_rag_chunk_is_named(rag) -> None:
    outcome = rag.world.redact("node", rag.chunk)
    assert outcome.plan.documents == [rag.artifact]
    assert any("redact it too" in note for note in outcome.to_dict()["notes"])
    assert rag.world.redact("node", rag.chunk).plan.documents == [rag.artifact]


def test_a_title_that_equals_the_marker_does_not_hide_a_document(world) -> None:
    w = world()
    sql("UPDATE knowledge_artifacts SET title = $2 WHERE artifact_id = $1", w.art, w.person)
    w.redact("person")
    outcome = w.redact("artifact")
    assert (outcome.counts["files"], outcome.counts["artifacts"]) == (1, 1)
    assert w.files.held == {} and _where(w.phrase) == set()


def test_a_text_that_equals_the_marker_does_not_hide_a_row(world) -> None:
    w = world()
    for table, column in (
        ("knowledge_graph_proposals", "reason"), ("evidence_items", "content"),
        ("scientific_memory_entries", "content"), ("memory_items", "content"),
        ("verification_sessions", "question"), ("verification_findings", "title"),
        ("skills", "skill_md"), ("compiled_skills", "skill_name"),
        ("catalog_objects", "deterministic_summary"),
    ):  # fmt: skip
        sql(f"UPDATE {table} t SET {column} = $1 WHERE t::text ~ $2", MARKER, w.tag)  # noqa: S608
    outcome = w.redact("artifact")
    assert outcome.remaining is None and _where(w.phrase) == set()
    status = "SELECT status FROM knowledge_graph_proposals WHERE proposal_id = $1"
    assert sql(status, f"prop-{w.tag}")[0][0] == "declined"


def test_the_file_goes_from_the_projects_own_store_too(world) -> None:
    w = world()
    own = _Files()
    own.held[w.key] = w.text.encode()
    redactor = Redactor(_Pool(), lambda _project: [w.files, own], _Bundles(w.files))
    target = w.target("artifact")
    shown = asyncio.run(redactor.plan(target))
    assert shown.counts["files"] == 1
    asyncio.run(redactor.run(target, confirm=shown.digest, actor="dana", reason="case 7"))
    assert own.held == {} and w.files.held == {}


def test_a_file_that_is_still_there_is_not_counted_as_deleted(world) -> None:
    w = world()
    w.files.delete = lambda _bucket, _key: None  # type: ignore[method-assign]
    outcome = w.redact("artifact")
    assert outcome.to_dict()["done"] is False and outcome.counts["files"] == 0


def test_the_stores_of_a_bound_project(monkeypatch) -> None:
    from umrs.api import knowledge_redaction as api
    from umrs.jobs import knowledge_adapters
    from umrs.shared.storage import project_storage, s3_config

    own = SimpleNamespace(bucket="site-b", get_client=_Files)
    monkeypatch.setattr(
        knowledge_adapters, "_build_s3_client", lambda _spec: (_Files(), _BUCKET)
    )
    monkeypatch.setattr(s3_config, "get_s3_config", lambda: SimpleNamespace(bucket=_BUCKET))
    monkeypatch.setattr(project_storage, "project_s3_config", lambda p: own if p == "p-1" else None)
    assert [s.content_bucket for s in api.file_stores("p-1")] == ["site-b"]
    assert [s.content_bucket for s in api.file_stores("p-2")] == [_BUCKET]
    monkeypatch.setattr(api, "object_store", lambda _project_id: None)
    assert api.file_stores("p-1") == []


def test_the_store_says_whether_it_holds_an_object() -> None:
    from botocore.exceptions import ClientError
    from umrs.api.knowledge_artifact_delete import S3ObjectStore

    def head(Bucket: str, Key: str) -> dict:  # noqa: N803
        if Key != "there":
            raise ClientError({"Error": {"Code": Key}}, "HeadObject")
        return {}

    store = S3ObjectStore(SimpleNamespace(head_object=head), _BUCKET, _BUCKET)
    assert store.holds(_BUCKET, "there") is True and store.holds(_BUCKET, "404") is False
    with pytest.raises(ClientError):
        store.holds(_BUCKET, "403")


def _import(w: World, bundle: Any) -> Any:
    from umrs.knowledge.artifact_storage import ArtifactStorage
    from umrs.knowledge.bundle_import import KnowledgeImportEngine
    from umrs.knowledge.store import KnowledgeStore

    def write(project_id: str, content: bytes) -> str:
        storage = ArtifactStorage(w.files, _BUCKET)
        return storage.key(project_id, storage.put_artifact(project_id, content)[0])

    engine = KnowledgeImportEngine(
        store=KnowledgeStore(_FetchPool()), secret_key="k" * 32, raw_writer=write
    )
    return asyncio.run(engine.import_project(bundle, target_project_id=w.project))


def _foreign_bundle(w: World, other: World, folder: Any) -> Any:
    """A bundle of another installation with the same bytes, under its ids."""
    sql("UPDATE scientific_catalogs SET licence = 'CC-BY-4.0' WHERE project_id = $1", other.project)
    _export(other, folder)
    _clean([other])
    return next(folder.rglob("manifest.json")).parent


def test_an_import_brings_no_file_and_no_summary_back(world, tmp_path) -> None:
    w, other = world(), world()
    sql(
        "UPDATE knowledge_artifacts SET content_hash = $2 WHERE artifact_id = $1",
        w.art,
        other.hash,
    )
    kept = f"data/{other.tag}-free.csv"
    _insert("catalog_objects", project_id=other.project, s3_key=kept, summary="free")
    # What another document says about the erased one is that document's own text.
    sql_redacting("DELETE FROM knowledge_nodes WHERE node_id = $1", f"node-other-{other.tag}")
    bundle = _foreign_bundle(w, other, tmp_path / "b")
    assert list((bundle / "raw").iterdir())
    w.redact("artifact")
    result = _import(w, bundle)
    assert result.raw_unbound == 1 and w.files.held == {}
    assert _where(other.phrase) == set()
    keys = sql("SELECT s3_key FROM catalog_objects WHERE project_id = $1", w.project)
    assert kept in {k[0] for k in keys}  # a row of another document is imported
    # A file that an import stored before this rule is found by its hash.
    again = f"projects/{w.project}/knowledge/artifacts/{other.hash}"
    w.files.held[again] = other.text.encode()
    assert w.redact("artifact").counts["files"] == 1 and w.files.held == {}


def test_a_chunk_of_a_refused_rag_document_is_not_imported() -> None:
    from umrs.knowledge.bundle_import import _Unwritten

    unwritten = _Unwritten()
    unwritten.artifact("artifact-rag-doc-1", "")
    assert unwritten.skips_node({"node_id": "n", "content": {"document_id": "doc-1"}})
    assert not unwritten.skips_node({"node_id": "n", "content": {"document_id": "doc-2"}})


# ── the route ────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def sync_pool() -> Any:
    from psycopg2.pool import ThreadedConnectionPool

    pool = ThreadedConnectionPool(1, 4, _URL)
    yield pool
    pool.closeall()


@pytest.fixture
def route(world, sync_pool, monkeypatch) -> Any:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from umrs.api import knowledge_redaction as api

    from umrs_protocol.handshake_hmac import sign_claims

    w = world()
    audit: list[dict[str, Any]] = []

    async def pool(_request: Any) -> Any:
        return _Pool()

    monkeypatch.setenv("UMRS_AUTH_MODE", "strict")
    monkeypatch.setenv("UMRS_HANDSHAKE_HMAC_SECRET", _SECRET_KEY)
    monkeypatch.setattr(api, "knowledge_asyncpg_pool", pool)
    monkeypatch.setattr(api, "file_stores", lambda _project: [w.files])
    monkeypatch.setattr(api, "StoredBundles", lambda: _Bundles(w.files))
    monkeypatch.setattr(api, "_refuse_disabled", lambda _actor: None)
    monkeypatch.setattr(api, "emit_audit", lambda e, **kw: audit.append({"event": e, **kw}))
    app = FastAPI()
    app.state.umrs_db_pool = sync_pool
    app.include_router(api.router)
    client = TestClient(app, raise_server_exceptions=False)

    def post(
        kind: str = "artifact", *, admin: bool = True, headers: Any = None, **body: Any
    ) -> Any:
        claims = {
            "X-User-ID": "dana",
            "X-Verified-Project-ID": w.project,
            "X-Verified-Is-Admin": str(admin).lower(),
            "X-Verified-HMAC": sign_claims(_SECRET_KEY, "dana", w.project, admin),
            **(headers or {}),
        }
        target = {"kind": kind, "id": w.target(kind).id}
        sent = {"project_id": w.project, "target": target, "reason": "case 7", **body}
        return client.post("/umrs/knowledge/redactions", json=sent, headers=claims)

    return SimpleNamespace(world=w, audit=audit, post=post)


def test_the_route_shows_then_redacts(route) -> None:
    shown = route.post()
    assert shown.status_code == 200, shown.text
    assert shown.json()["dry_run"] is True and shown.json()["counts"]["nodes"] == 2
    assert route.post(dry_run=False).status_code == 409
    done = route.post(dry_run=False, confirm=shown.json()["digest"])
    assert done.status_code == 200, done.text
    assert done.json()["done"] is True and done.json()["counts"] == shown.json()["counts"]
    assert _where(route.world.phrase) == set()


@pytest.mark.parametrize("kind", ["artifact", "node", "person"])
def test_the_audit_never_holds_the_removed_text(route, kind) -> None:
    digest = route.post(kind).json()["digest"]
    assert route.post(kind, dry_run=False, confirm=digest).json()["done"] is True
    planned, ran = route.audit
    assert (planned["event"], ran["event"]) == ("knowledge.redaction_planned", "knowledge.redacted")
    assert ran["actor"] == "dana" and ran["details"]["reason"] == "case 7"
    assert ran["details"]["counts"] == planned["details"]["counts"]
    text = json.dumps(route.audit)
    gone = {
        "artifact": route.world.phrase,
        "node": route.world.phrase,
        "person": route.world.person,
    }
    assert gone[kind] not in text


def test_a_run_that_loses_the_store_halfway_is_recorded(route, monkeypatch) -> None:
    from umrs.api import knowledge_redaction as api

    w = route.world
    digest = route.post().json()["digest"]
    route.audit.clear()
    monkeypatch.setattr(api, "StoredBundles", lambda: _dies_after(1, w.files))
    answer = route.post(dry_run=False, confirm=digest)
    assert answer.status_code == 200, answer.text
    assert answer.json()["done"] is False and "OSError" in answer.json()["error"]
    (record,) = route.audit
    assert (record["event"], record["outcome"]) == ("knowledge.redacted", "failure")
    assert record["details"]["counts"]["files"] == 1 and record["details"]["done"] is False


def test_a_store_that_is_down_changes_nothing(route, monkeypatch) -> None:
    from umrs.api import knowledge_redaction as api

    before = _contents(route.world.project)
    monkeypatch.setattr(api, "file_stores", lambda _project: [])
    assert route.post(dry_run=False, confirm="x").status_code == 503
    assert _contents(route.world.project) == before


@pytest.mark.parametrize(
    ("admin", "headers"),
    [
        (True, {"x-r4-actor": "agent"}),
        (True, {"x-umrs-actor": "agent"}),
        (True, {"x-r4-scope": "forged"}),
        (True, {"x-umrs-scope": "forged"}),
        (False, {}),
    ],
)
def test_agents_scopes_and_members_are_refused(route, admin, headers) -> None:
    before = _contents(route.world.project)
    answer = route.post(admin=admin, headers=headers)
    assert answer.status_code in (401, 403), answer.text
    assert route.audit == [] and _contents(route.world.project) == before


def test_a_valid_scope_is_refused_too(route) -> None:
    from umrs.scopes import tokens

    token, _claims = tokens.issue(
        user="dana",
        project=route.world.project,
        path="loop-1",
        grants=("ingest",),
        secret=_SECRET_KEY,
    )
    answer = route.post(headers={"x-r4-scope": token})
    assert answer.status_code == 403 and "work-level scope" in answer.text


def test_the_reason_may_not_name_the_person(route) -> None:
    answer = route.post("person", reason=f"asked by {route.world.person}")
    assert answer.status_code == 400 and route.audit == []


def test_a_second_uploader_is_told_and_nothing_is_kept(route, sync_pool) -> None:
    from umrs.api.knowledge_upload import _refuse_erased

    w = route.world
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(umrs_db_pool=sync_pool)))

    def upload() -> None:
        w.files.held["staged"] = w.text.encode()
        asyncio.run(
            _refuse_erased(request, w.project, w.hash, client=w.files, bucket=_BUCKET, key="staged")
        )

    upload()  # not erased yet: accepted
    del w.files.held["staged"]
    w.redact("artifact")
    with pytest.raises(Exception, match="erased from the project") as refused:
        upload()
    assert refused.value.status_code == 409 and w.files.held == {}


def test_stored_bundles_are_found_in_the_store_and_on_disk(tmp_path, monkeypatch) -> None:
    from umrs.knowledge.redaction import StoredBundles

    files = _Files()
    files.held = {"p-1/knowledge-exports/j.kb.tar.gz": b"x", "p-2/knowledge-exports/k": b"y"}
    monkeypatch.setenv("UMRS_KB_EXPORT_DIR", str(tmp_path))
    own = _Files()
    own.held = {"p-1/knowledge-exports/k.kb.tar.gz": b"z"}
    stores = [(own, "site-b"), (files, _BUCKET)]
    monkeypatch.setattr(StoredBundles, "_stores", lambda _self, _project: stores)
    (tmp_path / "p-1").mkdir()
    (tmp_path / "p-1" / "nodes.jsonl").write_text("text")
    shelf = StoredBundles()
    names = shelf.stored("p-1")
    exports = "p-1/knowledge-exports/"
    assert names == [f"{exports}j.kb.tar.gz", f"{exports}k.kb.tar.gz", "local:p-1"]
    shelf.delete("p-1", names)
    assert shelf.stored("p-1") == [] and own.held == {}
    assert list(files.held) == ["p-2/knowledge-exports/k"]
    with pytest.raises(ValueError):
        shelf.stored("../p-1")
