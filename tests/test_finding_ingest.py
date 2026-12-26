"""Findings → knowledge assets with provenance (ADR-036 D4, WP-05; G-P1-1)."""

from __future__ import annotations

from pathlib import Path

import pytest
from umrs.knowledge import finding_ingest
from umrs.knowledge.finding_ingest import InMemoryFindingSink, mint_iteration
from umrs.knowledge.loop import Finding as LoopFinding
from umrs.knowledge.loop import (
    LoopIteration,
    LoopPhase,
    LoopStatus,
    ResearchLoop,
)
from umrs.knowledge.loop_hosting import HostingWiring, _pin_real_findings, configure

from umrs_protocol.research import EvidenceRef, EvidenceSource, Finding


def _loop() -> ResearchLoop:
    return ResearchLoop(
        loop_id="loop-f1",
        project_id="proj-a",
        research_goal="Does X raise yield?",
        status=LoopStatus.RUNNING,
        phase=LoopPhase.PUBLISHING,
        max_iterations=3,
        current_iteration=1,
        metadata={"durable_job_id": "job-42"},
    )


def _finding(fid: str = "finding-1", *, simulated: bool = False, evidence=("art-1",)) -> Finding:
    return Finding(
        finding_id=fid,
        statement="Batch-3 yield 85%",
        hypothesis_id="hyp-0",
        evidence_refs=[
            EvidenceRef(source=EvidenceSource.CATALOG, excerpt="yield 85%", artifact_id=a)
            for a in evidence
        ],
        workflow_run_id="wf-run-9",
        durable_job_id="job-wf-9",
        confidence=0.7,
        simulated=simulated,
    )


def _iteration(findings, *, status: str = "completed", results=None) -> LoopIteration:
    return LoopIteration(
        iteration_id="it-1",
        loop_id="loop-f1",
        iteration_number=1,
        phase=LoopPhase.MEMORY_UPDATE,
        hypothesis="X raises yield",
        analysis="a",
        evaluation="e",
        findings=list(findings),
        results=results or {},
        status=status,
    )


def _minted():
    """One real finding minted into an in-memory sink → (loop, sink, iteration, outcome)."""
    loop, sink = _loop(), InMemoryFindingSink()
    iteration = _iteration([_finding()])
    outcome = mint_iteration(loop, iteration, sink=sink)
    return loop, sink, iteration, outcome


def test_real_finding_minted_as_knowledge_artifact_with_provenance():
    _, sink, _, outcome = _minted()
    assert outcome.minted == ["finding-1"]
    art = sink.artifacts["finding-1"]
    assert art["project_id"] == "proj-a"
    assert art["source_ref"] == "loop:loop-f1#iteration-1"
    meta = art["metadata"]
    assert meta["asset_kind"] == "finding"
    assert meta["source_loop"] == "loop-f1"
    assert meta["hosting_job_id"] == "job-42"
    assert meta["evidence_artifact_ids"] == ["art-1"]
    assert meta["finding"]["statement"] == "Batch-3 yield 85%"


def test_real_finding_gets_graph_lineage_nodes_and_edges():
    _, sink, _, _ = _minted()
    assert set(sink.nodes) == {"finding-1", "loop:loop-f1", "art-1"}
    assert sink.nodes["finding-1"]["node_type"] == "concept"
    assert sink.nodes["loop:loop-f1"]["node_type"] == "entity"
    relations = {(e["source_id"], e["relation_type"], e["target_id"]) for e in sink.edges.values()}
    assert relations == {
        ("finding-1", "produced_by", "loop:loop-f1"),
        ("finding-1", "derived_from", "art-1"),
    }


def test_lineage_declares_core_classes_and_relations(monkeypatch):
    """The production sink preserves lineage while declaring its core types."""
    import asyncio
    from contextlib import asynccontextmanager

    from umrs.jobs import knowledge_adapters as ka
    from umrs.knowledge import store as store_mod

    loop = _loop()
    finding = _finding(evidence=("art-1", "art-2")).to_dict()
    nodes, edges = finding_ingest._lineage(loop, "finding-1", finding, "content-hash")
    written_nodes = []
    written_edges = []

    @asynccontextmanager
    async def pool():
        yield object()

    class _Store:
        def __init__(self, _pool):
            pass

        async def upsert_node(self, node):
            written_nodes.append(node)

        async def upsert_edge(self, edge):
            written_edges.append(edge)

    monkeypatch.setattr(ka, "_open_pool", pool)
    monkeypatch.setattr(store_mod, "KnowledgeStore", _Store)
    asyncio.run(finding_ingest.KnowledgeFindingSink()._link(loop.project_id, nodes, edges))

    assert {
        (node.node_id, node.node_type, node.node_class) for node in written_nodes
    } == {
        ("finding-1", "concept", "r4:Finding"),
        ("loop:loop-f1", "entity", "r4:Run"),
        ("art-1", "entity", "r4:Entity"),
        ("art-2", "entity", "r4:Entity"),
    }
    assert {
        (
            edge.edge_id,
            edge.source_id,
            edge.relation_type,
            edge.relation_class,
            edge.target_id,
        )
        for edge in written_edges
    } == {
        (
            "edge-27a3da91eee3aed980796209",
            "finding-1",
            "produced_by",
            "r4:producedBy",
            "loop:loop-f1",
        ),
        (
            "edge-9ed5a78624346671b2be0991",
            "finding-1",
            "derived_from",
            "r4:derivedFrom",
            "art-1",
        ),
        (
            "edge-aa39d4165ce128e8d04f367c",
            "finding-1",
            "derived_from",
            "r4:derivedFrom",
            "art-2",
        ),
    }


def test_minting_records_artifact_ids_and_folds_outcome_into_loop_metadata():
    loop, _, iteration, _ = _minted()
    assert iteration.artifact_ids == ["finding-1"]
    assert loop.metadata["finding_ingest"] == {
        "sink": "process",
        "minted": 1,
        "skipped_simulated": 0,
        "errors": 0,
        "last_error": "",
    }


def test_simulated_findings_are_never_minted():
    loop, sink = _loop(), InMemoryFindingSink()
    iteration = _iteration([_finding(simulated=True)])
    outcome = mint_iteration(loop, iteration, sink=sink)
    assert outcome.minted == [] and outcome.skipped_simulated == 1
    assert sink.artifacts == {} and sink.edges == {}
    assert iteration.artifact_ids == []
    assert loop.metadata["finding_ingest"]["skipped_simulated"] == 1


def test_rerun_is_idempotent():
    loop, sink = _loop(), InMemoryFindingSink()
    iteration = _iteration([_finding()])
    mint_iteration(loop, iteration, sink=sink)
    second = mint_iteration(loop, iteration, sink=sink)
    assert second.minted == [] and second.skipped_existing == 1
    assert iteration.artifact_ids == ["finding-1"]
    assert len(sink.artifacts) == 1
    assert loop.metadata["finding_ingest"]["minted"] == 1


def test_incomplete_iteration_is_untouched():
    loop, sink = _loop(), InMemoryFindingSink()
    iteration = _iteration([_finding()], status="running")
    assert mint_iteration(loop, iteration, sink=sink).minted == []
    assert sink.artifacts == {} and "finding_ingest" not in loop.metadata


def test_workflow_artifacts_recorded_alongside_findings():
    loop, sink = _loop(), InMemoryFindingSink()
    iteration = _iteration(
        [_finding()],
        results={"artifacts": ["wf-art-1", {"artifact_id": "wf-art-2"}, {"id": "wf-art-3"}]},
    )
    mint_iteration(loop, iteration, sink=sink)
    assert iteration.artifact_ids == ["wf-art-1", "wf-art-2", "wf-art-3", "finding-1"]


def test_dict_findings_from_reloaded_rows_are_handled():
    loop, sink = _loop(), InMemoryFindingSink()
    iteration = _iteration([_finding("finding-d").to_dict()])
    assert mint_iteration(loop, iteration, sink=sink).minted == ["finding-d"]
    assert ("finding-d", "derived_from", "art-1") in {
        (e["source_id"], e["relation_type"], e["target_id"]) for e in sink.edges.values()
    }


def test_missing_sink_is_reported_not_silent():
    loop = _loop()
    iteration = _iteration([_finding()], results={"artifacts": ["wf-art-1"]})
    outcome = mint_iteration(loop, iteration, sink=None)
    assert outcome.minted == []
    assert iteration.artifact_ids == ["wf-art-1"]  # workflow ids still recorded
    assert loop.metadata["finding_ingest"]["sink"] == "none"


def test_sink_failure_is_folded_into_loop_metadata():
    class _Broken(InMemoryFindingSink):
        def mint_artifact(self, **fields):
            raise RuntimeError("knowledge pool unavailable")

    loop = _loop()
    iteration = _iteration([_finding(), _finding("finding-2")])
    outcome = mint_iteration(loop, iteration, sink=_Broken())
    assert outcome.minted == [] and len(outcome.errors) == 2
    assert iteration.artifact_ids == []
    fi = loop.metadata["finding_ingest"]
    assert fi["errors"] == 2 and "knowledge pool unavailable" in fi["last_error"]


def test_workflow_artifact_id_helper_dedupes():
    iteration = _iteration([], results={"artifacts": ["a", "a", {"artifact_id": "b"}, None]})
    assert finding_ingest.workflow_artifact_ids(iteration) == ["a", "b"]


def test_migration_0082_adds_artifact_ids_column():
    root = Path(__file__).resolve().parents[1] / "src" / "umrs" / "migrations"
    sql = (root / "0082_research_loop_iteration_artifacts.sql").read_text(encoding="utf-8")
    assert "ALTER TABLE research_loop_iterations" in sql
    assert "ADD COLUMN IF NOT EXISTS artifact_ids JSONB NOT NULL DEFAULT '[]'" in sql


def test_iteration_record_carries_artifact_ids():
    iteration = _iteration([_finding()])
    iteration.artifact_ids.append("finding-1")
    record = iteration.to_record()
    assert record.artifact_ids == ["finding-1"]
    assert record.to_dict()["artifact_ids"] == ["finding-1"]


def test_engine_runner_invokes_hosting_hook_per_completed_iteration():
    from umrs.knowledge.engine_loop_runner import EngineLoopRunner
    from umrs.knowledge.loop import AutonomousResearchLoop

    loop = ResearchLoop(
        loop_id="loop-hook",
        project_id="p",
        research_goal="g",
        status=LoopStatus.RUNNING,
        phase=LoopPhase.PLANNING,
        max_iterations=3,
        metadata={"simulated": True, "mode": "auto"},
    )
    seen: list[tuple[str, int, str]] = []

    class _Store:
        def get(self, loop_id):
            return loop

        def save(self, _loop):
            pass

    runner = EngineLoopRunner(
        loop,
        engine_factory=lambda: AutonomousResearchLoop(simulated=True),
        store=_Store(),
        on_iteration=lambda lp, it: seen.append((lp.loop_id, it.iteration_number, it.status)),
    )
    out = runner.drive(loop)
    assert out.status == LoopStatus.STOPPED
    assert [n for _, n, s in seen if s == "completed"] == [1, 2, 3]


def test_finding_metadata_carries_trace_id():
    """D-52: minted findings carry the loop's trace_id (may be empty pre-stamp)."""
    from umrs.knowledge.finding_ingest import _finding_payload
    from umrs.knowledge.loop import LoopIteration, LoopPhase, LoopStatus, ResearchLoop

    loop = ResearchLoop(
        loop_id="L-t",
        project_id="proj",
        research_goal="g",
        status=LoopStatus.RUNNING,
    )
    loop.metadata["trace_id"] = "L-t"
    iteration = LoopIteration(
        iteration_id="it-1",
        loop_id="L-t",
        iteration_number=1,
        phase=LoopPhase.EXPERIMENT_EXECUTION,
        started_at="",
        completed_at="",
        hypothesis="",
        experiment_id="",
        results={},
        analysis="",
        evaluation="",
        findings=[],
        status="completed",
    )
    _, metadata = _finding_payload(loop, iteration, {"statement": "s"})
    assert metadata["trace_id"] == "L-t"
    assert metadata["source_loop"] == "L-t"


# ── D-43/D-52: real findings pin onto the single active catalog ─────────


def _loop_iter(findings):
    loop = ResearchLoop(loop_id="l1", project_id="p1")
    it = LoopIteration(iteration_number=1)
    it.findings = findings
    it.status = "completed"
    return loop, it


def _mk(fid, *, simulated=False):
    return LoopFinding(
        finding_id=fid,
        hypothesis_id="h-1",
        statement="s",
        evidence_refs=["e-1"],
        workflow_run_id="wf-1",
        durable_job_id="j-1",
        confidence=0.7,
        simulated=simulated,
    )


@pytest.fixture()
def _wired_pinner(monkeypatch):
    calls = []

    def pinner(project_id, pins):
        calls.append((project_id, list(pins)))

    configure(
        HostingWiring(
            store=lambda: None,
            engine_factory=lambda: lambda: None,
            agent_executor=lambda _pid: None,
            checkpoint_store=lambda: None,
            finding_sink=lambda: None,
            catalog_pinner=lambda: pinner,
        )
    )
    yield calls
    configure(None)


def test_real_findings_pin_with_trace_note(_wired_pinner):
    loop, it = _loop_iter([_mk("f-1"), _mk("f-sim", simulated=True)])
    _pin_real_findings(loop, it)
    assert _wired_pinner == [
        ("p1", [("f-1", "h-1 wf=wf-1")])  # simulated excluded, honest provenance
    ]


def test_all_simulated_findings_pin_nothing(_wired_pinner):
    loop, it = _loop_iter([_mk("f-sim", simulated=True)])
    _pin_real_findings(loop, it)
    assert _wired_pinner == []


def test_unwired_pinner_reports_never_silent(caplog, monkeypatch):
    configure(
        HostingWiring(
            store=lambda: None,
            engine_factory=lambda: lambda: None,
            agent_executor=lambda _pid: None,
            checkpoint_store=lambda: None,
            finding_sink=lambda: None,
        )
    )
    loop, it = _loop_iter([_mk("f-1")])
    _pin_real_findings(loop, it)  # must not raise
    assert any("catalog pinner unwired" in r.getMessage() for r in caplog.records)
    configure(None)


def test_pinner_failure_never_blocks(caplog, monkeypatch, _wired_pinner):
    def boom(project_id, pins):
        raise RuntimeError("pool down")

    import umrs.knowledge.loop_hosting as lh

    monkeypatch.setattr(lh, "_safe", lambda _g, _label: boom)
    loop, it = _loop_iter([_mk("f-1")])
    _pin_real_findings(loop, it)  # must not raise
    assert any("finding pin skipped" in r.getMessage() for r in caplog.records)


def test_a_finding_whose_bytes_another_artifact_holds_is_not_minted(monkeypatch):
    """Wave F (ADR-093 D-11): the store returns the id that holds the bytes.
    A finding stored under another id has no row of its own; linking its
    lineage would hang nodes on a rowless id, so it fails by name."""
    import asyncio
    from contextlib import asynccontextmanager

    import pytest
    from umrs.jobs import knowledge_adapters as ka
    from umrs.knowledge import store as store_mod

    @asynccontextmanager
    async def pool():
        yield object()

    class _Store:
        def __init__(self, _pool):
            pass

        async def insert_artifact(self, **_fields):
            return "finding-older"

    monkeypatch.setattr(ka, "_open_pool", pool)
    monkeypatch.setattr(store_mod, "KnowledgeStore", _Store)
    fields = {
        "artifact_id": "finding-1",
        "content_hash": "h",
        "project_id": "p",
        "source_ref": "loop:x",
        "size_bytes": 1,
        "metadata": {},
    }
    with pytest.raises(store_mod.ArtifactWriteError, match="finding-older"):
        asyncio.run(finding_ingest.KnowledgeFindingSink()._mint(fields))
