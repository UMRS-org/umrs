"""Loop findings → knowledge assets with provenance (ADR-036 D4, ADR-027 P4).

Before WP-05 a research-loop finding lived only inside its loop record
(``research_loop_iterations.findings`` JSONB): workflow artifacts entered the
knowledge store with PRODUCED_BY provenance, findings never did (G-P1-1).
This module mints each *real* finding of a completed iteration as one
knowledge artifact plus the graph nodes/edges that carry its lineage:

    finding  --produced_by-->  loop:<loop_id>          (provenance node)
    finding  --derived_from--> <evidence artifact id>  (one edge per evidence ref)

and records the minted artifact ids on the iteration (``artifact_ids``) so
the asset index derives ``loop → artifact`` (fanout.py) without a new model.

Honesty rules:
- Simulated findings are NEVER minted (a fabricated finding in the KG is
  exactly the failure the engine's evidence guard exists to prevent).
- Minting is idempotent: artifact id = finding id; already-recorded ids and
  hash-deduped rows are skipped, never duplicated.
- The sink is injected. ``KnowledgeFindingSink`` writes through the asyncpg
  ``KnowledgeStore`` from the sync driver thread (own event loop, own pool,
  like the ingest chain's provenance writer); ``InMemoryFindingSink`` backs
  tests and DB-less processes. Absence of a sink is reported on the loop
  (``metadata.finding_ingest.sink == "none"``), not swallowed.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from typing import Any, Protocol

from . import canonical_identity
from .loop import LoopIteration, ResearchLoop

logger = logging.getLogger(__name__)

FINDING_ARTIFACT_KIND = "document"  # knowledge_artifacts.kind CHECK vocabulary
FINDING_MIME = "application/vnd.r4.finding+json"
RELATION_PRODUCED_BY = "produced_by"
RELATION_DERIVED_FROM = "derived_from"


class FindingSink(Protocol):
    """Where minted findings land (knowledge store or an in-memory double)."""

    @property
    def durability(self) -> str: ...

    def mint_artifact(
        self,
        *,
        artifact_id: str,
        content_hash: str,
        project_id: str,
        source_ref: str,
        size_bytes: int,
        metadata: dict[str, Any],
        graph_id: str = "",
        owner_user_id: str = "",
    ) -> bool: ...

    def link(
        self,
        *,
        project_id: str,
        nodes: list[dict[str, Any]],
        edges: list[dict[str, Any]],
    ) -> None: ...


@dataclass
class IngestOutcome:
    """What one ``mint_iteration`` call did (also folded into loop metadata)."""

    minted: list[str] = field(default_factory=list)
    skipped_simulated: int = 0
    skipped_existing: int = 0
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "minted": list(self.minted),
            "skipped_simulated": self.skipped_simulated,
            "skipped_existing": self.skipped_existing,
            "errors": list(self.errors),
        }


# ── sinks ───────────────────────────────────────────────────────────────────


class InMemoryFindingSink:
    """Test / DB-less double: keeps artifacts, nodes and edges in dicts."""

    durability = "process"

    def __init__(self) -> None:
        self.artifacts: dict[str, dict[str, Any]] = {}
        self.nodes: dict[str, dict[str, Any]] = {}
        self.edges: dict[str, dict[str, Any]] = {}

    def mint_artifact(self, **fields: Any) -> bool:
        artifact_id = fields["artifact_id"]
        if artifact_id in self.artifacts:
            return False
        self.artifacts[artifact_id] = dict(fields)
        return True

    def link(
        self,
        *,
        project_id: str,
        nodes: list[dict[str, Any]],
        edges: list[dict[str, Any]],
    ) -> None:
        for node in nodes:
            self.nodes[node["node_id"]] = {**node, "project_id": project_id}
        for edge in edges:
            self.edges[edge["edge_id"]] = {**edge, "project_id": project_id}


class KnowledgeFindingSink:
    """Production sink over the asyncpg ``KnowledgeStore`` (migration 0055).

    Called from the sync driver thread: each call runs its coroutine on a
    helper thread with its own event loop and a fresh codec-aware pool —
    the same discipline the ingest chain's provenance writer uses
    (asyncpg pools are not loop-portable).
    """

    durability = "postgres"

    def mint_artifact(self, **fields: Any) -> bool:
        return bool(self._run(self._mint(fields), "finding-mint"))

    def link(
        self,
        *,
        project_id: str,
        nodes: list[dict[str, Any]],
        edges: list[dict[str, Any]],
    ) -> None:
        self._run(self._link(project_id, nodes, edges), "finding-link")

    @staticmethod
    def _run(coro: Any, label: str) -> Any:
        from umrs.jobs.knowledge_adapters import _run_coroutine_sync

        return _run_coroutine_sync(coro, label)

    async def _mint(self, fields: dict[str, Any]) -> bool:
        """True once the finding's own row holds it. Bytes the project holds
        under another id fail by name: the lineage would hang on a rowless
        id (ADR-093 D-11, wave F)."""
        from umrs.jobs.knowledge_adapters import _open_pool

        from .contributions import artifact_stored, record_with_pool
        from .store import ArtifactWriteError, KnowledgeStore

        async with _open_pool() as pool:
            if pool is None:
                raise RuntimeError("knowledge pool unavailable")
            held_before = await artifact_stored(pool, fields["artifact_id"])
            stored = await KnowledgeStore(pool).insert_artifact(
                artifact_id=fields["artifact_id"],
                content_hash=fields["content_hash"],
                kind=FINDING_ARTIFACT_KIND,
                project_id=fields["project_id"],
                source_ref=fields["source_ref"],
                size_bytes=fields["size_bytes"],
                mime_type=FINDING_MIME,
                metadata=fields["metadata"],
            )
            if stored != fields["artifact_id"]:
                raise ArtifactWriteError(
                    f"finding {fields['artifact_id']}: its bytes are stored as "
                    f"{stored}; not minted"
                )
            contribution = _finding_contribution(fields, minted=not held_before)
            await record_with_pool(pool, contribution)
        return True

    async def _link(
        self, project_id: str, nodes: list[dict[str, Any]], edges: list[dict[str, Any]]
    ) -> None:
        from umrs.jobs.knowledge_adapters import _open_pool

        from .store import KnowledgeEdge, KnowledgeNode, KnowledgeStore

        async with _open_pool() as pool:
            if pool is None:
                raise RuntimeError("knowledge pool unavailable")
            store = KnowledgeStore(pool)
            for node in nodes:
                await store.upsert_node(KnowledgeNode(project_id=project_id, **node))
            for edge in edges:
                await store.upsert_edge(KnowledgeEdge(project_id=project_id, **edge))


def _finding_contribution(fields: dict[str, Any], *, minted: bool = False) -> Any:
    """K1.2: a finding is the loop owner's contribution, origin ``loop``,
    to the loop's graph."""
    from .contributions import Contribution

    statement = str((fields["metadata"].get("finding") or {}).get("statement") or "")
    return Contribution(
        artifact_id=fields["artifact_id"],
        graph_id=str(fields.get("graph_id") or ""),
        project_id=fields["project_id"],
        user_id=str(fields.get("owner_user_id") or ""),
        origin_actor="loop",
        title=statement[:200] or f"finding {fields['artifact_id']}",
        minted=minted,
    )


# ── minting ─────────────────────────────────────────────────────────────────


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _finding_dict(finding: Any) -> dict[str, Any]:
    """Findings arrive as ``Finding`` dataclasses (engine) or dicts (store)."""
    if isinstance(finding, dict):
        return dict(finding)
    if hasattr(finding, "to_dict"):
        return dict(finding.to_dict())
    return {"finding_id": str(finding), "statement": str(finding)}


def _evidence_artifact_ids(finding: dict[str, Any]) -> list[str]:
    ids: list[str] = []
    for ref in finding.get("evidence_refs") or []:
        aid = (
            ref.get("artifact_id")
            if isinstance(ref, dict)
            else getattr(ref, "artifact_id", None)
        )
        if aid and str(aid) not in ids:
            ids.append(str(aid))
    return ids


def workflow_artifact_ids(iteration: LoopIteration) -> list[str]:
    """Artifact ids the iteration's workflow run reported (``results.artifacts``)."""
    ids: list[str] = []
    for item in (iteration.results or {}).get("artifacts") or []:
        aid = (
            item.get("artifact_id") or item.get("id")
            if isinstance(item, dict)
            else item
        )
        if aid and str(aid) not in ids:
            ids.append(str(aid))
    return ids


def _finding_payload(
    loop: ResearchLoop, iteration: LoopIteration, finding: dict[str, Any]
) -> tuple[bytes, dict[str, Any]]:
    content = {
        "finding_id": finding.get("finding_id", ""),
        "statement": finding.get("statement", ""),
        "hypothesis_id": finding.get("hypothesis_id", ""),
        "hypothesis": iteration.hypothesis,
        "confidence": finding.get("confidence", 0.0),
        "evidence_refs": finding.get("evidence_refs") or [],
        "workflow_run_id": finding.get("workflow_run_id", ""),
        "durable_job_id": finding.get("durable_job_id"),
        "source_loop": loop.loop_id,
        "iteration": iteration.iteration_number,
        "iteration_id": iteration.iteration_id,
        "analysis": iteration.analysis,
        "evaluation": iteration.evaluation,
    }
    raw = json.dumps(content, sort_keys=True, default=str).encode("utf-8")
    metadata = {
        "asset_kind": "finding",
        "source_loop": loop.loop_id,
        "trace_id": str(loop.metadata.get("trace_id") or ""),
        "iteration": iteration.iteration_number,
        "iteration_id": iteration.iteration_id,
        "hypothesis_id": finding.get("hypothesis_id", ""),
        "workflow_run_id": finding.get("workflow_run_id", ""),
        "durable_job_id": finding.get("durable_job_id") or "",
        "hosting_job_id": str(loop.metadata.get("durable_job_id") or ""),
        "confidence": finding.get("confidence", 0.0),
        "evidence_artifact_ids": _evidence_artifact_ids(finding),
        "finding": content,
    }
    return raw, metadata


def _edge_id(source: str, relation: str, target: str) -> str:
    return "edge-" + _sha256(f"{source}|{relation}|{target}".encode())[:24]


def loop_graph_id(loop: ResearchLoop) -> str:
    """The graph a loop's findings land in: ``metadata.graph_id`` when the
    loop names one, else its project's default graph (no registry lookup).

    No loop producer sets ``metadata.graph_id`` yet (2026-10-24): every
    finding lands in the default graph until a loop can be started on a
    named graph (knowledge plan K2)."""
    from .graph_registry import default_graph_id

    named = str(loop.metadata.get("graph_id") or "").strip()
    return named or default_graph_id(loop.project_id)


def _as_proposed(
    loop: ResearchLoop, rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """K1.1(b): a loop finding is machine-written, so its graph rows land
    ``proposed`` with no claimed confidence, in the loop's graph. CONSTITUTION
    §2: agents propose, humans establish (``establish_node`` is the only
    promotion; an upsert never promotes an existing row)."""
    graph_id = loop_graph_id(loop)
    return [
        {**row, "status": "proposed", "confidence": 0.0, "graph_id": graph_id}
        for row in rows
    ]


def _lineage(
    loop: ResearchLoop,
    artifact_id: str,
    finding: dict[str, Any],
    content_hash: str,
    *,
    stated_at: str = "",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Nodes + edges anchoring one finding to its loop and its evidence.

    Node ids follow the ingest chain: an artifact's node id IS its artifact
    id (edge endpoints are FKs into ``knowledge_nodes``); ``node_type`` stays
    inside the DB CHECK vocabulary (semantic role lives in the label). Every
    row is ``proposed`` in the loop's graph (K1.1(b)) and names its loop
    (``source_loop``), evidence stubs and edges included, so establishing the
    loop's run promotes all of them (review of K1 part A, 2026-10-24).
    """
    loop_node = f"loop:{loop.loop_id}"
    nodes: list[dict[str, Any]] = [
        {
            "node_id": artifact_id,
            "label": f"finding:{artifact_id}",
            "node_type": "concept",
            "node_class": "r4:Finding",
            "content": {
                "statement": finding.get("statement", ""),
                "hypothesis_id": finding.get("hypothesis_id", ""),
                "confidence": finding.get("confidence", 0.0),
                "source_loop": loop.loop_id,
                # Migration 0184's statement-claim coordinate; the finding's
                # hypothesis is its subject and its evidence names durable rows.
                # These are legacy claim attributes, not ontology declarations.
                "undeclared": {
                    "subject": str(finding.get("hypothesis_id") or ""),
                    "property": "r4:states",
                    "qualifier": hashlib.sha1(
                        str(finding.get("statement") or "").encode("utf-8"),
                        usedforsecurity=False,
                    ).hexdigest()[:12],
                    "statement": str(finding.get("statement") or ""),
                    "stated_at": stated_at,
                    "lifecycle": "candidate",
                    "evidence_refs": _evidence_artifact_ids(finding),
                },
            },
            "content_hash": content_hash,
            "source_ir": None,
        },
        {
            "node_id": loop_node,
            "label": loop_node,
            "node_type": "entity",
            "node_class": "r4:Run",
            "content": {
                "loop_id": loop.loop_id,
                "project_id": loop.project_id,
                "research_goal": loop.research_goal,
                "hosting_job_id": str(loop.metadata.get("durable_job_id") or ""),
            },
            "content_hash": _sha256(f"loop-node-{loop.loop_id}".encode()),
            "source_ir": None,
        },
    ]
    edges: list[dict[str, Any]] = [
        {
            "edge_id": _edge_id(artifact_id, RELATION_PRODUCED_BY, loop_node),
            "source_id": artifact_id,
            "target_id": loop_node,
            "relation_type": RELATION_PRODUCED_BY,
            "relation_class": "r4:producedBy",
            "content": {"iteration": finding.get("iteration", 0), "source_loop": loop.loop_id},
        }
    ]
    for evidence_id in _evidence_artifact_ids(finding):
        nodes.append(
            {
                "node_id": evidence_id,
                "label": f"artifact:{evidence_id}",
                "node_type": "entity",
                "node_class": "r4:Entity",
                "content": {"role": "evidence", "source_loop": loop.loop_id},
                "content_hash": _sha256(f"artifact-node-{evidence_id}".encode()),
                "source_ir": None,
            }
        )
        edges.append(
            {
                "edge_id": _edge_id(artifact_id, RELATION_DERIVED_FROM, evidence_id),
                "source_id": artifact_id,
                "target_id": evidence_id,
                "relation_type": RELATION_DERIVED_FROM,
                "relation_class": "r4:derivedFrom",
                "content": {"source_loop": loop.loop_id},
            }
        )
    return _as_proposed(loop, nodes), _as_proposed(loop, edges)


def _mint_one(
    loop: ResearchLoop,
    iteration: LoopIteration,
    finding: dict[str, Any],
    sink: FindingSink,
    outcome: IngestOutcome,
) -> None:
    artifact_id = str(finding.get("finding_id") or "")
    if not artifact_id:
        outcome.errors.append("finding without finding_id skipped")
        return
    if finding.get("simulated"):
        outcome.skipped_simulated += 1
        return
    if artifact_id in iteration.artifact_ids:
        outcome.skipped_existing += 1
        return
    raw, metadata = _finding_payload(loop, iteration, finding)
    content_hash = _sha256(raw)
    sink.mint_artifact(
        artifact_id=artifact_id,
        content_hash=content_hash,
        project_id=loop.project_id,
        source_ref=f"loop:{loop.loop_id}#iteration-{iteration.iteration_number}",
        size_bytes=len(raw),
        metadata={**metadata, **canonical_identity.stamp(raw, content_hash)},
        graph_id=loop_graph_id(loop),
        owner_user_id=str(loop.metadata.get("owner_user_id") or ""),
    )
    nodes, edges = _lineage(
        loop, artifact_id, finding, content_hash, stated_at=iteration.completed_at
    )
    sink.link(project_id=loop.project_id, nodes=nodes, edges=edges)
    iteration.artifact_ids.append(artifact_id)
    outcome.minted.append(artifact_id)


def mint_iteration(
    loop: ResearchLoop, iteration: LoopIteration, *, sink: FindingSink | None
) -> IngestOutcome:
    """Mint a completed iteration's real findings; record artifact ids.

    Best-effort per finding (one failure never blocks the others); the
    outcome is returned AND folded into ``loop.metadata["finding_ingest"]``
    so the loop record says what happened (sink kind, counts, errors).
    """
    outcome = IngestOutcome()
    if iteration.status != "completed":
        return outcome
    for aid in workflow_artifact_ids(iteration):
        if aid not in iteration.artifact_ids:
            iteration.artifact_ids.append(aid)
    if sink is None:
        _fold(loop, outcome, sink_kind="none")
        return outcome
    for finding in iteration.findings:
        try:
            _mint_one(loop, iteration, _finding_dict(finding), sink, outcome)
        except Exception as exc:  # noqa: BLE001 — per-finding degradation, reported
            logger.warning("finding mint failed for loop %s: %s", loop.loop_id, exc)
            outcome.errors.append(str(exc)[:200])
    _fold(loop, outcome, sink_kind=sink.durability)
    return outcome


def _fold(loop: ResearchLoop, outcome: IngestOutcome, *, sink_kind: str) -> None:
    prior = loop.metadata.get("finding_ingest") or {}
    loop.metadata["finding_ingest"] = {
        "sink": sink_kind,
        "minted": int(prior.get("minted", 0)) + len(outcome.minted),
        "skipped_simulated": int(prior.get("skipped_simulated", 0))
        + outcome.skipped_simulated,
        "errors": int(prior.get("errors", 0)) + len(outcome.errors),
        "last_error": outcome.errors[-1]
        if outcome.errors
        else prior.get("last_error", ""),
    }


__all__ = [
    "FINDING_ARTIFACT_KIND",
    "FindingSink",
    "InMemoryFindingSink",
    "IngestOutcome",
    "KnowledgeFindingSink",
    "mint_iteration",
    "workflow_artifact_ids",
]
