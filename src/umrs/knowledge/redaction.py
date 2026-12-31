"""Redaction of knowledge for an erasure request (ADR-118 D-6, K-8).

An admin names one target in one project: a document (artifact), a node, or a
person's identifier. :meth:`Redactor.plan` is the dry run: it counts what
would change. :meth:`Redactor.run` does it, only when it is given the digest
of a dry run that still holds. Content and identifiers become ``[redacted]``;
row ids, tombstones and events stay. Migration 0178 keeps a tombstone from
being filled again, whichever writer tries.

What is reached:

===========================  =================================================
copy                         what happens
===========================  =================================================
knowledge_artifacts          document: status ``redacted``, no title, content,
                             references or metadata; the content hash stays,
                             to recognise the same bytes. Rows with the same
                             bytes go together, and so do a scanned PDF and
                             its OCR text. Person: replaced in the text
stored file, staged upload   document: deleted from the project's own store and
                             from the server's. Person: a staged upload with
                             the name in its key is deleted, its copy stays
knowledge_ir                 content replaced, no longer current
knowledge_nodes              label, content, attributes and search text
                             replaced. An id made from a name in the text is
                             replaced by a hash (``node-redacted-...``)
knowledge_node_embeddings    deleted (a vector is a copy of its text)
knowledge_edges              content replaced; edges of a node whose id was
                             replaced are deleted
aliases_reviewed             the label is removed from the partner nodes
contributions                document: title. Person: user id and title
proposals                    content replaced; an open one is declined
verification findings,       text replaced
verification sessions
evidence, scientific memory  text of the rows that name the target
memory_items, memory_vectors the same; their vectors are deleted
skills, compiled_skills      compiled from the document: replaced, disabled
vocabulary gaps              a gap whose sample is an erased node is deleted
write batches                the list of violations that names the target
knowledge_events             details and source; ids, actor and times stay
knowledge_claims             statement, subject, source, method and evidence
                             are erased; the claim row and history ids stay
catalog_objects,             rows of a deleted file go; a catalog row linked
object_provenance            to the document loses its summaries and tags
catalog_regions              rows derived from the document or node go; person
                             identifiers in region metadata are replaced
tool_output_cache            entries that name the target are deleted
export bundles               stored archives and the working copy are deleted:
                             a bundle is signed and cannot be edited
graphs, scientific catalogs, person: names, owners, access lists, notes
ontologies, namespaces, corpus access, approvals, sat_* objects
===========================  =================================================

What is not reached, and why, is :data:`NOT_REACHED`; every table of the
schema is in one of the two lists (a test compares them with the database).
Neither is anything outside the database and the platform's own prefixes:
exports already downloaded, backups, object versions kept by the store, logs,
the rag endpoint's own index, and the original file in a user's bucket.

A person's identifier is matched exactly, as a whole word (``@name`` and
``name.pdf`` count). Other spellings (another case, an e-mail address, a longer
name) may be somebody else, so they are not replaced: the report counts them
by table and lists them, to be redacted in a run of their own. A document
whose text or file name names the person is *held*: its rows are final and
nothing is derived from it again, but its stored file may still name the
person. The report lists these documents, and those that only record the
person; redact each as a document to erase the file too.

No umrs.api or umrs.server imports (foundation boundary).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import shutil
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from .artifact_delete import (
    CONTENT_PREFIX,
    RAG_ARTIFACT_PREFIX,
    ObjectStore,
    ObjectTarget,
    object_targets,
)

MARKER = "[redacted]"
KINDS = ("artifact", "node", "person")
#: Rows changed in one transaction.
BATCH = 500
#: Rows changed by one call; the answer then carries the digest to go on with.
MAX_ROWS = 50_000
#: Document ids listed in a report (the count is complete).
LISTED = 200

#: Tables that hold no knowledge text, or a copy that stays, by reason.
NOT_REACHED: dict[str, tuple[str, ...]] = {
    "ids, hashes, counts and vocabulary; no text of a document or person": (
        "a2l_artifact_refs", "a2l_artifact_edges", "a2l_execution_artifacts",
        "artifact_lineage", "artifact_registry_schema_version",
        "audit_schema_version", "embedding_model_versions",
        "governance_schema_version", "knowledge_a2l_links",
        "knowledge_embedding_spaces", "knowledge_ontology_terms",
        "knowledge_term_closure", "knowledge_terms",
        "model_registry_schema_version", "schema_migrations", "schema_versions",
        "umrs_installation", "verification_reports",
    ),
    "job, run and loop records: the ledger of what ran, under its own retention": (
        "a2l_agent_executions", "a2l_artifacts", "a2l_decisions", "artifacts",
        "build_sweeps", "checkpoints", "endpoint_registry", "endpoint_run_lease",
        "endpoint_run_release", "execution_traces", "experiment_results",
        "experiments", "hpc_usage_ledger", "hypotheses", "hypothesis_history",
        "job_attempts", "job_locks", "jobs", "loop_iterations", "reembed_jobs",
        "research_loop_iterations", "research_loops", "research_session_loops",
        "routing_feedback", "workflow_executions", "workflow_outcomes",
    ),
    "audit and usage records: kept as evidence": (
        "audit_events", "audit_logs", "egress_requests", "gateway_audit_log",
        "llm_usage_log", "platform_audit_log", "secret_audit",
        "security_incidents", "security_watch_action_labels",
        "security_watch_actions", "user_source_audit",
    ),
    "a person's own chats and sessions: deleted with the session or account": (
        "chat_turn_approvals", "chat_turn_questions", "companion_approval_inbox",
        "companion_session_archives", "companion_session_snapshots",
        "companion_trust_allowlist", "companion_trust_revoke_log",
        "companion_turns", "companion_venue_agent_settings",
        "companion_venue_sessions", "companion_workers", "conversation_summaries",
        "conversations", "messages", "research_sessions",
    ),
    "accounts, membership, grants, credentials and quotas: the account cascade": (
        "admin_tokens", "asset_grants", "circle_members", "circles",
        "credential_provenance", "group_members", "groups", "hpc_grants",
        "login_console_codes", "login_grants", "login_keys", "login_starts",
        "login_used_tokens", "platform_notifications", "project_allowed_providers",
        "project_budgets", "project_site_allocations", "project_storage_bindings",
        "projects", "resource_ownership", "resource_quotas", "resource_shares",
        "scope_owners", "scope_token_revocations", "secret_leases", "session_policy_rules",
        "site_accounts", "source_grants", "user_buckets", "user_config",
        "user_disk_objects", "user_disk_reservations", "user_disk_usage",
        "user_sources_sealed", "users",
    ),
    "hosts, models, tools and connectors: not project knowledge": (
        "connector_seen_hashes", "connector_sync_state", "data_sources",
        "host_assignments", "host_enrollments", "host_keys", "host_token_nonces",
        "hosts", "hub_registry_copy_markers", "intake_upload_manifests",
        "mcp_servers", "mcp_tools", "model_artifacts", "model_catalog_entries",
        "model_certifications", "model_policies", "model_releases",
        "namespace_visibility_policies", "sat_tenants", "site_capabilities",
        "step_images", "umrs_instances",
    ),
}  # fmt: skip


class TargetNotFound(LookupError):
    """The project holds no document or node of that id."""


class PlanChanged(RuntimeError):
    """The digest names no dry run that still holds. Nothing was changed."""


class StoreUnavailable(RuntimeError):
    """The files cannot be listed or deleted now."""


class BadIdentifier(ValueError):
    """An identifier that cannot be replaced safely."""


@dataclass(frozen=True)
class Target:
    kind: str
    id: str
    project_id: str


# ── statements ───────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Step:
    """One kind of change to one table (alias ``t``).

    ``where`` holds only for rows still to change, so a second run finds
    none. ``sets`` empty deletes the rows; ``sql`` replaces the statement.
    ``@name`` is a value of the plan (:func:`bind`).
    """

    name: str
    table: str
    key: str
    where: str
    sets: str = ""
    sql: str = ""
    before: str = ""
    #: For a person: the rows of the project, and the columns replaced in them.
    scope: str = ""
    columns: tuple[str, ...] = ()

    def select(self) -> str:
        return f"SELECT {self.key} FROM {self.table} t WHERE {self.where} ORDER BY 1"

    def change(self) -> str:
        if self.sql:
            return self.sql
        rows = f"WHERE {self.key} = ANY(@keys::text[]) AND ({self.where})"
        if self.sets:
            return f"UPDATE {self.table} t SET {self.sets} {rows}"
        return f"DELETE FROM {self.table} t {rows}"


_NAME = re.compile(r"@([a-z_]+)")


def bind(sql: str, values: dict[str, Any]) -> tuple[str, list[Any]]:
    """``@name`` SQL as ``$n`` SQL and the arguments it uses."""
    names = list(dict.fromkeys(_NAME.findall(sql)))
    numbered = _NAME.sub(lambda m: f"${names.index(m.group(1)) + 1}", sql)
    return numbered, [values[name] for name in names]


_M = f"'{MARKER}'"
_ERASED = "'{\"redacted\": true}'::jsonb"
_ERASED_LIST = f"'[\"{MARKER}\"]'::jsonb"
_OWN_PROJECT = "t.project_id = @project"
_MY_GRAPHS = (
    "(SELECT g.graph_id FROM knowledge_graphs g "
    "WHERE g.project_id = @project OR coalesce(g.project_id, '') = '')"
)
_PROJECT_GRAPHS = (
    "(SELECT g.graph_id FROM knowledge_graphs g WHERE g.project_id = @project)"
)
_PROJECT_ARTIFACTS = (
    "(SELECT a.artifact_id FROM knowledge_artifacts a WHERE a.project_id = @project)"
)
_NODE = "t.node_id = ANY(@nodes::text[])"
#: The id stays (made of a document id), or it holds a name from the text.
_KEPT_ID = "knowledge_redacted_id(t.node_id) = t.node_id"
_TOUCHES = "(t.source_id = ANY(@{0}::text[]) OR t.target_id = ANY(@{0}::text[]))"


def _naming(*columns: str) -> str:
    """The row names the target's id in one of the columns."""
    text = " || ' ' || ".join(f"coalesce(t.{c}::text, '')" for c in columns)
    return f"({text}) ~ ANY(@mentions::text[])"


def _erase(
    name: str, table: str, key: str, where: str, sets: dict[str, str], also: str = ""
) -> Step:
    """The columns of *sets* get their erased values. A row is done when it
    has all of them: a text that happens to equal the marker proves nothing.
    ``also`` is set too, and not compared."""
    left = " OR ".join(f"t.{c} IS DISTINCT FROM {v}" for c, v in sets.items())
    assigned = [f"{column} = {value}" for column, value in sets.items()]
    return Step(
        name,
        table,
        key,
        f"{where} AND ({left})",
        ", ".join(assigned + [also] * bool(also)),
    )


#: Moves a node to a hashed id; its edges and vectors go with the old row.
# The claim FK is RESTRICT, so replacement, claim remapping and deletion are
# separate transactional steps: the replacement must exist before claims move,
# and every claim must move before the old node can be deleted.
_INSERT_NODES_SQL = """INSERT INTO knowledge_nodes
    (node_id, project_id, label, node_type, node_class, content, content_hash, graph_id,
     visibility, status, confidence, created_at, updated_at, scope_path,
     discard_event, invalidated_at, invalid_reason)
SELECT knowledge_redacted_id(node_id), project_id, '[redacted]', node_type, node_class,
       jsonb_strip_nulls(jsonb_build_object(
           'redacted', true, 'artifact_id', content->'artifact_id',
           'document_id', content->'document_id')), '', graph_id,
       visibility, status, confidence, created_at, now(), scope_path,
       discard_event, now(), 'redacted'
  FROM knowledge_nodes t
 WHERE t.node_id = ANY(@keys::text[]) AND t.project_id = @project
ON CONFLICT (node_id) DO NOTHING"""

_DELETE_NODES_SQL = """DELETE FROM knowledge_nodes t
 WHERE t.node_id = ANY(@keys::text[]) AND t.project_id = @project"""

_ERASE_NODE = f"""label = {_M}, attrs = '{{}}'::jsonb, search_text = NULL,
    natural_key = NULL, content_hash = '', updated_at = now(),
    content = jsonb_strip_nulls(jsonb_build_object(
        'redacted', true, 'artifact_id', t.content->'artifact_id',
        'document_id', t.content->'document_id', 'chunk_index', t.content->'chunk_index',
        'kind', CASE WHEN t.content->>'kind' = 'chunk' THEN 'chunk' END)),
    invalidated_at = coalesce(t.invalidated_at, now()), invalidated_by = NULL,
    invalid_reason = 'redacted'"""

#: Relation names the platform writes; any other is a phrase from the text.
_RELATIONS = "('part_of', 'mentions', 'contains', 'defines', 'produced_by', 'caused_by', 'same_as')"
_ERASE_EDGE = f"""content = {_ERASED}, relation_type = CASE
    WHEN t.relation_type IN {_RELATIONS} THEN t.relation_type ELSE 'redacted' END"""

_CLAIM_REDACTED = f"""(
    t.lifecycle = 'retracted' AND t.subject = {_M} AND t.property = {_M}
    AND t.qualifier = '' AND t.value = {_ERASED} AND t.unit IS NULL
    AND t.statement = {_M} AND t.source_section IS NULL AND t.source_span IS NULL
    AND t.method = '' AND t.evidence_refs = '[]'::jsonb AND t.created_by = ''
)"""
_CLAIM_PENDING = f"""(NOT {_CLAIM_REDACTED} OR (
    t.node_id = ANY(@named_nodes::text[])
    AND knowledge_redacted_id(t.node_id) <> t.node_id))"""
_CLAIM_NODE_ID = """CASE WHEN t.node_id = ANY(@named_nodes::text[])
    THEN knowledge_redacted_id(t.node_id) ELSE t.node_id END"""
_CLAIM_SETS = {
    "subject": _M,
    "property": _M,
    "qualifier": "''",
    "value": _ERASED,
    "unit": "NULL",
    "statement": _M,
    "source_section": "NULL",
    "source_span": "NULL",
    "method": "''",
    "lifecycle": "'retracted'",
    "evidence_refs": "'[]'::jsonb",
    "created_by": "''",
    # A fully erased row with an old node FK is selected once for the remap.
    "updated_at": f"CASE WHEN {_CLAIM_PENDING} THEN now() ELSE t.updated_at END",
}
_CLAIM_REPLACE_SETS = {"node_id": _CLAIM_NODE_ID, **_CLAIM_SETS}
_CLAIM_TEXT = "concat_ws(' ', t.subject, t.property, t.qualifier, t.statement, t.source_section, t.method, t.created_by, t.value::text, t.source_span::text, t.evidence_refs::text)"
_CLAIM_LABELS = f"""EXISTS (
    SELECT 1 FROM unnest(@claim_labels::text[]) AS claim_label(label)
     WHERE strpos({_CLAIM_TEXT}, claim_label.label) > 0)"""
_CLAIM_NODE_TEXT = f"""EXISTS (
    SELECT 1 FROM unnest(@nodes::text[]) AS claim_node(id)
     WHERE strpos({_CLAIM_TEXT}, claim_node.id) > 0)"""
_CLAIM_NAMED_TEXT = f"""EXISTS (
    SELECT 1 FROM unnest(@named_nodes::text[]) AS claim_node(id)
     WHERE strpos({_CLAIM_TEXT}, claim_node.id) > 0)"""
_CLAIM_TARGET = f"""{_OWN_PROJECT} AND (
    t.node_id = ANY(@nodes::text[]) OR t.subject = ANY(@nodes::text[])
    OR t.evidence_refs ?| @nodes::text[] OR t.evidence_refs ?| @artifacts::text[]
    OR {_naming('subject', 'property', 'qualifier', 'statement', 'source_section', 'method', 'created_by', 'value', 'source_span', 'evidence_refs')}
    OR {_CLAIM_NODE_TEXT} OR {_CLAIM_LABELS})"""
_CLAIM_NAMED_TARGET = f"""{_OWN_PROJECT} AND (
    t.node_id = ANY(@named_nodes::text[]) OR t.subject = ANY(@named_nodes::text[])
    OR t.evidence_refs ?| @named_nodes::text[] OR t.evidence_refs ?| @documents::text[]
    OR {_CLAIM_NAMED_TEXT} OR {_CLAIM_LABELS})"""


def _claim_step(where: str, name: str = "claims", *, replace: bool = False) -> Step:
    """Erase a claim, optionally after its replacement node exists."""
    sets = _CLAIM_REPLACE_SETS if replace else _CLAIM_SETS
    return _erase(name, "knowledge_claims", "t.claim_id", where, sets)


_ALIASES = "(t.content->'aliases_reviewed')"

#: A document or a node: what is linked to it, before the node itself.
LINKED_STEPS: tuple[Step, ...] = (
    _claim_step(_CLAIM_TARGET),
    _erase(
        "proposals", "knowledge_graph_proposals", "t.proposal_id",
        f"t.target_graph_id IN {_MY_GRAPHS} AND "
        + _naming("source_artifacts", "proposed_operations", "missing_information",
                  "reason", "execution"),
        {
            "reason": _M, "missing_information": "'[]'::jsonb", "execution": "NULL",
            "source_artifacts": _ERASED_LIST, "proposed_operations": _ERASED_LIST,
            "status": "CASE WHEN t.status IN ('pending', 'approved') THEN 'declined' "
            "ELSE t.status END",
        },
        "decided_at = coalesce(t.decided_at, now()), updated_at = now()",
    ),
    _erase(
        "evidence", "evidence_items", "t.evidence_id",
        f"{_OWN_PROJECT} AND (t.source_id = ANY(@nodes::text[]) "
        f"OR {_naming('source_id', 'content_uri', 'metadata')})",
        {
            "content": _M, "content_uri": "''", "citation": "''", "metadata": _ERASED,
            "source_id": "knowledge_redacted_id(t.source_id)",
        },
    ),
    _erase(
        "scientific_memory", "scientific_memory_entries", "t.entry_id",
        f"{_OWN_PROJECT} AND " + _naming("refs", "content_uri", "metadata"),
        {
            "content": _M, "summary": _M, "content_uri": "''", "metadata": _ERASED,
            "tags": "'[]'::jsonb", "refs": "'[]'::jsonb",
        },
    ),
    Step(
        "memory_vectors", "memory_vectors", "t.vector_id::text",
        "t.memory_id IN (SELECT m.memory_id FROM memory_items m WHERE "
        "m.project_id = @project AND (coalesce(m.metadata::text, '') || ' ' || "
        "coalesce(m.document_source_uri, '')) ~ ANY(@mentions::text[]))",
    ),
    _erase(
        "memory_items", "memory_items", "t.memory_id::text",
        f"{_OWN_PROJECT} AND " + _naming("metadata", "document_source_uri"),
        {"content": _M, "metadata": _ERASED, "document_source_uri": "NULL"},
    ),
    _erase(
        "verification_sessions", "verification_sessions", "t.session_id",
        f"{_OWN_PROJECT} AND " + _naming("evidence_ids", "graph_traversal", "question"),
        {"question": _M, "graph_traversal": "''", "evidence_ids": "'[]'::jsonb"},
    ),
    Step(
        "vocabulary_gaps", "knowledge_vocab_gaps",
        "t.graph_id || '|' || t.kind || '|' || t.value",
        "t.sample_id = ANY(@nodes::text[])",
    ),
    Step(
        "write_batches", "knowledge_write_batches", "t.batch_id",
        f"{_OWN_PROJECT} AND {_naming('violations')}",
        "violations = '[]'::jsonb",
    ),
    Step(
        "catalog_regions", "catalog_regions", "t.region_id",
        f"{_OWN_PROJECT} AND (t.node_id = ANY(@nodes::text[]) "
        "OR t.derived_from_key IN (SELECT c.s3_key FROM catalog_objects c "
        "WHERE c.project_id = @project AND c.node_id = ANY(@nodes::text[])))",
    ),
    Step(
        "tool_cache", "tool_output_cache", "t.entry_id",
        _naming("inputs_summary", "output", "output_ref"),
    ),
)  # fmt: skip

NODE_STEPS: tuple[Step, ...] = (
    Step(
        "vectors", "knowledge_node_embeddings", "t.node_id || '|' || t.model_name",
        _NODE,
    ),
    Step(
        "aliases", "knowledge_nodes", "t.node_id",
        f"{_OWN_PROJECT} AND jsonb_typeof({_ALIASES}) = 'array' "
        f"AND {_ALIASES} ?| @labels::text[]",
        f"content = jsonb_set(t.content, '{{aliases_reviewed}}', {_ALIASES} - @labels::text[])",
    ),
    Step("edges_deleted", "knowledge_edges", "t.edge_id", _TOUCHES.format("named_nodes")),
    Step(
        "edges", "knowledge_edges", "t.edge_id",
        f"{_TOUCHES.format('nodes')} AND NOT {_TOUCHES.format('named_nodes')} "
        f"AND t.content IS DISTINCT FROM {_ERASED}",
        _ERASE_EDGE,
    ),
    Step(
        "nodes_replaced", "knowledge_nodes", "t.node_id",
        f"{_OWN_PROJECT} AND t.node_id = ANY(@named_nodes::text[])",
        sql=_INSERT_NODES_SQL,
    ),
    _claim_step(_CLAIM_NAMED_TARGET, name="claims_replaced", replace=True),
    Step(
        "nodes_deleted", "knowledge_nodes", "t.node_id",
        f"{_OWN_PROJECT} AND t.node_id = ANY(@named_nodes::text[])",
        sql=_DELETE_NODES_SQL,
    ),
    Step(
        "nodes", "knowledge_nodes", "t.node_id",
        f"{_OWN_PROJECT} AND {_NODE} AND {_KEPT_ID} "
        "AND t.invalid_reason IS DISTINCT FROM 'redacted'",
        _ERASE_NODE,
    ),
)  # fmt: skip

#: Only a document has these.
ARTIFACT_STEPS: tuple[Step, ...] = (
    Step(
        "ir", "knowledge_ir", "t.ir_id",
        f"t.artifact_id = ANY(@artifacts::text[]) AND t.content <> {_ERASED}",
        f"content = {_ERASED}, status = 'archived'",
    ),
    Step(
        "contribution_titles", "knowledge_artifact_contributions",
        "t.artifact_id || '|' || t.graph_id || '|' || t.user_id",
        f"t.artifact_id = ANY(@artifacts::text[]) AND t.title NOT IN ('', {_M})",
        f"title = {_M}",
    ),
    _erase(
        "findings", "verification_findings", "t.finding_key",
        "t.artifact_id = ANY(@artifacts::text[])",
        {"title": _M, "description": _M, "evidence": _M, "waived_evidence": "NULL"},
    ),
    _erase(
        "skills", "skills", "t.skill_id",
        f"{_OWN_PROJECT} AND (t.manifest->'source_artifact_ids' ?| @artifacts::text[] "
        "OR t.review_state->'source_artifact_ids' ?| @artifacts::text[])",
        {
            "name": "'redacted-' || md5(t.skill_id)", "enabled": "false",
            "skill_md": _M, "manifest": _ERASED, "review_state": _ERASED,
        },
        "updated_at = now()",
    ),
    _erase(
        "compiled_skills", "compiled_skills", "t.skill_id",
        f"{_OWN_PROJECT} AND t.compiled_from && @irs::text[]",
        {
            "skill_name": _M, "skill_content": _ERASED, "content_hash": "''",
            "status": "'archived'",
        },
    ),
    Step(
        "events", "knowledge_events", "t.event_id",
        "(t.artifact_id = ANY(@artifacts::text[]) "
        "OR t.details->>'artifact_id' = ANY(@artifacts::text[])) "
        "AND NOT coalesce(t.details, '{}'::jsonb) ? 'redacted'",
        "source_ref = CASE WHEN coalesce(t.source_ref, '') = '' THEN t.source_ref "
        f"ELSE {_M} END, details = jsonb_strip_nulls(jsonb_build_object("
        "'redacted', true, 'artifact_id', t.details->'artifact_id', "
        "'project_id', t.details->'project_id', 'scope', t.details->'scope', "
        "'graph_ids', t.details->'graph_ids', 'actor', t.details->'actor'))",
    ),
    Step(
        "catalog_region_files", "catalog_regions", "t.region_id",
        f"{_OWN_PROJECT} AND t.derived_from_key = ANY(@object_keys::text[])",
    ),
    Step(
        "object_provenance", "object_provenance",
        "t.bucket || '|' || t.key || '|' || t.etag",
        f"{_OWN_PROJECT} AND t.key = ANY(@object_keys::text[])",
    ),
    Step(
        "catalog_deleted", "catalog_objects", "t.s3_key",
        f"{_OWN_PROJECT} AND t.s3_key = ANY(@object_keys::text[])",
    ),
    _erase(
        "catalog", "catalog_objects", "t.s3_key",
        f"{_OWN_PROJECT} AND {_NODE} AND NOT t.s3_key = ANY(@object_keys::text[])",
        {
            "summary": _M, "deterministic_summary": _M, "perception_summary": "NULL",
            "tags": "'[]'::jsonb", "filename_signals": "'[]'::jsonb",
            "facets": "'{}'::jsonb", "extracted_text_ref": "NULL",
            "extracted_knowledge_ref": "NULL", "error_note": "NULL",
        },
    ),
)  # fmt: skip

#: Last: until it is done, the row still names the files to delete.
ARTIFACT_ROW = _erase(
    "artifacts",
    "knowledge_artifacts",
    "t.artifact_id",
    "t.artifact_id = ANY(@artifacts::text[]) AND t.project_id = @project",
    {
        **dict.fromkeys(("title", "content", "source_uri", "source_ref"), _M),
        "status": "'redacted'",
        "metadata": "jsonb_strip_nulls(jsonb_build_object('redacted', true, "
        "'ocr', CASE WHEN t.metadata ? 'ocr' THEN jsonb_build_object("
        "'artifact_id', t.metadata->'ocr'->'artifact_id') END))",
    },
)


# ── a person ─────────────────────────────────────────────────────────────────


def _new_text(column: str) -> str:
    return f"regexp_replace(t.{column}, @pattern::text, {_M}, 'g')"


def _new_json(value: str) -> str:
    return f"knowledge_redact_json({value}, @pattern::text)"


def _json_names(value: str) -> str:
    """The JSON value names the person (the cheap test first)."""
    return (
        f"(strpos({value}::text, @json_name::text) > 0 "
        f"AND {_new_json(value)} IS DISTINCT FROM {value})"
    )


def _person(
    table: str,
    key: str,
    text: tuple[str, ...] = (),
    jsons: tuple[str, ...] = (),
    *,
    scope: str = _OWN_PROJECT,
    name: str = "",
    instead: dict[str, str] | None = None,
) -> Step:
    """The person's identifier replaced in the named columns of a table.
    ``instead`` gives a column its own new value."""
    named = [f"t.{c} ~ @pattern::text" for c in text]
    named += [_json_names(f"t.{c}") for c in jsons]
    values = {c: _new_text(c) for c in text}
    values |= {c: _new_json(f"t.{c}") for c in jsons}
    values |= instead or {}
    sets = [f"{column} = {value}" for column, value in values.items()]
    where = f"{scope} AND ({' OR '.join(named)})"
    return Step(
        name or table,
        table,
        key,
        where,
        ", ".join(sets),
        scope=scope,
        columns=text + jsons,
    )


def _still_unique(key: str, *columns: str) -> str:
    """The new name of a row whose name and owner are unique: two erased
    persons would otherwise collide."""
    named = " OR ".join(f"t.{c} ~ @pattern::text" for c in columns)
    return (
        f"{_new_text('name')} || CASE WHEN {named} "
        f"THEN '-' || left(md5({key}), 8) ELSE '' END"
    )


_CONTENT_NAMES = _json_names("t.content")
#: The person is named in what the node says, not only in who reviewed it.
_NODE_SAYS = (
    "(t.label ~ @pattern::text OR t.search_text ~ @pattern::text OR "
    "(jsonb_typeof(t.content) = 'object' AND "
    + _json_names("(t.content - 'review')")
    + "))"
)
_HEADER = (
    "CASE WHEN jsonb_typeof(t.content->'header_chars') = 'number' "
    "THEN (t.content->>'header_chars')::int ELSE 0 END"
)
_NEW_HEADER = (
    f"regexp_replace(left(t.search_text, {_HEADER}), @pattern::text, {_M}, 'g')"
)
_NEW_BODY = (
    f"regexp_replace(substr(t.search_text, {_HEADER} + 1), @pattern::text, {_M}, 'g')"
)
#: A changed chunk carries its own text: its offsets into the file would read
#: the name back from there (retrieval.hydrate checks md5 and offsets).
_NEW_CHUNK = (
    f"({_new_json('t.content')} - '{{chunk_start,chunk_end}}'::text[]) || "
    f"jsonb_build_object('text', {_NEW_BODY}, 'chunk_md5', md5({_NEW_BODY}), "
    f"'header_chars', length({_NEW_HEADER}))"
)
_IS_CHUNK = (
    "t.content->>'kind' = 'chunk' AND t.search_text IS NOT NULL "
    f"AND {_NODE_SAYS}"
)  # fmt: skip

_STAGED = "t.metadata->>'staged_from'"
#: A staged upload whose key names the person is deleted, and so is the
#: reference to it. While the file is kept, so is the reference: the redaction
#: of the document needs it to find the file.
_UNSTAGED = "t.metadata - 'staged_from'"
_NEW_METADATA = (
    f"CASE WHEN {_STAGED} = ANY(@kept_files::text[]) THEN "
    f"{_new_json('t.metadata')} || jsonb_build_object('staged_from', {_STAGED}) "
    f"WHEN {_STAGED} = ANY(@staged_files::text[]) THEN "
    f"{_new_json(_UNSTAGED)} ELSE {_new_json('t.metadata')} END"
)
_ARTIFACT_TEXT = ("title", "content", "source_uri")

PERSON_STEPS: tuple[Step, ...] = (
    Step(
        "vectors", "knowledge_node_embeddings", "t.node_id || '|' || t.model_name",
        "t.node_id IN (SELECT t.node_id FROM knowledge_nodes t "
        f"WHERE {_OWN_PROJECT} AND {_NODE_SAYS}) OR t.node_id = ANY(@named_nodes::text[])",
    ),
    Step(
        "vocabulary_gaps", "knowledge_vocab_gaps",
        "t.graph_id || '|' || t.kind || '|' || t.value",
        f"t.graph_id IN {_PROJECT_GRAPHS} AND (t.value ~ @pattern::text "
        "OR t.writer ~ @pattern::text "
        "OR t.sample_id = ANY(@named_nodes::text[]))",
        scope=f"t.graph_id IN {_PROJECT_GRAPHS}", columns=("value", "writer"),
    ),
    Step("edges_deleted", "knowledge_edges", "t.edge_id", _TOUCHES.format("named_nodes")),
    Step(
        "nodes_replaced", "knowledge_nodes", "t.node_id",
        f"{_OWN_PROJECT} AND t.node_id = ANY(@named_nodes::text[])",
        sql=_INSERT_NODES_SQL,
    ),
    _claim_step(_CLAIM_NAMED_TARGET, name="claims_replaced", replace=True),
    Step(
        "nodes_deleted", "knowledge_nodes", "t.node_id",
        f"{_OWN_PROJECT} AND t.node_id = ANY(@named_nodes::text[])",
        sql=_DELETE_NODES_SQL,
    ),
    Step(
        "nodes", "knowledge_nodes", "t.node_id",
        f"{_OWN_PROJECT} AND NOT t.node_id = ANY(@named_nodes::text[]) AND "
        f"(t.label ~ @pattern::text OR t.search_text ~ @pattern::text OR {_CONTENT_NAMES} "
        f"OR {_json_names('t.attrs')} OR t.natural_key ~ @pattern::text)",
        f"label = {_new_text('label')}, attrs = {_new_json('t.attrs')}, "
        "natural_key = CASE WHEN t.natural_key ~ @pattern::text THEN NULL "
        f"ELSE t.natural_key END, search_text = {_new_text('search_text')}, "
        f"content = CASE WHEN {_IS_CHUNK} THEN {_NEW_CHUNK} ELSE {_new_json('t.content')} END, "
        f"content_hash = CASE WHEN {_IS_CHUNK} THEN md5({_NEW_BODY}) ELSE t.content_hash END, "
        "updated_at = now()",
        scope=f"{_OWN_PROJECT} AND NOT t.node_id = ANY(@named_nodes::text[])",
        columns=("label", "search_text", "content", "attrs", "natural_key"),
    ),
    _person("knowledge_edges", "t.edge_id", ("relation_type",), ("content",), name="edges",
            scope=f"{_OWN_PROJECT} AND NOT {_TOUCHES.format('named_nodes')}"),
    _person(
        "knowledge_claims", "t.claim_id",
        ("subject", "property", "qualifier", "statement", "source_section", "method", "created_by"),
        ("value", "source_span", "evidence_refs"),
        name="claims",
        scope=f"{_OWN_PROJECT} AND NOT ({_CLAIM_NAMED_TARGET})",
        instead={"unit": "NULL", "lifecycle": "'retracted'", "updated_at": "now()"},
    ),
    _person("knowledge_ir", "t.ir_id", (), ("content",), name="ir",
            scope=f"t.artifact_id IN {_PROJECT_ARTIFACTS}"),
    Step(
        "artifacts", "knowledge_artifacts", "t.artifact_id",
        f"{_OWN_PROJECT} AND ({' OR '.join(f't.{c} ~ @pattern::text' for c in _ARTIFACT_TEXT)} "
        "OR (strpos(t.metadata::text, @json_name::text) > 0 "
        f"AND {_NEW_METADATA} IS DISTINCT FROM t.metadata))",
        ", ".join([*(f"{c} = {_new_text(c)}" for c in _ARTIFACT_TEXT),
                   f"metadata = {_NEW_METADATA}"]),
        scope=_OWN_PROJECT, columns=(*_ARTIFACT_TEXT, "metadata"),
    ),
    _person("knowledge_artifact_contributions",
            "t.artifact_id || '|' || t.graph_id || '|' || t.user_id",
            ("title",), name="contribution_titles"),
    Step(
        "contributions", "knowledge_artifact_contributions",
        "t.artifact_id || '|' || t.graph_id || '|' || t.user_id",
        f"{_OWN_PROJECT} AND t.user_id = @person",
        f"user_id = {_M}",
        # A graph that already has an erased contributor keeps one such row.
        before="DELETE FROM knowledge_artifact_contributions t USING "
        "knowledge_artifact_contributions o WHERE t.project_id = @project AND "
        "t.user_id = @person AND o.artifact_id = t.artifact_id AND "
        f"o.graph_id = t.graph_id AND o.user_id = {_M}",
        scope=_OWN_PROJECT, columns=("user_id",),
    ),
    _person("knowledge_events", "t.event_id", ("source_ref",), ("details",), name="events",
            scope=f"(t.artifact_id IN {_PROJECT_ARTIFACTS} "
            "OR t.details->>'project_id' = @project)"),
    _person("knowledge_graph_proposals", "t.proposal_id",
            ("reason", "created_by", "decided_by"),
            ("missing_information", "source_artifacts", "proposed_operations", "execution"),
            name="proposals", scope=f"t.target_graph_id IN {_PROJECT_GRAPHS}"),
    _person("knowledge_graphs", "t.graph_id", ("name", "description", "owner_id"),
            ("provenance", "access"), name="graphs"),
    _person("knowledge_write_batches", "t.batch_id", ("writer",), ("violations",),
            name="write_batches"),
    _person("knowledge_ontologies", "t.record_id", ("description", "owner_id", "source_text"),
            ("spec", "profile"), name="ontologies"),
    _person("knowledge_namespaces", "t.namespace_id", ("name", "description", "owner_id"),
            name="namespaces"),
    _person("verification_findings", "t.finding_key",
            ("title", "description", "evidence", "waived_evidence"), name="findings",
            scope=f"t.artifact_id IN {_PROJECT_ARTIFACTS}"),
    _person("verification_sessions", "t.session_id", ("question", "graph_traversal")),
    _person("readiness_approvals", "t.approval_id", ("approved_by", "reason")),
    _person("evidence_items", "t.evidence_id",
            ("content", "content_uri", "citation", "created_by"), ("metadata",),
            name="evidence"),
    _person("scientific_memory_entries", "t.entry_id",
            ("content", "content_uri", "summary", "created_by"), ("metadata", "tags"),
            name="scientific_memory"),
    Step(
        "memory_vectors", "memory_vectors", "t.vector_id::text",
        "t.memory_id IN (SELECT m.memory_id FROM memory_items m "
        "WHERE m.project_id = @project AND m.content ~ @pattern::text)",
    ),
    _person("memory_items", "t.memory_id::text",
            ("content", "user_id", "document_source_uri"), ("metadata",)),
    _person("scientific_catalogs", "t.catalog_id",
            ("name", "description", "owner_id", "change_note"),
            ("contributors", "provenance", "access", "access_confirmed"),
            instead={"name": _still_unique("t.catalog_id", "name")}),
    _person("rag_corpus_access", "t.project_id", ("set_by",), ("access",)),
    _person("skills", "t.skill_id", ("name", "skill_md", "owner_id"),
            ("manifest", "review_state"),
            instead={"name": _still_unique("t.skill_id", "name", "owner_id")}),
    _person("compiled_skills", "t.skill_id", ("skill_name",), ("skill_content",)),
    _person("catalog_objects", "t.s3_key",
            ("owner", "summary", "deterministic_summary", "perception_summary", "error_note"),
            ("tags", "filename_signals", "facets"), name="catalog"),
    _person("catalog_regions", "t.region_id",
            ("region_kind", "time_origin", "time_basis", "extractor", "extractor_version"),
            ("bbox", "polygon", "attrs"), name="catalog_region_metadata"),
    _person("object_provenance", "t.bucket || '|' || t.key || '|' || t.etag",
            ("uploader",), ("source_ref",)),
    # The cache names no project; an entry is computed again when it is needed.
    Step(
        "tool_cache", "tool_output_cache", "t.entry_id",
        "(coalesce(t.inputs_summary::text, '') || ' ' || coalesce(t.output::text, '') "
        "|| ' ' || coalesce(t.output_ref, '')) ~ @pattern::text",
    ),
    _person("sat_knowledge_objects", "t.object_id", ("created_by",), ("content", "metadata")),
    _person("sat_knowledge_object_versions", "t.version_id", ("created_by",),
            ("content", "metadata"), scope="t.object_id IN (SELECT o.object_id "
            "FROM sat_knowledge_objects o WHERE o.project_id = @project)"),
    _person("sat_knowledge_tombstones", "t.object_id", ("deleted_by", "deletion_reason"),
            scope="t.object_id IN (SELECT o.object_id "
            "FROM sat_knowledge_objects o WHERE o.project_id = @project)"),
    _person("sat_embeddings", "t.embedding_id", ("text",), ("metadata",),
            instead={"vector": "NULL"}),
)  # fmt: skip

_ALL_STEPS = (*LINKED_STEPS, *NODE_STEPS, *ARTIFACT_STEPS, ARTIFACT_ROW, *PERSON_STEPS)
#: Every table a redaction changes.
REACHED = frozenset(step.table for step in _ALL_STEPS)


def _similar_sql(table: str, scope: str, columns: tuple[str, ...]) -> str:
    """The rows of a table that hold another spelling of the identifier after
    the run, and those spellings: the replaced columns as they will be, every
    other column as it is. The project id is not looked at."""
    changed = ", ".join(f"'{c}', t.{c}" for c in columns)
    dropped = ", ".join(
        ("project_id", "embedding", "vector", "search_vector", *columns)
    )
    after = (
        f"(to_jsonb(t) - '{{{dropped}}}'::text[])::text || ' ' || "
        f"{_new_json(f'jsonb_build_object({changed})')}::text"
    )
    return (
        "WITH held AS (SELECT regexp_replace(replace(replace("  # \\n is no letter
        f"{after}, @project::text, ' '), {_M}, ' '), '\\\\[bfnrt]', ' ', 'g') AS line "
        f"FROM {table} t WHERE {scope} "
        "AND strpos(lower(to_jsonb(t)::text), lower(@json_name::text)) > 0), "
        "others AS (SELECT line FROM held WHERE line ~ @spelling::text) "
        "SELECT (SELECT count(*) FROM others), ARRAY(SELECT DISTINCT rtrim(m[1], '.') "
        "FROM others, regexp_matches(line, @spelled::text, 'g') m ORDER BY 1 LIMIT 20)"
    )


def _similar_reads() -> dict[str, str]:
    """:func:`_similar_sql` per table with an identifier in named columns."""
    scopes: dict[str, str] = {}
    columns: dict[str, tuple[str, ...]] = {}
    for step in PERSON_STEPS:
        if step.columns:
            scopes[step.table] = step.scope
            columns[step.table] = columns.get(step.table, ()) + step.columns
    return {t: _similar_sql(t, scopes[t], columns[t]) for t in scopes}


_SIMILAR = _similar_reads()

#: Words that structure the stored JSON; replacing them would break it.
_RESERVED = frozenset(
    (
        "agent",
        "artifact",
        "chunk",
        "circle",
        "document",
        "file",
        "import",
        "loop",
        "node",
    )
    + ("person", "project", "redacted", "system", "unknown", "user", "workflow")
)


#: A name before one of these is the name of a file.
_EXTENSIONS = "pdf|docx?|pptx?|xlsx?|csv|tsv|txt|md|rtf|html?|json|xml|ya?ml|py|ipynb|png|jpe?g|tiff?|zip"


def person_pattern(identifier: str) -> str:
    """The identifier as a whole word: ``alice`` is not in ``alice-b``,
    ``alice.b`` or ``alice@site-a``, but it is in ``@alice`` and
    ``alice.pdf``. Case counts. Postgres regex."""
    # A letter outside ASCII is no part of the word: Japanese has no spaces.
    end = "(?![A-Za-z0-9_@-])"
    return (
        r"(?<![A-Za-z0-9_-]|[A-Za-z0-9_]\.|[A-Za-z0-9_.-]@)"
        + re.escape(identifier)
        + rf"{end}(?!\.(?!(?:{_EXTENSIONS}){end})[A-Za-z0-9_])"
    )


def _spelling(json_name: str) -> str:
    """The identifier in any case and next to any sign, but not inside a
    longer word: a short one is a part of many."""
    return rf"(?i)(?<![A-Za-z0-9]){re.escape(json_name)}(?![A-Za-z0-9])"


def check_identifier(identifier: str, project_id: str) -> None:
    """Raise :class:`BadIdentifier` for one that is too short, or structural."""
    if len(identifier) < 2 or identifier != identifier.strip():
        raise BadIdentifier(
            "an identifier has at least two characters and no outer spaces"
        )
    if not _slug(identifier) or any(ord(ch) < 32 for ch in identifier):
        raise BadIdentifier(
            "an identifier has a letter or digit and no control characters"
        )
    if identifier.lower() in _RESERVED or identifier == project_id:
        raise BadIdentifier("this word is part of the stored structure, not a person")


def _slug(identifier: str) -> str:
    """The identifier as the extractor writes it into a node id. A long one
    is cut and given a hash (``knowledge_adapters._id_slug``)."""
    words = "".join(c if c.isalnum() else " " for c in identifier.lower()).split()
    slug = "-".join(words)
    if len(slug) <= 40:
        return slug
    return f"{slug[:31]}-{hashlib.sha256(slug.encode()).hexdigest()[:8]}"


# ── the plan ─────────────────────────────────────────────────────────────────

#: The document: every row with its bytes, and a scan with the text that OCR
#: read from it (a row of its own that names the scan), from either side.
_ARTIFACTS_SQL = """WITH RECURSIVE document AS (
    SELECT a.artifact_id, a.content_hash, a.metadata->'ocr'->>'artifact_id' AS scan
      FROM knowledge_artifacts a WHERE a.artifact_id = $1 AND a.project_id = $2
    UNION
    SELECT a.artifact_id, a.content_hash, a.metadata->'ocr'->>'artifact_id'
      FROM document d JOIN knowledge_artifacts a ON a.project_id = $2
       AND (a.content_hash = nullif(d.content_hash, '')
            OR knowledge_bytes_key(a.artifact_id, a.content_hash)
               = knowledge_bytes_key(d.artifact_id, d.content_hash)
            OR a.artifact_id = d.scan
            OR a.metadata->'ocr'->>'artifact_id' = d.artifact_id))
SELECT a.artifact_id, a.content_hash, a.source_ref, a.metadata
  FROM knowledge_artifacts a JOIN document USING (artifact_id) ORDER BY 1"""
_IRS_SQL = "SELECT ir_id FROM knowledge_ir WHERE artifact_id = ANY($1::text[])"
#: As ``artifact_delete.NODES_SQL``, for several documents.
_NODES_SQL = """WITH own AS (
    SELECT node_id, node_type FROM knowledge_nodes
     WHERE project_id = $1 AND content->>'artifact_id' = ANY($2::text[])
    UNION SELECT node_id, node_type FROM knowledge_nodes
     WHERE project_id = $1 AND source_ir = ANY($3::text[])
    UNION SELECT node_id, node_type FROM knowledge_nodes
     WHERE project_id = $1 AND node_id = ANY($2::text[]))
SELECT node_id FROM own
UNION SELECT n.node_id FROM knowledge_nodes n
  JOIN knowledge_edges e ON e.source_id = n.node_id AND e.relation_type = 'part_of'
  JOIN own f ON f.node_id = e.target_id AND f.node_type = 'file'
 WHERE n.project_id = $1 AND n.content->>'kind' = 'chunk'"""
_ONE_NODE_SQL = """SELECT n.node_id, a.artifact_id FROM knowledge_nodes n
  LEFT JOIN knowledge_artifacts a ON a.project_id = n.project_id
   AND a.artifact_id = knowledge_node_artifact(n.content, n.source_ir)
 WHERE n.project_id = $1 AND n.node_id IN ($2, knowledge_redacted_id($2))"""
#: Of the nodes, the ones to erase under a new id, and the labels to look for.
_NAMED_SQL = """SELECT node_id, label FROM knowledge_nodes
 WHERE node_id = ANY($1::text[]) AND knowledge_redacted_id(node_id) <> node_id"""
#: Nodes of the person: the id holds the name, and so does the label. The slug
#: alone proves nothing (``alice`` is in the id of ``alice-b``); an id made of
#: this name only is enough when the node says it anywhere.
_PERSON_NODES_SQL = f"""SELECT t.node_id, t.label FROM knowledge_nodes t
 WHERE {_OWN_PROJECT} AND knowledge_redacted_id(t.node_id) <> t.node_id
   AND strpos(lower('-' || t.node_id || '-'), '-' || @slug || '-') > 0
   AND (t.label ~ @pattern::text OR ({_NODE_SAYS} AND t.node_id IN (
        'node-sem-' || @slug || '-' || (t.content->>'artifact_id'),
        'node-sem-' || t.graph_id || '-' || @slug || '-' || (t.content->>'artifact_id'))))
 ORDER BY 1"""
#: Documents whose record names the person: listed.
_RECORDING_DOCUMENTS_SQL = f"""SELECT t.artifact_id FROM knowledge_artifacts t
 WHERE {_OWN_PROJECT} AND t.status <> 'redacted'
   AND (concat_ws(' ', t.title, t.content, t.source_uri, t.source_ref) ~ @pattern::text
        OR {_json_names("t.metadata")})"""
#: Of the documents, the staged uploads whose key names the person.
_STAGED_SQL = f"""SELECT t.artifact_id, t.content_hash, t.source_ref, t.metadata
  FROM knowledge_artifacts t
 WHERE t.artifact_id = ANY(@documents::text[]) AND {_STAGED} ~ @pattern::text"""
#: Documents whose own text or file name names the person, and the scan such a
#: text was read from: held.
_NAMING_DOCUMENTS_SQL = f"""WITH naming AS (
SELECT t.artifact_id FROM knowledge_artifacts t
 WHERE {_OWN_PROJECT} AND t.status <> 'redacted' AND concat_ws(' ', t.title, t.content,
       t.metadata->>'title', t.metadata->>'source_name', t.metadata->>'filename',
       t.metadata->>'staged_from') ~ @pattern::text
UNION
SELECT t.artifact_id FROM knowledge_ir t
  JOIN knowledge_artifacts a ON a.artifact_id = t.artifact_id
 WHERE a.project_id = @project AND a.status <> 'redacted' AND {_CONTENT_NAMES}
UNION SELECT a.artifact_id FROM knowledge_nodes t
  JOIN knowledge_artifacts a ON a.project_id = t.project_id AND a.status <> 'redacted'
   AND a.artifact_id = knowledge_node_artifact(t.content, t.source_ir)
 WHERE t.project_id = @project AND t.node_id NOT LIKE 'node-file-%'
   AND t.label <> 'artifact:' || a.artifact_id
   AND ({_NODE_SAYS} OR t.node_id = ANY(@named_nodes::text[])))
SELECT artifact_id FROM naming
UNION SELECT scan.artifact_id FROM naming JOIN knowledge_artifacts a USING (artifact_id)
  JOIN knowledge_artifacts scan ON scan.artifact_id = a.metadata->'ocr'->>'artifact_id'
   AND scan.project_id = a.project_id AND scan.status <> 'redacted'
ORDER BY 1"""
_UNREAD_CHUNKS_SQL = """SELECT count(*) FROM knowledge_nodes WHERE project_id = $1
   AND content->>'kind' = 'chunk' AND search_text IS NULL
   AND invalid_reason IS DISTINCT FROM 'redacted'"""

_LOCK_SQL = (
    "SELECT 1 FROM knowledge_artifacts WHERE artifact_id = ANY($1::text[]) "
    "ORDER BY artifact_id FOR UPDATE"
)
_ERASE_STATUS_SQL = (
    "UPDATE knowledge_artifacts SET status = 'redacted', updated_at = now()::text "
    "WHERE artifact_id = ANY($1::text[])"
)
_HOLD_SQL = (
    "UPDATE knowledge_artifacts SET metadata = coalesce(metadata, '{}'::jsonb) "
    '|| \'{"redacted": "identifiers"}\'::jsonb WHERE artifact_id = ANY($1::text[])'
)
_EVENT_SQL = (
    "INSERT INTO knowledge_events (event_id, event_type, artifact_id, details) "
    "VALUES ($1, 'redacted', $2, $3::text::jsonb)"
)
_OTHER_REFS_SQL = (
    "SELECT count(*) FROM knowledge_artifacts WHERE NOT artifact_id = ANY($1::text[]) "
    "AND (source_ref = $2 OR metadata->>'staged_from' = $2)"
)


@dataclass
class Plan:
    """What a redaction changes: the row keys per step, and the files."""

    target: Target
    steps: tuple[Step, ...]
    values: dict[str, Any]
    keys: dict[str, list[str]] = field(default_factory=dict)
    objects: list[ObjectTarget] = field(default_factory=list)
    bundles: list[str] = field(default_factory=list)
    #: The erased documents; for a node, the document it came from; for a
    #: person, the documents that name them.
    documents: list[str] = field(default_factory=list)
    chunks_without_text: int = 0
    #: For a person: nodes that go with their id, and other spellings left.
    replaced_nodes: list[dict[str, str]] = field(default_factory=list)
    similar: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def counts(self) -> dict[str, int]:
        counts = {name: len(keys) for name, keys in self.keys.items()}
        return {
            **counts,
            "files": len(self.objects),
            "export_bundles": len(self.bundles),
        }

    @property
    def total(self) -> int:
        return sum(self.counts.values())

    @property
    def digest(self) -> str:
        """Names this plan: the target and every row and file it changes."""
        body = [
            [self.target.kind, self.target.id, self.target.project_id],
            self.keys,
            [o.ref for o in self.objects],
            self.bundles,
            self.documents,
        ]
        text = json.dumps(body, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(text.encode()).hexdigest()

    @property
    def shown_target(self) -> str:
        """The target without text: a person, or an id made from a name, is
        not repeated in an audit record."""
        if self.target.kind == "person":
            return MARKER
        return str(self.values.get("shown_id") or self.target.id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "project_id": self.target.project_id,
            "target": {"kind": self.target.kind, "id": self.target.id},
            "counts": self.counts,
            "total": self.total,
            "digest": self.digest,
            "documents": self.documents[:LISTED],
            "documents_total": len(self.documents),
            "chunks_without_text": self.chunks_without_text,
            "replaced_nodes": self.replaced_nodes[:LISTED],
            "similar": self.similar,
            "notes": _notes(self),
        }


def _notes(plan: Plan) -> list[str]:
    not_reached = (
        "not reached: exports already downloaded, backups, logs, job and run "
        "records, chats, the rag endpoint's own index, and an original file in "
        "a user's bucket"
    )
    notes = [not_reached]
    if plan.target.kind == "node" and plan.documents:
        notes.append(
            "the document the node came from still holds the text: redact it too"
        )
    if plan.target.kind == "person" and plan.documents:
        notes.append(
            "the stored files of the listed documents may still name the person: "
            "redact each as an artifact to erase the file"
        )
    if plan.values.get("kept_files"):
        notes.append(
            f"{len(plan.values['kept_files'])} stored files with the identifier in "
            "their name are kept, and so are the references to them: redact the "
            "listed documents"
        )
    if plan.similar:
        notes.append(
            "other spellings of the identifier are left in the rows counted under "
            "'similar': make a dry run for each spelling that is this person"
        )
    if plan.chunks_without_text:
        notes.append(
            f"{plan.chunks_without_text} chunks have no stored text and cannot be "
            "searched: run python -m umrs.knowledge.retrieval.backfill first"
        )
    return notes


class FileStore(ObjectStore, Protocol):
    """A store that can also say whether it holds an object."""

    def holds(self, bucket: str, key: str) -> bool: ...


def _places(stores: list[FileStore], item: ObjectTarget) -> list[tuple[FileStore, str]]:
    """Where the file may be: a content key in the content bucket of every
    store, a staged upload in the bucket it names, if that is the platform's."""
    return [
        (store, item.bucket or store.content_bucket)
        for store in stores
        if not item.bucket or item.bucket in store.buckets
    ]


def _held_in(
    stores: list[FileStore], item: ObjectTarget
) -> list[tuple[FileStore, str]]:
    return [
        (s, bucket) for s, bucket in _places(stores, item) if s.holds(bucket, item.key)
    ]


def _delete_file(stores: list[FileStore], item: ObjectTarget) -> None:
    """Delete the file wherever it is, and make sure that it is gone."""
    for store, bucket in _held_in(stores, item):
        store.delete(bucket, item.key)
        if store.holds(bucket, item.key):
            raise StoreUnavailable("the store still holds the file")


class BundleShelf(Protocol):
    """The export bundles the server still stores for a project."""

    def stored(self, project_id: str) -> list[str]: ...

    def delete(self, project_id: str, names: list[str]) -> None: ...


class StoredBundles:
    """Export archives in the project's object store, and the export job's
    working copy on this server."""

    _LOCAL = "local:"

    def _stores(self, project_id: str) -> list[tuple[Any, str]]:
        """The project's bound store, or the server's for an unbound project."""
        from umrs.shared.storage.project_storage import project_s3_config
        from umrs.shared.storage.s3_config import get_s3_config

        bound = project_s3_config(project_id)
        configs = (bound,) if bound is not None else (get_s3_config(),)
        return [(c.get_client(), c.bucket) for c in configs if c is not None]

    def _archives(self, project_id: str) -> list[tuple[Any, str, str]]:
        prefix = f"{project_id}/knowledge-exports/"
        return [
            (client, bucket, str(item["Key"]))
            for client, bucket in self._stores(project_id)
            for page in client.get_paginator("list_objects_v2").paginate(
                Bucket=bucket, Prefix=prefix
            )
            for item in page.get("Contents", [])
        ]

    def _folder(self, project_id: str) -> Path:
        root = os.getenv("UMRS_KB_EXPORT_DIR") or str(Path(os.getcwd()) / ".kb_exports")
        folder = (Path(root) / project_id).resolve()
        if folder.parent != Path(root).resolve():
            raise ValueError("the project id is no folder name")
        return folder

    def stored(self, project_id: str) -> list[str]:
        names = {key for _client, _bucket, key in self._archives(project_id)}
        local = [self._LOCAL + project_id] if self._folder(project_id).is_dir() else []
        return sorted(names) + local

    def delete(self, project_id: str, names: list[str]) -> None:
        for client, bucket, key in self._archives(project_id):
            if key in names:
                client.delete_object(Bucket=bucket, Key=key)
        if self._LOCAL + project_id in names:
            shutil.rmtree(self._folder(project_id))


@dataclass
class Outcome:
    """What a run did. ``remaining`` is the plan of what is left, or None."""

    redaction_id: str
    plan: Plan
    counts: dict[str, int] = field(default_factory=dict)
    remaining: Plan | None = None
    error: str = ""
    at: str = "files"

    def to_dict(self) -> dict[str, Any]:
        left = self.remaining
        # The removed labels are shown in the dry run only.
        shown = {k: v for k, v in self.plan.to_dict().items() if k != "replaced_nodes"}
        return {
            **shown,
            "redaction_id": self.redaction_id,
            "counts": dict(self.counts),
            "total": sum(self.counts.values()),
            "done": left is None and not self.error,
            "error": self.error,
            "remaining": left.counts if left else {},
            "digest": left.digest if left else "",
        }


class _Stopped(Exception):
    """The row limit of one call is reached."""


class Redactor:
    """Plans and runs redactions over an asyncpg pool."""

    def __init__(
        self,
        pool: Any,
        stores: Callable[[str], list[FileStore]],
        bundles: BundleShelf,
        *,
        batch: int = BATCH,
        max_rows: int = MAX_ROWS,
    ) -> None:
        self._pool = pool
        self._stores = stores
        self._bundles = bundles
        self._batch = batch
        self._max_rows = max_rows

    # ── dry run ──────────────────────────────────────────────────────────────

    async def plan(self, target: Target) -> Plan:
        """The dry run: every row and file a run would change. One snapshot,
        read only."""
        async with (
            self._pool.acquire() as conn,
            conn.transaction(isolation="repeatable_read", readonly=True),
        ):
            plan = await _RESOLVE[target.kind](conn, target)
            if plan.objects:
                await self._choose_files(conn, plan)
            for step in plan.steps:
                sql, args = bind(step.select(), plan.values)
                plan.keys[step.name] = [str(r[0]) for r in await conn.fetch(sql, *args)]
            if target.kind == "person":
                plan.similar = await _similar(conn, plan.values)
        if any(plan.keys.values()):  # else the stored bundles hold nothing to erase
            plan.bundles = await self._list_bundles(target.project_id)
        return plan

    async def _list_bundles(self, project_id: str) -> list[str]:
        try:
            return await asyncio.to_thread(self._bundles.stored, project_id)
        except Exception as exc:
            raise StoreUnavailable(
                f"the stored export bundles cannot be listed ({type(exc).__name__})"
            ) from exc

    async def _choose_files(self, conn: Any, plan: Plan) -> None:
        """Leave in the plan the files that go: those a store still holds, in
        a bucket of the platform, and not used by another document. The others
        that are still there are its ``kept_files``."""
        stores = await self._open_stores(plan.target.project_id)
        going: list[ObjectTarget] = []
        for item in plan.objects:
            try:
                held = await asyncio.to_thread(_held_in, stores, item)
            except Exception as exc:
                raise StoreUnavailable(
                    f"a stored file cannot be looked up ({type(exc).__name__})"
                ) from exc
            shared = await conn.fetchval(_OTHER_REFS_SQL, plan.documents, item.ref)
            if held and not shared:
                going.append(item)
            elif held or not _places(stores, item):
                plan.values["kept_files"].append(item.ref)
        plan.objects = going

    async def _open_stores(self, project_id: str) -> list[FileStore]:
        try:
            stores = await asyncio.to_thread(self._stores, project_id)
        except Exception as exc:
            raise StoreUnavailable(
                f"the object store is not available ({type(exc).__name__})"
            ) from exc
        if not stores:
            raise StoreUnavailable("the object store is not available")
        return stores

    # ── the run ──────────────────────────────────────────────────────────────

    async def run(
        self, target: Target, *, confirm: str, actor: str, reason: str
    ) -> Outcome:
        """Redact what the dry run named by *confirm* showed, and no more.

        Rows go in batches, one transaction each. A run that stops halfway
        leaves the target marked, so nothing new is derived from it; the
        outcome then says what is left and the digest that goes on with it.
        After the target is marked no error leaves this method: the caller
        always has an outcome to record.
        """
        plan = await self.plan(target)
        if plan.digest != confirm:
            raise PlanChanged(
                "the digest does not name the current state of this target: "
                "make a new dry run and confirm its digest"
            )
        outcome = Outcome(uuid.uuid4().hex, plan)
        if not plan.total:
            return outcome
        await self._mark(plan, outcome, actor, reason)
        try:
            await self._change(plan, outcome)
        except _Stopped:
            pass
        except Exception as exc:  # noqa: BLE001 — batches before it stand: say so
            # Only the type: a database message may quote the row.
            outcome.error = f"{type(exc).__name__} at {outcome.at}"
        await self._look_again(outcome)
        return outcome

    async def _look_again(self, outcome: Outcome) -> None:
        """What is left. A run that cannot say so is not done."""
        try:
            left = await self.plan(outcome.plan.target)
        except Exception as exc:  # noqa: BLE001 — rows are erased already: say so
            outcome.error = outcome.error or f"{type(exc).__name__} at the last check"
            return
        outcome.remaining = left if left.total else None

    async def _mark(
        self, plan: Plan, outcome: Outcome, actor: str, reason: str
    ) -> None:
        """The tombstone first, with its event: from here on no writer adds
        to the target."""
        mark = {"artifact": _ERASE_STATUS_SQL, "person": _HOLD_SQL}.get(
            plan.target.kind
        )
        details = {
            "redacted": True,
            "scope": "redaction",
            "redaction_id": outcome.redaction_id,
            "project_id": plan.target.project_id,
            "target": {"kind": plan.target.kind, "id": plan.shown_target},
            "actor": actor,
            "reason": reason,
            "planned": plan.counts,
        }
        linked = plan.target.id if plan.target.kind == "artifact" else None
        async with self._writing() as conn:
            marked = plan.values.get("held", plan.documents)
            if mark and marked:
                await conn.execute(_LOCK_SQL, marked)
                await conn.execute(mark, marked)
            await conn.execute(
                _EVENT_SQL, uuid.uuid4().hex, linked, json.dumps(details)
            )

    def _writing(self) -> _Writing:
        return _Writing(self._pool)

    async def _change(self, plan: Plan, outcome: Outcome) -> None:
        """Files and bundles first: while one of them is left, so are the rows
        that name it, and the next run finds it."""
        outcome.counts["files"] = 0
        if plan.objects:
            stores = await self._open_stores(plan.target.project_id)
            for item in plan.objects:
                await asyncio.to_thread(_delete_file, stores, item)
                outcome.counts["files"] += 1
        outcome.at = "export_bundles"
        await self._delete_bundles(plan, plan.bundles)
        outcome.counts["export_bundles"] = len(plan.bundles)
        for step in plan.steps:
            await self._step(step, plan, outcome)
        outcome.at = "export_bundles"
        # An export that was running meanwhile may have read the old rows.
        late = await self._list_bundles(plan.target.project_id)
        await self._delete_bundles(plan, late)

    async def _delete_bundles(self, plan: Plan, names: list[str]) -> None:
        if names:
            await asyncio.to_thread(self._bundles.delete, plan.target.project_id, names)

    async def _step(self, step: Step, plan: Plan, outcome: Outcome) -> None:
        keys = plan.keys[step.name]
        outcome.at = step.name
        outcome.counts[step.name] = 0
        for start in range(0, len(keys), self._batch):
            if sum(outcome.counts.values()) >= self._max_rows:
                raise _Stopped
            values = {**plan.values, "keys": keys[start : start + self._batch]}
            async with self._writing() as conn:
                if step.before:
                    sql, args = bind(step.before, values)
                    outcome.counts[step.name] += _count(await conn.execute(sql, *args))
                sql, args = bind(step.change(), values)
                outcome.counts[step.name] += _count(await conn.execute(sql, *args))


class _Writing:
    """A transaction with the triggers of migration 0178 switched off."""

    def __init__(self, pool: Any) -> None:
        self._acquired = pool.acquire()

    async def __aenter__(self) -> Any:
        conn = await self._acquired.__aenter__()
        self._tx = conn.transaction()
        await self._tx.start()
        await conn.execute("SELECT set_config('umrs.redacting', 'on', true)")
        return conn

    async def __aexit__(self, kind: object, exc: object, tb: object) -> None:
        try:
            await (self._tx.rollback() if kind else self._tx.commit())
        finally:
            await self._acquired.__aexit__(kind, exc, tb)


def _count(status: Any) -> int:
    tail = str(status or "").rsplit(" ", 1)[-1]
    return int(tail) if tail.isdigit() else 0


# ── resolving a target ───────────────────────────────────────────────────────


def _mention(target_id: str) -> str:
    """The id as a whole word, in a Postgres regex."""
    return f"(^|[^A-Za-z0-9]){re.escape(target_id)}([^A-Za-z0-9]|$)"


async def _node_values(conn: Any, nodes: list[str]) -> dict[str, Any]:
    rows = await conn.fetch(_NAMED_SQL, nodes)
    labels = await conn.fetch(
        "SELECT label FROM knowledge_nodes WHERE node_id = ANY($1::text[])", nodes
    )
    return {
        "nodes": nodes,
        "named_nodes": [str(r[0]) for r in rows],
        "labels": sorted({str(r[1]) for r in rows if str(r[1] or "").strip()}),
        "claim_labels": sorted({str(r[0]) for r in labels if str(r[0] or "").strip()}),
    }


def _as_dict(value: Any) -> dict[str, Any]:
    loaded = json.loads(value) if isinstance(value, str) else value
    return loaded if isinstance(loaded, dict) else {}


_SHA256 = re.compile("[0-9a-f]{64}")


def _files(rows: list[Any], project_id: str) -> list[ObjectTarget]:
    """The files the documents name, and the content key of their bytes: an
    erased row names no file, but an old import may have stored it again."""
    found: dict[str, ObjectTarget] = {}
    for row in rows:
        meta = _as_dict(row[3])
        refs = [row[2]]
        if _SHA256.fullmatch(str(row[1] or "")):
            refs.append(CONTENT_PREFIX.format(project_id=project_id) + row[1])
        for ref in refs:
            for item in object_targets((row[0], row[1], ref, meta), project_id):
                found[item.ref] = item
    return [found[ref] for ref in sorted(found)]


async def _resolve_artifact(conn: Any, target: Target) -> Plan:
    rows = await conn.fetch(_ARTIFACTS_SQL, target.id, target.project_id)
    if not rows:
        raise TargetNotFound(
            f"no artifact {target.id!r} in project {target.project_id!r}"
        )
    ids = [str(r[0]) for r in rows]
    irs = [str(r[0]) for r in await conn.fetch(_IRS_SQL, ids)]
    nodes = sorted(
        str(r[0]) for r in await conn.fetch(_NODES_SQL, target.project_id, ids, irs)
    )
    files = _files(rows, target.project_id)
    documents = [i.removeprefix(RAG_ARTIFACT_PREFIX) for i in ids]
    values = {
        "project": target.project_id,
        "artifacts": ids,
        "documents": ids,
        "irs": irs,
        "mentions": [_mention(i) for i in documents],
        "object_keys": [f.key for f in files],
        "kept_files": [],
        **await _node_values(conn, nodes),
    }
    steps = (*LINKED_STEPS, *NODE_STEPS, *ARTIFACT_STEPS, ARTIFACT_ROW)
    return Plan(target, steps, values, objects=files, documents=ids)


async def _resolve_node(conn: Any, target: Target) -> Plan:
    rows = await conn.fetch(_ONE_NODE_SQL, target.project_id, target.id)
    if not rows:
        raise TargetNotFound(f"no node {target.id!r} in project {target.project_id!r}")
    values = {
        "project": target.project_id,
        "artifacts": [],
        "mentions": [_mention(target.id)],
        "shown_id": await conn.fetchval("SELECT knowledge_redacted_id($1)", target.id),
        **await _node_values(conn, [str(r[0]) for r in rows]),
    }
    documents = sorted({str(r[1]) for r in rows if r[1]})
    values["documents"] = documents
    return Plan(target, (*LINKED_STEPS, *NODE_STEPS), values, documents=documents)


async def _read(conn: Any, sql: str, values: dict[str, Any]) -> list[Any]:
    bound, args = bind(sql, values)
    return await conn.fetch(bound, *args)


async def _similar(conn: Any, values: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Per table, the rows with another spelling of the identifier."""
    found = {}
    for table, sql in _SIMILAR.items():
        (count, spellings), *_ = await _read(conn, sql, values)
        if count:
            found[table] = {"rows": int(count), "spellings": list(spellings)}
    return found


def _staged_of(row: Any, project_id: str) -> tuple[dict[str, ObjectTarget], bool]:
    """The staged uploads a document names, and whether it has its own copy."""
    targets = object_targets((*row[:3], _as_dict(row[3])), project_id)
    staged = {t.ref: t for t in targets if t.bucket}
    return staged, len(staged) < len(targets)


def _staged_files(rows: list[Any], values: dict[str, Any]) -> list[ObjectTarget]:
    """The staged uploads to delete. One whose document has no other copy is
    kept, with the reference to it, until the document is redacted."""
    going: dict[str, ObjectTarget] = {}
    kept: set[str] = set()
    for row in rows:
        staged, copied = _staged_of(row, values["project"])
        values["staged_files"] += staged
        if copied:
            going |= staged
        else:
            kept |= set(staged)
    values["kept_files"] = sorted(kept)
    return [going[ref] for ref in sorted(set(going) - kept)]


async def _resolve_person(conn: Any, target: Target) -> Plan:
    json_name = json.dumps(target.id, ensure_ascii=False)[1:-1]
    spelling = _spelling(json_name)
    values: dict[str, Any] = {
        "project": target.project_id,
        "person": target.id,
        "pattern": person_pattern(target.id),
        "json_name": json_name,
        "slug": _slug(target.id),
        "spelling": spelling,
        "spelled": rf"(?i)([A-Za-z0-9_.@-]*{spelling[4:]}[A-Za-z0-9_.@-]*)",
        "staged_files": [],
        "kept_files": [],
    }
    named = await _read(conn, _PERSON_NODES_SQL, values)
    values["named_nodes"] = [str(r[0]) for r in named]
    values["labels"] = sorted({str(r[1]) for r in named if str(r[1] or "").strip()})
    values["claim_labels"] = values["labels"]
    held = {str(r[0]) for r in await _read(conn, _NAMING_DOCUMENTS_SQL, values)}
    recording = {str(r[0]) for r in await _read(conn, _RECORDING_DOCUMENTS_SQL, values)}
    values["held"] = sorted(held)
    values["documents"] = sorted(held | recording)
    staged = await _read(conn, _STAGED_SQL, values)
    return Plan(
        target,
        PERSON_STEPS,
        values,
        objects=_staged_files(staged, values),
        documents=values["documents"],
        chunks_without_text=int(
            await conn.fetchval(_UNREAD_CHUNKS_SQL, target.project_id)
        ),
        replaced_nodes=[{"id": str(r[0]), "label": str(r[1])} for r in named],
    )


_RESOLVE = {
    "artifact": _resolve_artifact,
    "node": _resolve_node,
    "person": _resolve_person,
}


# ── what the writers ask ─────────────────────────────────────────────────────

#: What a person reads who brings an erased document back.
ERASED = (
    "knowledge redacted: this document was erased from the project on request and "
    "is not stored again; a project admin can tell you more"
)
HELD = (
    "knowledge redacted: {0} names a person who was erased from the project; what "
    "was derived from it is final"
)
_STATE_SQL = (
    "SELECT CASE WHEN status = 'redacted' THEN 'erased' "
    "WHEN coalesce(metadata, '{}'::jsonb) ? 'redacted' THEN 'held' ELSE '' END "
    "FROM knowledge_artifacts WHERE artifact_id = $1"
)
#: ``%s`` twice: the project and the bytes' SHA-256 (psycopg).
ERASED_BYTES_SQL = (
    "SELECT 1 FROM knowledge_artifacts WHERE project_id = %s AND status = 'redacted' "
    "AND knowledge_bytes_key(artifact_id, content_hash) = left(%s, 12) LIMIT 1"
)


_REFUSED_SQL = (
    "SELECT d.id FROM unnest($2::text[], $3::text[], $4::text[]) AS d(id, hash, scan) "
    "WHERE knowledge_document_erased($1, d.id, d.hash, nullif(d.scan, ''))"
)


async def refused_documents(
    pool: Any, project_id: str, documents: list[tuple[str, str, str]]
) -> set[str]:
    """The ids of the ``(id, content hash, scan id)`` that the project erased:
    the database will refuse their rows, so nothing else of them is stored."""
    ids, hashes, scans = (list(column) for column in zip(*documents, strict=True))
    async with pool.acquire() as conn:
        rows = await conn.fetch(_REFUSED_SQL, project_id, ids, hashes, scans)
    return {str(r[0]) for r in rows}


_HELD_SQL = (
    "SELECT d.id FROM unnest($2::text[], $3::text[]) AS d(id, hash) "
    "WHERE knowledge_artifact_held(d.id) OR EXISTS ("
    "SELECT 1 FROM knowledge_artifacts a WHERE a.project_id = $1 "
    "AND coalesce(a.metadata, '{}'::jsonb) ? 'redacted' "
    "AND (a.content_hash = nullif(d.hash, '') "
    "OR knowledge_bytes_key(a.artifact_id, a.content_hash) "
    "= knowledge_bytes_key(d.id, d.hash)))"
)


async def held_documents(
    pool: Any, project_id: str, documents: list[tuple[str, str, str]]
) -> set[str]:
    """The ids of the ``(id, content hash, scan id)`` whose bytes the project
    holds because they name an erased person: nothing derived of them comes
    in. The database knows a row by its document's id only."""
    ids, hashes, _scans = (list(column) for column in zip(*documents, strict=True))
    async with pool.acquire() as conn:
        rows = await conn.fetch(_HELD_SQL, project_id, ids, hashes)
    return {str(r[0]) for r in rows}


async def derivation_refusal(conn: Any, artifact_id: str) -> str:
    """Why nothing more is derived from the document, or ``""``."""
    state = await conn.fetchval(_STATE_SQL, artifact_id)
    return {"erased": ERASED, "held": HELD.format(artifact_id)}.get(state, "")


def discard_refused(
    client: Any,
    bucket: str,
    project_id: str,
    offered: list[dict[str, Any]],
    failed: list[dict[str, Any]],
) -> None:
    """Delete the files an ingest stored for documents that were then refused
    as erased (the row is written after the file)."""
    from umrs.shared.storage.s3_config import get_s3_config

    own = (bucket, get_s3_config().bucket)
    refused = {
        i["artifact_id"] for i in failed if "knowledge redacted" in str(i.get("error"))
    }
    for desc in offered:
        if desc.get("artifact_id") not in refused:
            continue
        row = (
            None,
            desc.get("content_hash"),
            desc.get("source_ref"),
            desc.get("metadata"),
        )
        for item in object_targets(row, project_id):
            held_in = item.bucket or bucket
            if held_in in own:
                client.delete_object(Bucket=held_in, Key=item.key)


__all__ = [
    "ERASED",
    "ERASED_BYTES_SQL",
    "KINDS",
    "MARKER",
    "NOT_REACHED",
    "REACHED",
    "BadIdentifier",
    "BundleShelf",
    "FileStore",
    "Outcome",
    "Plan",
    "PlanChanged",
    "Redactor",
    "StoreUnavailable",
    "StoredBundles",
    "Target",
    "TargetNotFound",
    "check_identifier",
    "derivation_refusal",
    "discard_refused",
    "held_documents",
    "person_pattern",
    "refused_documents",
]
