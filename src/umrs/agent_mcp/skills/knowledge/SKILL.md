---
name: umrs-knowledge
description: Query UMRS knowledge and prepare governed knowledge/RAG ingestion.
---

# Knowledge and RAG

## Read first

- `knowledge_graph_list` discovers relevant graphs; inspect one with
  `knowledge_graph_get` or bounded `knowledge_graph_content`.
- `knowledge_query` searches the project knowledge lanes. Honor graph include
  and exclude filters literally and report graph provenance.
- `rag_list_documents` and `rag_get_document` inspect the RAG corpus;
  `rag_query` answers with an adaptive retrieval policy chosen by UMRS.
- `skill_list` and `skill_get` read reviewed server-registered procedures.

## Extend knowledge safely

Agents propose; people decide. Use `knowledge_propose` to stage a graph
extension with a reason, missing information, sources, and proposed
operations. Show the proposal to the user and stop. Do not call any approval
endpoint on the user's behalf.

After a person approves the proposal outside this MCP adapter, call
`knowledge_ingest` with the approved `proposal_id` and source specifications.
Remote fetch and execution happen in the durable, egress-controlled UMRS
job—not in the MCP process. Track it with `job_status` / `job_events`, then
confirm the result through `knowledge_query` or `rag_list_documents`.

Model-selected local-file RAG upload is deliberately not exposed. Workflow
ZIP upload has its own constrained adapter; no other local path should be
read or uploaded by implication.
