"""Route tests for the knowledge graph registry + proposals APIs (0069)."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import replace
from types import SimpleNamespace

from fake_pg_pool import FakeCursor, FakePool
from fastapi import FastAPI
from fastapi.testclient import TestClient
from umrs.api import knowledge_graphs as graphs_api
from umrs.api.knowledge_graphs import router as graphs_router
from umrs.api.knowledge_proposals import router as proposals_router
from umrs.knowledge.graph_registry import default_graph_id
from umrs.knowledge.ontology import DEFAULT_ONTOLOGY

_IDENTITY = {"caller_user_id": "alice", "caller_project_id": "proj-a"}


def _graph_row(**overrides):
    row = {
        "graph_id": "g-abc",
        "name": "experiment-history",
        "description": "History",
        "owner_id": "alice",
        "project_id": "proj-a",
        "kind": "research",
        "status": "active",
        "ontology_id": None,
        "ontology_version": None,
        "provenance": {},
        "created_at": None,
        "updated_at": None,
    }
    row.update(overrides)
    return row


def _proposal_row(**overrides):
    row = {
        "proposal_id": "gp-1",
        "target_graph_id": "g-abc",
        "reason": "gap",
        "missing_information": ["x"],
        "source_artifacts": [],
        "proposed_operations": [],
        "created_by": "agent",
        "session_id": "s-1",
        "status": "pending",
        "decided_by": "",
        "decided_at": None,
        "execution": None,
        "created_at": None,
        "updated_at": None,
    }
    row.update(overrides)
    return row


def _client(script, pool=None):
    app = FastAPI()
    app.include_router(graphs_router)
    app.include_router(proposals_router)
    pool = pool or FakePool(script)
    pool.conn.rollback = lambda: None
    app.state.umrs_db_pool = pool
    return TestClient(app), pool


_FALSE_VALIDITY_STRINGS = {"false", "0", "no", "invalid", "expired"}


def _json_text(value):
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "true" if value else "false"
    return json.dumps(value)


def _legacy_sql_valid(content, valid):
    """Model the pre-fix SQL text extraction, including its object blind spot."""
    value = content.get("valid")
    if value is not None:
        text = _json_text(value)
    else:
        validity = content.get("validity")
        nested = validity.get("valid") if isinstance(validity, dict) else validity
        text = _json_text(nested)
    return ((text or "true").strip().lower() not in _FALSE_VALIDITY_STRINGS) is valid


def _jsonb_type(value):
    if value is None:
        return None
    value = json.loads(value)
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, dict):
        return "object"
    if isinstance(value, list):
        return "array"
    if isinstance(value, str):
        return "string"
    return "number"


def _claim_validity_sql_result(content, valid):
    """Execute the generated predicate with SQLite's JSON1 representation."""
    connection = sqlite3.connect(":memory:")
    connection.create_function("jsonb_typeof", 1, _jsonb_type)
    connection.create_function(
        "btrim", 1, lambda value: value.strip() if value is not None else None
    )
    value_sql = graphs_api._claim_valid_value_sql()
    false_sql = graphs_api._claim_valid_false_sql()
    predicate = "NOT " if valid else ""
    statement = (
        "SELECT CASE WHEN " + predicate + "(" + false_sql + ") THEN 1 ELSE 0 END "
        "FROM (SELECT content, (" + value_sql + ") AS claim_validity "
        "FROM (SELECT :content AS content))"
    )
    statement = statement.replace("::jsonb", "")
    for index in range(5):
        statement = statement.replace("%s", f":false_{index}", 1)
    statement = statement.replace(
        "content ? 'validity'", "json_type(content, '$.validity') IS NOT NULL"
    )
    statement = statement.replace(
        "claim_validity ? 'valid'", "json_type(claim_validity, '$.valid') IS NOT NULL"
    )
    params = {"content": json.dumps(content)}
    params.update({f"false_{index}": value for index, value in enumerate(
        ("false", "0", "no", "invalid", "expired")
    )})
    try:
        return bool(connection.execute(statement, params).fetchone()[0])
    finally:
        connection.close()


def _legacy_sql_subject(content):
    subject = content.get("subject")
    if not isinstance(subject, dict) and _json_text(subject) == "subject-1":
        return True
    if _json_text(content.get("subject_id")) == "subject-1":
        return True
    if isinstance(subject, dict):
        return any(_json_text(subject.get(key)) == "subject-1" for key in ("id", "subject_id"))
    return _json_text(content.get("hypothesis_id")) == "subject-1"


def _canonical_sql_subject(content):
    subject = content.get("subject", content.get("subject_id", ""))
    if isinstance(subject, dict):
        value = subject.get("id") or subject.get("subject_id") or ""
    else:
        value = subject or content.get("hypothesis_id") or ""
    return str(value) == "subject-1"


def _claim_page_eligible(candidates, normalized, valid):
    canonical = "content ? 'subject'" in normalized
    subject_matches = _canonical_sql_subject if canonical else _legacy_sql_subject
    eligible = [row for row in candidates if subject_matches(row["content"])]
    if valid is None:
        return eligible
    corrected = "AS claim_validity" in normalized
    validity = _claim_validity_sql_result if corrected else _legacy_sql_valid
    return [row for row in eligible if validity(row["content"], valid)]


class _ClaimPageCursor(FakeCursor):
    """Model the SQL predicates and page position, not the route's Python filter."""

    def __init__(self, conn, candidates, valid=None):
        super().__init__(conn)
        self._candidates = candidates
        self._valid = valid

    def execute(self, sql, params=None):
        super().execute(sql, params)
        normalized = " ".join(str(sql).split())
        if "FROM knowledge_nodes" not in normalized:
            return
        eligible = _claim_page_eligible(self._candidates, normalized, self._valid)
        limit, offset = params[-2:]
        self._current = [
            {**row, "total": len(eligible)} for row in eligible[offset : offset + limit]
        ]


class _ClaimPagePool(FakePool):
    def __init__(self, candidates, valid=None):
        super().__init__([_graph_row(), None, None])
        self.conn.cursor = lambda **_: _ClaimPageCursor(self.conn, candidates, valid)


def _schema_get(client):
    return client.get(
        "/umrs/knowledge/graphs/g-abc/schema",
        params=_IDENTITY,
        headers={"X-Project-ID": "proj-a"},
    )


def _assert_schema_summary_response(response, summary):
    payload = response.json()
    schema = payload["schema"]
    assert (response.status_code, response.headers["etag"]) == (200, '"17"'), response.text
    assert payload["graph_version"] == 17
    assert {
        key: schema[key]
        for key in (
            "counts", "class_counts", "relation_counts", "tiers", "attributes",
            "time_bases", "missing_required", "gap_count", "mode", "truncated",
        )
    } == {
        "counts": {"nodes": 3, "edges": 2},
        "class_counts": summary["class_counts"],
        "relation_counts": summary["relation_counts"],
        "tiers": {"nodes": summary["node_tiers"], "edges": summary["edge_tiers"]},
        "attributes": summary["attribute_counts"],
        "time_bases": summary["time_bases"],
        "missing_required": 1,
        "gap_count": 2,
        "mode": "enforce",
        "truncated": False,
    }
    assert schema["classes"]["concept"]["count"] == 2
    assert schema["classes"]["concept"]["tiers"] == {"established": 2}
    assert schema["relations"]["cites"]["count"] == 2
    assert schema["relations"]["cites"]["tiers"] == {"established": 2}


def _assert_schema_summary_sql(pool):
    sql, params = next(
        (sql, params) for sql, params in pool.record if "WITH node_scope" in sql
    )
    assert all(
        term in sql
        for term in (
            "knowledge_nodes", "knowledge_edges", "knowledge_vocab_gaps",
            "graph_id = %s OR (%s AND graph_id = '' AND project_id = %s)",
            "LIMIT %s",
        )
    )
    assert params[-1] == "g-abc"


def _assert_capped_schema_response(response, oversized):
    schema = response.json()["schema"]
    encoded = json.dumps(schema, ensure_ascii=False, separators=(",", ":")).encode()
    assert (response.status_code, response.headers["etag"]) == (200, '"4"'), response.text
    assert len(encoded) <= 2048
    assert schema["truncated"] is True
    assert len(schema["classes"]) < len(oversized.entity_types)
    assert (schema["missing_required"], schema["gap_count"]) == (0, 0)


def _assert_foreign_schema_is_unknown():
    foreign, _ = _client([_graph_row(project_id="proj-b", owner_id="bob")])
    unknown, _ = _client([None])
    foreign_response = _schema_get(foreign)
    unknown_response = _schema_get(unknown)
    assert foreign_response.status_code == unknown_response.status_code == 404
    assert foreign_response.json() == unknown_response.json()
    assert foreign_response.headers["x-platform-error-code"] == "knowledgegraphs.not_found"


class TestGraphRegistryApi:
    def test_create_graph_201(self):
        client, pool = _client([None, _graph_row()])
        resp = client.post(
            "/umrs/knowledge/graphs",
            json={
                "name": "experiment-history",
                "description": "History",
                "project_id": "proj-a",
                "kind": "research",
            },
            params=_IDENTITY,
        )
        assert resp.status_code == 201, resp.text
        body = resp.json()
        assert body["name"] == "experiment-history"
        assert body["owner_id"] == "alice"
        assert "INSERT INTO knowledge_graphs" in pool.record[0][0]

    def test_list_with_project_materializes_default_graph(self):
        default_id = default_graph_id("proj-a")
        client, pool = _client(
            [
                None,
                _graph_row(graph_id=default_id, name="proj-a"),
                [_graph_row(graph_id=default_id, name="proj-a")],
            ]
        )
        resp = client.get("/umrs/knowledge/graphs", params={"project_id": "proj-a"})
        assert resp.status_code == 200, resp.text
        assert resp.json()["graphs"][0]["graph_id"] == default_id
        assert "ON CONFLICT (graph_id) DO NOTHING" in pool.record[0][0]

    def test_get_unknown_graph_404(self):
        client, _ = _client([None, None])
        resp = client.get("/umrs/knowledge/graphs/g-nope")
        assert resp.status_code == 404

    def test_patch_archive_is_soft_delete(self):
        client, pool = _client(
            [
                _graph_row(),  # get_graph existence check
                None,  # set_status update
                _graph_row(status="archived"),  # set_status re-read
                _graph_row(status="archived"),  # update_graph (no fields) re-read
            ]
        )
        resp = client.patch("/umrs/knowledge/graphs/g-abc", json={"status": "archived"})
        assert resp.status_code == 200, resp.text
        assert resp.json()["status"] == "archived"
        assert "UPDATE knowledge_graphs SET status" in pool.record[1][0]

    def test_patch_invalid_status_400(self):
        client, _ = _client([_graph_row()])
        resp = client.patch("/umrs/knowledge/graphs/g-abc", json={"status": "deleted"})
        assert resp.status_code == 400


class TestGraphContentApi:
    def _node_row(self, **overrides):
        row = {
            "node_id": "n1",
            "project_id": "proj-a",
            "label": "hypothesis-1",
            "node_type": "hypothesis",
            "graph_id": "g-abc",
            "created_at": None,
        }
        row.update(overrides)
        return row

    def _edge_row(self, **overrides):
        row = {
            "edge_id": "e1",
            "source_id": "n1",
            "target_id": "n2",
            "relation_type": "supports",
            "graph_id": "g-abc",
            "created_at": None,
        }
        row.update(overrides)
        return row

    def test_content_200_webview_shape(self):
        script = [
            _graph_row(),
            [
                self._node_row(),
                self._node_row(node_id="n2", label="finding-1", node_type="finding"),
            ],
            [self._edge_row()],
        ]
        client, _ = _client(script)
        resp = client.get("/umrs/knowledge/graphs/g-abc/content")
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["graph_id"] == "g-abc"
        assert body["name"] == "experiment-history"
        assert body["truncated"] is False
        assert [n["id"] for n in body["nodes"]] == ["n1", "n2"]
        assert body["nodes"][0]["type"] == "hypothesis"
        assert body["nodes"][0]["name"] == "hypothesis-1"
        assert body["edges"] == [
            {
                "from": "n1",
                "to": "n2",
                "label": "supports",
                "type": "supports",
                "graph_id": "g-abc",
                "created_at": None,
            }
        ]

    def _governed_claim_rows(self):
        return [
            {
                "node_id": "n-finding",
                "project_id": "proj-a",
                "label": "A governed finding",
                "node_type": "concept",
                "status": "established",
                "confidence": 0.9,
                "graph_id": "g-abc",
                "content": {
                    "kind": "finding",
                    "claim_id": "claim-finding",
                    "subject": "subject-1",
                    "status": "established",
                    "valid": True,
                    "validity": "supported",
                    "evidence": ["artifact-1"],
                    "reason": "reviewed",
                    "statement": "The finding is supported",
                },
            },
            {
                "node_id": "n-hypothesis",
                "project_id": "proj-a",
                "label": "A governed hypothesis",
                "node_type": "concept",
                "status": "proposed",
                "confidence": 0.4,
                "graph_id": "g-abc",
                "content": {
                    "kind": "hypothesis",
                    "subject": "subject-2",
                    "valid": False,
                    "statement": "The hypothesis remains open",
                },
            },
            {
                "node_id": "n-string-validity",
                "project_id": "proj-a",
                "label": "A string-valued finding",
                "node_type": "concept",
                "status": "proposed",
                "graph_id": "g-abc",
                "content": {
                    "kind": "finding",
                    "valid": "false",
                    "validity": "invalid",
                    "statement": "A serialized false value",
                },
            },
        ]

    def _assert_schema_route(self):
        schema_client, _ = _client([None, _graph_row(), {"graph_version": 0}])
        schema_resp = schema_client.get(
            "/umrs/knowledge/graphs/experiment-history/schema",
            params=_IDENTITY,
            headers={"X-Project-ID": "proj-a"},
        )
        assert schema_resp.status_code == 200, schema_resp.text
        schema = schema_resp.json()
        assert isinstance(schema["ontology"], dict)
        assert isinstance(schema["schema"]["classes"], dict)
        assert isinstance(schema["schema"]["relations"], dict)
        assert "concept" in schema["schema"]["classes"]
        assert "cites" in schema["schema"]["relations"]

    def _assert_filtered_claims(self, rows):
        claims_client, claims_pool = _client([_graph_row(), None, None, rows])
        claims_resp = claims_client.get(
            "/umrs/knowledge/graphs/g-abc/claims",
            params={
                **_IDENTITY,
                "subject": "subject-1",
                "status": "established",
                "kind": "finding",
                "valid": "true",
                "limit": 1,
            },
            headers={"X-Project-ID": "proj-a"},
        )
        assert claims_resp.status_code == 200, claims_resp.text
        claims = claims_resp.json()["claims"]
        assert len(claims) == 1
        assert claims[0] == {
            "claim_id": "claim-finding",
            "status": "established",
            "kind": "finding",
            "valid": True,
            "validity": "supported",
            "evidence": ["artifact-1"],
            "reason": "reviewed",
            "statement": "The finding is supported",
            "subject": "subject-1",
            "node_id": "n-finding",
            "project_id": "proj-a",
            "graph_id": "g-abc",
        }
        self._assert_claim_filter_sql(claims_pool)

    @staticmethod
    def _claim_query(pool):
        return next(
            (sql, params)
            for sql, params in pool.record
            if "FROM knowledge_nodes" in sql
        )

    @staticmethod
    def _assert_claim_pyformat(claim_sql, claim_params):
        # psycopg2 uses pyformat: escaped LIKE wildcards must survive parameter parsing.
        rendered_sql = claim_sql % tuple(claim_params)
        assert "label LIKE 'finding:%'" in rendered_sql
        assert "label LIKE 'hypothesis:%'" in rendered_sql

    def _assert_claim_filter_sql(self, claims_pool):
        claim_sql, claim_params = self._claim_query(claims_pool)
        self._assert_claim_pyformat(claim_sql, claim_params)
        assert "LIMIT %s" in claim_sql
        assert claim_params[-2:] == (1, 0)
        assert "subject-1" in claim_params
        assert "established" in claim_params
        assert "finding" in claim_params
        assert "content->>'valid'" in claim_sql
        assert "content->>'validity'" in claim_sql

    def _assert_default_claims_and_bounds(self, rows):
        default_client, default_pool = _client([_graph_row(), None, None, rows])
        default_resp = default_client.get(
            "/umrs/knowledge/graphs/g-abc/claims", params=_IDENTITY
        )
        assert default_resp.status_code == 200, default_resp.text
        assert default_resp.json()["claims"][1]["valid"] is False
        assert default_resp.json()["claims"][2]["valid"] is False
        default_sql, default_params = self._claim_query(default_pool)
        assert default_params[-2:] == (100, 0)
        assert "LIMIT %s" in default_sql
        assert default_client.get(
            "/umrs/knowledge/graphs/g-abc/claims", params={**_IDENTITY, "limit": 0}
        ).status_code == 422
        assert default_client.get(
            "/umrs/knowledge/graphs/g-abc/claims", params={**_IDENTITY, "limit": 1001}
        ).status_code == 422

    def _assert_claim_access_denied(self):
        denied_client, _ = _client([_graph_row(project_id="proj-b", owner_id="bob")])
        for suffix in ("schema", "claims"):
            denied = denied_client.get(
                f"/umrs/knowledge/graphs/g-abc/{suffix}",
                params=_IDENTITY,
                headers={"X-Project-ID": "proj-a"},
            )
            assert denied.status_code == 404
            assert denied.headers["x-platform-error-code"] == "knowledgegraphs.not_found"
        unknown_client, _ = _client([None])
        unknown = unknown_client.get(
            "/umrs/knowledge/graphs/does-not-exist/claims",
            params=_IDENTITY,
            headers={"X-Project-ID": "proj-a"},
        )
        assert unknown.status_code == 404
        assert unknown.headers["x-platform-error-code"] == "knowledgegraphs.not_found"

    def _assert_established_review_evidence(self):
        rows = self._governed_claim_rows()
        content = rows[0]["content"]
        content.pop("evidence")
        content["review"] = {"evidence_refs": ["artifact-review"]}
        client, _ = _client([_graph_row(), None, None, rows])
        resp = client.get(
            "/umrs/knowledge/graphs/g-abc/claims",
            params={**_IDENTITY, "subject": "subject-1"},
        )
        assert resp.status_code == 200, resp.text
        assert resp.json()["claims"][0]["evidence"] == ["artifact-review"]

    @staticmethod
    def _durable_claim_kinds(store):
        kinds = {}
        for edge in store.edges.values():
            if (
                edge.content.get("project_id") != "proj-a"
                or edge.content.get("kind") == "evidence_ref"
            ):
                continue
            kinds[edge.source_id] = "finding"
            kinds[edge.target_id] = "hypothesis"
        for node in store.nodes.values():
            if node.node_type == "entity" and {
                "hypothesis_id",
                "workflow_run_id",
                "durable_job_id",
                "simulated",
            }.issubset(node.content):
                kinds[node.node_id] = "finding"
        return kinds

    @staticmethod
    def _durable_claim_rows():
        from umrs.knowledge.adapters import UMRSKnowledgeGraphAdapter
        from umrs.knowledge.canonical_graph_view import CanonicalGraphView
        from umrs.knowledge.project import ResearchProject

        class Store:
            def __init__(self):
                self.nodes = {}
                self.edges = {}

            async def upsert_node(self, node):
                self.nodes[node.node_id] = node

            async def upsert_edge(self, edge):
                self.edges[edge.edge_id] = edge

        store = Store()
        graph = CanonicalGraphView(store=store, project_id="proj-a", graph_id="g-abc")
        project = ResearchProject(project_id="proj-a")
        project._umrs_knowledge_graph = UMRSKnowledgeGraphAdapter(graph=graph)
        finding = SimpleNamespace(
            finding_id="durable-finding",
            statement="A durable finding",
            hypothesis_id="durable-hypothesis",
            confidence=0.8,
            workflow_run_id="run-1",
            durable_job_id="job-1",
            simulated=False,
            evidence_refs=[],
        )
        unlinked = SimpleNamespace(
            finding_id="unlinked-finding",
            statement="An unlinked durable finding",
            hypothesis_id="",
            confidence=0.6,
            workflow_run_id="run-2",
            durable_job_id="job-2",
            simulated=False,
            evidence_refs=[],
        )
        project._register_finding_graph_edges(finding, supporting=True)
        project._register_finding_graph_edges(unlinked, supporting=False)
        project._register_finding_evidence_edge(
            graph, "durable-finding", 0.8, SimpleNamespace(artifact_id="evidence-artifact")
        )
        # FakePool emulates the derived column from the captured durable edges.
        kinds = TestGraphContentApi._durable_claim_kinds(store)
        return [dict(node.__dict__, claim_kind=kinds.get(node.node_id)) for node in store.nodes.values()]

    def _assert_durable_claims(self):
        rows = self._durable_claim_rows()
        client, pool = _client(
            [
                _graph_row(), None, None, rows,
                _graph_row(), None, None, rows,
                _graph_row(), None, None, rows,
            ]
        )
        response = client.get("/umrs/knowledge/graphs/g-abc/claims", params=_IDENTITY)
        self._assert_durable_claim_payloads(response)
        self._assert_durable_claim_sql_and_filters(client, pool)

    @staticmethod
    def _assert_durable_claim_payloads(response):
        assert response.status_code == 200, response.text
        claims = {claim["claim_id"]: claim for claim in response.json()["claims"]}
        assert set(claims) == {"durable-finding", "durable-hypothesis", "unlinked-finding"}
        assert (
            claims["durable-finding"]["statement"],
            claims["durable-finding"]["kind"],
            claims["durable-finding"]["subject"],
        ) == ("A durable finding", "finding", "durable-hypothesis")
        assert claims["durable-hypothesis"]["statement"] == "durable-hypothesis"
        assert claims["durable-hypothesis"]["kind"] == "hypothesis"
        assert claims["unlinked-finding"]["statement"] == "An unlinked durable finding"

    def _assert_durable_claim_sql_and_filters(self, client, pool):
        sql, _ = self._claim_query(pool)
        assert "node_type = 'entity'" in sql
        assert "knowledge_edges" in sql
        assert "e.graph_id = knowledge_nodes.graph_id" in sql
        hypotheses = client.get(
            "/umrs/knowledge/graphs/g-abc/claims", params={**_IDENTITY, "kind": "hypothesis"}
        )
        assert [claim["claim_id"] for claim in hypotheses.json()["claims"]] == [
            "durable-hypothesis"
        ]
        subject = client.get(
            "/umrs/knowledge/graphs/g-abc/claims",
            params={**_IDENTITY, "subject": "durable-hypothesis"},
        )
        assert [claim["claim_id"] for claim in subject.json()["claims"]] == [
            "durable-finding"
        ]

    def test_graph_schema_and_claims_routes(self):
        self._assert_schema_route()
        rows = self._governed_claim_rows()
        self._assert_filtered_claims(rows)
        self._assert_default_claims_and_bounds(rows)
        self._assert_established_review_evidence()
        self._assert_durable_claims()
        self._assert_claim_access_denied()

    def test_claim_reads_use_a_bounded_read_only_transaction(self, monkeypatch):
        client, pool = _client([_graph_row(), None, None, self._governed_claim_rows()])
        returned = []
        rolled_back = []
        monkeypatch.setattr(pool, "putconn", lambda conn: returned.append(conn))
        monkeypatch.setattr(pool.conn, "rollback", lambda: rolled_back.append(True))

        response = client.get("/umrs/knowledge/graphs/g-abc/claims", params=_IDENTITY)

        assert response.status_code == 200, response.text
        assert pool.record[1:3] == [
            ("SET TRANSACTION READ ONLY", None),
            ("SET LOCAL statement_timeout = %s", (1500,)),
        ]
        assert "FROM knowledge_nodes" in pool.record[3][0]
        assert rolled_back == [True]
        assert returned == [pool.conn, pool.conn]

    @staticmethod
    def _claim_page_response(candidates, offset, valid=None):
        client, pool = _client([], _ClaimPagePool(candidates, valid=valid))
        response = client.get(
            "/umrs/knowledge/graphs/g-abc/claims",
            params={
                **_IDENTITY,
                "subject": "subject-1",
                "limit": 2,
                "offset": offset,
                **({"valid": str(valid).lower()} if valid is not None else {}),
            },
        )
        assert response.status_code == 200, response.text
        claim_queries = [
            (sql, params) for sql, params in pool.record if "FROM knowledge_nodes" in sql
        ]
        assert len(claim_queries) == 1
        claim_sql, claim_params = claim_queries[0]
        assert "project_id = %s" in claim_sql
        assert "COUNT(*) OVER () AS total" in claim_sql
        assert claim_params[-2:] == (2, offset)
        return response.json(), claim_sql

    @staticmethod
    def _assert_claim_page(body, offset, shown, more, next_cursor, claim_ids):
        assert body["graph_id"] == "g-abc"
        assert body["offset"] == offset
        assert body["limit"] == 2
        assert body["shown"] == shown
        assert body["more"] is more
        assert body["next_cursor"] == next_cursor
        assert [claim["claim_id"] for claim in body["claims"]] == claim_ids

    def _assert_claim_pages(self, pages):
        for body, offset, shown, more, next_cursor, claim_ids in pages:
            self._assert_claim_page(body, offset, shown, more, next_cursor, claim_ids)

    @staticmethod
    def _assert_claim_page_sql(claim_sql):
        filtered_end = claim_sql.index(") AS claims ORDER BY")
        outer_from = claim_sql.index("FROM (SELECT")
        assert "content ? 'subject'" in claim_sql
        assert "content->'subject'->>'id'" in claim_sql
        assert claim_sql.index(" WHERE ") < filtered_end
        assert claim_sql.index("COUNT(*) OVER () AS total") < outer_from
        assert outer_from < filtered_end
        assert claim_sql.index("LIMIT %s OFFSET %s") > filtered_end

    def test_claim_pages_report_offset_and_more(self):
        rows = self._governed_claim_rows()
        claims = [
            {
                **rows[0],
                "node_id": f"n-{index}",
                "content": {**rows[0]["content"], "claim_id": f"claim-{index}"},
            }
            for index in range(5)
        ]
        hidden = {
            **claims[0],
            "node_id": "n-hidden",
            "content": {
                **claims[0]["content"],
                "claim_id": "hidden",
                "subject": {"id": "other"},
                "subject_id": "subject-1",
            },
        }
        candidates = [claims[0], hidden, *claims[1:]]
        visible = [row for row in candidates if row["content"]["subject"] == "subject-1"]
        first, claim_sql = self._claim_page_response(candidates, 0)
        middle, _ = self._claim_page_response(candidates, 2)
        final, _ = self._claim_page_response(candidates, 4)
        beyond, _ = self._claim_page_response(candidates, 5)
        exact_full, _ = self._claim_page_response(visible[:2], 0)

        self._assert_claim_pages(
            (
                (first, 0, 2, True, "2", ["claim-0", "claim-1"]),
                (middle, 2, 2, True, "4", ["claim-2", "claim-3"]),
                (final, 4, 1, False, None, ["claim-4"]),
                (beyond, 5, 0, False, None, []),
                (exact_full, 0, 2, False, None, ["claim-0", "claim-1"]),
            )
        )
        self._assert_claim_page_sql(claim_sql)

        invalid_client, _ = _client([])
        invalid = invalid_client.get(
            "/umrs/knowledge/graphs/g-abc/claims",
            params={**_IDENTITY, "offset": -1},
        )
        assert invalid.status_code == 422

    def test_claim_pages_filter_nested_validity_before_counting(self):
        rows = self._governed_claim_rows()
        hidden = {
            **rows[0],
            "node_id": "n-invalid",
            "content": {
                **rows[0]["content"],
                "claim_id": "invalid",
                "valid": {"valid": False},
            },
        }
        visible = {
            **rows[0],
            "node_id": "n-valid",
            "content": {**rows[0]["content"], "claim_id": "valid"},
        }

        body, claim_sql = self._claim_page_response([hidden, visible], 0, valid=True)

        assert body["shown"] == 1
        assert [claim["claim_id"] for claim in body["claims"]] == ["valid"]
        assert body["more"] is False
        assert body["next_cursor"] is None
        assert "claim_validity->'valid'" in claim_sql

    def test_agent_schema_summary_and_etag(self):
        summary = {
            "node_count": 3,
            "edge_count": 2,
            "class_counts": {"concept": 2, "entity": 1},
            "relation_counts": {"cites": 2},
            "class_tiers": {"concept": {"established": 2}, "entity": {"proposed": 1}},
            "relation_tiers": {"cites": {"established": 2}},
            "node_tiers": {"established": 2, "proposed": 1},
            "edge_tiers": {"established": 2},
            "attribute_counts": {"r4:confidence": 3},
            "time_bases": {"created_at": 3, "updated_at": 2},
            "missing_required": 1,
            "gap_count": 2,
            "mode": "enforce",
            "graph_version": 17,
        }
        client, pool = _client([_graph_row(), summary])
        _assert_schema_summary_response(_schema_get(client), summary)
        _assert_schema_summary_sql(pool)

    def test_agent_schema_aggregate_truncation_is_explicit(self, monkeypatch):
        ontology = replace(
            DEFAULT_ONTOLOGY,
            entity_types=frozenset({"concept"}),
            relation_types=frozenset(),
            descriptions=(),
            aliases=(),
            class_buckets=(),
            relation_signatures=(),
            abstract_types=frozenset(),
        )
        monkeypatch.setattr(
            "umrs.knowledge.ontology.ontology_for_graph", lambda *_args, **_kwargs: ontology
        )
        summary = {
            "graph_version": 3,
            "class_counts": {f"class-{i}": 1 for i in range(33)},
            "class_tiers": {"concept": {f"tier-{i}": 1 for i in range(33)}},
        }
        client, _ = _client([_graph_row(), summary])
        schema = _schema_get(client).json()["schema"]
        assert schema["truncated"] is True
        assert len(schema["class_counts"]) == 32
        assert len(schema["classes"]["concept"]["tiers"]) == 32

    def test_agent_schema_read_failure_is_unavailable(self):
        client, _ = _client([_graph_row(), None])
        response = _schema_get(client)
        assert response.status_code == 503
        assert response.headers["x-platform-error-code"] == "knowledgegraphs.unavailable"
        assert response.json() == {"detail": "Knowledge store unavailable"}
        assert "etag" not in response.headers

    def test_agent_schema_vocabulary_is_capped_and_foreign_graph_is_unknown(
        self, monkeypatch
    ):
        oversized = replace(
            DEFAULT_ONTOLOGY,
            entity_types=frozenset(f"r4:Class{i:03d}" for i in range(100)),
            relation_types=frozenset(f"r4:relation{i:03d}" for i in range(100)),
        )
        monkeypatch.setattr(
            "umrs.knowledge.ontology.ontology_for_graph", lambda *_args, **_kwargs: oversized
        )
        client, _ = _client([_graph_row(), {"graph_version": 4}])
        _assert_capped_schema_response(_schema_get(client), oversized)
        _assert_foreign_schema_is_unknown()

    def test_content_default_graph_legacy_fallback(self):
        default_id = default_graph_id("proj-a")
        script = [
            _graph_row(graph_id=default_id),
            [self._node_row(graph_id="")],
            [],
        ]
        client, pool = _client(script)
        resp = client.get(f"/umrs/knowledge/graphs/{default_id}/content")
        assert resp.status_code == 200, resp.text
        node_sql, node_params = pool.record[1]
        assert "graph_id = '' AND project_id = %s" in node_sql
        assert node_params[1] is True
        assert node_params[2] == "proj-a"

    def test_content_non_default_no_legacy_fallback(self):
        client, pool = _client(
            [
                _graph_row(graph_id="g-custom"),
                [],
                [],
            ]
        )
        resp = client.get("/umrs/knowledge/graphs/g-custom/content")
        assert resp.status_code == 200, resp.text
        _, node_params = pool.record[1]
        assert node_params[1] is False
        assert resp.json()["nodes"] == []

    def test_content_unknown_graph_404(self):
        client, _ = _client([None, None])
        resp = client.get("/umrs/knowledge/graphs/g-nope/content")
        assert resp.status_code == 404

    def test_content_resolves_by_name(self):
        script = [
            None,
            _graph_row(),
            [self._node_row()],
            [],
        ]
        client, _ = _client(script)
        resp = client.get("/umrs/knowledge/graphs/experiment-history/content")
        assert resp.status_code == 200, resp.text
        assert resp.json()["graph_id"] == "g-abc"


class TestProposalApi:
    def test_create_proposal_requires_existing_graph(self):
        client, _ = _client([None, None])
        resp = client.post(
            "/umrs/knowledge/graphs/g-nope/proposals", json={"reason": "gap"}, params=_IDENTITY
        )
        assert resp.status_code == 404

    def test_create_then_approve_flow(self):
        client, pool = _client(
            [
                _graph_row(),  # _require_graph
                None,  # create insert
                _proposal_row(),  # create re-read
                _proposal_row(),  # decision: get_proposal
                _graph_row(),  # decision: the target graph (read + write access)
                None,  # decision: update
                _proposal_row(status="approved", decided_by="bob"),
            ]
        )
        created = client.post(
            "/umrs/knowledge/graphs/g-abc/proposals",
            json={
                "reason": "missing experiment X",
                "missing_information": ["No experiment X data"],
                "source_artifacts": ["exp-x.json"],
                "proposed_operations": [{"op": "knowledge_ingest"}],
                "session_id": "s-1",
            },
            params=_IDENTITY,
        )
        assert created.status_code == 201, created.text
        proposal_id = created.json()["proposal_id"]
        assert created.json()["status"] == "pending"

        decided = client.post(
            f"/umrs/knowledge/proposals/{proposal_id}/decision",
            json={"approved": True},
            params={"caller_user_id": "bob", "caller_project_id": "proj-a"},
        )
        assert decided.status_code == 200, decided.text
        body = decided.json()
        assert body["status"] == "approved"
        assert body["decided_by"] == "bob"
        assert "AND status = 'pending'" in pool.record[5][0]

    def test_double_decision_409(self):
        client, _ = _client([_proposal_row(status="approved"), _graph_row()])
        resp = client.post(
            "/umrs/knowledge/proposals/gp-1/decision", json={"approved": False}, params=_IDENTITY
        )
        assert resp.status_code == 409
        assert resp.json()["detail"]["error"] == "proposal_already_decided"

    def test_decline_persisted(self):
        client, _ = _client(
            [
                _proposal_row(),
                _graph_row(),
                None,
                _proposal_row(status="declined", decided_by="bob"),
            ]
        )
        resp = client.post(
            "/umrs/knowledge/proposals/gp-1/decision", json={"approved": False}, params=_IDENTITY
        )
        assert resp.status_code == 200
        assert resp.json()["status"] == "declined"


class TestOntologyTraversalBlock:
    def test_graph_detail_carries_resolved_default_ontology(self):
        """B-part-2 (ADR-049): traversal detail exposes the resolved ontology."""
        graph = _graph_row()
        client, _ = _client([graph])
        resp = client.get("/umrs/knowledge/graphs/g-abc")
        assert resp.status_code == 200, resp.text
        block = resp.json()["ontology"]
        assert block["graph_id"] == "g-abc"
        assert block["ontology"]["ontology_id"] == "r4-default"
        assert "transitive_relations" in block["ontology"]

    def test_graph_detail_carries_inline_registered_custom_ontology(self):
        """Inline provenance graphs resolve to their custom ontology."""
        from umrs.knowledge.ontology import Ontology

        custom = Ontology(
            ontology_id="lab-x",
            version="2",
            entity_types=frozenset({"concept"}),
            relation_types=frozenset({"supports"}),
        )
        graph = _graph_row(
            ontology_id="lab-x",
            ontology_version="2",
            provenance={"ontology": custom.to_dict()},
        )
        client, _ = _client([graph])
        resp = client.get("/umrs/knowledge/graphs/g-abc")
        assert resp.status_code == 200, resp.text
        block = resp.json()["ontology"]
        assert block["ontology"]["ontology_id"] == "lab-x"

    def test_graph_detail_unknown_reference_named_not_smudged(self):
        graph = _graph_row(ontology_id="ghost-o", ontology_version="1")
        client, _ = _client([graph])
        resp = client.get("/umrs/knowledge/graphs/g-abc")
        assert resp.status_code == 200, resp.text
        block = resp.json()["ontology"]
        assert "ontology_error" in block


class TestProposalAccess:
    """KG-05 (2026-10-09): agents propose, people decide (ADR-084 D-3), and a
    proposal answers only to a caller who may read its graph (ADR-080). Before,
    an agent could approve its own proposal and then pass the mutation guard,
    and any caller could read or decide any project's proposals."""

    _CAROL = {"caller_user_id": "carol", "caller_project_id": "proj-c"}

    def test_an_agent_cannot_decide(self):
        client, pool = _client([_proposal_row(), _graph_row()])
        resp = client.post(
            "/umrs/knowledge/proposals/gp-1/decision",
            json={"approved": True},
            params=_IDENTITY,
            headers={"x-r4-actor": "agent"},
        )
        assert resp.status_code == 403
        assert resp.headers["x-platform-error-code"] == "proposals.forbidden"
        assert pool.record == []  # refused before anything is read

    def test_another_projects_proposal_is_not_found(self):
        for method, path in [
            ("get", "/umrs/knowledge/proposals/gp-1"),
            ("post", "/umrs/knowledge/proposals/gp-1/decision"),
        ]:
            client, _ = _client([_proposal_row(), _graph_row()])
            kwargs = {"json": {"approved": True}} if method == "post" else {}
            resp = getattr(client, method)(path, params=self._CAROL, **kwargs)
            assert resp.status_code == 404, (path, resp.text)

    def test_another_projects_proposal_list_is_not_found(self):
        client, _ = _client([_graph_row()])
        resp = client.get("/umrs/knowledge/graphs/g-abc/proposals", params=self._CAROL)
        assert resp.status_code == 404

    def test_deciding_needs_write_access(self):
        """A system graph is readable by everyone, writable by admins only."""
        system = _graph_row(kind="system", project_id=None, owner_id="")
        client, _ = _client([_proposal_row(), system])
        resp = client.post(
            "/umrs/knowledge/proposals/gp-1/decision", json={"approved": True}, params=_IDENTITY
        )
        assert resp.status_code == 403
        assert resp.headers["x-platform-error-code"] == "proposals.forbidden"

    def test_a_proposal_named_by_graph_name_targets_the_graph_id(self):
        """The resolved row was thrown away: a name went into the FK column (500)."""
        client, pool = _client([None, [_graph_row()], None, _proposal_row()])
        resp = client.post(
            "/umrs/knowledge/graphs/experiment-history/proposals",
            json={"reason": "gap"},
            params=_IDENTITY,
        )
        assert resp.status_code == 201, resp.text
        insert = next(p for sql, p in pool.record if "INSERT INTO knowledge_graph_proposals" in sql)
        assert "g-abc" in insert and "experiment-history" not in insert


class TestGraphCreateProject:
    def test_a_graph_created_without_a_project_is_stored_in_the_callers(self):
        """The write check admitted the caller's project but NULL was stored, so
        no non-admin (its creator included) could ever update, archive or decide
        on the graph (review, 2026-10-09)."""
        client, pool = _client([None, _graph_row()])
        resp = client.post(
            "/umrs/knowledge/graphs",
            json={"name": "mygraph", "kind": "research"},
            params=_IDENTITY,
        )
        assert resp.status_code in (200, 201), resp.text
        insert = next(p for sql, p in pool.record if "INSERT INTO knowledge_graphs" in sql)
        assert "proj-a" in insert
