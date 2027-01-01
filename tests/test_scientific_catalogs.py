"""D-39 pins: Scientific Catalog registry (Phase 1, wave 2026-09-22).

Contracts locked:

- one row per (project_id, name, version); re-create of the same triple is
  idempotent (existing row returned, never stomped).
- version rows carry the member ids (graphs/skills/MCP servers/embedding
  models) plus contributors, licence, provenance.
- PATCH is metadata-only; retire is a tombstone, never a DELETE; unknown
  ids are a typed 404 (x-platform-error-code header set).
- non-admin writes are project-scoped to the caller's verified project.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from umrs.api.scientific_catalogs import (
    CatalogNotFound,
    CatalogPatch,
    CatalogSpec,
    ScientificCatalogStore,
    router,
)


class _Cursor:
    def __init__(self, conn):
        self._conn = conn
        self._result = []

    def execute(self, sql, params=None):
        self._conn._handle(sql, params, self)

    def fetchone(self):
        if not self._result:
            return None
        return self._result.pop(0)

    def fetchall(self):
        out = self._result[:]
        self._result.clear()
        return out


def _tuple_from_dict(d: dict) -> tuple:
    return (
        d["catalog_id"],
        d["project_id"],
        d["name"],
        d["version"],
        d["description"],
        d["ontology"],
        d["member_graph_ids"],
        d["skill_ids"],
        d["mcp_server_ids"],
        d["embedding_model_ids"],
        d.get("mcp_trust_classes", {}),
        d["contributors"],
        d["licence"],
        d["provenance"],
        d["change_note"],
        d["redaction_rules"],
        d["owner_id"],
        d["status"],
        d["created_at"],
        d["updated_at"],
        d.get("access", []),
        d.get("origin_catalog_id", ""),
        d.get("origin_fingerprint", ""),
    )


class _Conn:
    """psycopg-shaped fake keyed by catalog_id, matching the 0101 columns."""

    def __init__(self):
        self.rows: dict[str, dict] = {}
        self._triples: dict[tuple, str] = {}

    def cursor(self):
        return _Cursor(self)

    def _handle_insert(self, params, cur: _Cursor) -> None:
        (
            cid,
            pid,
            name,
            version,
            desc,
            onto,
            graphs,
            skills,
            mcps,
            embeds,
            trust_classes,
            contribs,
            licence,
            prov,
            change_note,
            redact,
            owner,
            origin_id,
            origin_fp,
        ) = params
        triple = (pid, name, version)
        if triple not in self._triples:
            now = datetime.now(timezone.utc)
            self._triples[triple] = cid
            self.rows[cid] = {
                "catalog_id": cid,
                "project_id": pid,
                "name": name,
                "version": version,
                "description": desc,
                "ontology": onto,
                "member_graph_ids": graphs,
                "skill_ids": skills,
                "mcp_server_ids": mcps,
                "embedding_model_ids": embeds,
                "mcp_trust_classes": trust_classes,
                "contributors": contribs,
                "licence": licence,
                "provenance": prov,
                "change_note": change_note,
                "redaction_rules": redact,
                "owner_id": owner,
                "origin_catalog_id": origin_id,
                "origin_fingerprint": origin_fp,
                "status": "active",
                "created_at": now,
                "updated_at": now,
            }
        cur._result = []

    def _handle_update(self, sql, params, cur: _Cursor) -> None:
        if "SET status = 'retired'" in sql:
            cid = params[0]
            self.rows[cid]["status"] = "retired"
        elif "jsonb_set" in sql:
            import json as _json

            pin_arr, cid = params
            prov = self.rows[cid]["provenance"]
            prov_dict = _json.loads(prov) if isinstance(prov, str) else dict(prov or {})
            prov_dict.setdefault("pins", [])
            prov_dict["pins"] = prov_dict["pins"] + _json.loads(pin_arr)
            self.rows[cid]["provenance"] = _json.dumps(prov_dict)
        else:
            *values, cid = params
            row = self.rows[cid]
            fields = (
                "description",
                "ontology",
                "contributors",
                "licence",
                "provenance",
                "redaction_rules",
            )
            row.update({k: v for k, v in zip(fields, values, strict=True) if v is not None})
            row["updated_at"] = datetime.now(timezone.utc)
        cur._result = []

    def _handle_select(self, sql, params, cur: _Cursor) -> None:
        handlers = (
            ("ORDER BY created_at, catalog_id", self._select_versions),
            ("provenance->'pins' @>", self._select_pinned),
            ("WHERE catalog_id = %s", self._select_by_id),
            ("AND name = %s", self._select_by_triple),
            ("ORDER BY project_id, name, created_at", self._select_active),
        )
        handler = next((h for marker, h in handlers if marker in sql), None)
        cur._result = handler(params) if handler else []

    def _select_versions(self, params):
        rows = [
            v for v in self.rows.values() if v["project_id"] == params[0] and v["name"] == params[1]
        ]
        rows.sort(key=lambda v: v["created_at"])
        return [_tuple_from_dict(v) for v in rows]

    def _select_pinned(self, params):
        ref = json.loads(params[0])[0]["ref"]
        want_pid = params[1] if len(params) > 1 else None
        out = []
        for v in self.rows.values():
            if want_pid and v["project_id"] != want_pid:
                continue
            prov = v["provenance"]
            prov = json.loads(prov) if isinstance(prov, str) else (prov or {})
            out.extend(
                (v["catalog_id"], v["project_id"], prov)
                for pin in prov.get("pins", [])
                if pin.get("ref") == ref
            )
        return out

    def _select_by_id(self, params):
        row = self.rows.get(params[0])
        return [_tuple_from_dict(row)] if row else []

    def _select_by_triple(self, params):
        cid = self._triples.get((params[0], params[1], params[2]))
        row = self.rows.get(cid) if cid else None
        return [_tuple_from_dict(row)] if row else []

    def _select_active(self, params):
        want = params[0] if params else None
        rows = [v for v in self.rows.values() if v["status"] != "retired"]
        if want:
            rows = [v for v in rows if v["project_id"] == want]
        return [_tuple_from_dict(v) for v in rows]

    def _handle(self, sql, params, cur: _Cursor) -> None:
        verb = sql.lstrip().upper()
        if verb.startswith("INSERT"):
            self._handle_insert(params, cur)
        elif verb.startswith("UPDATE"):
            self._handle_update(sql, params, cur)
        elif verb.startswith("SELECT"):
            self._handle_select(sql, params, cur)
        else:
            cur._result = []

    def commit(self):
        pass


def _spec(**over) -> CatalogSpec:
    base = {
        "project_id": "proj-a",
        "name": "mof-defects",
        "version": "0.1.0",
        "description": "MOF defect analysis catalog",
        "ontology": "mof-v2",
        "member_graph_ids": ["kg-1"],
        "skill_ids": ["skl-1"],
        "mcp_server_ids": ["mcp-1"],
        "embedding_model_ids": ["intfloat/e5-base-v2"],
        "contributors": ["alice"],
        "licence": "CC-BY-4.0",
        "provenance": {"source": "lab-ingest"},
    }
    base.update(over)
    return CatalogSpec(**base)


def _client(store) -> TestClient:
    from fastapi import FastAPI

    app = FastAPI()
    app.include_router(router)
    pool = MagicMock()
    pool.getconn.return_value = store._conn
    app.state.umrs_db_pool = pool
    return TestClient(app)


def _headers(user: str, project: str = "proj-a", admin: bool = False) -> dict[str, str]:
    headers = {"X-User-ID": user, "X-Verified-Project-ID": project}
    if admin:
        headers["X-Verified-Is-Admin"] = "true"
    return headers


class TestStoreLifecycle:
    def test_create_returns_members_and_metadata(self) -> None:
        store = ScientificCatalogStore(_Conn())
        row = store.create(spec=_spec(), owner_id="alice")
        assert row["catalog_id"].startswith("scat-")
        expected = {
            "member_graph_ids": ["kg-1"],
            "skill_ids": ["skl-1"],
            "mcp_server_ids": ["mcp-1"],
            "embedding_model_ids": ["intfloat/e5-base-v2"],
            "contributors": ["alice"],
            "licence": "CC-BY-4.0",
        }
        assert {k: row[k] for k in expected} == expected
        # D-11 pin: embedding model ids stamp into provenance at create
        # (fake conn resolves nothing — honest registry_resolved: False).
        assert row["provenance"]["source"] == "lab-ingest"
        assert row["provenance"]["embedding_models"] == [
            {"id": "intfloat/e5-base-v2", "registry_resolved": False}
        ]

    def test_create_same_triple_is_idempotent(self) -> None:
        store = ScientificCatalogStore(_Conn())
        first = store.create(spec=_spec(), owner_id="alice")
        again = store.create(spec=_spec(description="stomped?"), owner_id="bob")
        assert again["catalog_id"] == first["catalog_id"]
        assert again["description"] == first["description"]
        assert again["owner_id"] == "alice"

    def test_new_version_is_a_new_row(self) -> None:
        store = ScientificCatalogStore(_Conn())
        v1 = store.create(spec=_spec(), owner_id="alice")
        v2 = store.create(spec=_spec(version="0.2.0"), owner_id="alice")
        assert v2["catalog_id"] != v1["catalog_id"]
        assert len(store.list(project_id="proj-a")) == 2

    def test_patch_is_metadata_only(self) -> None:
        store = ScientificCatalogStore(_Conn())
        row = store.create(spec=_spec(), owner_id="alice")
        patched = store.update_metadata(
            row["catalog_id"], patch=CatalogPatch(licence="MIT", description="v")
        )
        assert patched["licence"] == "MIT"
        assert patched["member_graph_ids"] == ["kg-1"]  # membership pinned

    def test_get_unknown_raises_not_found(self) -> None:
        store = ScientificCatalogStore(_Conn())
        with pytest.raises(CatalogNotFound):
            store.get("scat-ghost")

    def test_retire_tombstones_never_deletes(self) -> None:
        store = ScientificCatalogStore(_Conn())
        row = store.create(spec=_spec(), owner_id="alice")
        dead = store.retire(row["catalog_id"])
        assert dead["status"] == "retired"
        store.get(row["catalog_id"])  # row kept
        assert store.list(project_id="proj-a") == []  # hidden from lists

    def test_json_columns_accept_string_payloads(self) -> None:
        # psycopg2 returns JSONB decoded; sqlite-ish fakes may return strings.
        store = ScientificCatalogStore(_Conn())
        row = store.create(spec=_spec(), owner_id="alice")
        conn_row = store._conn.rows[row["catalog_id"]]
        assert isinstance(json.loads(conn_row["skill_ids"]), list)


class TestRoutes:
    def test_create_binds_caller_owner_and_scope(self) -> None:
        client = _client(ScientificCatalogStore(_Conn()))
        r = client.post(
            "/umrs/scientific-catalogs",
            json=_spec().model_dump(),
            headers=_headers("alice"),
        )
        assert r.status_code == 201
        assert r.json()["owner_id"] == "alice"

    def test_create_outside_project_scope_forbidden(self) -> None:
        client = _client(ScientificCatalogStore(_Conn()))
        r = client.post(
            "/umrs/scientific-catalogs",
            json=_spec().model_dump(),
            headers=_headers("alice", project="proj-other"),
        )
        assert r.status_code == 403

    def test_admin_may_write_any_project(self) -> None:
        client = _client(ScientificCatalogStore(_Conn()))
        r = client.post(
            "/umrs/scientific-catalogs",
            json=_spec().model_dump(),
            headers=_headers("ops", project="proj-other", admin=True),
        )
        assert r.status_code == 201

    def test_list_is_project_scoped_for_non_admin(self) -> None:
        store = ScientificCatalogStore(_Conn())
        store.create(spec=_spec(), owner_id="alice")
        store.create(spec=_spec(project_id="proj-b", name="other"), owner_id="bob")
        client = _client(store)
        r = client.get("/umrs/scientific-catalogs", headers=_headers("alice"))
        assert r.status_code == 200
        names = [c["name"] for c in r.json()["catalogs"]]
        assert names == ["mof-defects"]

    def test_get_unknown_404_typed(self) -> None:
        client = _client(ScientificCatalogStore(_Conn()))
        r = client.get("/umrs/scientific-catalogs/scat-ghost", headers=_headers("alice"))
        assert r.status_code == 404
        assert "x-platform-error-code" in r.headers

    def test_patch_and_retire_flow(self) -> None:
        client = _client(ScientificCatalogStore(_Conn()))
        created = client.post(
            "/umrs/scientific-catalogs",
            json=_spec().model_dump(),
            headers=_headers("alice"),
        ).json()
        cid = created["catalog_id"]
        patched = client.patch(
            f"/umrs/scientific-catalogs/{cid}",
            json={"licence": "Apache-2.0"},
            headers=_headers("alice"),
        )
        assert patched.status_code == 200
        assert patched.json()["licence"] == "Apache-2.0"
        retired = client.delete(f"/umrs/scientific-catalogs/{cid}", headers=_headers("alice"))
        assert retired.status_code == 200
        assert retired.json()["status"] == "retired"

    def test_store_unavailable_without_pool(self) -> None:
        from fastapi import FastAPI

        app = FastAPI()
        app.include_router(router)
        client = TestClient(app)
        r = client.get("/umrs/scientific-catalogs", headers=_headers("alice"))
        assert r.status_code == 503


# ── D-43: version chain + pins ────────────────────────────────────────────


class TestVersionChainAndPins:
    def test_restore_creates_a_new_version(self) -> None:
        store = ScientificCatalogStore(_Conn())
        created = store.create(
            spec=_spec(
                origin_catalog_id="scat-imported",
                origin_fingerprint="inst-" + "a" * 32,
                redaction_rules=[{"target": "members", "action": "hash"}],
            ),
            owner_id="alice",
        )
        store.add_pin(created["catalog_id"], kind="job", ref="job-1")
        source = store.get(created["catalog_id"])

        response = _client(store).post(
            f"/umrs/scientific-catalogs/{source['catalog_id']}/restore",
            json={"version": "0.2.0", "change_note": "restore v1"},
            headers=_headers("bob"),
        )
        assert response.status_code == 201, response.text
        restored = response.json()

        assert restored["catalog_id"] != source["catalog_id"]
        assert restored["version"] == "0.2.0"
        assert restored["status"] == "active"
        assert restored["change_note"] == "restore v1"
        assert (
            restored["project_id"],
            restored["name"],
            restored["description"],
            restored["member_graph_ids"],
            restored["skill_ids"],
            restored["mcp_server_ids"],
            restored["embedding_model_ids"],
            restored["contributors"],
            restored["licence"],
            restored["redaction_rules"],
            restored["origin_catalog_id"],
            restored["origin_fingerprint"],
        ) == (
            source["project_id"],
            source["name"],
            source["description"],
            source["member_graph_ids"],
            source["skill_ids"],
            source["mcp_server_ids"],
            source["embedding_model_ids"],
            source["contributors"],
            source["licence"],
            source["redaction_rules"],
            source["origin_catalog_id"],
            source["origin_fingerprint"],
        )
        assert (
            restored["provenance"]["source"],
            restored["provenance"]["restored_from"],
        ) == ("lab-ingest", source["catalog_id"])
        assert store.get(source["catalog_id"]) == source

    def test_restore_refuses_a_version_that_holds_other_content(self) -> None:
        store = ScientificCatalogStore(_Conn())
        old = store.create(spec=_spec(description="old"), owner_id="alice")
        new = store.create(
            spec=_spec(version="0.2.0", description="new"), owner_id="alice"
        )
        url = f"/umrs/scientific-catalogs/{old['catalog_id']}/restore"

        refused = _client(store).post(
            url, json={"version": "0.2.0"}, headers=_headers("bob")
        )
        assert refused.status_code == 409, refused.text
        assert refused.headers["x-platform-error-code"] == "scientificcatalogs.conflict"
        assert store.get(new["catalog_id"]) == new

        # A repeated restore is the same request, not a conflict.
        body = {"version": "0.3.0"}
        first = _client(store).post(url, json=body, headers=_headers("bob"))
        again = _client(store).post(url, json=body, headers=_headers("bob"))
        assert (first.status_code, again.status_code) == (201, 201)
        assert again.json()["catalog_id"] == first.json()["catalog_id"]
        assert again.json()["description"] == "old"

    def test_versions_chain_oldest_first_with_change_notes(self) -> None:
        store = ScientificCatalogStore(_Conn())
        store.create(spec=_spec(change_note="first"), owner_id="alice")
        store.create(
            spec=_spec(version="0.2.0", change_note="added defect class"),
            owner_id="alice",
        )
        chain = store.versions(project_id="proj-a", name="mof-defects")
        assert [r["version"] for r in chain] == ["0.1.0", "0.2.0"]
        assert chain[1]["change_note"] == "added defect class"

    def test_create_carries_change_note(self) -> None:
        store = ScientificCatalogStore(_Conn())
        row = store.create(spec=_spec(change_note="initial"), owner_id="alice")
        assert row["change_note"] == "initial"

    def test_add_pin_appends_never_rewrites(self) -> None:
        store = ScientificCatalogStore(_Conn())
        row = store.create(spec=_spec(), owner_id="alice")
        cid = row["catalog_id"]
        store.add_pin(cid, kind="job", ref="5432", note="defect run")
        row = store.add_pin(cid, kind="finding", ref="f-9")
        pins = row["provenance"]["pins"]
        assert [p["ref"] for p in pins] == ["5432", "f-9"]
        assert row["member_graph_ids"] == ["kg-1"]  # membership untouched

    def test_pin_unknown_raises_not_found(self) -> None:
        store = ScientificCatalogStore(_Conn())
        with pytest.raises(CatalogNotFound):
            store.add_pin("scat-ghost", kind="job", ref="1")

    def test_pins_by_ref_inverse_index(self) -> None:
        """D-45 join: the inverse pin index resolves refs to catalog ids."""
        store = ScientificCatalogStore(_Conn())
        row_a = store.create(spec=_spec(), owner_id="alice")
        row_b = store.create(spec=_spec(name="other-catalog", version="9.9.9"), owner_id="alice")
        store.add_pin(row_a["catalog_id"], kind="paper", ref="pub-1", note="draft")
        store.add_pin(row_b["catalog_id"], kind="job", ref="5434")
        store.add_pin(row_b["catalog_id"], kind="paper", ref="pub-1")

        hits = store.pins_by_ref("pub-1")
        assert {h["catalog_id"] for h in hits} == {
            row_a["catalog_id"],
            row_b["catalog_id"],
        }
        assert all(h["kind"] == "paper" for h in hits)

        assert store.pins_by_ref("pub-unknown") == []  # never invented

    def test_pins_by_ref_project_scoped(self) -> None:
        store = ScientificCatalogStore(_Conn())
        row_a = store.create(spec=_spec(), owner_id="alice")
        row_b = store.create(spec=_spec(project_id="proj-b"), owner_id="bob")
        store.add_pin(row_a["catalog_id"], kind="paper", ref="pub-1")
        store.add_pin(row_b["catalog_id"], kind="paper", ref="pub-1")
        hits = store.pins_by_ref("pub-1", project_id="proj-a")
        assert [h["catalog_id"] for h in hits] == [row_a["catalog_id"]]

    def test_pin_route_201(self) -> None:
        client = _client(ScientificCatalogStore(_Conn()))
        created = client.post(
            "/umrs/scientific-catalogs",
            json=_spec().model_dump(),
            headers=_headers("alice"),
        ).json()
        r = client.post(
            f"/umrs/scientific-catalogs/{created['catalog_id']}/pins",
            json={"kind": "job", "ref": "5434", "note": "n"},
            headers=_headers("alice"),
        )
        assert r.status_code == 201
        assert r.json()["provenance"]["pins"][0]["ref"] == "5434"

    def test_pins_by_ref_route_scopes_non_admin(self) -> None:
        """D-45 join route: non-admin callers only see own-project pins."""
        client = _client(ScientificCatalogStore(_Conn()))
        created = client.post(
            "/umrs/scientific-catalogs",
            json=_spec().model_dump(),
            headers=_headers("alice"),
        ).json()
        client.post(
            f"/umrs/scientific-catalogs/{created['catalog_id']}/pins",
            json={"kind": "paper", "ref": "pub-1", "note": "draft"},
            headers=_headers("alice"),
        )
        same = client.get(
            "/umrs/scientific-catalogs/pins/by-ref/pub-1",
            headers=_headers("alice"),
        )
        assert same.status_code == 200
        assert [p["catalog_id"] for p in same.json()["pins"]] == [created["catalog_id"]]
        other = client.get(
            "/umrs/scientific-catalogs/pins/by-ref/pub-1",
            headers=_headers("bob", project="proj-b"),
        )
        assert other.status_code == 200
        assert other.json()["pins"] == []  # cross-project pins stay invisible

    def test_versions_route(self) -> None:
        client = _client(ScientificCatalogStore(_Conn()))
        client.post(
            "/umrs/scientific-catalogs",
            json=_spec().model_dump(),
            headers=_headers("alice"),
        )
        r = client.get(
            "/umrs/scientific-catalogs/versions/list",
            params={"project_id": "proj-a", "name": "mof-defects"},
            headers=_headers("alice"),
        )
        assert r.status_code == 200
        assert [v["version"] for v in r.json()["versions"]] == ["0.1.0"]


class TestEmbeddingModelPins:
    """D-11: catalog create pins embedding model ids into provenance."""

    def test_registry_resolved_true_when_table_knows_the_id(self) -> None:
        conn = _Conn()
        orig = conn._handle_select

        def _select_with_registry(sql, params, cur):
            if "model_catalog_entries" in sql:
                cur._result = [(1,)]
                return
            orig(sql, params, cur)

        conn._handle_select = _select_with_registry
        store = ScientificCatalogStore(conn)
        row = store.create(spec=_spec(), owner_id="alice")
        assert row["provenance"]["embedding_models"] == [
            {"id": "intfloat/e5-base-v2", "registry_resolved": True}
        ]

    def test_registry_read_failure_fails_open_with_honest_marker(self) -> None:
        conn = _Conn()
        orig = conn._handle_select

        def _boom(sql, params, cur):
            if "model_catalog_entries" in sql:
                raise RuntimeError("registry table missing")
            orig(sql, params, cur)

        conn._handle_select = _boom
        store = ScientificCatalogStore(conn)
        row = store.create(spec=_spec(), owner_id="alice")
        pin = row["provenance"]["embedding_models"][0]
        assert pin["registry_resolved"] is False
        assert pin["registry_unreachable"] is True

    def test_no_embedding_models_leaves_provenance_untouched(self) -> None:
        store = ScientificCatalogStore(_Conn())
        row = store.create(spec=_spec(embedding_model_ids=[]), owner_id="alice")
        assert "embedding_models" not in row["provenance"]


# ── D-24: the catalog declares the trust class per member server id ───


def test_spec_carries_trust_classes_field() -> None:
    spec = _spec(mcp_trust_classes={"mcp-1": "front-end"})
    assert spec.mcp_trust_classes == {"mcp-1": "front-end"}
    assert _spec().mcp_trust_classes == {}  # default honest-empty


def test_create_persists_the_declaration() -> None:
    store = ScientificCatalogStore(_Conn())
    row = store.create(spec=_spec(mcp_trust_classes={"mcp-1": "front-end"}), owner_id="alice")
    fetched = store.get(row["catalog_id"])
    assert fetched["mcp_trust_classes"] == {"mcp-1": "front-end"}


def test_row_dict_reads_legacy_rows_without_declaration() -> None:
    """Rows written before 0108 (19 columns, no declaration) read as {}."""
    from datetime import datetime, timezone

    now = datetime.now(timezone.utc)
    legacy = (
        "scat-legacy",
        "proj-a",
        "mof",
        "0.1.0",
        "",
        "",
        "[]",
        "[]",
        "[]",
        "[]",
        '["alice"]',
        "",
        "{}",
        "",
        "[]",
        "alice",
        "active",
        now,
        now,
    )
    d = ScientificCatalogStore._row_dict(legacy)
    assert d["mcp_trust_classes"] == {}
    assert d["owner_id"] == "alice"
    assert (d["origin_catalog_id"], d["origin_fingerprint"]) == ("", "")


class TestOriginColumns:
    """S-D39a (DEC-D39, 0144): origin is stored for the import and never
    taken from a route caller."""

    def test_store_records_origin_from_spec(self) -> None:
        store = ScientificCatalogStore(_Conn())
        spec = _spec(origin_catalog_id="scat-src", origin_fingerprint="inst-" + "a" * 32)
        row = store.create(spec=spec, owner_id="bundle-import")
        assert row["origin_catalog_id"] == "scat-src"
        assert row["origin_fingerprint"] == "inst-" + "a" * 32

    def test_local_row_reads_empty_origin(self) -> None:
        row = ScientificCatalogStore(_Conn()).create(spec=_spec(), owner_id="alice")
        assert (row["origin_catalog_id"], row["origin_fingerprint"]) == ("", "")

    def test_route_clears_caller_supplied_origin(self) -> None:
        store = ScientificCatalogStore(_Conn())
        body = _spec(origin_catalog_id="scat-forged", origin_fingerprint="inst-" + "b" * 32)
        resp = _client(store).post(
            "/umrs/scientific-catalogs",
            json=body.model_dump(),
            headers=_headers("alice"),
        )
        assert resp.status_code == 201, resp.text
        assert resp.json()["origin_catalog_id"] == ""
        assert resp.json()["origin_fingerprint"] == ""
