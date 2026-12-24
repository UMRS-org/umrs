"""Scientific Catalog access scopes (ADR-080) + the read-guard fix.

Before this wave ``GET /{catalog_id}`` and ``GET /versions/list`` had NO
scope check — any verified caller read any project's catalog rows. Now:
owning project, admin, or the row's access list (user:/project:/circle:/
system, several entries; multi-membership admitted); anything else is 404
(no disclosure). Writes stay project-scoped.

ADR-118 D-8 (2026-12-24): any project writer could share a catalog outside
its project. An added outside entry now needs the project owner or an admin
AND a ``non_sensitive`` project, by the gate graphs already had; and a circle
of the catalog's own project admits only a reader inside that project.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from umrs.api import _access, scientific_catalogs
from umrs.api.scientific_catalogs import ScientificCatalogStore, router


class _Cursor:
    def __init__(self, conn):
        self._conn = conn
        self._result = []

    def execute(self, sql, params=None):
        self._conn._handle(" ".join(str(sql).split()), params, self)

    def fetchone(self):
        return self._result.pop(0) if self._result else None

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
        "",
        "",
        d.get("access_confirmed", []),
    )


class _Conn:
    """psycopg-shaped fake over the 0116 column set (access included)."""

    def __init__(self):
        self.rows: dict[str, dict] = {}
        self.circle_refs: list[str] = []
        self.active_circles: list[tuple[str, str]] = []
        self.record: list[str] = []
        # project_id -> (owner_id, data_class); "project/circle" -> user ids
        self.projects: dict[str, tuple[str, str]] = {"proj-a": ("alice", "non_sensitive")}
        self.rosters: dict[str, list[str]] = {}

    def cursor(self):
        return _Cursor(self)

    def commit(self):
        pass

    rollback = commit

    # -- SQL routing ------------------------------------------------------
    # (predicate on the SQL text, handler) in match order; anything else is
    # the active list (project-scoped or all).
    _ROUTES = (
        (lambda sql: sql.startswith("INSERT"), "_insert"),
        (lambda sql: sql.startswith("UPDATE"), "_update_access"),
        (lambda sql: "FROM projects WHERE" in sql, "_project_facts"),
        (lambda sql: sql.startswith("SELECT cm.user_id"), "_roster"),
        (lambda sql: "FROM circle_members" in sql, "_circle_rows"),
        (lambda sql: "FROM circles WHERE status = 'active'" in sql, "_active_circle"),
        (lambda sql: "WHERE catalog_id = %s" in sql, "_one_row"),
        (lambda sql: "access != '[]'::jsonb" in sql, "_shared_rows"),
        (lambda sql: "ORDER BY created_at, catalog_id" in sql, "_name_versions"),
    )

    def _handle(self, sql, params, cur: _Cursor) -> None:
        self.record.append(sql)
        for matches, handler in self._ROUTES:
            if matches(sql):
                getattr(self, handler)(params, cur)
                return
        self._active_rows(params, cur)

    def _update_access(self, params, cur: _Cursor) -> None:
        access, confirmed, catalog_id = params
        self.rows[catalog_id]["access"] = json.loads(access)
        self.rows[catalog_id]["access_confirmed"] = json.loads(confirmed)
        cur._result = []

    def _project_facts(self, params, cur: _Cursor) -> None:
        facts = self.projects.get(params[0])
        cur._result = [facts] if facts else []

    def _roster(self, params, cur: _Cursor) -> None:
        cur._result = [(user,) for user in self.rosters.get("/".join(params), [])]

    def _circle_rows(self, _params, cur: _Cursor) -> None:
        cur._result = [(g,) for g in self.circle_refs]

    def _active_circle(self, params, cur: _Cursor) -> None:
        # find_active_circle: an existing circle, matched ignoring case.
        wanted = (params[0].lower(), params[1].lower())
        cur._result = [c for c in self.active_circles if (c[0].lower(), c[1].lower()) == wanted][:1]

    def _one_row(self, params, cur: _Cursor) -> None:
        row = self.rows.get(params[0])
        cur._result = [_tuple_from_dict(row)] if row else []

    def _shared_rows(self, _params, cur: _Cursor) -> None:
        cur._result = [
            _tuple_from_dict(v)
            for v in self.rows.values()
            if v["status"] != "retired" and v["access"]
        ]

    def _name_versions(self, params, cur: _Cursor) -> None:
        rows = [
            v for v in self.rows.values() if v["project_id"] == params[0] and v["name"] == params[1]
        ]
        cur._result = [_tuple_from_dict(v) for v in rows]

    def _active_rows(self, params, cur: _Cursor) -> None:
        rows = [v for v in self.rows.values() if v["status"] != "retired"]
        if params:
            rows = [v for v in rows if v["project_id"] == params[0]]
        cur._result = [_tuple_from_dict(v) for v in rows]

    def _insert(self, params, cur: _Cursor) -> None:
        now = datetime.now(timezone.utc)
        self.rows[params[0]] = {
            "catalog_id": params[0],
            "project_id": params[1],
            "name": params[2],
            "version": params[3],
            "description": params[4],
            "ontology": params[5],
            "member_graph_ids": params[6],
            "skill_ids": params[7],
            "mcp_server_ids": params[8],
            "embedding_model_ids": params[9],
            "mcp_trust_classes": params[10],
            "contributors": params[11],
            "licence": params[12],
            "provenance": params[13],
            "change_note": params[14],
            "redaction_rules": params[15],
            "owner_id": params[16],
            "status": "active",
            "created_at": now,
            "updated_at": now,
            "access": [],
        }
        cur._result = []


def _row(
    conn: _Conn,
    catalog_id: str,
    project: str,
    name: str = "mof-defects",
    version: str = "0.1.0",
    access: list | None = None,
) -> dict:
    now = datetime.now(timezone.utc)
    row = {
        "catalog_id": catalog_id,
        "project_id": project,
        "name": name,
        "version": version,
        "description": "",
        "ontology": "",
        "member_graph_ids": [],
        "skill_ids": [],
        "mcp_server_ids": [],
        "embedding_model_ids": [],
        "mcp_trust_classes": {},
        "contributors": [],
        "licence": "",
        "provenance": {},
        "change_note": "",
        "redaction_rules": [],
        "owner_id": "alice",
        "status": "active",
        "created_at": now,
        "updated_at": now,
        "access": access or [],
    }
    conn.rows[catalog_id] = row
    return row


def _client(conn: _Conn) -> TestClient:
    app = FastAPI()
    app.include_router(router)
    pool = MagicMock()
    pool.getconn.return_value = conn
    app.state.umrs_db_pool = pool
    return TestClient(app)


def _headers(user: str, project: str = "proj-a", admin: bool = False) -> dict[str, str]:
    headers = {"X-User-ID": user, "X-Verified-Project-ID": project}
    if admin:
        headers["X-Verified-Is-Admin"] = "true"
    return headers


@pytest.fixture(autouse=True)
def members(monkeypatch):
    """Live project members (ADR-097): user -> projects."""
    table: dict[str, list[str]] = {"alice": ["proj-a"], "bob": ["proj-a"], "carol": ["proj-a"]}

    def fake(_request, user, project_id):
        return project_id in table.get(user, [])

    monkeypatch.setattr(_access, "_live_member", fake)
    return table


class TestCrossProjectReads:
    def test_plain_row_is_invisible_across_projects(self):
        conn = _Conn()
        _row(conn, "scat-x", "proj-b")
        r = _client(conn).get("/umrs/scientific-catalogs/scat-x", headers=_headers("alice"))
        assert r.status_code == 404  # the leak fix: was an unguarded 200

    def test_own_project_still_reads(self):
        conn = _Conn()
        _row(conn, "scat-x", "proj-a")
        r = _client(conn).get("/umrs/scientific-catalogs/scat-x", headers=_headers("alice"))
        assert r.status_code == 200

    def test_user_scope_opens_one_named_user(self):
        conn = _Conn()
        _row(conn, "scat-x", "proj-b", access=["user:bob"])
        client = _client(conn)
        assert (
            client.get(
                "/umrs/scientific-catalogs/scat-x", headers=_headers("bob", "proj-b")
            ).status_code
            == 200
        )
        assert (
            client.get(
                "/umrs/scientific-catalogs/scat-x", headers=_headers("heidi", "proj-c")
            ).status_code
            == 404
        )

    def test_circle_scope_via_active_membership(self):
        conn = _Conn()
        conn.circle_refs = ["proj-a/lab"]
        _row(conn, "scat-x", "proj-b", access=["circle:proj-a/lab"])
        client = _client(conn)
        assert (
            client.get(
                "/umrs/scientific-catalogs/scat-x", headers=_headers("carol", "proj-c")
            ).status_code
            == 200
        )
        assert any("FROM circle_members" in sql for sql in conn.record)

    @pytest.mark.parametrize(("user", "status"), [("carol", 200), ("mallory", 404)])
    def test_own_project_circle_admits_only_project_insiders(self, user, status):
        """A circle manager may add anyone; mallory is no member of proj-a."""
        conn = _Conn()
        conn.circle_refs = ["proj-a/lab"]
        _row(conn, "scat-x", "proj-a", access=["circle:proj-a/lab"])
        client = _client(conn)
        for path in ("scat-x", "scat-x/access"):
            r = client.get(f"/umrs/scientific-catalogs/{path}", headers=_headers(user, "proj-c"))
            assert r.status_code == status, r.text
        listed = client.get("/umrs/scientific-catalogs", headers=_headers(user, "proj-c"))
        assert len(listed.json()["catalogs"]) == (1 if status == 200 else 0)

    def test_system_scope_reads_for_everyone(self):
        conn = _Conn()
        _row(conn, "scat-x", "proj-b", access=["system"])
        assert (
            _client(conn)
            .get("/umrs/scientific-catalogs/scat-x", headers=_headers("heidi", "proj-c"))
            .status_code
            == 200
        )

    def test_list_shows_own_plus_shared_only(self):
        conn = _Conn()
        _row(conn, "scat-own", "proj-b", name="own")
        _row(conn, "scat-shared", "proj-a", name="shared", access=["user:bob"])
        _row(conn, "scat-hidden", "proj-a", name="hidden")
        r = _client(conn).get("/umrs/scientific-catalogs", headers=_headers("bob", "proj-b"))
        names = sorted(row["name"] for row in r.json()["catalogs"])
        assert names == ["own", "shared"]

    def test_versions_chain_is_filtered(self):
        conn = _Conn()
        _row(conn, "scat-v1", "proj-b", version="0.1.0")
        _row(conn, "scat-v2", "proj-b", version="0.2.0", access=["user:alice"])
        r = _client(conn).get(
            "/umrs/scientific-catalogs/versions/list",
            params={"project_id": "proj-b", "name": "mof-defects"},
            headers=_headers("alice"),
        )
        assert [v["version"] for v in r.json()["versions"]] == ["0.2.0"]


class TestSetCatalogAccess:
    def test_project_member_sets_users_and_circles(self):
        conn = _Conn()
        conn.active_circles = [("proj-a", "lab")]
        _row(conn, "scat-x", "proj-a")
        client = _client(conn)
        r = client.put(
            "/umrs/scientific-catalogs/scat-x/access",
            json={"access": ["user:bob", "circle:proj-a/lab"]},
            headers=_headers("alice"),
        )
        assert r.status_code == 200, r.text
        assert r.json()["access"] == ["user:bob", "circle:proj-a/lab"]
        assert conn.rows["scat-x"]["access"] == ["user:bob", "circle:proj-a/lab"]

    def test_a_circle_typo_is_refused_with_the_circle_it_meant(self):
        # 2026-10-22: `circle:BDR/opossum` was stored while the circle is
        # `bdr/opossum`, and admitted no one.
        conn = _Conn()
        conn.active_circles = [("proj-a", "lab")]
        _row(conn, "scat-x", "proj-a")
        r = _client(conn).put(
            "/umrs/scientific-catalogs/scat-x/access",
            json={"access": ["circle:PROJ-A/lab"]},
            headers=_headers("alice"),
        )
        assert r.status_code == 403
        assert "did you mean circle:proj-a/lab" in r.text
        assert conn.rows["scat-x"]["access"] == []

    def test_foreign_project_cannot_set(self):
        conn = _Conn()
        _row(conn, "scat-x", "proj-b")
        r = _client(conn).put(
            "/umrs/scientific-catalogs/scat-x/access",
            json={"access": ["user:bob"]},
            headers=_headers("alice"),
        )
        assert r.status_code == 403

    def test_system_is_admin_only(self):
        conn = _Conn()
        _row(conn, "scat-x", "proj-a")
        client = _client(conn)
        assert (
            client.put(
                "/umrs/scientific-catalogs/scat-x/access",
                json={"access": ["system"]},
                headers=_headers("alice"),
            ).status_code
            == 403
        )
        assert (
            client.put(
                "/umrs/scientific-catalogs/scat-x/access",
                json={"access": ["system"]},
                headers=_headers("ops", admin=True),
            ).status_code
            == 200
        )

    def test_access_route_visible_to_shared_readers(self):
        conn = _Conn()
        _row(conn, "scat-x", "proj-b", access=["user:bob"])
        r = _client(conn).get(
            "/umrs/scientific-catalogs/scat-x/access", headers=_headers("bob", "proj-b")
        )
        assert r.status_code == 200
        assert r.json()["access"] == ["user:bob"]


def _put(conn: _Conn, access: list[str], user: str, admin: bool = False):
    return _client(conn).put(
        "/umrs/scientific-catalogs/scat-x/access",
        json={"access": access},
        headers=_headers(user, admin=admin),
    )


def _refused(resp) -> str:
    assert resp.status_code == 403, resp.text
    assert resp.headers["x-platform-error-code"] == "scientificcatalogs.forbidden"
    return str(resp.json()["detail"])


class TestShareGate:
    """alice owns proj-a; bob is a member who may write its catalogs."""

    @pytest.mark.parametrize(
        "entry", ["project:proj-b", "user:mallory", "circle:proj-b/lab", "circle:proj-a/leak"]
    )
    def test_a_writer_cannot_share_outside_the_project(self, entry):
        conn = _Conn()
        conn.active_circles = [("proj-b", "lab"), ("proj-a", "leak")]
        conn.rosters = {"proj-a/leak": ["carol", "mallory"]}
        _row(conn, "scat-x", "proj-a")
        message = _refused(_put(conn, [entry], "bob"))
        assert f"sharing catalog scat-x outside project 'proj-a' ({entry})" in message
        assert "limited to the project owner or an admin" in message
        assert conn.rows["scat-x"]["access"] == []

    def test_a_writer_still_shares_inside_a_sensitive_project(self):
        conn = _Conn()
        conn.projects["proj-a"] = ("alice", "sensitive")
        conn.active_circles = [("proj-a", "lab")]
        conn.rosters = {"proj-a/lab": ["alice", "carol"]}
        _row(conn, "scat-x", "proj-a")
        r = _put(conn, ["user:carol", "circle:proj-a/lab"], "bob")
        assert r.status_code == 200, r.text
        assert r.json()["effective_readers"] == {
            "tier": "live members of project proj-a",
            "entries": [
                {"scope": "user:carol", "kind": "user", "users": ["carol"]},
                {
                    "scope": "circle:proj-a/lab",
                    "kind": "circle",
                    "users": ["alice", "carol"],
                    "not_admitted": [],
                },
            ],
        }

    def test_the_owner_shares_a_non_sensitive_project(self):
        conn = _Conn()
        _row(conn, "scat-x", "proj-a")
        r = _put(conn, ["project:proj-b"], "alice")
        assert r.status_code == 200, r.text
        assert conn.rows["scat-x"]["access"] == ["project:proj-b"]

    @pytest.mark.parametrize(("user", "admin"), [("alice", False), ("ops", True)])
    def test_nobody_shares_a_sensitive_project_outside(self, user, admin):
        conn = _Conn()
        conn.projects["proj-a"] = ("alice", "sensitive")
        _row(conn, "scat-x", "proj-a")
        message = _refused(_put(conn, ["project:proj-b"], user, admin))
        assert "project 'proj-a' has data_class 'sensitive': its catalogs are not" in message

    def test_an_unknown_project_fails_closed(self):
        conn = _Conn()
        conn.projects = {}
        _row(conn, "scat-x", "proj-a")
        assert "data_class 'unknown'" in _refused(_put(conn, ["system"], "ops", True))

    def test_a_writer_may_keep_and_narrow_stored_entries(self):
        """Shares made before the gate stay; removing them needs no owner."""
        conn = _Conn()
        conn.projects["proj-a"] = ("alice", "sensitive")
        _row(conn, "scat-x", "proj-a", access=["project:proj-b", "user:mallory"])
        r = _put(conn, ["project:proj-b"], "bob")
        assert r.status_code == 200, r.text
        assert conn.rows["scat-x"]["access"] == ["project:proj-b"]

    def test_a_share_withdrawn_meanwhile_is_not_restored(self, monkeypatch):
        """bob's gate kept project:proj-b as stored; alice withdraws it before
        bob's write, which must not put it back."""
        conn = _Conn()
        _row(conn, "scat-x", "proj-a", access=["project:proj-b"])
        gate = scientific_catalogs.enforce_share_gate

        def gate_then_withdraw(*args):
            gate(*args)
            monkeypatch.setattr(scientific_catalogs, "enforce_share_gate", gate)
            assert _put(conn, [], "alice").status_code == 200

        monkeypatch.setattr(scientific_catalogs, "enforce_share_gate", gate_then_withdraw)
        r = _put(conn, ["project:proj-b", "user:bob"], "bob")
        assert r.status_code == 409, r.text
        assert r.headers["x-platform-error-code"] == "scientificcatalogs.conflict"
        assert conn.rows["scat-x"]["access"] == []


class TestConfirmedEntries:
    """Only the owner's or an admin's decision opens the member graphs
    outside the project; ``access_confirmed`` records it."""

    def _confirmed(self, conn, access, user, admin=False) -> list[str]:
        r = _put(conn, access, user, admin)
        assert r.status_code == 200, r.text
        assert r.json()["access_confirmed"] == conn.rows["scat-x"]["access_confirmed"]
        return r.json()["access_confirmed"]

    def test_a_writer_keeps_an_old_share_without_confirming_it(self):
        conn = _Conn()
        _row(conn, "scat-x", "proj-a", access=["project:proj-b"])
        assert self._confirmed(conn, ["project:proj-b", "user:carol"], "bob") == []

    @pytest.mark.parametrize(("user", "admin"), [("alice", False), ("ops", True)])
    def test_the_owner_or_an_admin_confirms_by_sending_the_list(self, user, admin):
        conn = _Conn()
        _row(conn, "scat-x", "proj-a", access=["project:proj-b"])
        assert self._confirmed(conn, ["project:proj-b"], user, admin) == ["project:proj-b"]
        # a later change by a writer keeps the decision
        kept = self._confirmed(conn, ["project:proj-b", "user:carol"], "bob")
        assert kept == ["project:proj-b"]
        assert self._confirmed(conn, ["user:carol"], "bob") == []

    def test_nothing_is_confirmed_in_a_sensitive_project(self):
        conn = _Conn()
        conn.projects["proj-a"] = ("alice", "sensitive")
        _row(conn, "scat-x", "proj-a", access=["project:proj-b"])
        assert self._confirmed(conn, ["project:proj-b"], "alice") == []


def test_store_set_access_sql():
    conn = _Conn()
    _row(conn, "scat-x", "proj-a")
    store = ScientificCatalogStore(conn)
    out = store.set_access("scat-x", ["system"])
    assert out["access"] == ["system"]
    assert any("SET access" in sql for sql in conn.record)
