"""ADR-118 D-3 and D-8 for Scientific Catalogs on real Postgres.

The fake-connection tests script every read; these run the gate's own SQL
and the read rule's catalog query over the migrated schema, through the
routes. Rows are written in the test's transaction, which ``db_connection`` rolls back.

D-3: a catalog's access list grants READ on its member graphs. The ids are
free strings, so the grant holds only for a graph of the catalog's own
project, never for a personal graph, and not outside a sensitive project.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from psycopg2.pool import ThreadedConnectionPool
from umrs.api import (
    _access,
    _artifact_scope,
    knowledge_graphs,
    knowledge_proposals,
    rag_retrieve,
    scientific_catalogs,
)
from umrs.knowledge.graph_registry import GraphAccessChanged, GraphRegistryStore
from umrs.scientific_catalogs.store import (
    CatalogAccessChanged,
    CatalogSpec,
    ScientificCatalogStore,
)

pytestmark = pytest.mark.integration

_CATALOGS = "/umrs/scientific-catalogs"
_GRAPHS = "/umrs/knowledge/graphs"
_MEMBERS = {
    "alice": ["cs-open", "cs-closed"],
    "bob": ["cs-open", "cs-closed"],
    "carol": ["cs-open", "cs-closed"],
}


class _TestConn:
    """The test's connection with commits and rollbacks left out, so the
    whole test stays one transaction."""

    def __init__(self, conn):
        self._conn = conn

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False

    def cursor(self, *args, **kwargs):
        return self._conn.cursor(*args, **kwargs)

    def commit(self):
        return None

    rollback = commit


class _TestPool:
    def __init__(self, conn):
        self._conn = _TestConn(conn)

    def getconn(self):
        return self._conn

    def putconn(self, conn):
        del conn


@pytest.fixture
def pool(db_connection, monkeypatch):
    """Two projects of alice, one non_sensitive and one sensitive, each with
    a circle whose manager let the outsider mallory in."""
    monkeypatch.setattr(
        _access, "_live_member", lambda _r, user, project: project in _MEMBERS.get(user, [])
    )
    cur = db_connection.cursor()
    cur.execute(
        "INSERT INTO projects (project_id, owner_id, data_class) VALUES"
        " ('cs-open', 'alice', 'non_sensitive'), ('cs-closed', 'alice', 'sensitive')"
    )
    cur.execute(
        "INSERT INTO circles (project_id, circle_id, owner_id) VALUES"
        " ('cs-open', 'lab', 'alice'), ('cs-closed', 'lab', 'alice')"
    )
    cur.execute(
        "INSERT INTO circle_members (project_id, circle_id, user_id, added_by) VALUES"
        " ('cs-open', 'lab', 'carol', 'alice'), ('cs-open', 'lab', 'mallory', 'bob'),"
        " ('cs-closed', 'lab', 'carol', 'alice'), ('cs-closed', 'lab', 'mallory', 'bob')"
    )
    cur.execute(
        "INSERT INTO knowledge_graphs (graph_id, name, owner_id, project_id, kind) VALUES"
        " ('g-cs-open', 'cs-open-methods', 'alice', 'cs-open', 'research'),"
        " ('g-cs-other', 'cs-open-other', 'alice', 'cs-open', 'research'),"
        " ('g-cs-closed', 'cs-closed-methods', 'alice', 'cs-closed', 'research'),"
        " ('g-cs-own', 'cs-open-diary', 'alice', 'cs-open', 'personal'),"
        " ('g-cs-diary', 'cs-diary', 'alice', NULL, 'personal')"
    )
    return _TestPool(db_connection)


@pytest.fixture
def client(pool):
    app = FastAPI()
    app.state.umrs_db_pool = pool
    app.include_router(scientific_catalogs.router)
    app.include_router(knowledge_graphs.router)
    app.include_router(knowledge_proposals.router)
    return TestClient(app)


def _as(user: str, project: str) -> dict[str, str]:
    return {"X-User-ID": user, "X-Verified-Project-ID": project}


def _catalog(
    pool, project: str, members: list[str], *, access=(), confirmed=None, version="1.0.0"
) -> str:
    """A stored catalog; *access* is written past the gate. Every entry is
    confirmed unless *confirmed* says otherwise."""
    store = ScientificCatalogStore(pool.getconn())
    spec = CatalogSpec(
        project_id=project, name="methods", version=version, member_graph_ids=members
    )
    row = store.create(spec=spec, owner_id="alice")
    if access:
        decided = access if confirmed is None else confirmed
        store.set_access(row["catalog_id"], list(access), confirmed=decided)
    return row["catalog_id"]


def _reads(client, graph_id: str, user="dana", project="cs-other") -> bool:
    """Do the graph's detail and the listing both show it? They must agree."""
    headers = _as(user, project)
    status = client.get(f"{_GRAPHS}/{graph_id}", headers=headers).status_code
    listed = client.get(_GRAPHS, headers=headers).json()["graphs"]
    shown = graph_id in {g["graph_id"] for g in listed}
    assert shown is (status == 200), (status, shown)
    return shown


class TestShareGate:
    def _put(self, client, catalog_id, user, project, entry):
        return client.put(
            f"{_CATALOGS}/{catalog_id}/access",
            json={"access": [entry]},
            headers=_as(user, project),
        )

    def test_owner_and_class_decide_an_outside_share(self, client, pool):
        opened, closed = _catalog(pool, "cs-open", []), _catalog(pool, "cs-closed", [])
        answers = [
            self._put(client, opened, "bob", "cs-open", "project:cs-other").status_code,
            self._put(client, closed, "alice", "cs-closed", "project:cs-other").status_code,
            self._put(client, opened, "alice", "cs-open", "project:cs-other").status_code,
        ]
        assert answers == [403, 403, 200]

    def test_a_circle_holding_an_outsider_is_outside(self, client, pool):
        closed = _catalog(pool, "cs-closed", [])
        resp = self._put(client, closed, "bob", "cs-closed", "circle:cs-closed/lab")
        assert resp.status_code == 403, resp.text

    def test_create_patch_and_a_new_version_share_nothing(self, client, pool):
        """The access route is the only way to share: the other writes take
        no list, and a new version does not inherit the list before it."""
        _catalog(pool, "cs-open", [], access=["project:cs-other"])
        body = {"project_id": "cs-open", "name": "methods", "version": "2.0.0"}
        made = client.post(
            _CATALOGS, json={**body, "access": ["system"]}, headers=_as("bob", "cs-open")
        )
        assert made.status_code == 201, made.text
        assert made.json()["access"] == []
        patched = client.patch(
            f"{_CATALOGS}/{made.json()['catalog_id']}",
            json={"licence": "CC-BY-4.0", "access": ["system"]},
            headers=_as("bob", "cs-open"),
        )
        assert patched.status_code == 200, patched.text
        assert patched.json()["access"] == []


class TestCatalogGrantsRead:
    """dana is verified into cs-other and is no member of alice's projects."""

    def test_the_audience_reads_the_member_graph_and_no_other(self, client, pool):
        _catalog(pool, "cs-open", ["g-cs-open"], access=["project:cs-other"])
        assert _reads(client, "g-cs-open")
        assert not _reads(client, "g-cs-other")
        assert not _reads(client, "g-cs-open", "erin", "cs-third")
        content = client.get(f"{_GRAPHS}/g-cs-open/content", headers=_as("dana", "cs-other"))
        assert content.status_code == 200, content.text

    def test_a_catalog_cannot_grant_another_projects_graph(self, client, pool):
        """dana lists alice's graph in a catalog of her own project."""
        cur = pool.getconn().cursor()
        cur.execute(
            "INSERT INTO projects (project_id, owner_id, data_class)"
            " VALUES ('cs-other', 'dana', 'non_sensitive')"
        )
        _catalog(pool, "cs-other", ["g-cs-open"], access=["user:dana", "project:cs-other"])
        assert not _reads(client, "g-cs-open")

    @pytest.mark.parametrize("graph_id", ["g-cs-own", "g-cs-diary"])
    def test_a_personal_graph_is_never_granted(self, client, pool, graph_id):
        _catalog(pool, "cs-open", ["g-cs-own", "g-cs-diary"], access=["system"])
        assert not _reads(client, graph_id)

    def test_a_retired_catalog_grants_nothing(self, client, pool):
        catalog_id = _catalog(pool, "cs-open", ["g-cs-open"], access=["project:cs-other"])
        ScientificCatalogStore(pool.getconn()).retire(catalog_id)
        assert not _reads(client, "g-cs-open")

    def test_a_sensitive_project_grants_only_its_own_members(self, client, pool):
        """A share stored before the gate: dana keeps the catalog row, not
        the graph. carol, a live member, reads it from her other project."""
        catalog_id = _catalog(
            pool, "cs-closed", ["g-cs-closed"], access=["project:cs-other", "user:carol"]
        )
        assert not _reads(client, "g-cs-closed")
        assert _reads(client, "g-cs-closed", "carol", "cs-third")
        row = client.get(f"{_CATALOGS}/{catalog_id}", headers=_as("dana", "cs-other"))
        assert row.status_code == 200, row.text

    def test_the_class_is_read_again_at_read_time(self, client, pool):
        _catalog(pool, "cs-open", ["g-cs-open"], access=["project:cs-other"])
        assert _reads(client, "g-cs-open")
        pool.getconn().cursor().execute(
            "UPDATE projects SET data_class = 'sensitive' WHERE project_id = 'cs-open'"
        )
        assert not _reads(client, "g-cs-open")

    def test_a_retired_project_grants_nothing(self, client, pool):
        """Its own members lose their live membership; so does the audience."""
        _catalog(pool, "cs-open", ["g-cs-open"], access=["project:cs-other"])
        assert _reads(client, "g-cs-open")
        pool.getconn().cursor().execute(
            "UPDATE projects SET status = 'retired' WHERE project_id = 'cs-open'"
        )
        assert not _reads(client, "g-cs-open")

    def test_an_old_share_grants_no_outsider_until_the_owner_confirms(self, client, pool):
        """bob stored it under the old rule, for the catalog row only. His
        own PUT of the same list does not confirm it; alice's does."""
        entries = ["project:cs-other", "user:carol"]
        catalog_id = _catalog(pool, "cs-open", ["g-cs-open"], access=entries, confirmed=[])
        row = client.get(f"{_CATALOGS}/{catalog_id}", headers=_as("dana", "cs-other"))
        assert row.status_code == 200, row.text
        assert not _reads(client, "g-cs-open")
        assert _reads(client, "g-cs-open", "carol", "cs-third")
        for user, opened in (("bob", False), ("alice", True)):
            resp = client.put(
                f"{_CATALOGS}/{catalog_id}/access",
                json={"access": entries},
                headers=_as(user, "cs-open"),
            )
            assert resp.status_code == 200, resp.text
            assert _reads(client, "g-cs-open") is opened

    def test_a_project_without_a_record_grants_nothing(self, client, pool):
        pool.getconn().cursor().execute(
            "INSERT INTO knowledge_graphs (graph_id, name, owner_id, project_id)"
            " VALUES ('g-cs-ghost', 'cs-ghost', 'alice', 'cs-ghost')"
        )
        _catalog(pool, "cs-ghost", ["g-cs-ghost"], access=["project:cs-other"])
        assert not _reads(client, "g-cs-ghost")

    def test_a_circle_of_the_project_admits_only_insiders(self, client, pool):
        """mallory is on the roster of cs-open/lab and is no member."""
        _catalog(pool, "cs-open", ["g-cs-open"], access=["circle:cs-open/lab"])
        assert _reads(client, "g-cs-open", "carol", "cs-third")
        assert not _reads(client, "g-cs-open", "mallory", "cs-third")

    def test_the_owner_sees_the_catalog_among_the_graphs_readers(self, client, pool):
        catalog_id = _catalog(pool, "cs-open", ["g-cs-open"], access=["project:cs-other"])
        resp = client.put(
            f"{_GRAPHS}/g-cs-open/access", json={"access": []}, headers=_as("alice", "cs-open")
        )
        assert resp.status_code == 200, resp.text
        assert resp.json()["effective_readers"]["catalogs"] == [
            {
                "catalog_id": catalog_id,
                "access": ["project:cs-other"],
                "outside_access": ["project:cs-other"],
            }
        ]


class TestReadOnly:
    @pytest.fixture(autouse=True)
    def shared(self, pool):
        _catalog(pool, "cs-open", ["g-cs-open"], access=["project:cs-other"])

    @pytest.mark.parametrize(
        ("method", "path", "body"),
        [
            ("PATCH", "g-cs-open", {"status": "archived"}),
            ("PUT", "g-cs-open/access", {"access": ["user:dana"]}),
        ],
    )
    def test_the_audience_changes_nothing_on_the_graph(self, client, method, path, body):
        resp = client.request(
            method, f"{_GRAPHS}/{path}", json=body, headers=_as("dana", "cs-other")
        )
        assert resp.status_code in (403, 404), resp.text

    def test_the_audience_reads_proposals_but_files_none(self, client):
        url = f"{_GRAPHS}/g-cs-open/proposals"
        headers = _as("dana", "cs-other")
        assert client.get(url, headers=headers).status_code == 200
        refused = client.post(url, json={"reason": "x"}, headers=headers)
        assert refused.status_code == 403, refused.text
        assert "grants read only" in refused.text
        unknown = client.post(
            f"{_GRAPHS}/g-cs-other/proposals", json={"reason": "x"}, headers=headers
        )
        assert unknown.status_code == 404, unknown.text
        filed = client.post(url, json={"reason": "x"}, headers=_as("bob", "cs-open"))
        assert filed.status_code == 201, filed.text


class TestRetrievalAndArtifactsAgree:
    """Rows of cs-other that sit in alice's graphs, seen by dana."""

    @pytest.fixture
    def request_(self, pool):
        cur = pool.getconn().cursor()
        for graph_id in ("g-cs-open", "g-cs-closed"):
            cur.execute(
                "INSERT INTO knowledge_nodes (node_id, node_type, label, project_id, graph_id, content_hash)"
                " VALUES (%s, 'concept', 'c', 'cs-other', %s, 'h')",
                (f"n-{graph_id}", graph_id),
            )
            cur.execute(
                "INSERT INTO knowledge_artifacts"
                " (artifact_id, project_id, kind, source_ref, content_hash)"
                " VALUES (%s, 'cs-other', 'document', 'x', %s)",
                (f"a-{graph_id}", f"h-{graph_id}"),
            )
            cur.execute(
                "INSERT INTO knowledge_artifact_contributions"
                " (artifact_id, graph_id, project_id, user_id)"
                " VALUES (%s, %s, 'cs-other', 'dana')",
                (f"a-{graph_id}", graph_id),
            )
        for project, graph_id in (("cs-open", "g-cs-open"), ("cs-closed", "g-cs-closed")):
            _catalog(pool, project, [graph_id], access=["project:cs-other"])
        return SimpleNamespace(
            headers={"x-user-id": "dana", "x-verified-project-id": "cs-other"},
            app=SimpleNamespace(state=SimpleNamespace(umrs_db_pool=pool)),
            state=SimpleNamespace(),
        )

    def test_both_show_the_granted_graph_and_hide_the_other(self, request_, pool):
        hidden = rag_retrieve.hidden_graphs(request_, pool, "cs-other")
        listed = _artifact_scope.readable_artifact_graphs(request_, pool, "cs-other")
        assert (hidden, listed) == (("g-cs-closed",), ("g-cs-open",))

    def test_a_path_that_changes_something_sees_neither(self, request_, pool):
        graphs = _artifact_scope.readable_artifact_graphs(
            request_, pool, "cs-other", via_catalog=False
        )
        assert graphs == ()


@pytest.fixture
def two_connections(db_url):
    """Two sessions over one committed catalog and one committed graph."""
    pool = ThreadedConnectionPool(2, 4, db_url)
    first, second = pool.getconn(), pool.getconn()
    spec = CatalogSpec(project_id="cs-race", name="methods", catalog_id="scat-cs-race")
    ScientificCatalogStore(first).create(spec=spec, owner_id="alice")
    with first, first.cursor() as cur:
        cur.execute(
            "INSERT INTO knowledge_graphs (graph_id, name, owner_id, project_id, access)"
            " VALUES ('g-cs-race', 'cs-race', 'alice', 'cs-race', '[\"project:cs-other\"]')"
        )
    yield pool, first, second
    second.rollback()
    with first, first.cursor() as cur:
        cur.execute("DELETE FROM scientific_catalogs WHERE project_id = 'cs-race'")
        cur.execute("DELETE FROM knowledge_graphs WHERE project_id = 'cs-race'")
    pool.closeall()


def test_a_catalog_write_judged_on_a_changed_list_is_refused(two_connections):
    _, first, second = two_connections
    bob, alice = ScientificCatalogStore(first), ScientificCatalogStore(second)
    bob.set_access("scat-cs-race", ["project:cs-other"])
    judged = bob.get("scat-cs-race")
    alice.set_access("scat-cs-race", [])
    with pytest.raises(CatalogAccessChanged):
        bob.set_access("scat-cs-race", ["project:cs-other", "user:bob"], judged=judged)
    # the refused write holds no lock
    second.cursor().execute("SET LOCAL lock_timeout = '2s'")
    alice.set_access("scat-cs-race", ["user:carol"], judged=alice.get("scat-cs-race"))
    assert bob.get("scat-cs-race")["access"] == ["user:carol"]


def test_a_graph_write_judged_on_a_changed_list_is_refused(two_connections):
    registry = GraphRegistryStore(two_connections[0])
    judged = registry.get_graph("g-cs-race").access
    assert judged == ["project:cs-other"]
    registry.set_access("g-cs-race", [], judged=judged)
    with pytest.raises(GraphAccessChanged):
        registry.set_access("g-cs-race", ["project:cs-other", "user:bob"], judged=judged)
    assert registry.get_graph("g-cs-race").access == []


def test_the_catalogs_are_read_once_per_request(client, pool, monkeypatch):
    _catalog(pool, "cs-open", ["g-cs-open"], access=["project:cs-other"])
    reads = []
    read = _access._read_catalog_grants
    monkeypatch.setattr(
        _access, "_read_catalog_grants", lambda request: reads.append(1) or read(request)
    )
    assert client.get(_GRAPHS, headers=_as("dana", "cs-other")).status_code == 200
    assert reads == [1]


def test_unreadable_catalogs_grant_nothing():
    class _Broken:
        def getconn(self):
            return self

        def putconn(self, _conn):
            return None

        def cursor(self):
            raise RuntimeError("relation does not exist")

    state = SimpleNamespace(umrs_db_pool=_Broken())
    assert _access.catalog_grants(SimpleNamespace(app=SimpleNamespace(state=state))) == ()
    assert _access.catalog_grants(SimpleNamespace()) == ()
