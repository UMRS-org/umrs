"""ADR-118 D-3 and D-8 for Scientific Catalogs on real Postgres.

The fake-connection tests script every read; these run the gate's own SQL
over the migrated schema, through the routes. Rows are
written in the test's transaction, which ``db_connection`` rolls back.
"""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from umrs.api import _access, scientific_catalogs
from umrs.scientific_catalogs.store import CatalogSpec, ScientificCatalogStore

pytestmark = pytest.mark.integration

_CATALOGS = "/umrs/scientific-catalogs"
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
    return _TestPool(db_connection)


@pytest.fixture
def client(pool):
    app = FastAPI()
    app.state.umrs_db_pool = pool
    app.include_router(scientific_catalogs.router)
    return TestClient(app)


def _as(user: str, project: str) -> dict[str, str]:
    return {"X-User-ID": user, "X-Verified-Project-ID": project}


def _catalog(pool, project: str, members: list[str], *, access=(), version="1.0.0") -> str:
    """A stored catalog; *access* is written past the gate, as before it."""
    store = ScientificCatalogStore(pool.getconn())
    spec = CatalogSpec(
        project_id=project, name="methods", version=version, member_graph_ids=members
    )
    row = store.create(spec=spec, owner_id="alice")
    if access:
        store.set_access(row["catalog_id"], list(access))
    return row["catalog_id"]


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
