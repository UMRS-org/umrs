"""A project's own provider list: storage, the PATCH actions and the reader.

Before this change ``PATCH /umrs/projects/{id}`` knew no ``allow_provider``
or ``remove_provider`` action (400) and ``umrs.shared.project_providers``
did not exist, so every test here fails on the old code.

Pinned:

* only the owner or an admin changes the list; a member is refused (403)
  and nothing is stored or audited;
* a wildcard, userinfo, a scheme other than http(s) and anything that is
  not one public host are refused (400); a port and a path are dropped and
  the answer names the stored host;
* every change writes one audit event that names who, which project and
  which host;
* the reader is per project, reads at call time, and raises when it cannot
  read (the gates turn that into a refusal).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from test_api_projects import _client, _Conn, _headers
from umrs.api.projects import ProjectStore
from umrs.shared import project_providers as pp

HOST = "api.example-provider.com"


class _ListConn(_Conn):
    """The projects fake plus the ``project_allowed_providers`` table."""

    def __init__(self):
        super().__init__()
        self.providers: dict[tuple[str, str], str] = {}
        self.broken = False

    def _handle_metadata_query(self, sql, params, cur) -> bool:
        if "project_allowed_providers" not in sql:
            return super()._handle_metadata_query(sql, params, cur)
        if self.broken:
            raise RuntimeError('relation "project_allowed_providers" does not exist')
        verb = sql.lstrip().split()[0].upper()
        getattr(self, f"_providers_{verb.lower()}")(params, cur)
        return True

    def _providers_select(self, params, cur) -> None:
        cur._result = sorted((h,) for (p, h) in self.providers if p == params[0])

    def _providers_insert(self, params, cur) -> None:
        self.providers.setdefault((params[0], params[1]), params[2])
        cur._result = []

    def _providers_delete(self, params, cur) -> None:
        self.providers.pop((params[0], params[1]), None)
        cur._result = []


@pytest.fixture
def audit_events(monkeypatch) -> list[tuple[str, dict]]:
    from umrs.api import audit_events

    events: list[tuple[str, dict]] = []
    monkeypatch.setattr(audit_events, "emit_audit", lambda event, **kw: events.append((event, kw)))
    return events


@pytest.fixture
def conn() -> _ListConn:
    conn = _ListConn()
    ProjectStore(conn).create("proj-s", owner_id="alice")
    ProjectStore(conn).create("proj-other", owner_id="alice")
    return conn


def _patch(conn, action, host, user="alice", admin=False, project="proj-s"):
    return _client(ProjectStore(conn)).patch(
        f"/umrs/projects/{project}",
        json={"action": action, "host": host},
        headers=_headers(user, admin=admin),
    )


class TestOwnerChangesTheList:
    @pytest.mark.usefixtures("audit_events")
    def test_allow_stores_the_host_and_answers_the_list(self, conn) -> None:
        resp = _patch(conn, "allow_provider", HOST)
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["provider"] == {
            "action": "allow_provider",
            "host": HOST,
            "changed": True,
            "allowed_providers": [HOST],
        }
        assert body["project"]["allowed_providers"] == [HOST]
        assert body["project"]["data_class"] == "sensitive"  # the class is untouched
        assert conn.providers == {("proj-s", HOST): "alice"}

    def test_allow_is_audited_with_actor_project_and_host(self, conn, audit_events) -> None:
        _patch(conn, "allow_provider", HOST)
        ((event, kw),) = audit_events
        assert event == "project.provider_allowed"
        assert (kw["actor"], kw["project_id"], kw["outcome"]) == ("alice", "proj-s", "success")
        assert kw["details"] == {
            "host": HOST,
            "changed": True,
            "data_class": "sensitive",
            "owner_id": "alice",
            "by_admin": False,
        }

    def test_remove_deletes_the_host_and_is_audited(self, conn, audit_events) -> None:
        _patch(conn, "allow_provider", HOST)
        resp = _patch(conn, "remove_provider", HOST)
        assert resp.json()["provider"]["allowed_providers"] == []
        assert conn.providers == {}
        event, kw = audit_events[-1]
        assert event == "project.provider_removed"
        assert (kw["actor"], kw["details"]["host"], kw["details"]["changed"]) == (
            "alice",
            HOST,
            True,
        )

    def test_admin_change_names_the_admin(self, conn, audit_events) -> None:
        resp = _patch(conn, "allow_provider", HOST, user="root", admin=True)
        assert resp.status_code == 200
        ((_event, kw),) = audit_events
        assert (kw["actor"], kw["details"]["by_admin"], kw["details"]["owner_id"]) == (
            "root",
            True,
            "alice",
        )
        assert conn.providers == {("proj-s", HOST): "root"}

    @pytest.mark.usefixtures("audit_events")
    def test_repeating_a_change_is_not_a_second_entry(self, conn) -> None:
        _patch(conn, "allow_provider", HOST)
        again = _patch(conn, "allow_provider", HOST)
        gone = _patch(conn, "remove_provider", "other.example.org")
        assert (again.json()["provider"]["changed"], gone.json()["provider"]["changed"]) == (
            False,
            False,
        )
        assert list(conn.providers) == [("proj-s", HOST)]

    def test_audit_record_reaches_the_audit_log(self, conn, monkeypatch) -> None:
        """Through the real emitter: the row lands in the audit trail."""
        from umrs.api import audit_events as audit_module
        from umrs.api.audit_events import query_audit_events

        monkeypatch.setattr(audit_module, "_audit_store", None)
        ProjectStore(conn).create("proj-audit-pl", owner_id="carol-pl")
        _patch(conn, "allow_provider", HOST, user="carol-pl", project="proj-audit-pl")
        found = query_audit_events(event="project.provider_allowed", actor="carol-pl")
        assert found and found[0]["project_id"] == "proj-audit-pl"
        assert found[0]["details"]["host"] == HOST

    def test_get_carries_the_list(self, conn) -> None:
        _patch(conn, "allow_provider", HOST)
        client = _client(ProjectStore(conn))
        mine = client.get("/umrs/projects/proj-s", headers=_headers("alice")).json()
        other = client.get("/umrs/projects/proj-other", headers=_headers("alice")).json()
        assert mine["project"]["allowed_providers"] == [HOST]
        assert other["project"]["allowed_providers"] == []

    def test_get_says_null_when_the_list_is_unreadable(self, conn) -> None:
        conn.broken = True
        got = _client(ProjectStore(conn)).get("/umrs/projects/proj-s", headers=_headers("alice"))
        assert got.status_code == 200
        assert got.json()["project"]["allowed_providers"] is None

    def test_a_committed_change_is_audited_even_if_the_read_back_fails(
        self, conn, audit_events
    ) -> None:
        original = conn.commit

        def commit_then_break() -> None:
            original()
            conn.broken = True

        conn.commit = commit_then_break
        resp = _patch(conn, "allow_provider", HOST)
        assert resp.status_code == 200
        assert resp.json()["provider"]["allowed_providers"] is None
        assert ("proj-s", HOST) in conn.providers
        assert [event for event, _kw in audit_events] == ["project.provider_allowed"]

    def test_the_project_row_is_locked_for_the_change(self, conn) -> None:
        seen: list[str] = []
        original = conn._handle

        def recording(sql, params, cur) -> None:
            seen.append(sql)
            original(sql, params, cur)

        conn._handle = recording
        _patch(conn, "allow_provider", HOST)
        assert any("FROM projects" in sql and "FOR UPDATE" in sql for sql in seen)

    def test_the_list_is_capped(self, conn, audit_events) -> None:
        for n in range(pp.MAX_PROVIDER_HOSTS):
            conn.providers[("proj-s", f"h{n}.example.org")] = "alice"
        resp = _patch(conn, "allow_provider", HOST)
        assert resp.status_code == 400
        assert "provider_list_full" in resp.text
        assert ("proj-s", HOST) not in conn.providers and audit_events == []


class TestWhoMayChangeIt:
    @pytest.mark.parametrize("action", ["allow_provider", "remove_provider"])
    def test_a_member_is_refused(self, conn, audit_events, action) -> None:
        """A project member who is not the owner: 403, nothing stored or
        removed, nothing audited."""
        conn.providers[("proj-s", "kept.example.org")] = "alice"
        host = HOST if action == "allow_provider" else "kept.example.org"
        member = {**_headers("mallory"), "X-Verified-Project-ID": "proj-s"}
        resp = _client(ProjectStore(conn)).patch(
            "/umrs/projects/proj-s", json={"action": action, "host": host}, headers=member
        )
        assert resp.status_code == 403
        assert conn.providers == {("proj-s", "kept.example.org"): "alice"}
        assert audit_events == []

    def test_an_unknown_project_is_404(self, conn) -> None:
        assert _patch(conn, "allow_provider", HOST, project="ghost").status_code == 404

    def test_an_owner_changes_only_the_named_project(self, conn) -> None:
        _patch(conn, "allow_provider", HOST, project="proj-other")
        assert list(conn.providers) == [("proj-other", HOST)]


REFUSED_ENTRIES = [
    "*.example-provider.com",
    "*",
    "api.*.com",
    "https://*.example-provider.com",
    "https://user:secret@api.example-provider.com",
    "user@api.example-provider.com",
    "ftp://api.example-provider.com",
    "ssh://api.example-provider.com",
    "file:///etc/passwd",
    "javascript://api.example-provider.com",
    "https://api.example-provider.com/v1?key=1",
    "https://api.example-provider.com/#frag",
    "api.example-provider.com, other.example.org",
    "api.example-provider.com other.example.org",
    ".example-provider.com",
    "api..example-provider.com",
    "api.ex\u0430mple-provider.com",  # a Cyrillic letter: write the xn-- form
    "https://api.example-provider.com\\@attacker.example",
    "https://api.example-provider.com:notaport",
    "localhost",
    "internal-relay",
    "127.0.0.1",
    "10.4.0.7",
    "169.254.169.254",
    "::1",
    "db.internal",
    "a.localhost",
    "host.containers.internal",
    "printer.local",
    "100.64.0.1",  # shared address space
    "2606:4700::1111%eth0",  # a scoped address
    "0x7f.0.0.1",  # a number to some resolvers, not a name
    "127.1",
    "2130706433",
    "",
    "   ",
]


class TestRefusedEntries:
    @pytest.mark.parametrize("entry", REFUSED_ENTRIES)
    def test_entry_is_refused_and_nothing_changes(self, conn, audit_events, entry) -> None:
        resp = _patch(conn, "allow_provider", entry)
        assert resp.status_code == 400, resp.text
        assert "provider_host_refused" in resp.text
        assert conn.providers == {} and audit_events == []

    def test_a_missing_host_is_refused(self, conn) -> None:
        resp = _client(ProjectStore(conn)).patch(
            "/umrs/projects/proj-s", json={"action": "allow_provider"}, headers=_headers("alice")
        )
        assert resp.status_code == 400

    def test_a_refusal_never_echoes_a_credential(self, conn) -> None:
        resp = _patch(conn, "allow_provider", "https://user:hunter2@api.example-provider.com")
        assert "hunter2" not in resp.text

    @pytest.mark.parametrize(
        ("entry", "stored"),
        [
            ("API.Example-Provider.COM", HOST),
            ("https://api.example-provider.com", HOST),
            ("https://api.example-provider.com:8443/v1", HOST),  # a port is not kept
            ("api.example-provider.com:8443", HOST),
            ("http://api.example-provider.com/", HOST),
            ("api.example-provider.com.", HOST),
            ("xn--exmple-provider-9jj.com", "xn--exmple-provider-9jj.com"),
            ("203.0.113.9", None),  # a documentation range is not global
            ("8.8.8.8", "8.8.8.8"),
        ],
    )
    def test_what_is_stored_is_the_bare_host(self, entry, stored) -> None:
        if stored is None:
            with pytest.raises(pp.ProviderEntryError):
                pp.provider_entry_host(entry)
        else:
            assert pp.provider_entry_host(entry) == stored


# ── the reader every gate uses ─────────────────────────────────────────────


class _Pool:
    def __init__(self, table=None, fail=False):
        self.table, self.fail, self.returned = table or {}, fail, 0

    def getconn(self):
        return SimpleNamespace(cursor=lambda: _ReadCursor(self))

    def putconn(self, _conn):
        self.returned += 1


class _ReadCursor:
    def __init__(self, pool):
        self._pool, self._rows = pool, []

    def execute(self, sql, params):
        if self._pool.fail:
            raise RuntimeError("relation does not exist")
        assert "project_allowed_providers" in sql and "project_id = %s" in sql
        self._rows = [(h,) for h in sorted(self._pool.table.get(params[0], ()))]

    def fetchall(self):
        return self._rows


class TestReader:
    def test_reads_only_the_named_project(self) -> None:
        pool = _Pool({"proj-s": {HOST}, "proj-b": {"b.example.org"}})
        assert pp.allowed_provider_hosts(pool, "proj-s") == frozenset({HOST})
        assert pool.returned == 1

    def test_a_removal_is_seen_by_the_next_call(self) -> None:
        pool = _Pool({"proj-s": {HOST}})
        assert pp.project_allows_host(pool, "proj-s", f"https://{HOST}/v1")
        pool.table["proj-s"].clear()
        assert not pp.project_allows_host(pool, "proj-s", f"https://{HOST}/v1")

    def test_another_projects_entry_allows_nothing(self) -> None:
        pool = _Pool({"proj-b": {HOST}})
        assert not pp.project_allows_host(pool, "proj-s", f"https://{HOST}")

    @pytest.mark.parametrize("pool", [None, _Pool(fail=True)])
    def test_an_unreadable_list_raises_and_refuses(self, pool) -> None:
        with pytest.raises(pp.ProviderListUnreadable):
            pp.allowed_provider_hosts(pool, "proj-s")
        assert not pp.project_allows_host(pool, "proj-s", f"https://{HOST}")

    def test_the_connection_is_returned_after_a_failure(self) -> None:
        pool = _Pool(fail=True)
        pp.project_allows_host(pool, "proj-s", f"https://{HOST}")
        assert pool.returned == 1

    @pytest.mark.parametrize("project", ["", None])
    def test_no_project_allows_nothing(self, project) -> None:
        assert not pp.project_allows_host(_Pool({"": {HOST}}), project, f"https://{HOST}")

    @pytest.mark.parametrize("stored", ["localhost", "10.4.0.7", "relay.internal", "A.Example.com"])
    def test_a_hand_written_row_the_api_would_refuse_is_left_out(self, stored) -> None:
        pool = _Pool({"proj-s": {stored, HOST}})
        assert pp.allowed_provider_hosts(pool, "proj-s") == frozenset({HOST})
        assert not pp.project_allows_host(pool, "proj-s", f"http://{stored}:8000")

    def test_a_stored_wildcard_row_matches_nothing(self) -> None:
        """A row written past the API (the CHECK forbids it) is still inert."""
        pool = _Pool({"proj-s": {"*", "*.example-provider.com", ".example-provider.com"}})
        assert not pp.project_allows_host(pool, "proj-s", f"https://{HOST}")


def test_the_migration_creates_the_table_the_code_reads() -> None:
    from pathlib import Path

    import umrs.migrations as migrations

    (path,) = Path(migrations.__file__).parent.glob("*_project_allowed_providers.sql")
    sql = path.read_text()
    assert "CREATE TABLE IF NOT EXISTS project_allowed_providers" in sql
    assert "PRIMARY KEY (project_id, host)" in sql
    assert "REFERENCES projects (project_id) ON DELETE CASCADE" in sql
