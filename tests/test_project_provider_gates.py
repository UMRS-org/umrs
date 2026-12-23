"""One function at every server gate: "may this project's data go to this host?"

A sensitive project reaches a public provider only when the provider's exact
host is on the project's own list. Before this change no gate knew the list,
so every "allowed host passes" test below fails on the old code (403), and
the neighbour tests pin that nothing next to the allowed host passes.

The gates, each exercised with the same allowed host and the same
neighbours:

* lease creation: ``api.infer_leases._refuse_class``;
* the proxy's sandbox check, workstation check and site-model relay
  (``infer_proxy/app.py``), through the real ASGI app;
* the registry route: ``shared.endpoint_locality.row_admitted`` and
  ``orchestrator.registry_route.gate_rows``.

Also pinned: an unreadable list refuses at each gate, a removal takes effect
on the next request (a lease issued before it included), a sealed row whose
request URL and pinned host disagree is refused, and external literature
search still reads only the class.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from test_infer_proxy import _app, _lease, _request
from test_infer_proxy_site import _post, _registry, _site_app
from test_infer_workstation_lease import _Harness, _ws_lease
from umrs.api import infer_leases
from umrs.orchestrator import registry_route
from umrs.shared import endpoint_locality
from umrs.shared import project_providers as pp
from umrs.shared.site_source import SITE_SOURCE_ID

HOST = "api.example-provider.com"
ALLOWED = f"https://{HOST}"
LOOKALIKE = "api.ex\u0430mple-provider.com"  # a Cyrillic "a"

# Hosts that are not the allowed one, however close they look.
NEIGHBOUR_HOSTS = {
    "shares the suffix": "xapi.example-provider.com",
    "a subdomain of it": "eu.api.example-provider.com",
    "its parent": "example-provider.com",
    "shares the prefix": "api.example-provider.com.attacker.example",
    "prefix without a dot": "api.example-provider.computer",
    "an IP for the same name": "104.18.2.161",
    "a trailing dot": "api.example-provider.com.",
    "mixed case": "API.Example-Provider.com",
    "a look-alike, raw": LOOKALIKE,
    "a look-alike, punycode": LOOKALIKE.encode("idna").decode(),
    "userinfo in front": "api.example-provider.com@attacker.example",
    "a wildcard": "*.example-provider.com",
}
NEIGHBOURS = pytest.mark.parametrize("neighbour", NEIGHBOUR_HOSTS.values(), ids=NEIGHBOUR_HOSTS)


class _Lists:
    """The ``project_allowed_providers`` table, as every gate reads it."""

    def __init__(self):
        self.table: dict[str, set[str]] = {}
        self.unreadable = False
        self.asked: list[str] = []

    def read(self, _pool, project):
        self.asked.append(project)
        if self.unreadable:
            raise pp.ProviderListUnreadable("no table")
        return frozenset(self.table.get(project, ()))


@pytest.fixture
def lists(monkeypatch) -> _Lists:
    """proj-secret allows HOST. The reader is replaced in the one module all
    gates call, so a gate that does not ask it cannot pass an allowed host."""
    lists = _Lists()
    lists.table["proj-secret"] = {HOST}
    monkeypatch.setattr(pp, "allowed_provider_hosts", lists.read)
    monkeypatch.delenv("UMRS_INSTITUTIONAL_PROVIDER_HOSTS", raising=False)
    return lists


@pytest.mark.parametrize("target", [f"https://{HOST}/v1", f"https://{HOST}:8443/v1", f"{HOST}:4000"])
def test_any_port_of_the_host_is_the_host(target) -> None:
    """A port is not part of an entry."""
    assert pp.destination_host(target) == HOST


@NEIGHBOURS
def test_a_neighbour_is_never_the_host(neighbour) -> None:
    assert pp.destination_host(f"https://{neighbour}/v1") != HOST


@pytest.mark.parametrize(
    "odd",
    [
        f"ftp://{HOST}",
        f"https://{HOST}:0x50",
        f"https://{HOST}:",
        "",
        None,
        # spellings two URL parsers may read differently
        f" https://{HOST}",
        f"https://{HOST}\\.attacker.example",
        f"https://{HOST}\t/",
    ],
)
def test_an_odd_spelling_has_no_destination(odd) -> None:
    assert pp.destination_host(odd) == ""


# ── gate 1: lease creation ─────────────────────────────────────────────────


def _meta(host_url: str, name: str = "openai-main", base_url: str | None = None):
    return SimpleNamespace(
        name=name,
        provider_kind="openai",
        allow_host=host_url,
        base_url=(host_url + "/v1") if base_url is None else base_url,
    )


def _lease_gate(monkeypatch, project: str, *metas) -> str:
    """``""`` when the lease gate admits, else the refusal text."""
    classes = {"proj-secret": "sensitive", "proj-two": "sensitive"}
    monkeypatch.setattr(
        infer_leases, "data_class_for_project", lambda _p, pid: classes.get(pid, "")
    )
    try:
        infer_leases._refuse_class(object(), project, list(metas))
    except HTTPException as exc:
        assert exc.status_code == 403
        return str(exc.detail)
    return ""


@pytest.mark.usefixtures("lists")
class TestLeaseGate:
    def test_allowed_host_passes(self, monkeypatch) -> None:
        assert _lease_gate(monkeypatch, "proj-secret", _meta(ALLOWED)) == ""
        assert _lease_gate(monkeypatch, "proj-secret", _meta(f"{ALLOWED}:8443")) == ""

    @NEIGHBOURS
    def test_neighbour_is_refused(self, monkeypatch, neighbour) -> None:
        refusal = _lease_gate(monkeypatch, "proj-secret", _meta(f"https://{neighbour}"))
        assert "source_class_refused" in refusal

    def test_only_the_unlisted_source_is_named(self, monkeypatch) -> None:
        refusal = _lease_gate(
            monkeypatch,
            "proj-secret",
            _meta(ALLOWED, name="listed"),
            _meta("https://api.other-provider.example", name="unlisted"),
        )
        assert "['unlisted']" in refusal

    def test_another_projects_list_does_not_help(self, monkeypatch) -> None:
        assert "source_class_refused" in _lease_gate(monkeypatch, "proj-two", _meta(ALLOWED))

    def test_unreadable_list_refuses(self, monkeypatch, lists) -> None:
        lists.unreadable = True
        assert "source_class_refused" in _lease_gate(monkeypatch, "proj-secret", _meta(ALLOWED))

    def test_a_name_is_not_a_host(self, monkeypatch) -> None:
        """A source renamed to the allowed host's name, at another host."""
        renamed = _meta("https://api.attacker.example", name=HOST)
        assert "source_class_refused" in _lease_gate(monkeypatch, "proj-secret", renamed)

    def test_request_url_and_pinned_host_must_agree(self, monkeypatch) -> None:
        split = _meta(ALLOWED, base_url="https://api.attacker.example/v1")
        assert "source_class_refused" in _lease_gate(monkeypatch, "proj-secret", split)


# ── gates 2 and 3: the proxy's sandbox and workstation checks ──────────────


def _sandbox(monkeypatch, allow_host: str, project: str = "proj-secret"):
    """(response, upstream calls seen) for a sandbox lease of a sensitive project."""
    monkeypatch.setattr("umrs.infer_proxy.app.data_class_for_project", lambda _p, _pr: "sensitive")
    lease = _lease(project=project, owner_id="alice")
    app, seen, _broker = _app(monkeypatch, lease=lease, allow_host=allow_host)
    resp = _request(
        app,
        "POST",
        "/s/sess-1/v1/chat/completions",
        json={"model": "m"},
        headers={"authorization": "Bearer tok-session"},
    )
    return resp, seen


def _workstation(monkeypatch, allow_host: str, project: str = "proj-secret"):
    h = _Harness(monkeypatch, _ws_lease(project=project), allow_host=allow_host)
    h.classes["proj-two"] = "sensitive"
    return h.call(), h.upstream


ROUTES = pytest.mark.parametrize("route", [_sandbox, _workstation], ids=["sandbox", "workstation"])


def _refused(resp) -> bool:
    return (resp.status_code, resp.json()["error"]) == (403, "source_class_refused")


@ROUTES
@pytest.mark.usefixtures("lists")
class TestProxyRoutes:
    def test_allowed_host_passes(self, monkeypatch, lists, route) -> None:
        resp, upstream = route(monkeypatch, ALLOWED)
        assert resp.status_code == 200, resp.text
        assert upstream and lists.asked == ["proj-secret"]

    @NEIGHBOURS
    def test_neighbour_is_refused(self, monkeypatch, route, neighbour) -> None:
        resp, upstream = route(monkeypatch, f"https://{neighbour}")
        assert _refused(resp), resp.text
        assert not upstream

    def test_another_projects_list_does_not_help(self, monkeypatch, route) -> None:
        resp, upstream = route(monkeypatch, ALLOWED, project="proj-two")
        assert _refused(resp) and not upstream

    def test_unreadable_list_refuses(self, monkeypatch, lists, route) -> None:
        lists.unreadable = True
        resp, upstream = route(monkeypatch, ALLOWED)
        assert _refused(resp) and not upstream



@ROUTES
def test_no_database_refuses(monkeypatch, route) -> None:
    """The real reader with the proxy's pool absent: fail closed."""
    monkeypatch.delenv("UMRS_INSTITUTIONAL_PROVIDER_HOSTS", raising=False)
    resp, upstream = route(monkeypatch, ALLOWED)
    assert _refused(resp) and not upstream


def test_a_lease_issued_before_a_removal_is_refused_after_it(monkeypatch, lists) -> None:
    """The list is read on every request, never copied into the lease."""
    h = _Harness(monkeypatch, _ws_lease(project="proj-secret"), allow_host=ALLOWED)
    assert h.call().status_code == 200
    lists.table["proj-secret"].discard(HOST)
    assert _refused(h.call())
    assert len(h.upstream) == 1


@pytest.mark.usefixtures("lists")
@pytest.mark.parametrize("workstation", [False, True], ids=["sandbox", "workstation"])
def test_a_row_sent_elsewhere_than_its_pinned_host_is_refused(
    monkeypatch, workstation
) -> None:
    """The request URL comes from ``base_url``, the pin from ``allow_host``:
    a row where they differ has no single destination to allow."""
    from umrs.infer_proxy import app as proxy_app

    full = SimpleNamespace(
        owner="alice",
        provider_kind="openai",
        allow_host=ALLOWED,
        base_url="https://api.attacker.example/v1",
    )
    lease = _ws_lease(project="proj-secret") if workstation else _lease(project="proj-secret")
    monkeypatch.setattr(proxy_app, "data_class_for_project", lambda _p, _pr: "sensitive")
    assert proxy_app._gate_refusal(None, lease, full) == "source_class_refused"
    full.base_url = ALLOWED + "/v1"
    assert proxy_app._gate_refusal(None, lease, full) == ""


# ── gate 4: the proxy's site-model relay ───────────────────────────────────


def _site(monkeypatch, host: str, project: str = "proj-a"):
    registry = _registry(
        **{
            "ep-pub": {
                "project_id": project,
                "model": "gpt-x",
                "host": host,
                "metadata": {"locality": "public"},
            }
        }
    )
    monkeypatch.setattr("umrs.infer_proxy.app.data_class_for_project", lambda _p, _pr: "sensitive")
    lease = _lease(source_ids=("src-a", SITE_SOURCE_ID), project=project, owner_id="alice")
    app, seen, _broker = _site_app(monkeypatch, registry=registry, lease=lease)
    return _post(app, model="gpt-x"), seen


class TestSiteRelay:
    @pytest.fixture(autouse=True)
    def _project_a_allows_the_host(self, lists) -> None:
        lists.table["proj-a"] = {HOST}

    def test_allowed_host_passes(self, monkeypatch) -> None:
        resp, seen = _site(monkeypatch, HOST)
        assert resp.status_code == 200, resp.text
        assert seen["url"] == f"http://{HOST}:4000/v1/chat/completions"

    @NEIGHBOURS
    def test_neighbour_is_refused(self, monkeypatch, neighbour) -> None:
        resp, seen = _site(monkeypatch, neighbour)
        assert _refused(resp) and seen == {}

    def test_an_internal_listener_stays_refused(self, monkeypatch) -> None:
        resp, seen = _site(monkeypatch, "10.4.0.7")
        assert _refused(resp) and seen == {}

    def test_another_projects_list_does_not_help(self, monkeypatch, lists) -> None:
        lists.table = {"proj-other": {HOST}}
        resp, seen = _site(monkeypatch, HOST)
        assert _refused(resp) and seen == {}

    def test_unreadable_list_refuses(self, monkeypatch, lists) -> None:
        lists.unreadable = True
        resp, seen = _site(monkeypatch, HOST)
        assert _refused(resp) and seen == {}


# ── gate 5: the registry route ─────────────────────────────────────────────


def _row(host: str, **meta):
    return SimpleNamespace(host=host, port=4000, metadata={"locality": "public", **meta})


def _admitted(host: str, project: str = "proj-secret") -> bool:
    return endpoint_locality.row_admitted(
        _row(host), "sensitive", project_id=project, pool=object()
    )


@pytest.mark.usefixtures("lists")
class TestRegistryRoute:
    def test_allowed_host_passes(self) -> None:
        assert _admitted(HOST)

    @NEIGHBOURS
    def test_neighbour_is_refused(self, neighbour) -> None:
        assert not _admitted(neighbour)

    def test_another_projects_list_does_not_help(self) -> None:
        assert not _admitted(HOST, project="proj-two")

    def test_unreadable_list_refuses(self, lists) -> None:
        lists.unreadable = True
        assert not _admitted(HOST)

    def test_no_project_named_refuses(self) -> None:
        assert not endpoint_locality.row_admitted(_row(HOST), "sensitive")

    @pytest.mark.parametrize("port", [None, "http", object()])
    def test_a_row_without_a_usable_port_refuses(self, port) -> None:
        row = SimpleNamespace(host=HOST, port=port, metadata={"locality": "public"})
        assert not endpoint_locality.row_admitted(
            row, "sensitive", project_id="proj-secret", pool=object()
        )

    def test_gate_rows_keeps_the_listed_row_only(self, monkeypatch) -> None:
        monkeypatch.setattr(endpoint_locality, "project_data_class", lambda _p, _pool: "sensitive")
        listed, unlisted = _row(HOST), _row("api.other-provider.example")
        own = SimpleNamespace(host="10.4.0.7", port=4000, metadata={})
        kept = registry_route.gate_rows([listed, unlisted, own], "proj-secret", pool=object())
        assert kept == [listed, own]
        assert registry_route.gate_rows([listed, unlisted], "proj-two", pool=object()) == []

    def test_other_classes_are_unchanged(self, lists) -> None:
        for data_class in ("non_sensitive", ""):
            assert endpoint_locality.row_admitted(_row("anything.example"), data_class)
        assert lists.asked == []


# ── other uses of the class do not read the list ───────────────────────────


def test_external_search_is_still_refused(monkeypatch, lists) -> None:
    """A sensitive project that allowed a provider host (and, to be sure, a
    search service's host) still may not send query text to external search."""
    from umrs.api import knowledge

    lists.table["proj-secret"] |= {"api.search-service.example"}
    monkeypatch.setenv("UMRS_KNOWLEDGE_EXTERNAL_SEARCH", "1")
    monkeypatch.setattr(
        "umrs.shared.project_data_class.data_class_for_project", lambda _p, _pr: "sensitive"
    )
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(umrs_db_pool=object())))
    with pytest.raises(HTTPException) as refused:
        knowledge._refuse_external_search(request, "proj-secret")
    assert refused.value.status_code == 403
    assert refused.value.detail["error"] == "external_search_restricted"
    assert lists.asked == []
