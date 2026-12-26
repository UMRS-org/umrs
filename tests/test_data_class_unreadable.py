"""A project's data class that cannot be read never opens the way outside.

Before 2026-12-26 the lookup answered ``""`` for a database error, a missing
right and an unknown project, and the checks before a public model provider
read ``""`` as "not sensitive": the request left the site. Each refusal here
fails on that code; the other tests pin that the site's own models go on.
"""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from test_infer_proxy import _FakePool
from test_infer_proxy_site import _post, _registry, _site_app
from test_infer_workstation_lease import ALICE, OWN, _Api, _Harness, _ws_lease
from umrs.api import chat, infer_leases, knowledge, llm, rag_service, vision
from umrs.jobs import knowledge_ocr_chain
from umrs.knowledge import ocr_stage
from umrs.migrations import MIGRATIONS_DIR
from umrs.orchestrator import registry_route
from umrs.orchestrator.endpoint_registry import EndpointRegistry
from umrs.pipeline_sdk.workflow import StepSpec
from umrs.server import step_router
from umrs.shared import endpoint_locality
from umrs.shared.project_data_class import (
    DATA_CLASS_UNREADABLE,
    DataClassUnreadable,
    data_class_for_project,
    sensitive_placement,
)

BROKEN = _FakePool(fail=True)


def _unreadable(*_a, **_k) -> str:
    raise DataClassUnreadable("p", "the database read failed")


# ── the lookup ────────────────────────────────────────────────────────────


@pytest.mark.parametrize("pool", [BROKEN, None])
def test_no_answer_is_an_error_not_a_class(pool):
    with pytest.raises(DataClassUnreadable, match="Try again") as caught:
        data_class_for_project(pool, "p")
    assert sensitive_placement(pool, "p") == (True, f" ({caught.value})")


def test_an_unregistered_project_is_told_to_register_and_placed_as_before():
    with pytest.raises(DataClassUnreadable, match="operator to register it") as caught:
        data_class_for_project(_FakePool({}), "default")
    assert "Try again" not in str(caught.value)
    assert sensitive_placement(_FakePool({}), "default") == (False, "")


def test_known_answers_are_unchanged():
    pool = _FakePool({"s": "sensitive", "o": "non_sensitive", "none": None})
    answers = [data_class_for_project(pool, p) for p in ("s", "o", "none", "")]
    assert answers == ["sensitive", "non_sensitive", "", ""]
    assert [sensitive_placement(pool, p)[0] for p in ("s", "o", "none", "")] == [
        True,
        False,
        False,
        False,
    ]


# ── the inference proxy ───────────────────────────────────────────────────


def test_the_site_route_refuses_the_public_row_only(monkeypatch):
    registry = _registry(
        **{"ep-1": {}, "ep-3": {"model": "gpt-x", "metadata": {"locality": "public"}}}
    )
    app, seen, broker = _site_app(monkeypatch, registry=registry, pool=BROKEN)
    res = _post(app, model="gpt-x")
    assert (res.status_code, res.json()["error"], seen) == (503, DATA_CLASS_UNREADABLE, {})
    assert res.headers["retry-after"]
    assert [a[1] for a in broker.audit] == ["deny"]
    assert _post(app, model="qwen3-8b").status_code == 200


def test_the_workstation_route_says_try_again(monkeypatch):
    harness = _Harness(monkeypatch, _ws_lease())
    monkeypatch.setattr("umrs.infer_proxy.app.data_class_for_project", _unreadable)
    resp = harness.call()
    assert (resp.status_code, resp.json()["error"]) == (503, DATA_CLASS_UNREADABLE)
    assert harness.upstream == []


def test_a_workstation_lease_is_not_issued(monkeypatch):
    api = _Api(monkeypatch, ALICE, OWN)
    monkeypatch.setattr(infer_leases, "data_class_for_project", _unreadable)
    resp = api.issue(project="proj-open")
    assert resp.status_code == 503 and DATA_CLASS_UNREADABLE in resp.text
    assert api.broker.list_leases() == []


# ── the registry route and its callers ────────────────────────────────────


@pytest.fixture()
def registry(monkeypatch):
    """One public row; the class lookup fails."""
    reg = EndpointRegistry()
    monkeypatch.setattr("umrs.orchestrator.endpoint_registry.get_registry", lambda: reg)
    monkeypatch.setattr(endpoint_locality, "_default_pool", lambda: BROKEN)
    _add(reg, "j-pub", locality="public")
    return reg


def _add(reg, job: str, **metadata) -> None:
    reg.register("p", "m", job, f"{job}.host", 4000, metadata={"model_type": "llm", **metadata})
    reg.mark_ready(job)


def test_the_registry_route_refuses_and_names_the_cause(registry):
    with pytest.raises(registry_route.RegistryRouteRefused, match="Try again") as caught:
        registry_route.resolve_registry_endpoint("p", "m")
    assert caught.value.reason == DATA_CLASS_UNREADABLE
    assert "is sensitive" not in str(caught.value)


def test_the_registry_route_keeps_the_sites_own_row(registry):
    _add(registry, "j-own")
    assert registry_route.resolve_registry_endpoint("p", "m").job_id == "j-own"


def test_a_public_url_from_a_setting_or_a_step_is_refused():
    for gate in (registry_route.gated_setting_url, registry_route.gated_pinned_url):
        with pytest.raises(registry_route.RegistryRouteRefused, match=DATA_CLASS_UNREADABLE):
            gate("p", "KEY", "https://api.example.com/v1", pool=BROKEN)
        assert gate("p", "KEY", "http://10.0.0.5:4000", pool=BROKEN) == "http://10.0.0.5:4000"


@pytest.mark.parametrize("api", [chat, llm])
def test_chat_and_llm_answer_503_with_the_cause(registry, api):
    with pytest.raises(HTTPException) as caught:
        api._discover_endpoint(registry, "p", "m")
    assert caught.value.status_code == 503
    assert DATA_CLASS_UNREADABLE in str(caught.value.detail)


def test_vision_answers_503_not_404(registry):
    _add(registry, "j-vision", locality="public", model_type="vision")
    with pytest.raises(HTTPException) as caught:
        vision._resolve_endpoint(registry, "p", endpoint_id="j-vision")
    assert caught.value.status_code == 503
    assert DATA_CLASS_UNREADABLE in str(caught.value.detail)


def test_a_configured_database_without_a_connection_is_unreadable(monkeypatch):
    monkeypatch.setattr(endpoint_locality, "_default_pool", lambda: None)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("DB_HOST", "db.example")
    with pytest.raises(DataClassUnreadable):
        endpoint_locality.project_data_class("p")
    monkeypatch.delenv("DB_HOST")
    assert endpoint_locality.project_data_class("p") == ""  # no database, no projects


# ── one failed read, then the database is back ────────────────────────────


class _FailsOnce(_FakePool):
    """The first read fails; later ones find a project that is not sensitive."""

    def __init__(self):
        super().__init__({"p": "non_sensitive"}, fail=True)

    def getconn(self):
        try:
            return super().getconn()
        finally:
            self._fail = False


@pytest.fixture()
def back_again(registry, monkeypatch):
    pool = _FailsOnce()
    monkeypatch.setattr(endpoint_locality, "_default_pool", lambda: pool)
    return registry


def test_one_failed_read_is_named_by_the_registry_route(back_again):
    with pytest.raises(registry_route.RegistryRouteRefused) as caught:
        registry_route.resolve_registry_endpoint("p", "m")
    assert caught.value.reason == DATA_CLASS_UNREADABLE


@pytest.mark.parametrize("gate", ["gated_setting_url", "gated_pinned_url"])
def test_one_failed_read_is_named_for_a_url(gate):
    with pytest.raises(registry_route.RegistryRouteRefused) as caught:
        getattr(registry_route, gate)("p", "KEY", "https://api.example.com/v1", pool=_FailsOnce())
    assert caught.value.reason == DATA_CLASS_UNREADABLE


def test_one_failed_read_does_not_skip_a_scanned_pdf(back_again, monkeypatch):
    monkeypatch.delenv("KNOWLEDGE_OCR_BASE_URL", raising=False)
    monkeypatch.setenv("KNOWLEDGE_OCR_MODEL", "m")
    _add(back_again, "j-ocr", locality="public", model_type="ocr")
    with pytest.raises(ocr_stage.OcrFailed, match=DATA_CLASS_UNREADABLE):
        ocr_stage.require_backend("p")


def test_one_failed_read_is_named_by_llm(back_again, monkeypatch):
    """The refusal is built after every lookup, when the class reads again."""
    monkeypatch.setattr(llm, "_routable_rows", lambda *_a: [])
    refused: list = []
    row = back_again.get_by_job_id("j-pub")
    assert llm._admitted_pick(back_again, "p", None, row, refused) is None
    with pytest.raises(HTTPException) as caught:
        llm._raise_unavailable("p", "m", refused)
    assert DATA_CLASS_UNREADABLE in str(caught.value.detail)


def test_one_failed_read_is_named_by_the_rag_service(back_again, monkeypatch):
    monkeypatch.delenv("VLLM_BASE_URL", raising=False)
    monkeypatch.setattr(rag_service, "_llm_registry_rows", back_again.list_all)
    _url, admitted, refusal = rag_service._gated_llm_backends("p")
    assert admitted == [] and refusal.reason == DATA_CLASS_UNREADABLE


def test_a_failed_lookup_is_named_by_the_step_router(registry, monkeypatch):
    """The class cannot be read while the row is looked up, and can right after."""
    pool = _FakePool({"p": "non_sensitive"}, fail=True)
    monkeypatch.setattr(endpoint_locality, "_default_pool", lambda: pool)
    monkeypatch.setattr(step_router, "_caller_models", lambda *_a, **_k: [{"name": "m"}])
    router = step_router.build_registry_backed_router(project_id="p", user_id="alice")
    lookup = router.find_endpoint

    def find_endpoint(*args):
        row = lookup(*args)
        pool._fail = False
        return row

    router.find_endpoint = find_endpoint
    with pytest.raises(step_router.StepRoutingError, match=DATA_CLASS_UNREADABLE):
        router.resolve(StepSpec(name="s", requires=["chat"]), project_id="p")


# ── OCR and external search ───────────────────────────────────────────────


def test_ocr_fails_for_a_retry_and_is_not_skipped(monkeypatch):
    refused = registry_route.RegistryClassUnreadable("p", None, "class unreadable")
    backend = SimpleNamespace(backend=lambda: (_ for _ in ()).throw(refused))
    monkeypatch.setattr("umrs.knowledge.ocr.RoutedOCRBackend", lambda _project: backend)
    with pytest.raises(ocr_stage.OcrFailed, match="class unreadable"):
        ocr_stage.require_backend("p")


def test_a_scanned_pdf_is_queued_so_that_its_own_job_retries(monkeypatch):
    def fail(_project):
        raise ocr_stage.OcrFailed("class unreadable")

    monkeypatch.setattr(ocr_stage, "require_backend", fail)
    monkeypatch.setattr(knowledge_ocr_chain, "_is_pdf", lambda *_a: True)
    monkeypatch.setattr(knowledge_ocr_chain, "_enqueue", lambda *_a: "job-1")
    result = SimpleNamespace(skipped_stages=[], ocr_jobs=[])
    knowledge_ocr_chain._route(None, "p", [{"artifact_id": "scan"}], result, (None, "b"))
    assert result.ocr_jobs == [{"artifact_id": "scan", "job_id": "job-1"}]
    assert result.skipped_stages == []


def test_external_search_says_try_again(monkeypatch):
    monkeypatch.setenv(knowledge.EXTERNAL_SEARCH_FLAG, "1")
    state = SimpleNamespace(umrs_db_pool=BROKEN)
    with pytest.raises(HTTPException) as caught:
        knowledge._refuse_external_search(SimpleNamespace(app=SimpleNamespace(state=state)), "p")
    assert caught.value.status_code == 503
    assert caught.value.detail["error"] == DATA_CLASS_UNREADABLE


# ── the proxy's own database role ─────────────────────────────────────────


class _OneConnection:
    def __init__(self, conn):
        self.conn = conn

    def getconn(self):
        return self.conn

    def putconn(self, _conn):
        self.conn.rollback()


def _tables_and_role(cur) -> None:
    cur.execute(
        "DO $$ BEGIN CREATE ROLE umrs_infer NOLOGIN;"
        " EXCEPTION WHEN duplicate_object THEN NULL; END $$"
    )
    cur.execute("CREATE SCHEMA class_probe")
    cur.execute("SET search_path TO class_probe")
    cur.execute("GRANT USAGE ON SCHEMA class_probe TO umrs_infer")
    for name in (
        "0095_projects.sql",
        "0107_projects_data_class.sql",
        "0164_project_allowed_providers.sql",
    ):
        cur.execute((MIGRATIONS_DIR / name).read_text(encoding="utf-8"))
    cur.execute("INSERT INTO projects (project_id, owner_id) VALUES ('p', 'alice')")


@pytest.fixture()
def role_conn():
    url = os.environ.get("UMRS_TEST_DB_URL")
    if not url:
        pytest.skip("no UMRS_TEST_DB_URL")
    psycopg2 = pytest.importorskip("psycopg2")
    conn = psycopg2.connect(url)
    with conn, conn.cursor() as cur:
        _tables_and_role(cur)
    with conn, conn.cursor() as cur:
        cur.execute("SET search_path TO class_probe")
        cur.execute("SET ROLE umrs_infer")
    yield conn
    conn.rollback()
    with conn, conn.cursor() as cur:
        cur.execute("RESET ROLE")
        cur.execute("DROP SCHEMA class_probe CASCADE")
    conn.close()


def test_a_missing_right_is_unreadable_until_migration_0180(role_conn):
    from umrs.shared.project_providers import allowed_provider_hosts

    pool = _OneConnection(role_conn)
    with pytest.raises(DataClassUnreadable, match="read failed"):
        data_class_for_project(pool, "p")
    with role_conn, role_conn.cursor() as cur:
        cur.execute("RESET ROLE")
        cur.execute((MIGRATIONS_DIR / "0180_infer_reads_data_class.sql").read_text())
        cur.execute("SET ROLE umrs_infer")
    assert data_class_for_project(pool, "p") == "sensitive"
    assert allowed_provider_hosts(pool, "p") == frozenset()
