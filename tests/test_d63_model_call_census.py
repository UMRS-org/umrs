"""Static D-63 census of model-backend call sites under ``src/umrs``.

Gap D-63 has one rule: a server-side model call resolves its backend through
the one gated resolver (``umrs.orchestrator.registry_route``), which applies
the project's ADR-062 data-class gate. This census is the tripwire for that
rule, after the pattern of ``test_d17_store_consumer_census.py``: every
module that names a model backend (a marker below) is classified here, so a
new call site cannot appear unnoticed, and a ``gated`` module must really use
a resolver symbol. Module paths are relative to ``src/umrs``.

The census reads names, not data flow: it shows where to look, it does not
prove a path is gated. ``tests/test_d63_model_seam_closeout.py`` and
``tests/test_registry_route_class_gate.py`` hold the behaviour.

Classes:

* ``resolver``: the seam and the registry it reads.
* ``gated``: picks its backend through a resolver symbol.
* ``given_backend``: a transport, SDK or path table; its caller, or the job
  environment a gated router built, hands it the backend.
* ``lifecycle``: provisions or probes rows; sends no project data.
* ``site_scope``: a call on the site's own behalf, with no project in it.
* ``open``: picks a backend WITHOUT the gate. Each entry is dated and says
  what is missing; the list only shrinks. It is empty since 2026-12-25 and
  must stay empty.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

UMRS_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = UMRS_ROOT / "src" / "umrs"

#: Inference wire paths (matched inside string constants, docstrings excluded).
WIRE_PATHS = ("chat/completions", "/v1/completions", "/v1/embeddings", "/infer/submit")
#: Names that read a row's address or pick a row for a call.
BACKEND_NAMES = frozenset(
    {"litellm_url", "endpoint_host", "select_shared_endpoint", "chat_completion"}
)
#: Site settings that name a model backend URL.
BACKEND_SETTING = re.compile(r"^[A-Z0-9_]*(LITELLM|LLM|OCR|UPSTREAM|OPENAI)[A-Z0-9_]*URL$")

RESOLVER_SYMBOLS = frozenset(
    {
        "agent_url_exception",
        "endpoint_admitted",
        "gate_rows",
        "gated_setting_url",
        "is_public_row",
        "resolve_candidates",
        "resolve_registry_endpoint",
        "resolve_service_role_candidates",  # wraps resolve_candidates (service_roles)
        # The host classifier the setting gate itself applies
        # (``umrs.shared.endpoint_locality``). A service with no database
        # gates on it alone and treats every project as sensitive.
        "url_locality",
    }
)
DECLARED_CLASSES = frozenset(
    {"resolver", "gated", "given_backend", "lifecycle", "site_scope", "open"}
)

MODEL_CALL_CENSUS = {
    "orchestrator/registry_route.py": "resolver",
    "orchestrator/endpoint_registry.py": "resolver",
    # Through the resolver (2026-11-24: S-D63-1).
    "api/chat.py": "gated",
    "api/llm.py": "gated",
    "data_catalog/perception.py": "gated",
    "jobs/knowledge_adapters.py": "gated",
    "knowledge/agent_executor.py": "gated",
    # umrs-infer's site source: its own lease gate over the shared predicate.
    "infer_proxy/site_models.py": "gated",
    # Through the resolver (2026-12-24: S-D63-2, S-D63-3 and the follow-up).
    "api/endpoints.py": "gated",
    "api/vision.py": "gated",
    "jobs/batch_infer.py": "gated",
    "jobs/model_eval.py": "gated",
    "knowledge/ocr.py": "gated",
    "knowledge/media_embedding.py": "gated",
    # Through the resolver (2026-12-24, second batch): registry rows, the
    # environment's backend and a step's own pin; the RAG answer model.
    "api/rag_service.py": "gated",
    "server/step_router.py": "gated",
    # Handed their backend.
    "api/rag_spine.py": "given_backend",  # answer_target -> _extract_chat_endpoint
    "infer_proxy/policies.py": "given_backend",  # the allowed-path table
    "knowledge/llm_chat.py": "given_backend",  # the transport of the gated callers
    "orchestrator/slurm_vision_script.py": "given_backend",  # job script text
    "pipeline_sdk/endpoint.py": "given_backend",  # the step's forwarder socket
    "pipeline_sdk/model_key.py": "given_backend",  # which key goes to a base already chosen
    "pipeline_sdk/templates/llm_step.py": "given_backend",
    "pipeline_sdk/templates/vision_step.py": "given_backend",
    "security_watch/model_contract.py": "given_backend",  # transport injected
    # Provision and probe rows.
    "jobs/monitor.py": "lifecycle",  # records a provisioning job's address
    "orchestrator/hybrid/wrappers/base.py": "lifecycle",
    "orchestrator/readiness.py": "lifecycle",
    "orchestrator/role_probes.py": "lifecycle",  # fixed text or operator fixtures only
    "orchestrator/service.py": "lifecycle",
    # ADR-088 watch: the site's own model, site events, no project.
    "server/security_watch_composition.py": "site_scope",
    # Gated without a database (2026-12-25): the upstream is classed by its
    # host at start; a public one needs an explicit opt-in and then serves no
    # request that names a project (tests/test_assistant_service_gate.py).
    "api/assistant_service.py": "gated",
    # ``rag/search.py`` left the census on 2026-12-25: ``query_with_llm``, its
    # only model call, had no caller and was deleted.
}

#: Why each ``open`` module is open, and since when. Remove a row with its fix.
#: Empty since 2026-12-25: every model call site is gated or handed its backend.
OPEN_SINCE: dict[str, tuple[str, str]] = {}


def _docstring_ids(tree: ast.AST) -> set[int]:
    owners = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
    found = set()
    for node in ast.walk(tree):
        body = getattr(node, "body", None) if isinstance(node, owners) else None
        first = body[0] if body else None
        if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
            found.add(id(first.value))
    return found


def _constant_markers(value: object) -> set[str]:
    if not isinstance(value, str):
        return set()
    found = {path for path in WIRE_PATHS if path in value}
    if value in BACKEND_NAMES or BACKEND_SETTING.match(value):
        found.add(value)
    return found


def _identifier(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.alias):
        return node.name
    return ""


def _module_symbols(path: Path) -> tuple[set[str], set[str]]:
    """(backend markers, resolver symbols) one module names."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    docstrings = _docstring_ids(tree)
    markers: set[str] = set()
    resolvers: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and id(node) not in docstrings:
            markers |= _constant_markers(node.value)
        name = _identifier(node)
        markers |= {name} & BACKEND_NAMES
        resolvers |= {name} & RESOLVER_SYMBOLS
    return markers, resolvers


def _scan() -> dict[str, tuple[set[str], set[str]]]:
    scanned = {}
    for path in sorted(SOURCE_ROOT.rglob("*.py")):
        markers, resolvers = _module_symbols(path)
        if markers:
            scanned[path.relative_to(SOURCE_ROOT).as_posix()] = (markers, resolvers)
    return scanned


@pytest.fixture(scope="module")
def scanned() -> dict[str, tuple[set[str], set[str]]]:
    return _scan()


def test_no_unclassified_model_call_site(scanned) -> None:
    unclassified = {
        module: sorted(scanned[module][0])
        for module in sorted(scanned.keys() - MODEL_CALL_CENSUS.keys())
    }
    if unclassified:
        pytest.fail(
            "a module names a model backend and is not in the D-63 census. Resolve "
            "the backend through umrs.orchestrator.registry_route and classify it "
            f"'gated', or classify it with its reason: {unclassified}"
        )


def test_no_classified_module_is_stale(scanned) -> None:
    stale = sorted(MODEL_CALL_CENSUS.keys() - scanned.keys())
    if stale:
        pytest.fail(f"remove census rows that no longer name a model backend: {stale}")


def test_every_class_belongs_to_the_declared_set() -> None:
    undeclared = sorted(set(MODEL_CALL_CENSUS.values()) - DECLARED_CLASSES)
    if undeclared:
        pytest.fail(f"declare a class before using it in the census: {undeclared}")


def test_every_gated_module_uses_a_resolver_symbol(scanned) -> None:
    gated = [module for module, kind in MODEL_CALL_CENSUS.items() if kind == "gated"]
    bare = sorted(module for module in gated if not scanned.get(module, (set(), set()))[1])
    if bare:
        pytest.fail(f"classified 'gated' but names no resolver symbol: {bare}")


def test_every_open_module_is_dated_and_explained() -> None:
    open_modules = {module for module, kind in MODEL_CALL_CENSUS.items() if kind == "open"}
    if open_modules != OPEN_SINCE.keys():
        pytest.fail("every 'open' census row needs exactly one OPEN_SINCE entry")
    undated = sorted(
        module
        for module, (since, why) in OPEN_SINCE.items()
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", since) or not why
    )
    if undated:
        pytest.fail(f"OPEN_SINCE rows need a date and a reason: {undated}")


def test_the_open_list_only_shrinks() -> None:
    """The open list is empty since 2026-12-25. An entry is a new bypass: gate it."""
    if len(OPEN_SINCE) > 0:
        pytest.fail("the D-63 open list grew; route the new call through the resolver")
    if "open" in MODEL_CALL_CENSUS.values():
        pytest.fail("a census row is 'open' again; route its call through the resolver")


def test_the_rag_pipeline_makes_no_model_call(scanned) -> None:
    """``rag/search.py`` assembles context only: no wire path, no gateway."""
    assert "rag/search.py" not in scanned
    source = (SOURCE_ROOT / "rag" / "search.py").read_text(encoding="utf-8")
    for gone in ("query_with_llm", "gateway_url", "aiohttp"):
        if re.search(rf"^\s*(async def|def|import|from)\b.*\b{gone}\b", source, re.M):
            pytest.fail(f"rag/search.py names {gone} again")
        if f"self.{gone}" in source:
            pytest.fail(f"rag/search.py names {gone} again")
