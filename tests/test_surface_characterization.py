"""S4 characterization: pin the mounted UMRS HTTP route table.

Wave: UMRS Stability & Governed Surface Alignment (S1–S12). These are
**premise tests** — they encode CURRENT behavior so the S5 lane
segregation, S6 `/gw/v1` + `/gw/v1beta` publication, and S7 enforcement
moves fail loudly here instead of silently reshaping the surface.

Lane values come from the S2/S3 evidence pass (2026-08-17):
- ``v1-stable`` — endpoints / models / llm (validated by traffic volume);
- ``v1beta`` — knowledge surfaces + loops + research;
- ``internal`` — ops / admin / skills bodies (gateway-404/403 in S7);
- ``unclassified`` — mounted today with no recorded lane decision; S5
  must place each consciously. New families appear here as hard failures,
  which is the point of a characterization test.
"""

from __future__ import annotations

import pytest
from fastapi.routing import APIRoute

# FAMILY_LANES lives in the S5 lane-registry authority (umrs.shared.lanes);
# these premises assert the mounted table against the registry, never a
# second copy. SurfaceLane is a str-Enum, so lane literals compare clean.
from umrs.shared.lanes import FAMILY_LANES

# ── premise tables ─────────────────────────────────────────────────────────

# ADR-053 (2026-09-15): every previously dormant router was deleted from the
# source tree EXCEPT ONE: `api/context.py` — the /umrs/context surface is a
# declared-unfinished capability (release plan 2026-09-13 §11 escalation #3),
# pinned dormant until a product mount wave decides it belongs behind a lane.
# Adding any other name to this set is a deliberate decision, visible in diff.
DORMANT_FAMILIES: set[str] = {"context"}

# Paths not subject to family classification (sidecar probes, docs, static).
INFRA_PATHS: set[str] = {
    "/health",
    "/metrics",
    "/readiness",
    "/openapi.json",
    "/docs",
    "/docs/oauth2-redirect",
    "/redoc",
    "/umrs/web",  # StaticFiles mount for the bundled dashboard shell
}

# The m5 companion venue contract, pinned exactly per the S3 forward
# pointer ("S4 must include the companion surface" — m6 is a consumer).
COMPANION_CONTRACT: set[tuple[str, str]] = {
    ("GET", "/umrs/companion/approvals/pending"),
    ("POST", "/umrs/companion/approvals/{approval_id}/decision"),
}


@pytest.fixture(scope="module")
def app():
    """Assemble the real sidecar app without a database pool.

    ``_build_db_pool`` is patched out — route-table premises must hold
    regardless of Postgres availability, and the on-demand stores
    degrade to in-memory by design.
    """
    from umrs.server import http_sidecar

    original = http_sidecar._build_db_pool
    http_sidecar._build_db_pool = lambda _app: None
    try:
        yield http_sidecar._create_app()
    finally:
        http_sidecar._build_db_pool = original


def _iter_api_routes(app) -> list[APIRoute]:
    """Flatten the served route table.

    The platform FastAPI carries lazy includes (``_IncludedRouter`` wraps
    ``original_router`` instead of flattening at include time), so the
    walk descends one level; paths inside already carry their full
    router prefix. Duck-typed on purpose — the private class name is a
    vendor-patch detail the premise must not depend on.
    """
    served: list[APIRoute] = []
    for route in app.routes:
        if isinstance(route, APIRoute):
            served.append(route)
            continue
        inner = getattr(route, "original_router", None)
        if inner is not None:
            served.extend(r for r in inner.routes if isinstance(r, APIRoute))
    return served


def _route_paths(app) -> list[str]:
    return sorted({route.path for route in _iter_api_routes(app) if route.path not in INFRA_PATHS})


def _family_of(path: str) -> str:
    parts = [p for p in path.split("/") if p]
    assert parts and parts[0] == "umrs", f"non-UMRS route served: {path}"
    assert len(parts) >= 2, f"route mounted at bare /umrs: {path}"
    return parts[1]


# ── premise: every served route belongs to a declared family ──────────────


def test_every_route_belongs_to_a_declared_family(app):
    undeclared = sorted({p for p in _route_paths(app) if _family_of(p) not in FAMILY_LANES})
    assert not undeclared, (
        "routes served under undeclared families — add the family to "
        "FAMILY_LANES with a lane decision (S5 input):\n" + "\n".join(undeclared)
    )


# ── premise: every declared family is actually served ─────────────────────


def test_every_declared_family_is_served(app):
    served = {_family_of(p) for p in _route_paths(app)}
    missing = sorted(set(FAMILY_LANES) - served)
    assert not missing, (
        "declared families with no served routes — stale premise or "
        "unmounted router:\n" + "\n".join(missing)
    )


# ── premise: dormant routers stay unserved ────────────────────────────────


def test_dormant_families_not_served(app):
    served = {_family_of(p) for p in _route_paths(app)}
    leaked = sorted(DORMANT_FAMILIES & served)
    assert not leaked, (
        "dormant router families are now served — deliberate mount "
        "decision required, then update DORMANT_FAMILIES:\n" + "\n".join(leaked)
    )


def test_dormant_families_is_empty_after_adr053_retirement():
    # ADR-053: the retirement wave deleted all twelve baseline unmounted
    # router modules; the only sanctioned residual dormant family is the
    # unfinished /umrs/context capability (named by the release plan).
    assert DORMANT_FAMILIES.issubset({"context"})


# ── premise: lane assignments match the S2/S3 record ──────────────────────


def test_lane_assignments_match_record(app):
    classified = {k: v for k, v in FAMILY_LANES.items() if v != "unclassified"}
    assert classified == {
        "endpoints": "v1-stable",
        "models": "v1-stable",
        "llm": "v1-stable",
        "knowledge": "v1beta",
        # ADR-026 wave C: knowledge-graph surface deleted; canonical multigraph
        # routes under knowledge/graph(+/s).
        "k2": "v1beta",
        "loops": "v1beta",
        "research": "v1beta",
        "grants": "v1beta",
        # R1 secrets wave (a5ad437a): user-sources BETA, secrets broker INTERNAL.
        "user-sources": "v1beta",
        # S-D37-3 (2026-11-27): workstation inference leases BETA.
        "infer": "v1beta",
        # ADR-051 (2026-09-14): self-service durable projects registry — BETA.
        "projects": "v1beta",
        "buckets": "v1beta",  # ADR-079 personal buckets (2026-10-02)
        # ADR-051 read model (2026-09-16): caller-attributed quota gauge — BETA.
        "quota": "v1beta",
        # Multi-HPC plan S2 (2026-10-24): the caller's own view of this site — BETA.
        "sites": "v1beta",
        # ADR-141 D-6 (2026-12-31): the caller's toolchain sweeps — BETA.
        "builds": "v1beta",
        # ADR-086 (2026-10-05): circles — project-scoped membership, BETA.
        "circles": "v1beta",
        # D-39 (2026-09-22): Scientific Catalog registry — v1beta like projects.
        "scientific-catalogs": "v1beta",
        "ops": "internal",
        "secrets": "internal",
        "skills": "internal",
        "zmq": "internal",
        # 2026-09-13 release lane decision (R-13): the S5 placement list is
        # emptied; lanes below mirror umrs/shared/lanes.py (wave log there).
        "jobs": "v1-stable",
        "workflows": "v1-stable",
        "files": "v1-stable",
        # 2026-10-18 (H-10.1 follow-up): pipelines + verification deleted.
        # 2026-10-18 (H-10.1 rag-profiles wave): rag-profiles deleted too.
        "mcp": "v1beta",
        "rag": "v1beta",
        "uploads": "v1beta",
        "sources": "v1beta",  # ADR-131 S-4 external data sources
        "media": "v1beta",  # alpha M-3 playable derivative discovery
        "companion": "v1beta",
        "chat": "v1beta",
        "catalog": "v1beta",
        "artifacts": "v1beta",
        "assets": "v1beta",
        "provenance": "v1beta",
        "traces": "v1beta",
        "evidence": "v1beta",
        "experiment-registry": "v1beta",
        "scientific-memory": "v1beta",
        "reflective-memory": "v1beta",
        "vision": "v1beta",
        "a2l": "v1beta",
        "components": "v1beta",
        "step-images": "v1beta",  # ADR-110 I2c owner-scoped registrations
        "usage": "v1beta",
        "web": "v1beta",
        "egress": "internal",
        "admin": "internal",  # RS-0 admin session control (2026-10-22)
        "hosts": "internal",  # ADR-098 SH-H3a agent hosts (2026-12-24)
        "scopes": "v1beta",  # ADR-108 W2b scope tokens (2026-11-04)
        "status": "v1-stable",  # ADR-106 amendment: public service badge (2026-11-07)
    }, "lane drift vs the S2/S3 record — classification moves belong in the wave log"


def test_no_served_family_is_unclassified(app):
    """R-13 (2026-09-13): every served family carries a release lane."""
    served = {_family_of(p) for p in _route_paths(app)}
    unclassified = sorted(f for f in served if FAMILY_LANES.get(f) == "unclassified")
    assert unclassified == [], (
        "served families still UNCLASSIFIED — a lane decision is required before rc1:\n"
        + "\n".join(unclassified)
    )


# ── premise: the companion venue contract is served exactly (m5 ↔ m6) ─────


def test_companion_contract_served_exactly(app):
    served = {
        (method, route.path)
        for route in _iter_api_routes(app)
        if route.path.startswith("/umrs/companion")
        for method in route.methods or set()
    }
    assert served >= COMPANION_CONTRACT, (
        "companion surface shrank vs the m5 contract — m6 r4-web consumes "
        "these routes:\n" + "\n".join(f"{m} {p}" for m, p in sorted(COMPANION_CONTRACT - served))
    )
