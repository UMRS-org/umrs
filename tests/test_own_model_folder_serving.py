"""ADR-128 B5: an own model in an approved folder is served, and only that.

A non-admin registers a user-scope model below one of the site's
``model_folders.approved_roots`` and provisions it. When that root lies
outside the caller mount roots, the request check admitted the catalog
entry's own ``storage_ref`` while ``_caller_roots_gate`` in
``serve-model.slurm`` refused the launch. The launch environment now carries
the caller's own approved root, for that model path only.

Real parts: the model store (over the fake catalog table), the site file, the
provision route, the durable backend's ``submit_job`` and the gate text cut
out of ``serve-model.slurm``.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from tests.model_catalog_fake import FakeCatalog
from umrs.model_registry.models import ModelScope
from umrs.model_registry.store import AccessContext, ModelStore, PathValidator
from umrs.orchestrator import site_config
from umrs.orchestrator.caller_roots import apply_caller_roots_env, caller_mount_roots

from umrs_protocol.handshake_hmac import sign_claims

SECRET = "own-model-folder-secret"
PROJECT = "proj-a"
MODEL = "own-model"
CERTIFIED = {
    "cert_id": "cert-1",
    "launcher_fingerprint": "launcher-test",
    "smoke_test_passed": True,
}
ROOTS_KEY = "RIVAULT_CALLER_ROOTS_JSON"
SLURM = Path(__file__).resolve().parents[1] / "src/umrs/mini-rivault-llm/serve-model.slurm"


class Site:
    """A scratch file system with a site file, a catalog and a launch service."""

    def __init__(self, base: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.base = base
        self._monkeypatch = monkeypatch
        self.store = ModelStore(
            FakeCatalog(), path_validator=PathValidator([f"{base}/*", f"{base}/*/*/*"])
        )
        self.requests: list = []

    def approve(self, *templates: str) -> None:
        """Write the site file; no template means no ``model_folders`` block."""
        text = "name: own-models\n"
        if templates:
            roots = [f"{self.base}/{template}" for template in templates]
            text += f"model_folders:\n  approved_roots: {json.dumps(roots)}\n"
        path = self.base / "site.yaml"
        path.write_text(text)
        self._monkeypatch.setenv("UMRS_SITE_CONFIG", str(path))
        site_config.reset_site_config()

    def folder(self, relative: str) -> str:
        path = self.base / relative
        path.mkdir(parents=True, exist_ok=True)
        return str(path)

    def register(self, folder: str, user: str = "alice", *, by_admin: bool = False):
        ctx = AccessContext(user_id="root" if by_admin else user, is_admin=by_admin)
        return self.store.create_model(MODEL, ModelScope.USER, folder, owner_id=user, ctx=ctx)

    async def provision(self, request):
        from umrs.orchestrator.service import ProvisionResult

        self.requests.append(request)
        return ProvisionResult(success=True, job_id="job-123")

    def post(self, user: str = "alice", *, admin: bool = False, **body):
        headers = {
            "X-User-ID": user,
            "X-Verified-Project-ID": PROJECT,
            "X-Verified-Is-Admin": "true" if admin else "false",
            "X-Verified-HMAC": sign_claims(SECRET, user, PROJECT, admin),
        }
        payload = {"model": MODEL, "tier": "user", **body}
        return _client().post("/umrs/endpoints/provision", json=payload, headers=headers)

    def launch_roots(self) -> list[str]:
        return json.loads(self.requests[-1].env_vars[ROOTS_KEY])


def _client() -> TestClient:
    from umrs.api.endpoints import router
    from umrs.orchestrator.endpoint_registry import EndpointRegistry, get_registry

    app = FastAPI()
    app.include_router(router)
    registry = EndpointRegistry()
    app.dependency_overrides[get_registry] = lambda: registry
    return TestClient(app, raise_server_exceptions=False)


@pytest.fixture
def site(tmp_path, monkeypatch):
    base = tmp_path.resolve()
    monkeypatch.setenv("UMRS_AUTH_MODE", "strict")
    monkeypatch.setenv("UMRS_HANDSHAKE_HMAC_SECRET", SECRET)
    monkeypatch.setenv("UMRS_ENDPOINT_ALLOWED_MOUNT_PREFIXES", str(base))
    monkeypatch.setenv(
        "UMRS_ENDPOINT_CALLER_MOUNT_ROOTS",
        f"{base}/home/{{user_id}},{base}/projects/{{project_id}}",
    )
    monkeypatch.setenv("EGRESS_GUARD_IMAGE", "localhost/r4-mcp:test")
    monkeypatch.setenv("EGRESS_GUARD_COMMAND", "egress-guard")
    monkeypatch.setenv("MCP_CUSTOM_IMAGE", "localhost/mcp-runner:test")
    monkeypatch.setenv("MCP_CUSTOM_COMMAND", "mcp-runner")
    made = Site(base, monkeypatch)
    monkeypatch.setattr("umrs.api.models._model_store", made.store)
    monkeypatch.setattr("umrs.api.endpoints._check_requesting_user_gate", lambda _user: None)
    monkeypatch.setattr("umrs.orchestrator.service.get_orchestration_service", lambda: made)
    yield made
    site_config.reset_site_config()


def _mount_roots(user: str = "alice") -> list[str]:
    return [str(root) for root in caller_mount_roots(PROJECT, user)]


def _node_gate(roots: list[str], model_path: str) -> subprocess.CompletedProcess:
    """Run ``_caller_roots_gate`` as ``serve-model.slurm`` defines it."""
    text = SLURM.read_text()
    start = text.index("_caller_roots_gate() {")
    end = text.index("\nPY\n}\n", start) + 6
    script = f'_vllm_host_model_path="$MODEL"\n{text[start:end]}_caller_roots_gate\n'
    env = {"PATH": os.environ["PATH"], "MODEL": model_path, ROOTS_KEY: json.dumps(roots)}
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=env)


def _node_refuses(roots: list[str], model_path: str) -> bool:
    gate = _node_gate(roots, model_path)
    return gate.returncode != 0 and "escapes caller mount roots" in gate.stderr


# ── HTTP provision ──────────────────────────────────────────────────────────


def test_an_own_model_in_an_approved_folder_is_served(site):
    """Fails before the fix: the node gate refuses the stored folder."""
    site.approve("data/{user_id}/models")
    folder = site.folder("data/alice/models/m")
    site.register(folder)

    resp = site.post()

    assert resp.status_code == 202, resp.text
    assert site.requests[0].model_path == folder
    assert site.launch_roots() == [*_mount_roots(), f"{site.base}/data/alice/models"]
    gate = _node_gate(site.launch_roots(), folder)
    assert gate.returncode == 0, gate.stderr


def test_the_added_root_admits_no_other_users_folder(site):
    site.approve("data/{user_id}/models", "scratch/{user_id}")
    site.register(site.folder("data/alice/models/m"))
    assert site.post().status_code == 202

    assert f"{site.base}/scratch/alice" not in site.launch_roots()
    for foreign in ("data/bob/models/m", "data/alice/other", "data/alice-2/models/m"):
        assert _node_refuses(site.launch_roots(), site.folder(foreign))


def test_a_model_folder_repointed_after_approval_fails_on_the_node(site):
    site.approve("data/{user_id}/models")
    folder = Path(site.folder("data/alice/models/m"))
    site.register(str(folder))
    assert site.post().status_code == 202

    folder.rmdir()
    folder.symlink_to(site.folder("home/bob/weights"), target_is_directory=True)

    assert _node_refuses(site.launch_roots(), str(folder))
    assert site.post().status_code == 403  # visible here: refused at request time


def test_a_root_the_mount_roots_cover_is_not_added(site):
    """The caller could re-point ``home/alice/models`` and the gate, which
    resolves the roots too, would follow it into another user's folder."""
    site.approve("home/{user_id}/models")
    site.register(site.folder("home/alice/models/m"))

    assert site.post().status_code == 202
    assert site.launch_roots() == _mount_roots()


def test_approved_roots_never_admit_a_mount_source(site):
    site.approve("data/{user_id}/models")
    site.register(site.folder("data/alice/models/m"))
    source = site.folder("data/alice/models/files")

    resp = site.post(mounts={"project_data": {"source": source, "target": "/project/files"}})

    assert resp.status_code == 403, resp.text
    assert site.requests == []


def test_approved_roots_never_admit_a_path_the_caller_names(site):
    site.approve("data/{user_id}/models")
    site.register(site.folder("data/alice/models/m"))

    assert site.post(model_path=site.folder("data/alice/models/other")).status_code == 403
    own = site.post(model_path=site.folder("home/alice/weights"))
    assert own.status_code == 202, own.text
    assert site.launch_roots() == _mount_roots()


def test_another_user_cannot_provision_the_model(site):
    site.approve("data/{user_id}/models")
    site.register(site.folder("data/alice/models/m"))

    assert site.post("bob").status_code == 403
    assert site.requests == []


@pytest.mark.parametrize("stored", ["home/alice/m", "data/bob/models/m", "data/alice/models"])
def test_a_model_outside_the_approved_roots_is_refused(site, stored):
    """Registered before the site had the block, or by an administrator."""
    site.approve()
    site.register(_registrable(site, stored), by_admin=True)
    site.approve("data/{user_id}/models")

    resp = site.post()

    assert resp.status_code == 403, resp.text
    assert "approved" in resp.text
    assert site.requests == []


def _registrable(site: Site, relative: str) -> str:
    folder = site.folder(relative)
    site.store.path_validator = PathValidator([folder])
    return folder


def test_a_shared_approved_root_widens_nothing(site):
    """A root without {user_id} holds every user's folders, so it is never
    added; the refusal comes at request time, not after the queue."""
    site.approve("pool")
    site.register(site.folder("pool/bob/m"))

    resp = site.post()

    assert resp.status_code == 403, resp.text
    assert "shared by all users" in resp.text


def test_a_shared_approved_root_serves_what_the_mount_roots_cover(site):
    site.approve("home")
    site.register(site.folder("home/alice/m"))

    assert site.post().status_code == 202
    assert site.launch_roots() == _mount_roots()


# ── unchanged callers and sites ─────────────────────────────────────────────


def test_a_site_without_the_block_is_unchanged(site):
    site.approve()
    site.register(_registrable(site, "elsewhere/m"), by_admin=True)

    assert site.post().status_code == 202
    assert site.launch_roots() == _mount_roots()


def test_an_administrator_is_unchanged(site):
    site.approve("data/{user_id}/models")
    site.register(_registrable(site, "elsewhere/m"), "root", by_admin=True)

    resp = site.post("root", admin=True)

    assert resp.status_code == 202, resp.text
    assert ROOTS_KEY not in site.requests[0].env_vars


@pytest.mark.parametrize("scope", ["system", "project"])
def test_system_and_project_models_do_not_read_the_policy(site, monkeypatch, scope):
    from umrs.api.endpoints import _authorize_model_entry_for_caller

    monkeypatch.setattr(
        site_config, "get_site_config", lambda: pytest.fail("the policy must not be read")
    )
    entry = {"scope": scope, "project_id": PROJECT, "storage_ref": "/anywhere/m"}

    _authorize_model_entry_for_caller(entry, "alice", PROJECT)
    env = apply_caller_roots_env(
        {},
        project_id=PROJECT,
        user_id="alice",
        model_entry=entry,
        model_path="/anywhere/m",
    )
    assert json.loads(env[ROOTS_KEY]) == _mount_roots()


def test_a_broken_site_file_refuses_the_launch(site):
    site.approve("data/{user_id}/models")
    site.register(site.folder("data/alice/models/m"))
    (site.base / "site.yaml").write_text("model_folders: {approved_roots: []}\n")
    site_config.reset_site_config()

    assert site.post().status_code == 500
    assert site.requests == []


# ── durable jobs ────────────────────────────────────────────────────────────


def _durable_env(monkeypatch, entry, user: str) -> dict[str, str]:
    """The environment ``submit_job`` hands to the orchestrator."""
    from umrs.jobs import adapters
    from umrs.orchestrator.deployment_spec import DeploymentSpec
    from umrs.orchestrator.preflight import PreflightResult

    orchestrator = AsyncMock(backend_type="slurm")
    orchestrator.submit_job.return_value = MagicMock(job_id="slurm-1")
    backend = adapters.EndpointProvisionBackend(
        orchestrator=orchestrator,
        registry=MagicMock(),
        port_manager=MagicMock(allocate=MagicMock(return_value=11434)),
    )
    deployment = MagicMock(huggingface_id="", partition="gpu", parallel_strategy="tp_pp")
    deployment.generate_sbatch_env.return_value = {}
    monkeypatch.setattr(backend, "_determine_target_host", lambda: "gpu-0")
    monkeypatch.setattr(adapters, "_resolve_model_entry", lambda *_a: entry)
    monkeypatch.setattr(adapters, "_check_active_certification", lambda *_a, **_k: CERTIFIED)
    monkeypatch.setattr(adapters, "_validate_partition", lambda *_a: None)
    monkeypatch.setattr(DeploymentSpec, "from_registry", lambda **_k: deployment)
    monkeypatch.setattr(
        "umrs.orchestrator.preflight.PreflightValidator.run_all",
        AsyncMock(return_value=PreflightResult(passed=True, checks=[])),
    )
    job = SimpleNamespace(
        job_id="job-1",
        project_id=PROJECT,
        user_id=user,
        spec={"model": MODEL, "launcher_fingerprint": "launcher-test"},
        ttl_seconds=0,
        created_at=datetime(2026, 12, 22),
    )
    asyncio.run(backend.submit_job(job, MagicMock(attempt_id="att-1", attempt_no=1)))
    return orchestrator.submit_job.call_args.kwargs["env"]


def test_the_durable_job_stamps_the_same_roots_as_the_route(site, monkeypatch):
    site.approve("data/{user_id}/models")
    entry = site.register(site.folder("data/alice/models/m"))
    assert site.post().status_code == 202

    env = _durable_env(monkeypatch, entry, "alice")

    assert json.loads(env[ROOTS_KEY]) == site.launch_roots()
    assert _node_gate(json.loads(env[ROOTS_KEY]), entry.storage_ref).returncode == 0


def test_the_durable_job_adds_nothing_for_another_user(site, monkeypatch):
    site.approve("data/{user_id}/models")
    entry = site.register(site.folder("data/alice/models/m"))

    env = _durable_env(monkeypatch, entry, "bob")

    assert json.loads(env[ROOTS_KEY]) == _mount_roots("bob")


def test_the_job_submit_policy_refuses_an_unapproved_folder(site):
    from umrs.api.endpoint_policy import enforce_endpoint_policy

    site.approve()
    site.register(_registrable(site, "home/alice/m"), by_admin=True)
    enforce_endpoint_policy({"model": MODEL}, "alice", PROJECT)
    site.approve("data/{user_id}/models")

    with pytest.raises(HTTPException) as refused:
        enforce_endpoint_policy({"model": MODEL}, "alice", PROJECT)
    assert refused.value.status_code == 403
