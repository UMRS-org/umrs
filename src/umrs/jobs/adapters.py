"""
Backend Adapters - Bridge between JobService and existing orchestrators.

This module provides adapters that wrap existing orchestration backends
(Compose, Kubernetes, Slurm) to work with the durable job tracking system.

Architecture:
    JobService → Scheduler → BackendAdapter → OrchestrationBackend
                 Monitor → StatusChecker → ReadinessPoller
"""

from __future__ import annotations

import codecs
import contextlib
import hashlib
import io
import json
import logging
import math
import os
import tempfile
from collections.abc import Callable
from typing import TYPE_CHECKING, Any
from urllib.parse import quote, unquote

from .models import Job, JobAttempt, JobType
from .monitor import AttemptCheckResult, BackendStatusChecker
from .scheduler import OrchestratorBackend

if TYPE_CHECKING:
    from umrs.model_registry.models import ModelEntry
    from umrs.orchestrator.base import OrchestratorBackend as BaseOrchestrator
    from umrs.orchestrator.endpoint_registry import EndpointRegistry
    from umrs.orchestrator.preflight import PreflightResult
    from umrs.orchestrator.readiness import ReadinessPoller

logger = logging.getLogger(__name__)

# Flag controlling whether preflight validation blocks sbatch submission.
# Set to "warn" during initial rollout; switch to "hard" once stable.
_PREFLIGHT_MODE = os.environ.get("UMRS_PREFLIGHT_MODE", "hard")

# Flag controlling whether certification is enforced.
# Set to "warn" during rollout; switch to "hard" once cert data is populated.
_CERTIFICATION_MODE = os.environ.get("UMRS_CERTIFICATION_MODE", "hard")


def _validate_partition(partition: str, site: Any) -> None:
    """Reject partition if not in site_config candidates or profiles.

    When a caller provides an explicit partition_override that doesn't
    match any partition known to this deployment's site_config, sbatch will
    fail with "invalid partition specified". Catch it early with a clear
    error so the job is rejected immediately (no retry loop). A comma list
    (candidates the submit chooses one of) is valid when every element is.
    """
    from umrs.orchestrator.partition_choice import split_partitions

    requested = split_partitions(partition)
    if not requested:
        raise RuntimeError(
            "No partition specified — set partition in pool roster, "
            "site_config scheduler.partition, or pass partition_override."
        )

    # Known: scheduler.partition candidates (comma-separated) + profile keys.
    candidates = split_partitions(getattr(site.scheduler, "partition", "") or "")
    profiles = getattr(site, "partition_profiles", {}) or {}
    unknown = [p for p in requested if p not in candidates and p not in profiles]
    if not unknown:
        return  # OK

    raise RuntimeError(
        f"Partition '{unknown[0]}' is not valid for this deployment. "
        f"Known partitions: {candidates + list(profiles.keys())}. "
        "Use a pool roster (UMRS_PROVISION_ROSTER) or pass a valid partition_override."
    )


def _parse_backend_ref(backend_ref: str) -> dict[str, str]:
    parts = backend_ref.split("|")
    if len(parts) < 2:
        raise ValueError(f"Malformed backend reference: {backend_ref}")

    parsed: dict[str, str] = {"kind": parts[0]}
    for item in parts[1:]:
        if "=" not in item:
            continue
        key, value = item.split("=", 1)
        parsed[key] = value
    return parsed


_SCOPE_ORDER = {"system": 0, "project": 1, "user": 2}


def _entry_rank(
    owned: tuple[str, str | None, str | None],
    user_id: str | None,
    project_id: str | None,
) -> int:
    """Sort key of one catalog entry of a name, for the job's caller.

    ADR-122 D-5, the same order as ``api.endpoints`` resolves at submit: the
    caller's own user-scope entry, then their project's project-scope entry,
    then the identity-less order (system, project, user). ``owned`` is the
    entry's ``(scope, owner_id, project_id)``.
    """
    scope, owner_id, entry_project = owned
    if scope == "user" and user_id and owner_id == user_id:
        return -2
    if scope == "project" and project_id and entry_project == project_id:
        return -1
    return _SCOPE_ORDER.get(scope, 99)


def _resolve_model_entry(
    model_name: str,
    user_id: str | None = None,
    project_id: str | None = None,
) -> ModelEntry | None:
    """Resolve a model from the authoritative Postgres registry.

    Returns a full ModelEntry with runtime_config populated, or None
    if the model is not found.  The JSON catalog fallback is deprecated
    and only used as a last resort with a loud warning. With the job's
    ``user_id`` / ``project_id`` the caller's own entry of the name wins
    (``_entry_rank``); the submit policy checked that same entry.
    """
    from umrs.model_registry.models import ModelEntry
    from umrs.model_registry.store import AccessContext, ModelStore, PathValidator
    from umrs.shared.pg import build_durable_job_db_pool_from_env

    # ── Authoritative: Durable Postgres model store ──────────────────────────
    try:
        db_pool = build_durable_job_db_pool_from_env()
        conn = db_pool.getconn()
        try:
            store = ModelStore(conn, path_validator=PathValidator())
            entries = store.list_models(
                AccessContext(user_id="", is_admin=True),
                limit=500,
            )
            matches = [e for e in entries if e.name == model_name]
            if matches:
                matches.sort(
                    key=lambda e: _entry_rank(
                        (e.scope.value, e.owner_id, e.project_id), user_id, project_id
                    )
                )
                entry = matches[0]
                logger.info(
                    "Resolved model %s from durable store: family=%s storage_ref=%s runtime_config=%s",
                    model_name,
                    entry.runtime_config.model_family or "unknown",
                    entry.storage_ref,
                    "populated" if entry.runtime_config.model_family else "empty",
                )
                return entry
        finally:
            db_pool.putconn(conn)
            db_pool.closeall()
    except Exception:
        logger.warning(
            "Durable model store unavailable while resolving %s; trying JSON fallback",
            model_name,
            exc_info=True,
        )

    # ── Deprecated: JSON catalog fallback ────────────────────────────────────
    try:
        from umrs.shared.model_catalog import load_catalog as _load_catalog

        models = _load_catalog().get("models", [])
        matches = [entry for entry in models if entry.get("name") == model_name]
        if matches:
            logger.warning(
                "Model %s resolved from DEPRECATED JSON catalog (not Postgres). "
                "Register it in the durable store via 'umrs-server model register'.",
                model_name,
            )
            matches.sort(
                key=lambda entry: _entry_rank(
                    (
                        str(entry.get("scope", "system")),
                        entry.get("owner_id"),
                        entry.get("project_id"),
                    ),
                    user_id,
                    project_id,
                )
            )
            # Convert dict to ModelEntry for compatibility
            return ModelEntry.from_dict(matches[0])
    except Exception:
        logger.debug("JSON catalog unavailable for %s", model_name, exc_info=True)

    return None


def _refuse_unserved_model(entry: ModelEntry) -> None:
    """The executor's own check, for a job the submit policy did not see (an
    administrator's, or one queued before its model was registered again)."""
    from umrs.model_registry.models import not_served_reason

    reason = not_served_reason(entry.name, entry.model_type.value)
    if reason:
        raise RuntimeError(f"endpoints.model_not_servable: {reason}")


def _resolve_registered_model(model_name: str) -> dict[str, Any] | None:
    """Resolve a model name from the UMRS catalog (backward-compat wrapper).

    Prefer _resolve_model_entry() for new code — it returns a full ModelEntry
    with runtime_config.  This wrapper exists for callers that expect a dict.
    """
    entry = _resolve_model_entry(model_name)
    if entry is None:
        return None
    return entry.to_dict()


def _check_active_certification(
    model_entry: ModelEntry,
    *,
    launcher_fingerprint: str = "",
) -> dict[str, Any] | None:
    """Return the active certification for *model_entry*, or None.

    Certification is enforced when _CERTIFICATION_MODE == "hard".
    In "warn" mode, missing certifications are logged but do not block.

    Returns a dict with keys: cert_id, model_name, launcher_fingerprint,
    sif_version, certified_config, smoke_test_passed, certified_at.
    """
    from umrs.shared.pg import build_durable_job_db_pool_from_env

    # If no launcher fingerprint is provided, skip fingerprint-based matching
    # but still check that at least one active certification exists.
    try:
        db_pool = build_durable_job_db_pool_from_env()
        conn = db_pool.getconn()
        try:
            with conn.cursor() as cur:
                if launcher_fingerprint:
                    cur.execute(
                        """
                        SELECT cert_id, model_id, model_name, launcher_fingerprint,
                               sif_version, sif_sha256, certified_config,
                               smoke_test_result, certified_at, tester, notes,
                               invalidated_at, invalidated_reason
                        FROM model_certifications
                        WHERE model_id = %s
                          AND launcher_fingerprint = %s
                          AND invalidated_at IS NULL
                          AND certified_at <= CURRENT_TIMESTAMP
                          AND (expires_at IS NULL OR expires_at > CURRENT_TIMESTAMP)
                        ORDER BY certified_at DESC
                        LIMIT 1
                        """,
                        (model_entry.model_id, launcher_fingerprint),
                    )
                else:
                    # No fingerprint available — accept any active certification
                    cur.execute(
                        """
                        SELECT cert_id, model_id, model_name, launcher_fingerprint,
                               sif_version, sif_sha256, certified_config,
                               smoke_test_result, certified_at, tester, notes,
                               invalidated_at, invalidated_reason
                        FROM model_certifications
                        WHERE model_id = %s
                          AND invalidated_at IS NULL
                          AND certified_at <= CURRENT_TIMESTAMP
                          AND (expires_at IS NULL OR expires_at > CURRENT_TIMESTAMP)
                        ORDER BY certified_at DESC
                        LIMIT 1
                        """,
                        (model_entry.model_id,),
                    )
                row = cur.fetchone()
                if row is None:
                    return None

                smoke_result = row[7] or {}
                return {
                    "cert_id": row[0],
                    "model_id": row[1],
                    "model_name": row[2],
                    "launcher_fingerprint": row[3],
                    "sif_version": row[4],
                    "sif_sha256": row[5],
                    "certified_config": row[6] or {},
                    "smoke_test_passed": (
                        smoke_result.get("passed", False)
                        if isinstance(smoke_result, dict)
                        else False
                    ),
                    "certified_at": str(row[8]) if len(row) > 8 else "",
                    "tester": row[9] if len(row) > 9 else "",
                }
        finally:
            db_pool.putconn(conn)
            db_pool.closeall()
    except Exception:
        logger.warning(
            "Certification check unavailable for %s; treating as uncertified",
            model_entry.name,
            exc_info=True,
        )
        return None


def _certification_smoke_passed(certification: dict[str, Any] | None) -> bool:
    """Return whether certification evidence contains a passing smoke result."""
    return certification is not None and certification.get("smoke_test_passed") is True


def _validate_certification_launcher_fingerprint(
    model_name: str, certification: dict[str, Any] | None
) -> None:
    """Reject passing evidence that is not bound to a launcher in enforce mode."""
    if not _certification_smoke_passed(certification):
        return
    if certification.get("launcher_fingerprint"):
        return

    message = (
        f"Model '{model_name}' has certification with missing launcher fingerprint evidence. "
        "Record a certification for the launcher with 'umrs model certify'."
    )
    if _CERTIFICATION_MODE == "hard":
        raise RuntimeError(message)
    if _CERTIFICATION_MODE == "warn":
        logger.warning(message)


def _validate_serving_launcher_fingerprint(model_name: str, launcher_fingerprint: str) -> None:
    """Require a request-to-launcher binding when certification is enforced."""
    if _CERTIFICATION_MODE == "hard" and not launcher_fingerprint:
        raise RuntimeError(
            f"Model '{model_name}' serving request is missing launcher_fingerprint. "
            "Provide the launcher fingerprint used for certification, or ask an "
            "administrator to record matching evidence with `umrs model certify MODEL_ID`."
        )


def _resolve_roster_defaults(model_name: str) -> dict[str, Any] | None:
    """Load roster defaults for ``model_name`` from the configured pool rosters.

    Degrades to ``None`` when the roster is unavailable (e.g. missing files or
    index load failure) — callers treat that as "no defaults". Previously the
    failure was completely silent; now we log once at WARNING level with the
    reason so operators can distinguish "no recipe" from "broken roster".
    """
    try:
        from ..orchestrator.provision_roster import resolve_model_provision_defaults

        return resolve_model_provision_defaults(model_name)
    except Exception:
        logger.warning(
            "Roster defaults resolution failed for %s; treating as no-defaults",
            model_name,
            exc_info=True,
        )
        return None


def build_deployment_profile(
    roster_defaults: dict[str, Any] | None,
    spec_overrides: dict[str, Any],
) -> dict[str, Any]:
    """Merge roster defaults with spec overrides for DeploymentSpec profile.

    env_vars precedence MUST NOT let an *empty* spec override stomp the
    roster: callers previously always passed "env_vars": requested_env even
    when it was {} (no spec env at all), zeroing the roster's env merge —
    observed silently losing VLLM_DOCKER_IMAGE + arch pins into every
    routine provision (verdict leg, 2026-09-11).
    """
    profile: dict[str, Any] = dict(roster_defaults or {})

    # Apply spec overrides — explicit values win; None values fall back
    # (profile stays the roster's); an empty env_vars map is NOT an
    # intentional override and cannot erase the roster's env key.
    for key, value in spec_overrides.items():
        if value is None:
            continue
        if key == "env_vars" and isinstance(value, dict) and not value:
            continue
        profile[key] = value

    # Handle env_vars merging — the roster side comes from roster_defaults
    # itself (the profile copy may already have been overwritten by a spec
    # env_map in the loop above; merging must not lose the roster keys).
    env_vars: dict[str, str] = {}
    roster_env = dict(roster_defaults or {}).get("env_vars")
    if isinstance(roster_env, dict):
        env_vars.update({str(k): str(v) for k, v in roster_env.items()})
    spec_env = spec_overrides.get("env_vars")
    if isinstance(spec_env, dict):
        env_vars.update({str(k): str(v) for k, v in spec_env.items()})
    if env_vars:
        profile["env_vars"] = env_vars

    return profile


def log_preflight_result(model_name: str, result: PreflightResult) -> None:
    """Log preflight validation results at appropriate level."""
    if result.passed:
        logger.info(
            "Preflight passed for %s: %d checks OK (%.0fms)",
            model_name,
            len(result.checks),
            result.total_duration_ms,
        )
    else:
        failures = [c for c in result.checks if c.status == "fail"]
        warnings = [c for c in result.checks if c.status == "warn"]
        logger.warning(
            "Preflight for %s: %d fail, %d warn, %d pass (%.0fms). Failures: %s",
            model_name,
            len(failures),
            len(warnings),
            len(result.checks) - len(failures) - len(warnings),
            result.total_duration_ms,
            [c.message for c in failures],
        )


def _record_hpc_identity(attempt: Any, job_info: Any) -> None:
    """Copy the backend's resolved HPC identity into the attempt (ADR-112 I-10).

    The scheduler persists ``attempt.metrics`` after the submit, so the
    login and account a provision ran under stay on record per attempt.
    """
    identity = (getattr(job_info, "metadata", None) or {}).get("hpc_identity")
    metrics = getattr(attempt, "metrics", None)
    if identity and isinstance(metrics, dict):
        metrics["hpc_identity"] = dict(identity)


def _short_progress_text(value: str | None, *, limit: int = 96) -> str:
    """Normalize and shorten progress text stored in job/endpoint metadata."""
    cleaned = " ".join((value or "").split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 3] + "..."


def _backend_progress_detail(job_info: Any) -> str:
    """Describe the current backend-side provisioning phase."""
    from umrs.orchestrator.base import JobStatus as OrchestratorJobStatus

    endpoint = getattr(job_info, "endpoint", None)
    target = None
    if endpoint and getattr(endpoint, "node", None) and endpoint.node != "pending":
        target = f"{endpoint.node}:{endpoint.litellm_port}"

    if job_info.status == OrchestratorJobStatus.PENDING:
        return "waiting for scheduler allocation"
    if job_info.status == OrchestratorJobStatus.STARTING:
        if target:
            return f"starting container / loading model at {target}"
        return "starting container / loading model"
    if job_info.status in (OrchestratorJobStatus.RUNNING, OrchestratorJobStatus.READY):
        if target:
            return f"services up at {target}; waiting for readiness"
        return "services starting; waiting for readiness"
    if job_info.status == OrchestratorJobStatus.STOPPED:
        return "backend job stopped"
    if job_info.error_message:
        return _short_progress_text(job_info.error_message)
    return "waiting for backend status"


def _readiness_progress_detail(endpoint: Any, error: str | None) -> str:
    """Describe readiness-probe progress in a user-facing way."""
    target = f"{endpoint.host}:{endpoint.port}"
    if not error:
        return f"waiting for endpoint readiness ({target})"

    lowered = error.lower()
    if "connection error" in lowered or "connection refused" in lowered:
        return "starting LiteLLM / waiting for service port"
    if "chat probe timeout" in lowered or "request timeout" in lowered:
        return "loading model weights / waiting for inference warmup"
    if any(
        code in lowered for code in ("http 404", "http 500", "http 502", "http 503")
    ):
        return "starting LiteLLM / waiting for proxy readiness"
    if "no models in response" in lowered or "expected model" in lowered:
        return "registering served model / loading model"
    if "chat probe http" in lowered or "chat probe error" in lowered:
        return "endpoint reachable; waiting for inference readiness"

    return f"waiting for endpoint readiness ({target}): {_short_progress_text(error, limit=72)}"


class EndpointProvisionBackend(OrchestratorBackend):
    """
    Backend adapter for endpoint provisioning jobs.

    Wraps the existing orchestration backend to submit vLLM/LiteLLM
    endpoint provisioning jobs via the durable job tracking system.
    """

    def __init__(
        self,
        orchestrator: BaseOrchestrator,
        registry: EndpointRegistry,
        port_manager,
        user_store=None,
    ):
        """
        Initialize adapter.

        Args:
            orchestrator: Underlying orchestrator (Compose/K8s/Slurm)
            registry: Endpoint registry for registration
            port_manager: Port allocation manager
            user_store: Optional UserStore for resolving per-user Slurm accounts
        """
        self.orchestrator = orchestrator
        self.registry = registry
        self.port_manager = port_manager
        self._user_store = user_store

    def _resolve_slurm_account(self, user_id: str) -> str | None:
        """Look up the submitting user's Slurm account from their admin record.

        Uses the per-site ``slurm_accounts`` dict when available, falling back
        to the flat ``slurm_account`` field.

        Returns ``None`` when no UserStore is configured, the user is not
        enrolled, or the record has no account set for the current site.
        """
        if not self._user_store or not user_id:
            return None
        try:
            from umrs.orchestrator.site_config import load_site_config

            site_name: str | None = None
            try:
                site_name = load_site_config().name
            except Exception:  # noqa: BLE001, S110 — best-effort adapter path, reported not raised
                pass
            record = self._user_store.get(user_id)
            return record.resolve_slurm_account(site_name)
        except Exception:  # noqa: BLE001 — best-effort adapter path, reported not raised
            logger.debug("Could not resolve slurm_account for user %s", user_id)
            return None

    @property
    def backend_name(self) -> str:
        """Return orchestrator type name."""
        backend_name = getattr(self.orchestrator, "backend_name", None)
        if isinstance(backend_name, str):
            return backend_name

        backend_type = getattr(self.orchestrator, "backend_type", None)
        if hasattr(backend_type, "value"):
            return backend_type.value
        if isinstance(backend_type, str):
            return backend_type

        return "unknown"

    async def submit_job(
        self,
        job: Job,
        attempt: JobAttempt,
    ) -> str:
        """
        Submit endpoint provisioning to the orchestrator.

        Builds a DeploymentSpec from the authoritative registry (with
        runtime_config), runs preflight validation, and generates explicit
        env vars so serve.slurm no longer derives runtime configuration
        from model-name pattern matching.

        Returns:
            Backend reference (slurm job ID)
        """
        # Lazy imports to avoid circular dependencies with orchestrator
        from umrs.model_registry.capabilities import endpoint_limit_metadata
        from umrs.orchestrator.deployment_spec import DeploymentSpec
        from umrs.orchestrator.endpoint_access import served_entry_metadata
        from umrs.orchestrator.endpoint_mounts import build_mount_environment
        from umrs.orchestrator.preflight import PreflightValidator
        from umrs.orchestrator.site_config import load_site_config

        spec = job.spec

        # ── Extract endpoint parameters ──────────────────────────────────────
        model_name = spec.get("model", "default")
        model_path = spec.get("model_path")
        project_id = job.project_id
        gpu_count = spec.get("gpu_count", 1)
        node_count = spec.get("node_count")
        max_model_len = spec.get("max_model_len", 4096)
        ttl_sec = (
            job.ttl_seconds
            if job.ttl_seconds is not None and job.ttl_seconds > 0
            else spec.get("ttl_sec", 3600)
        )
        idle_ttl_sec = spec.get("idle_ttl_sec")
        parallel_strategy = spec.get("parallel_strategy")
        partition_override = spec.get("partition_override")
        nodelist_hint = spec.get("nodelist_hint")
        requested_env = dict(spec.get("env_vars") or {})
        tier = spec.get("tier") or "user"
        mount_env, mount_metadata = build_mount_environment(
            tier=str(tier),
            mounts=spec.get("mounts") if isinstance(spec.get("mounts"), dict) else None,
            egress_domains=spec.get("egress_domains")
            if isinstance(spec.get("egress_domains"), list)
            else None,
        )

        # ── Resolve model from authoritative registry ────────────────────────
        # ADR-122 D-5: for the job's caller (own user model, the project's,
        # then system), the entry the submit policy scope-checked.
        model_entry = _resolve_model_entry(model_name, job.user_id, str(project_id))
        if model_entry is None:
            raise RuntimeError(
                f"Model '{model_name}' not found in registry. "
                "Register it first: umrs-server model register {model_name} <path>"
            )
        _refuse_unserved_model(model_entry)
        if not model_path:
            model_path = model_entry.storage_ref

        # H-1 launcher leg (2026-10-19, same as the HTTP provision seam): a
        # non-admin durable endpoint_provision carries its caller roots into
        # the launch env; the launcher re-resolves every bind source and
        # fails closed on any escape. tier=system (admin-only) skips the gate.
        from umrs.orchestrator.caller_roots import apply_caller_roots_env

        requested_env = apply_caller_roots_env(
            requested_env,
            tier=str(tier),
            project_id=str(project_id),
            user_id=job.user_id,
            model_entry=model_entry.to_dict(),
            model_path=model_path,
        )

        # ── Check certification (enforced per _CERTIFICATION_MODE) ──────────
        certification = _check_active_certification(
            model_entry,
            launcher_fingerprint=spec.get("launcher_fingerprint", ""),
        )
        _validate_certification_launcher_fingerprint(model_name, certification)
        if not _certification_smoke_passed(certification):
            if _CERTIFICATION_MODE == "hard":
                raise RuntimeError(
                    f"Model '{model_name}' has no active certification. "
                    "Ask an administrator to record certification evidence with "
                    "`umrs model certify MODEL_ID`, or run with "
                    "UMRS_CERTIFICATION_MODE=warn"
                )
            else:
                logger.warning(
                    "Model '%s' has no active certification (mode=%s) — proceeding "
                    "anyway; ask an administrator to record certification evidence "
                    "with `umrs model certify MODEL_ID`",
                    model_name,
                    _CERTIFICATION_MODE,
                )
        else:
            logger.info(
                "Certification found for %s: cert_id=%s fingerprint=%s smoke=%s certified=%s",
                model_name,
                certification["cert_id"],
                certification.get("launcher_fingerprint", "none"),
                certification.get("smoke_test_passed", False),
                certification.get("certified_at", "unknown"),
            )

        _validate_serving_launcher_fingerprint(
            model_name, spec.get("launcher_fingerprint", "")
        )

        # ── Build DeploymentSpec ─────────────────────────────────────────────
        site = load_site_config()
        roster_defaults = _resolve_roster_defaults(model_name)
        profile = build_deployment_profile(
            roster_defaults=roster_defaults,
            spec_overrides={
                "gpu_count": gpu_count,
                "node_count": node_count,
                "max_model_len": max_model_len,
                "partition": partition_override,
                "parallel_strategy": parallel_strategy,
                "ttl_sec": ttl_sec,
                "tier": tier,
                **({"env_vars": requested_env} if requested_env else {}),
            },
        )

        deployment_spec = DeploymentSpec.from_registry(
            entry=model_entry,
            profile=profile,
            site_config=site,
        )

        logger.info(
            "DeploymentSpec generated: %s family=%s parser=%s reasoning=%s "
            "tp=%s pp=%s ctx=%s partition=%s",
            model_name,
            deployment_spec.model_family,
            deployment_spec.tool_call_parser,
            deployment_spec.reasoning_parser,
            deployment_spec.tp,
            deployment_spec.pp,
            deployment_spec.max_model_len,
            deployment_spec.partition,
        )

        # ── Validate partition against site_config ─────────────────────────
        _validate_partition(deployment_spec.partition, site)

        # ── Run preflight validation ─────────────────────────────────────────
        preflight = PreflightValidator(spec=deployment_spec, site_config=site)
        result = await preflight.run_all()

        log_preflight_result(model_name, result)

        if not result.passed:
            if _PREFLIGHT_MODE == "hard":
                failures = [c for c in result.checks if c.status == "fail"]
                raise RuntimeError(
                    f"Preflight validation failed for '{model_name}': "
                    + "; ".join(c.message for c in failures)
                )
            else:
                logger.warning(
                    "Preflight validation failed for '%s' but UMRS_PREFLIGHT_MODE=%s "
                    "— proceeding anyway. Failures: %s",
                    model_name,
                    _PREFLIGHT_MODE,
                    [c.message for c in result.checks if c.status == "fail"],
                )

        # ── Generate sbatch env from DeploymentSpec ──────────────────────────
        submit_env = deployment_spec.generate_sbatch_env()

        # Overlay deployment-time values that are not part of DeploymentSpec
        submit_env["LITELLM_PORT"] = ""  # filled after port allocation
        submit_env["PROJECT_ID"] = project_id
        submit_env["MODEL_NAME"] = model_name
        submit_env["VLLM_MODEL_PATH"] = model_path
        submit_env["UMRS_JOB_TTL_SECONDS"] = str(job.ttl_seconds or 0)
        # ADR-048 D-1: the durable job id rides the wrapper so its respawn
        # budget ledger keys to the JOB lineage — one fic per job across any
        # number of attempts. Without this key each attempt's wrapper would
        # boot its own budget state and multiply respawn capacity.
        submit_env["UMRS_DURABLE_JOB_ID"] = job.job_id

        # LiteLLM master key from orchestrator process env
        litellm_master_key = os.environ.get("LITELLM_MASTER_KEY")
        if litellm_master_key:
            submit_env["LITELLM_MASTER_KEY"] = litellm_master_key

        # Mount env vars (MCP, RAG, egress)
        submit_env.update(mount_env)

        # Merge any user-provided env overrides (they win over spec)
        for k, v in requested_env.items():
            if isinstance(v, (str, int, float)):
                submit_env[str(k)] = str(v)

        # ── Allocate port ────────────────────────────────────────────────────
        target_host = self._determine_target_host()
        port = self.port_manager.allocate(attempt.attempt_id, target_host)
        if port is None:
            raise RuntimeError("Failed to allocate port for endpoint")
        submit_env["LITELLM_PORT"] = str(port)

        # ── Resolve Slurm account ────────────────────────────────────────────
        slurm_account = self._resolve_slurm_account(job.user_id)

        try:
            # ── Submit to orchestrator ───────────────────────────────────────
            submit_kwargs: dict[str, Any] = {
                "model_path": model_path,
                "env": submit_env,
                "gpu_count": deployment_spec.gpus_per_node,
                "requesting_user": job.user_id,
                "ttl_seconds": job.ttl_seconds,
            }
            if slurm_account:
                submit_kwargs["slurm_account"] = slurm_account
            self._apply_advanced_layout_kwargs(
                submit_kwargs,
                node_count=deployment_spec.node_count,
                parallel_strategy=deployment_spec.parallel_strategy,
                partition_override=deployment_spec.partition,
                nodelist_hint=nodelist_hint,
                requested_env=submit_env,
            )
            job_info = await self.orchestrator.submit_job(**submit_kwargs)

            if not job_info or not job_info.job_id:
                self.port_manager.release(port, target_host)
                raise RuntimeError("Backend failed to submit job")
            _record_hpc_identity(attempt, job_info)

            actual_host = job_info.endpoint.node if job_info.endpoint else target_host

            # ── Register endpoint ────────────────────────────────────────────
            endpoint_metadata: dict[str, Any] = {
                "durable_job_id": job.job_id,
                "attempt_id": attempt.attempt_id,
                "attempt_no": attempt.attempt_no,
                "deployment_spec": deployment_spec.to_dict(),
                "preflight_passed": result.passed,
                "certification": certification,
                # Surfaced to Gateway (/gw/llm/v1/models, /gw/endpoints) so
                # clients (VS Code Copilot model picker) size their context
                # window correctly instead of falling back to a ~32k default.
                "max_model_len": deployment_spec.max_model_len,
            }
            if idle_ttl_sec is not None:
                with contextlib.suppress(TypeError, ValueError):
                    parsed_idle_ttl = int(idle_ttl_sec)
                    if parsed_idle_ttl > 0:
                        endpoint_metadata["idle_ttl_sec"] = parsed_idle_ttl
            endpoint_metadata.update(mount_metadata)
            # W5/U3 (2026-10-05): max_output_tokens / reasoning flags for the
            # LLM proxy's /v1/models listing, from the catalog entry.
            endpoint_metadata.update(endpoint_limit_metadata(model_entry.to_dict()))
            # ADR-122 D-4: an endpoint serving a user-scope model starts
            # owner-only, as on POST /umrs/endpoints/provision; D-5: the row
            # records which catalog entry it serves.
            endpoint_metadata.update(
                served_entry_metadata(model_entry.to_dict(), job.user_id, tier)
            )
            env_served_name = deployment_spec.huggingface_id
            if env_served_name and env_served_name != model_name:
                endpoint_metadata["served_model_name"] = env_served_name
            endpoint_metadata.setdefault("job_status", job_info.status.value)
            endpoint_metadata.setdefault("detail", _backend_progress_detail(job_info))
            if deployment_spec.parallel_strategy != "tp_pp":
                endpoint_metadata["parallel_strategy"] = (
                    deployment_spec.parallel_strategy
                )

            self.registry.register(
                project_id=project_id,
                model=model_name,
                job_id=job_info.job_id,
                host=actual_host,
                port=port,
                backend=self.backend_name,
                ttl_sec=ttl_sec,
                metadata=endpoint_metadata,
            )

            logger.info(
                "Submitted endpoint provision: job=%s attempt=%s backend_ref=%s spec_version=%s",
                job.job_id,
                attempt.attempt_id,
                job_info.job_id,
                deployment_spec.spec_version,
            )

            return job_info.job_id

        except Exception:
            self.port_manager.release(port, target_host)
            raise

    @staticmethod
    def _apply_advanced_layout_kwargs(
        submit_kwargs: dict[str, Any],
        *,
        node_count: int | None,
        parallel_strategy: str | None,
        partition_override: str | None,
        nodelist_hint: str | None,
        requested_env: dict[str, Any] | None,
    ) -> None:
        """Inject multi-node layout and explicit placement flags.

        Forwards multi-node sizing (``node_count``/``parallel_strategy``) and
        operator-requested placement (``partition_override``/``nodelist_hint``)
        to the orchestrator. Without the placement flags, the Slurm wrapper
        backend auto-selects a partition and ignores explicit ``--partition``
        sizing requested at provision time.
        """
        if node_count is not None:
            submit_kwargs["node_count"] = node_count
        if partition_override:
            submit_kwargs["partition_override"] = partition_override
        if nodelist_hint:
            submit_kwargs["nodelist_hint"] = nodelist_hint
        eff_strategy = parallel_strategy or (requested_env or {}).get(
            "VLLM_PARALLEL_STRATEGY", ""
        )
        if eff_strategy:
            submit_kwargs["env"]["VLLM_PARALLEL_STRATEGY"] = eff_strategy
            is_tep = eff_strategy.lower() == "tep"
            if is_tep and node_count and node_count > 1:
                submit_kwargs["env"]["VLLM_EXPERT_PARALLEL"] = "1"

    def _determine_target_host(self) -> str:
        """Determine target host based on orchestrator type."""
        backend_name = self.backend_name.lower()
        if backend_name in ("compose", "docker-compose"):
            return "localhost"
        if backend_name in ("kubernetes", "k8s"):
            return "mini-rivault"  # K8s Service DNS
        if backend_name in ("slurm", "slurm-podman"):
            return "pending"  # Updated after allocation
        return "localhost"


async def _venue_first_ready_marker(job_id: str, orchestrator: Any) -> str | None:
    """Wrapper's own `RIVAULT_FIRST_READY_AT` from the venue drop, when readable."""
    read = getattr(orchestrator, "_read_remote_job_info", None)
    if not (job_id and callable(read)):
        return None
    try:
        info_content = await read(job_id)
    except Exception:  # noqa: BLE001 — informational read, never blocks
        return None
    if not isinstance(info_content, str) or not info_content:
        return None
    for line in info_content.splitlines():
        if line.startswith("RIVAULT_FIRST_READY_AT="):
            return line.split("=", 1)[1].strip()
    return None


async def _maybe_emit_venue_first_ready_span(
    *, attempt: Any, orchestrator: Any
) -> None:
    """WP-12 venue leg: emit `umrs.venue.first_ready` once per provision.

    Start = attempt.created_at (the provision accepted). End = the wrapper's OWN
    stamp `RIVAULT_FIRST_READY_AT` when the venue info.drop carries it (venue
    time exactly, per the package's venue-emitted rule); otherwise the server's
    first READY instant (attribute `umrs.source="control"`). Missing markers at
    pre-WP-12 launchers stay honest — never invented. No-op when OTel is off or
    the read errors — the obs path never blocks a registry transition.
    """
    job_id = str(attempt.backend_ref or "")
    from umrs.jobs.timing import maybe_emit_span

    venue_marker = await _venue_first_ready_marker(job_id, orchestrator)
    started = getattr(attempt, "created_at", None) or getattr(
        attempt, "started_at", None
    )
    end_val = (
        venue_marker
        or getattr(attempt, "ended_at", None)
        or getattr(attempt, "started_at", None)
    )
    if started is None or end_val is None:
        return
    maybe_emit_span(
        "umrs.venue.first_ready",
        started_at=started,
        transitioned_at=end_val,
        attributes={
            "umrs.job_id": str(attempt.job_id),
            "umrs.attempt_id": str(attempt.attempt_id),
            "umrs.backend_ref": job_id,
            "umrs.source": "venue" if venue_marker else "control",
        },
    )


class EndpointProvisionStatusChecker(BackendStatusChecker):
    """
    Status checker for endpoint provisioning jobs.

    Uses ReadinessPoller to check if endpoints are up and healthy.
    """

    def __init__(
        self,
        readiness_poller: ReadinessPoller,
        registry: EndpointRegistry,
        orchestrator: BaseOrchestrator | None = None,
    ):
        """
        Initialize checker.

        Args:
            readiness_poller: Poller for health/readiness checks
            registry: Endpoint registry to lookup endpoints
            orchestrator: Optional backend for status refresh and host discovery
        """
        self.readiness_poller = readiness_poller
        self.registry = registry
        self.orchestrator = orchestrator
        self._readiness_attempts: dict[str, int] = {}
        self._last_readiness_error: dict[str, str] = {}
        self._last_readiness_target: dict[str, tuple[str, int]] = {}

    @property
    def job_type(self) -> JobType:
        return JobType.ENDPOINT_PROVISION

    async def check_status(
        self,
        attempt: JobAttempt,
        job: Job,
    ) -> AttemptCheckResult:
        """
        Check status of an endpoint provisioning attempt.

        Looks up the endpoint in registry and checks readiness.
        """
        # Get backend ref (container/k8s/slurm job ID)
        backend_ref = attempt.backend_ref
        if not backend_ref:
            return AttemptCheckResult.failed("No backend reference")

        backend_error = await self._refresh_from_backend(backend_ref)
        if backend_error:
            return AttemptCheckResult.failed(backend_error)

        # Lookup endpoint in registry
        endpoint = self.registry.get_by_job_id(backend_ref)
        if not endpoint:
            return AttemptCheckResult.running("waiting for endpoint registration")

        from umrs.orchestrator.endpoint_registry import EndpointStatus

        if endpoint.status == EndpointStatus.FAILED:
            self._clear_readiness_tracking(backend_ref)
            return AttemptCheckResult.failed(
                endpoint.error_message
                or endpoint.metadata.get("error", "endpoint failed")
            )

        if endpoint.host in ("", "pending"):
            return AttemptCheckResult.running(
                str(endpoint.metadata.get("detail") or "waiting for backend allocation")
            )

        # Check if endpoint is ready
        try:
            readiness_probe = str(endpoint.metadata.get("readiness_probe") or "chat")
            (
                is_ready,
                is_degraded,
                models,
                error,
            ) = await self.readiness_poller.check_ready_detail(
                endpoint.host,
                endpoint.port,
                probe_model=endpoint.model,
                probe_kind=readiness_probe,
            )

            check_no = self._next_readiness_check_no(
                backend_ref,
                endpoint.host,
                endpoint.port,
            )

            if check_no == 1:
                logger.info(
                    "Starting readiness polling for %s at %s:%s via durable monitor (auth=%s)",
                    backend_ref,
                    endpoint.host,
                    endpoint.port,
                    "yes" if self.readiness_poller.config.auth_token else "no",
                )

            if is_ready:
                logger.info(
                    "Endpoint %s ready after durable monitor check %s at %s:%s. Models: %s",
                    backend_ref,
                    check_no,
                    endpoint.host,
                    endpoint.port,
                    models,
                )
                self._clear_readiness_tracking(backend_ref)
                # Transition the endpoint registry status to READY
                self.registry.update_metadata(
                    backend_ref,
                    {
                        "detail": "endpoint ready",
                        "readiness_error": None,
                    },
                )
                self.registry.mark_ready(backend_ref)
                await _maybe_emit_venue_first_ready_span(
                    attempt=attempt, orchestrator=self.orchestrator
                )
                return AttemptCheckResult.succeeded(
                    metrics={
                        "host": endpoint.host,
                        "port": endpoint.port,
                        "endpoint_status": "ready",
                    },
                )

            if is_degraded:
                logger.warning(
                    "Endpoint %s degraded at check %s — reachable but unhealthy: %s",
                    backend_ref,
                    check_no,
                    error or "no error detail",
                )
                progress_detail = _readiness_progress_detail(endpoint, error)
                self.registry.update_metadata(
                    backend_ref,
                    {
                        "detail": f"degraded: {progress_detail}"
                        if progress_detail
                        else "degraded",
                        "readiness_error": _short_progress_text(error)
                        if error
                        else None,
                    },
                )
                self.registry.mark_degraded(backend_ref)
                return AttemptCheckResult.running(
                    "degraded: endpoint reachable but unhealthy"
                )

            last_error = self._last_readiness_error.get(backend_ref)
            if check_no == 1 or check_no % 5 == 0 or error != last_error:
                logger.info(
                    "Readiness pending for %s at %s:%s after durable monitor check %s: %s",
                    backend_ref,
                    endpoint.host,
                    endpoint.port,
                    check_no,
                    error or "not ready",
                )
            self._last_readiness_error[backend_ref] = error or ""

            progress_detail = _readiness_progress_detail(endpoint, error)
            self.registry.update_metadata(
                backend_ref,
                {
                    "detail": progress_detail,
                    "readiness_error": _short_progress_text(error) if error else None,
                    "readiness_check_no": check_no,
                },
            )

            return AttemptCheckResult.running(progress_detail)

        except Exception as e:  # noqa: BLE001 — best-effort adapter path, reported not raised
            logger.warning(f"Readiness check failed for {backend_ref}: {e}")

            # Don't mark as failed on transient errors
            # Only fail if endpoint explicitly reports failure
            if endpoint.status == EndpointStatus.FAILED:
                self._clear_readiness_tracking(backend_ref)
                return AttemptCheckResult.failed(
                    endpoint.error_message or endpoint.metadata.get("error", str(e))
                )

            progress_detail = _readiness_progress_detail(endpoint, str(e))
            self.registry.update_metadata(
                backend_ref,
                {
                    "detail": progress_detail,
                    "readiness_error": _short_progress_text(str(e)),
                },
            )

            return AttemptCheckResult.running(progress_detail)

    async def check_attempt(
        self,
        attempt: JobAttempt,
        job: Job,
    ) -> AttemptCheckResult:
        """Backward-compatible wrapper for older tests/callers."""
        return await self.check_status(attempt, job)

    async def _refresh_from_backend(self, backend_ref: str) -> str | None:
        """Refresh endpoint coordinates and coarse status from backend state."""
        if self.orchestrator is None:
            return None

        try:
            job_info = await self.orchestrator.get_job_status(backend_ref)
        except Exception as exc:  # noqa: BLE001 — best-effort adapter path, reported not raised
            logger.warning(
                "Failed to refresh backend status for %s: %s", backend_ref, exc
            )
            return None

        from umrs.orchestrator.base import JobStatus as OrchestratorJobStatus
        from umrs.orchestrator.endpoint_registry import EndpointStatus

        progress_metadata = {
            "job_status": job_info.status.value,
            "detail": _backend_progress_detail(job_info),
        }
        if job_info.error_message:
            progress_metadata["backend_error"] = _short_progress_text(
                job_info.error_message
            )

        if job_info.endpoint:
            self.registry.update_location(
                backend_ref,
                host=job_info.endpoint.node,
                port=job_info.endpoint.litellm_port,
                metadata=progress_metadata,
            )
        else:
            self.registry.update_metadata(backend_ref, progress_metadata)

        if job_info.status == OrchestratorJobStatus.PENDING:
            self.registry.update_status(backend_ref, EndpointStatus.PROVISIONING)
        elif job_info.status in (
            OrchestratorJobStatus.STARTING,
            OrchestratorJobStatus.RUNNING,
            OrchestratorJobStatus.READY,
        ):
            self.registry.update_status(backend_ref, EndpointStatus.STARTING)
        elif job_info.status in (
            OrchestratorJobStatus.FAILED,
            OrchestratorJobStatus.STOPPED,
        ):
            self._clear_readiness_tracking(backend_ref)
            error = job_info.error_message or (
                f"Backend job {backend_ref} {job_info.status.value}"
            )
            self.registry.update_metadata(
                backend_ref,
                {
                    "job_status": job_info.status.value,
                    "detail": _short_progress_text(error),
                },
            )
            self.registry.mark_failed(backend_ref, error)
            return error

        return None

    def _next_readiness_check_no(self, backend_ref: str, host: str, port: int) -> int:
        target = (host, port)
        if self._last_readiness_target.get(backend_ref) != target:
            self._last_readiness_target[backend_ref] = target
            self._readiness_attempts[backend_ref] = 0
            self._last_readiness_error.pop(backend_ref, None)

        check_no = self._readiness_attempts.get(backend_ref, 0) + 1
        self._readiness_attempts[backend_ref] = check_no
        return check_no

    def _clear_readiness_tracking(self, backend_ref: str) -> None:
        self._readiness_attempts.pop(backend_ref, None)
        self._last_readiness_error.pop(backend_ref, None)
        self._last_readiness_target.pop(backend_ref, None)


def _embedding_path(value: Any, label: str) -> str:
    """Read a path from either the flat or the nested input/output spec."""
    if isinstance(value, dict):
        value = value.get("path", value.get("file"))
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"embedding_batch_invalid_spec: {label} path is required")
    return value.strip()


def _validate_embedding_formats(spec: dict[str, Any]) -> None:
    for direction in ("input", "output"):
        value = spec.get(f"{direction}_format", "jsonl")
        if not isinstance(value, str) or value.lower() not in {"jsonl", "jsonlines"}:
            raise ValueError(
                f"embedding_batch_invalid_spec: {direction}_format must be jsonl"
            )
    if spec.get("input_key", "text") != "text":
        raise ValueError("embedding_batch_invalid_spec: input_key must be text")


# File-backed batches use the same 500-row budget as the other batch lanes.
# Read at most one byte beyond the byte budget so oversized files are rejected
# before they can be materialized or parsed as a whole.
_EMBEDDING_BATCH_MAX_FILE_BYTES = 1024 * 1024
_EMBEDDING_BATCH_MAX_ROWS = 500
_JSONL_READ_CHUNK_BYTES = 64 * 1024
_JSONL_RESULT_ENDINGS = (
    "\r\n",
    "\n",
    "\r",
    "\v",
    "\f",
    "\x1c",
    "\x1d",
    "\x1e",
    "\x85",
    "\u2028",
    "\u2029",
)
_JSONL_RESULT_SEPARATOR_CHARS = "".join(_JSONL_RESULT_ENDINGS)


def _jsonl_records(text: str, label: str, *, final: bool) -> tuple[list[str], str]:
    """Split a decoded chunk without splitting a record across chunk reads."""
    if label == "result":
        lines = text.splitlines(keepends=True)
        endings = _JSONL_RESULT_ENDINGS
    else:
        lines = list(io.StringIO(text, newline=None))
        endings = ("\n",)
    if not final and text.endswith("\r"):
        pending = lines[-1][:-1] + "\r" if label == "input" else lines[-1]
        return lines[:-1], pending
    if not final and lines and not lines[-1].endswith(endings):
        return lines[:-1], lines[-1]
    return lines, ""


def _jsonl_row_count(lines: list[str], label: str) -> int:
    """Count records using the same blank-line rules as their JSON parser."""
    if label == "result":
        return sum(bool(line.rstrip(_JSONL_RESULT_SEPARATOR_CHARS)) for line in lines)
    return sum(bool(line.strip()) for line in lines)


def _read_jsonl(path: str, label: str) -> tuple[bytes, str]:
    """Stream bounded JSONL bytes, rejecting byte/row overflow before parsing."""
    prefix = "invalid_spec" if label == "input" else "result_inconsistent"
    decoder = codecs.getincrementaldecoder("utf-8")()
    payload = bytearray()
    pending = ""
    total_bytes = 0
    row_count = 0
    with open(path, "rb") as stream:
        while True:
            read_size = min(
                _JSONL_READ_CHUNK_BYTES,
                _EMBEDDING_BATCH_MAX_FILE_BYTES + 1 - total_bytes,
            )
            chunk = stream.read(read_size)
            if chunk:
                total_bytes += len(chunk)
                if total_bytes > _EMBEDDING_BATCH_MAX_FILE_BYTES:
                    raise ValueError(
                        f"embedding_batch_{prefix}: {label} JSONL exceeds "
                        f"{_EMBEDDING_BATCH_MAX_FILE_BYTES}-byte limit"
                    )
            final = not chunk
            text = pending + decoder.decode(chunk, final=final)
            lines, pending = _jsonl_records(text, label, final=final)
            row_count += _jsonl_row_count(lines, label)
            if row_count > _EMBEDDING_BATCH_MAX_ROWS:
                raise ValueError(
                    f"embedding_batch_{prefix}: {label} JSONL capped at "
                    f"{_EMBEDDING_BATCH_MAX_ROWS} rows"
                )
            payload.extend(chunk)
            if final:
                break
    return bytes(payload), hashlib.sha256(payload).hexdigest()


def _embedding_spec(job: Job) -> tuple[str, str, str]:
    """Validate the small, file-based EMBEDDING_BATCH contract."""
    spec = job.spec
    if not isinstance(spec, dict):
        raise TypeError("embedding_batch_invalid_spec: spec must be an object")
    model = spec.get("model", spec.get("model_name"))
    if not isinstance(model, str) or not model.strip():
        raise ValueError("embedding_batch_invalid_spec: model is required")
    input_value = spec.get("input_path", spec.get("input"))
    output_value = spec.get("output_path", spec.get("output"))
    input_path = _embedding_path(input_value, "input")
    output_path = _embedding_path(output_value, "output")
    if os.path.abspath(input_path) == os.path.abspath(output_path):
        raise ValueError("embedding_batch_invalid_spec: input and output must differ")
    _validate_embedding_formats(spec)
    return model.strip(), input_path, output_path


def _read_embedding_inputs(path: str) -> list[dict[str, Any]]:
    """Read JSONL rows containing an optional id and a required text string."""
    rows: list[dict[str, Any]] = []
    try:
        payload, _ = _read_jsonl(path, "input")
        lines = io.StringIO(payload.decode("utf-8"), newline=None)
        for line_no, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"embedding_batch_invalid_input: line {line_no} is not JSON"
                ) from exc
            if not isinstance(value, dict) or not isinstance(value.get("text"), str):
                raise TypeError(f"embedding_batch_invalid_input: line {line_no} needs text")
            row_id = value.get("id", len(rows))
            if isinstance(row_id, bool) or not isinstance(row_id, (str, int)):
                raise TypeError(f"embedding_batch_invalid_input: line {line_no} has invalid id")
            rows.append({"id": row_id, "text": value["text"]})
    except (OSError, UnicodeError) as exc:
        raise RuntimeError(f"embedding_batch_input_read_failed: {exc}") from exc
    return rows


def _load_embedding_inference(model_name: str) -> Any:
    """Load the existing in-process embedding model only when a job runs."""
    from umrs.inference.embeddings import load_embedding_model

    return load_embedding_model(model_name)


def _embedding_vectors(result: Any) -> Any:
    """Accept the model's list result and the common result-wrapper shapes."""
    if isinstance(result, dict):
        return result.get("vectors", result.get("embeddings"))
    for name in ("vectors", "embeddings"):
        if hasattr(result, name):
            return getattr(result, name)
    return result


def _normalise_embedding_vectors(result: Any, expected: int) -> list[list[float]]:
    """Convert model output to finite JSON numbers and enforce row cardinality."""
    vectors = _embedding_vectors(result)
    if hasattr(vectors, "tolist"):
        vectors = vectors.tolist()
    if vectors is None:
        raise ValueError("inference returned no vectors")
    vectors = list(vectors)
    if expected == 1 and vectors and isinstance(vectors[0], (int, float)):
        vectors = [vectors]
    if len(vectors) != expected:
        raise ValueError(f"inference returned {len(vectors)} vectors for {expected} inputs")
    return [_normalise_embedding_vector(vector, i) for i, vector in enumerate(vectors)]


def _normalise_embedding_vector(vector: Any, row_no: int) -> list[float]:
    if hasattr(vector, "tolist"):
        vector = vector.tolist()
    if isinstance(vector, (str, bytes)):
        raise TypeError(f"inference returned an invalid vector at row {row_no}")
    try:
        values = [float(value) for value in vector]
    except (TypeError, ValueError) as exc:
        raise TypeError(f"inference returned an invalid vector at row {row_no}") from exc
    if not values or not all(math.isfinite(value) for value in values):
        raise ValueError(f"inference returned an invalid vector at row {row_no}")
    return values


def _embedding_payload(rows: list[dict[str, Any]]) -> bytes:
    """Canonical JSONL makes retries and result verification byte-stable."""
    return "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
        for row in rows
    ).encode("utf-8")


def _write_embedding_result(path: str, rows: list[dict[str, Any]]) -> str:
    """Write one complete result, never exposing a partially written JSONL file."""
    payload = _embedding_payload(rows)
    if len(payload) > _EMBEDDING_BATCH_MAX_FILE_BYTES:
        raise ValueError(
            "embedding_batch_output_too_large: generated result JSONL exceeds "
            f"{_EMBEDDING_BATCH_MAX_FILE_BYTES}-byte limit"
        )
    temporary: str | None = None
    try:
        parent = os.path.dirname(os.path.abspath(path))
        os.makedirs(parent, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=".embedding_batch-", dir=parent)
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = None
    except (OSError, TypeError, ValueError) as exc:
        raise RuntimeError(f"embedding_batch_output_write_failed: {exc}") from exc
    finally:
        if temporary is not None:
            with contextlib.suppress(OSError):
                os.unlink(temporary)
    return hashlib.sha256(payload).hexdigest()


def _embedding_backend_ref(
    output_path: str, model: str, count: int, digest: str
) -> str:
    return "|".join(
        (
            "embedding_batch",
            f"output_path={quote(output_path, safe='')}",
            f"model={quote(model, safe='')}",
            f"count={count}",
            f"sha256={digest}",
        )
    )


class EmbeddingBatchBackend(OrchestratorBackend):
    """Synchronous durable executor for file-based text embedding batches.

    ``inference_backend`` is deliberately an injection point: production uses
    the existing ``EmbeddingModel.compute_embeddings`` implementation, while
    tests can provide a tiny object with that same method (or ``encode``).
    """

    def __init__(self, inference_backend: Any = None, model_loader: Any = None) -> None:
        self.inference_backend = inference_backend
        self.model_loader = model_loader or _load_embedding_inference

    @property
    def backend_name(self) -> str:
        return "embedding_batch"

    def _compute(self, model: str, texts: list[str]) -> Any:
        backend = self.inference_backend or self.model_loader(model)
        vectors: list[list[float]] = []
        for start in range(0, len(texts), 64):
            chunk = texts[start : start + 64]
            if hasattr(backend, "compute_embeddings"):
                result = backend.compute_embeddings(chunk)
            elif hasattr(backend, "encode"):
                result = backend.encode(chunk)
            elif callable(backend):
                result = backend(chunk)
            else:
                raise TypeError("inference backend has no compute_embeddings or encode method")
            vectors.extend(_normalise_embedding_vectors(result, len(chunk)))
        return vectors

    async def submit_job(self, job: Job, attempt: JobAttempt) -> str:
        model, input_path, output_path = _embedding_spec(job)
        inputs = _read_embedding_inputs(input_path)
        try:
            result = self._compute(model, [row["text"] for row in inputs])
            vectors = _normalise_embedding_vectors(result, len(inputs))
        except Exception as exc:
            raise RuntimeError(f"embedding_batch_inference_failed: {exc}") from exc
        rows = [
            {"id": row["id"], "text": row["text"], "model": model, "vector": vector}
            for row, vector in zip(inputs, vectors, strict=True)
        ]
        digest = _write_embedding_result(output_path, rows)
        metadata = {
            "output_path": output_path,
            "result_path": output_path,
            "model": model,
            "count": len(rows),
            "sha256": digest,
        }
        attempt.metrics = {**getattr(attempt, "metrics", {}), **metadata}
        return _embedding_backend_ref(output_path, model, len(rows), digest)


def _embedding_ref_metadata(backend_ref: str) -> dict[str, Any]:
    parsed = _parse_backend_ref(backend_ref)
    if parsed.get("kind") != "embedding_batch":
        raise ValueError("embedding_batch_result_inconsistent: unexpected backend reference")
    required = ("output_path", "model", "count", "sha256")
    if any(not parsed.get(key) for key in required):
        raise ValueError("embedding_batch_result_inconsistent: incomplete backend reference")
    try:
        count = int(parsed["count"])
    except ValueError as exc:
        raise ValueError("embedding_batch_result_inconsistent: invalid count") from exc
    if count < 0:
        raise ValueError("embedding_batch_result_inconsistent: invalid count")
    return {
        "output_path": unquote(parsed["output_path"]),
        "model": unquote(parsed["model"]),
        "count": count,
        "sha256": parsed["sha256"],
    }


def _decode_embedding_rows(
    payload: bytes, expected_count: int, expected_model: str
) -> list[dict[str, Any]]:
    try:
        rows = [json.loads(line) for line in payload.decode("utf-8").splitlines() if line]
        if len(rows) != expected_count:
            raise ValueError("embedding_batch_result_inconsistent: count mismatch")
        for row in rows:
            if not isinstance(row, dict) or row.get("model") != expected_model:
                raise ValueError("embedding_batch_result_inconsistent: model mismatch")
            _normalise_embedding_vector(row.get("vector"), len(rows))
    except (UnicodeError, TypeError, ValueError) as exc:
        if str(exc).startswith("embedding_batch_result_inconsistent"):
            raise
        raise ValueError(f"embedding_batch_result_inconsistent: {exc}") from exc
    return rows


def _verify_embedding_result(metadata: dict[str, Any], job: Job) -> dict[str, Any]:
    path = metadata["output_path"]
    try:
        expected_model, _, expected_path = _embedding_spec(job)
        if metadata["model"] != expected_model:
            raise ValueError("embedding_batch_result_inconsistent: model differs from job spec")
        if os.path.abspath(path) != os.path.abspath(expected_path):
            raise ValueError("embedding_batch_result_inconsistent: output path differs")
        payload, digest = _read_jsonl(path, "result")
    except UnicodeError as exc:
        raise ValueError(f"embedding_batch_result_inconsistent: {exc}") from exc
    except OSError as exc:
        raise RuntimeError(f"embedding_batch_result_missing: {exc}") from exc
    if digest != metadata["sha256"]:
        raise ValueError("embedding_batch_result_inconsistent: sha256 mismatch")
    _decode_embedding_rows(payload, metadata["count"], metadata["model"])
    return {**metadata, "result_path": path, "verified_after_submit": True}


class EmbeddingBatchStatusChecker(BackendStatusChecker):
    """Reconstruct terminal success solely from durable ref and result bytes."""

    @property
    def job_type(self) -> JobType:
        return JobType.EMBEDDING_BATCH

    async def check_status(self, attempt: JobAttempt, job: Job) -> AttemptCheckResult:
        if not attempt.backend_ref:
            return AttemptCheckResult.failed("embedding_batch_result_missing: no backend reference")
        try:
            metadata = _embedding_ref_metadata(attempt.backend_ref)
            metrics = _verify_embedding_result(metadata, job)
        except Exception as exc:  # noqa: BLE001 - terminal verification errors are explicit
            return AttemptCheckResult.failed(str(exc))
        return AttemptCheckResult.succeeded(metrics=metrics)

    async def check_attempt(self, attempt: JobAttempt, job: Job) -> AttemptCheckResult:
        return await self.check_status(attempt, job)


class IndexBuildBackend(OrchestratorBackend):
    """
    Backend adapter for index build jobs.

    Executes pgvector/HNSW index maintenance synchronously against the target
    database using the same admin connection settings as the server runtime.
    """

    @property
    def backend_name(self) -> str:
        return "index_build"

    async def submit_job(
        self,
        job: Job,
        attempt: JobAttempt,
    ) -> str:
        spec = job.spec
        database = (spec.get("database") or "").strip()
        table = (spec.get("table") or "").strip()
        if not database:
            raise ValueError("index_build requires spec.database")
        if not table:
            raise ValueError("index_build requires spec.table")

        rebuild = bool(spec.get("rebuild", False))
        index_name = spec.get("index_name") or None
        from umrs.shared.pgvector_index import (
            maintain_pgvector_index,
        )

        metrics = maintain_pgvector_index(
            database,
            table,
            rebuild=rebuild,
            index_name=index_name,
        )

        logger.info(
            "Completed index maintenance: job=%s attempt=%s db=%s table=%s action=%s",
            job.job_id,
            attempt.attempt_id,
            database,
            table,
            metrics.get("action", "unknown"),
        )

        return (
            f"index_build|database={database}|table={table}|"
            f"index={metrics['index_name']}|action={metrics['action']}"
        )


class IndexBuildStatusChecker(BackendStatusChecker):
    """Status checker for synchronous index-build jobs."""

    @property
    def job_type(self) -> JobType:
        return JobType.INDEX_BUILD

    async def check_status(
        self,
        attempt: JobAttempt,
        job: Job,
    ) -> AttemptCheckResult:
        backend_ref = attempt.backend_ref
        if not backend_ref:
            return AttemptCheckResult.failed("No backend reference")

        try:
            parsed = _parse_backend_ref(backend_ref)
        except ValueError as exc:
            return AttemptCheckResult.failed(str(exc))

        database = parsed.get("database") or job.spec.get("database")
        table = parsed.get("table") or job.spec.get("table")
        if not database or not table:
            return AttemptCheckResult.failed("Missing database/table metadata")

        if parsed.get("action"):
            return AttemptCheckResult.succeeded(
                metrics={
                    "database": database,
                    "table": table,
                    "index_name": parsed.get("index"),
                    "action": parsed["action"],
                    "verified_after_submit": True,
                }
            )

        try:
            from umrs.shared.pgvector_index import (
                maintain_pgvector_index,
            )

            metrics = maintain_pgvector_index(
                database,
                table,
                rebuild=False,
                index_name=parsed.get("index"),
            )
        except Exception as exc:  # noqa: BLE001 — best-effort adapter path, reported not raised
            return AttemptCheckResult.failed(str(exc))

        metrics["verified_after_submit"] = True
        return AttemptCheckResult.succeeded(metrics=metrics)

    async def check_attempt(
        self,
        attempt: JobAttempt,
        job: Job,
    ) -> AttemptCheckResult:
        return await self.check_status(attempt, job)


class CleanupBackend(OrchestratorBackend):
    """Backend adapter for explicit durable cleanup jobs."""

    def __init__(
        self,
        orchestrator,
        registry: EndpointRegistry,
        get_job_with_attempts: Callable[[str], tuple[Job, list[JobAttempt]]]
        | None = None,
    ):
        self.orchestrator = orchestrator
        self.registry = registry
        self.get_job_with_attempts = get_job_with_attempts

    @property
    def backend_name(self) -> str:
        return "cleanup"

    def _resolve_endpoint_job_id(self, target_job_id: str) -> str:
        endpoint = self.registry.get_by_job_id(target_job_id)
        if endpoint is not None:
            return target_job_id

        if self.get_job_with_attempts is None:
            return target_job_id

        try:
            target_job, attempts = self.get_job_with_attempts(target_job_id)
        except Exception:  # noqa: BLE001 — best-effort adapter path, reported not raised
            return target_job_id

        if target_job.job_type != JobType.ENDPOINT_PROVISION:
            raise ValueError(
                "cleanup target=endpoint requires an endpoint_provision job_id "
                "or a backend endpoint job id"
            )

        for prior_attempt in reversed(attempts):
            if prior_attempt.backend_ref:
                return prior_attempt.backend_ref

        raise ValueError(
            f"cleanup target job {target_job_id} has no provisioned backend reference yet"
        )

    async def submit_job(
        self,
        job: Job,
        attempt: JobAttempt,
    ) -> str:
        spec = job.spec
        target = (spec.get("target") or "").strip().lower()
        if target != "endpoint":
            raise ValueError(
                f"Unsupported cleanup target: {target or '<missing>'}. "
                "Supported targets: ['endpoint']"
            )

        target_job_id = (spec.get("job_id") or "").strip()
        if not target_job_id:
            raise ValueError("cleanup target=endpoint requires spec.job_id")

        resolved_job_id = self._resolve_endpoint_job_id(target_job_id)
        force = bool(spec.get("force", False))
        endpoint = self.registry.get_by_job_id(resolved_job_id)
        if endpoint is None:
            logger.info(
                "Cleanup job %s treated endpoint %s (requested=%s) as already absent",
                job.job_id,
                resolved_job_id,
                target_job_id,
            )
        else:
            await self.orchestrator.cleanup(resolved_job_id, force=force)
            self.registry.remove(resolved_job_id)

        logger.info(
            "Completed cleanup: job=%s attempt=%s target=%s resolved_target=%s force=%s",
            job.job_id,
            attempt.attempt_id,
            target_job_id,
            resolved_job_id,
            force,
        )
        backend_ref = f"cleanup|target=endpoint|job_id={resolved_job_id}"
        if resolved_job_id != target_job_id:
            backend_ref += f"|requested_job_id={target_job_id}"
        backend_ref += f"|force={int(force)}"
        return backend_ref


class CleanupStatusChecker(BackendStatusChecker):
    """Status checker for synchronous cleanup jobs."""

    def __init__(self, registry: EndpointRegistry):
        self.registry = registry

    @property
    def job_type(self) -> JobType:
        return JobType.CLEANUP

    async def check_status(
        self,
        attempt: JobAttempt,
        job: Job,
    ) -> AttemptCheckResult:
        backend_ref = attempt.backend_ref
        if not backend_ref:
            return AttemptCheckResult.failed("No backend reference")

        try:
            parsed = _parse_backend_ref(backend_ref)
        except ValueError as exc:
            return AttemptCheckResult.failed(str(exc))

        target = parsed.get("target") or (job.spec.get("target") or "")
        if target != "endpoint":
            return AttemptCheckResult.failed(
                f"Unsupported cleanup target in backend state: {target or '<missing>'}"
            )

        target_job_id = parsed.get("job_id") or job.spec.get("job_id")
        if not target_job_id:
            return AttemptCheckResult.failed("Missing cleanup target job_id")

        if self.registry.get_by_job_id(target_job_id) is None:
            metrics = {
                "target": "endpoint",
                "target_job_id": target_job_id,
            }
            requested_job_id = parsed.get("requested_job_id")
            if requested_job_id:
                metrics["requested_job_id"] = requested_job_id
            return AttemptCheckResult.succeeded(
                metrics=metrics,
                commit=False,
            )

        return AttemptCheckResult.failed(
            f"Cleanup target still present after submit: {target_job_id}"
        )

    async def check_attempt(
        self,
        attempt: JobAttempt,
        job: Job,
    ) -> AttemptCheckResult:
        return await self.check_status(attempt, job)


def _session_gc_backend(shared, session_store):
    """The SESSION_GC backend the status checker shares, else one of our own."""
    if shared is not None:
        return shared
    from .session_gc import SessionGcBackend

    return SessionGcBackend(session_store=session_store)


def create_backend_factory(
    orchestrator: BaseOrchestrator,
    registry: EndpointRegistry,
    port_manager,
    get_job_with_attempts: Callable[[str], tuple[Job, list[JobAttempt]]] | None = None,
    embedding_worker=None,
    s3_client=None,
    model_store=None,
    path_validator=None,
    user_store=None,
    session_store=None,
    extension_backends=None,
    session_gc_backend=None,
    extension_context=None,
    db_pool=None,
    embedding_backend=None,
):
    """
    Create a backend factory function for JobService.

    Args:
        orchestrator: Underlying orchestrator for endpoint jobs
        registry: Endpoint registry
        port_manager: Port allocation manager
        embedding_worker: Worker for index jobs (optional)
        s3_client: S3 client (optional)
        model_store: Model registry store for download jobs (optional)
        path_validator: Path validator for download jobs (optional)
        user_store: Optional UserStore for per-user Slurm account resolution
        session_gc_backend: The SESSION_GC backend shared with the status
            checker (optional; built from ``session_store`` when absent)

    Returns:
        Factory function: (JobType) -> OrchestratorBackend
    """
    # Pre-create backends
    endpoint_backend = EndpointProvisionBackend(
        orchestrator=orchestrator,
        registry=registry,
        port_manager=port_manager,
        user_store=user_store,
    )
    index_backend = IndexBuildBackend()
    embedding_batch_backend = EmbeddingBatchBackend(inference_backend=embedding_backend)
    from .data_ingestion import DataIngestionBackend

    data_ingestion_backend = DataIngestionBackend()
    cleanup_backend = CleanupBackend(
        orchestrator=orchestrator,
        registry=registry,
        get_job_with_attempts=get_job_with_attempts,
    )
    from .workflow_run import WorkflowRunBackend

    workflow_run_backend = WorkflowRunBackend()

    from .batch_infer import BatchInferBackend

    batch_infer_backend = BatchInferBackend()

    from .model_eval import ModelEvalBackend

    model_eval_backend = ModelEvalBackend()

    session_gc_backend = _session_gc_backend(session_gc_backend, session_store)

    from .knowledge_adapters import (
        DomainBenchmarkBackend,
        KnowledgeEmbedBackend,
        KnowledgeExportBackend,
        KnowledgeIngestBackend,
        KnowledgeUnderstandBackend,
        KnowledgeVerifyBackend,
    )

    model_download_backend = None
    if model_store and path_validator:
        from .model_download import ModelDownloadBackend

        model_download_backend = ModelDownloadBackend(
            model_store=model_store,
            path_validator=path_validator,
        )

    from .upgrade import EndpointUpgradeBackend

    endpoint_upgrade_backend = EndpointUpgradeBackend(
        orchestrator=orchestrator,
        registry=registry,
        port_manager=port_manager,
        user_store=user_store,
    )

    knowledge_ingest_backend = KnowledgeIngestBackend()
    knowledge_understand_backend = KnowledgeUnderstandBackend()
    knowledge_embed_backend = KnowledgeEmbedBackend()
    knowledge_verify_backend = KnowledgeVerifyBackend()
    domain_benchmark_backend = DomainBenchmarkBackend()
    knowledge_export_backend = KnowledgeExportBackend()

    from .reindex import KnowledgeReindexBackend

    knowledge_reindex_backend = KnowledgeReindexBackend()

    static_backends: dict[JobType, OrchestratorBackend] = {
        JobType.ENDPOINT_PROVISION: endpoint_backend,
        JobType.ENDPOINT_UPGRADE: endpoint_upgrade_backend,
        JobType.INDEX_BUILD: index_backend,
        JobType.EMBEDDING_BATCH: embedding_batch_backend,
        JobType.DATA_INGESTION: data_ingestion_backend,
        JobType.CLEANUP: cleanup_backend,
        JobType.WORKFLOW_RUN: workflow_run_backend,
        JobType.BATCH_INFER: batch_infer_backend,
        JobType.MODEL_EVAL: model_eval_backend,
        JobType.KNOWLEDGE_INGEST: knowledge_ingest_backend,
        JobType.KNOWLEDGE_UNDERSTAND: knowledge_understand_backend,
        JobType.KNOWLEDGE_EMBED: knowledge_embed_backend,
        JobType.KNOWLEDGE_VERIFY: knowledge_verify_backend,
        JobType.DOMAIN_BENCHMARK: domain_benchmark_backend,
        JobType.KNOWLEDGE_REINDEX: knowledge_reindex_backend,
        JobType.KNOWLEDGE_EXPORT: knowledge_export_backend,
    }

    def factory(job_type: JobType) -> OrchestratorBackend:
        if job_type == JobType.SESSION_GC:
            if session_gc_backend.session_store is None:
                raise RuntimeError(
                    "session_gc lacks a shared umrs_db session store (wiring missing)"
                )
            return session_gc_backend
        if job_type == JobType.MODEL_DOWNLOAD:
            if model_download_backend is None:
                raise RuntimeError(
                    "Model download backend not configured. Provide model_store and path_validator."
                )
            return model_download_backend
        if job_type in static_backends:
            return static_backends[job_type]
        lazy = _LAZY_BACKENDS.get(job_type)
        if lazy is None:
            raise ValueError(f"Unsupported job type: {job_type}")
        return lazy()

    return _with_extension_lanes(
        factory,
        extension_backends or {},
        extension_context=extension_context,
        db_pool=db_pool,
    )


def _research_loop_backend() -> OrchestratorBackend:
    from .research_loop_backend import ResearchLoopBackend

    return ResearchLoopBackend()


def _hpc_script_backend() -> OrchestratorBackend:
    from .hpc_script import build_hpc_script_services

    return build_hpc_script_services()["backend"]


def _object_verify_backend() -> OrchestratorBackend:
    from .object_verify import ObjectVerifyBackend

    return ObjectVerifyBackend()


def _step_image_check_backend() -> OrchestratorBackend:
    from umrs.step_images.check_job import StepImageCheckBackend

    return StepImageCheckBackend()


def _source_import_backend() -> OrchestratorBackend:
    from .source_import import SourceImportBackend

    return SourceImportBackend()


def _native_build_backend() -> OrchestratorBackend:
    from .native_build import build_native_build_services

    return build_native_build_services()["backend"]


def _mcp_server_backend() -> OrchestratorBackend:
    from .mcp_server import build_mcp_server_services

    return build_mcp_server_services(_mcp_registry_factory())["backend"]


# Lanes built per claim (lazy imports; a fresh backend each time, as before).
_LAZY_BACKENDS: dict[JobType, Callable[[], OrchestratorBackend]] = {
    JobType.RESEARCH_LOOP: _research_loop_backend,
    JobType.HPC_SCRIPT: _hpc_script_backend,
    JobType.MCP_SERVER: _mcp_server_backend,
    # ADR-115 D-5 (MB-S2c): OBJECT_VERIFY re-reads one object and records
    # its SHA-256 verdict on object_provenance.
    JobType.OBJECT_VERIFY: _object_verify_backend,
    # ADR-110 I2d: archive inspection stays in the durable job runtime.
    JobType.STEP_IMAGE_CHECK: _step_image_check_backend,
    # ADR-131 S-5: SOURCE_IMPORT hands one file to the transfer worker.
    JobType.SOURCE_IMPORT: _source_import_backend,
    # ADR-141 slice 4: NATIVE_BUILD hands one signed build to the person's gate.
    JobType.NATIVE_BUILD: _native_build_backend,
}


def _with_extension_lanes(
    inner,
    backends: dict[str, Any],
    *,
    extension_context: Any | None = None,
    db_pool: Any | None = None,
):
    """Serve the cached extension pair, retrying unavailable construction.

    The optional arguments preserve the old standalone-factory API.  Durable
    startup passes its actual pool/context so REST, dispatch and reconciliation
    resolve the same backend instead of independently constructing lanes.
    """
    from .extension_job_types import EXTENSION_JOB_TYPES, build_job_type_lane

    def factory(job_type: JobType) -> OrchestratorBackend:
        backend = backends.get(job_type.value)
        if backend is not None:
            return backend
        if job_type.value in EXTENSION_JOB_TYPES:
            lane = build_job_type_lane(job_type.value, db_pool, ctx=extension_context)
            backends[job_type.value] = lane[0]
            return lane[0]
        return inner(job_type)

    return factory


def _mcp_registry_factory():
    """The MCP store singleton (foundation-safe; None when unwired).

    ADR-053: jobs must not import umrs.api — the sidecar installs the
    store on THIS module (set_mcp_registry), mirroring set_mcp_store on
    the api layer. Unwired → the degraded ref names it downstream.
    """
    return _MCP_REGISTRY


_MCP_REGISTRY: Any = None


def set_mcp_registry(store: Any) -> None:
    """Sidecar boot installs the MCP store for the D-22 jobs lane."""
    global _MCP_REGISTRY
    _MCP_REGISTRY = store


def create_status_checker(
    readiness_poller: ReadinessPoller,
    registry: EndpointRegistry,
    orchestrator: BaseOrchestrator | None = None,
    embedding_worker=None,
    include_model_download: bool = True,
    instance_id: str | None = None,
    session_store=None,
    session_gc_backend=None,
    extension_checkers=None,
):
    """
    Create a composite status checker for JobService.

    Args:
        readiness_poller: For endpoint provisioning checks
        registry: Endpoint registry
        orchestrator: Underlying orchestrator for backend status refresh
        embedding_worker: For index build checks (optional)
        include_model_download: Whether to include model download checker

    Returns:
        CompositeStatusChecker instance
    """
    from .monitor import CompositeStatusChecker

    checker = CompositeStatusChecker()
    checker.register(
        JobType.ENDPOINT_PROVISION,
        EndpointProvisionStatusChecker(
            readiness_poller=readiness_poller,
            registry=registry,
            orchestrator=orchestrator,
        ),
    )
    from .workflow_run import WorkflowRunStatusChecker

    checker.register(JobType.WORKFLOW_RUN, WorkflowRunStatusChecker())

    from .batch_infer import BatchInferStatusChecker

    checker.register(JobType.BATCH_INFER, BatchInferStatusChecker())

    from .model_eval import ModelEvalStatusChecker

    checker.register(JobType.MODEL_EVAL, ModelEvalStatusChecker())

    from .session_gc import SessionGcStatusChecker

    checker.register(
        JobType.SESSION_GC, SessionGcStatusChecker(backend=session_gc_backend)
    )
    checker.register(JobType.INDEX_BUILD, IndexBuildStatusChecker())
    checker.register(JobType.EMBEDDING_BATCH, EmbeddingBatchStatusChecker())
    from .data_ingestion import DataIngestionStatusChecker

    checker.register(JobType.DATA_INGESTION, DataIngestionStatusChecker())
    from .object_verify import ObjectVerifyStatusChecker

    checker.register(JobType.OBJECT_VERIFY, ObjectVerifyStatusChecker())
    from umrs.step_images.check_job import StepImageCheckStatusChecker

    checker.register(JobType.STEP_IMAGE_CHECK, StepImageCheckStatusChecker())
    from .source_import import SourceImportStatusChecker

    checker.register(JobType.SOURCE_IMPORT, SourceImportStatusChecker())
    from .native_build import build_native_build_services

    checker.register(JobType.NATIVE_BUILD, build_native_build_services()["checker"])
    checker.register(JobType.CLEANUP, CleanupStatusChecker(registry=registry))

    if include_model_download:
        from .model_download import ModelDownloadStatusChecker

        checker.register(JobType.MODEL_DOWNLOAD, ModelDownloadStatusChecker())

    from .knowledge_adapters import (
        DomainBenchmarkStatusChecker,
        KnowledgeEmbedStatusChecker,
        KnowledgeExportStatusChecker,
        KnowledgeIngestStatusChecker,
        KnowledgeUnderstandStatusChecker,
        KnowledgeVerifyStatusChecker,
    )

    checker.register(JobType.KNOWLEDGE_INGEST, KnowledgeIngestStatusChecker())
    checker.register(JobType.KNOWLEDGE_UNDERSTAND, KnowledgeUnderstandStatusChecker())
    checker.register(JobType.KNOWLEDGE_EMBED, KnowledgeEmbedStatusChecker())
    checker.register(JobType.KNOWLEDGE_VERIFY, KnowledgeVerifyStatusChecker())
    checker.register(JobType.DOMAIN_BENCHMARK, DomainBenchmarkStatusChecker())
    checker.register(JobType.KNOWLEDGE_EXPORT, KnowledgeExportStatusChecker())

    from .reindex import KnowledgeReindexStatusChecker

    checker.register(JobType.KNOWLEDGE_REINDEX, KnowledgeReindexStatusChecker())

    from .research_loop_backend import ResearchLoopStatusChecker

    checker.register(
        JobType.RESEARCH_LOOP, ResearchLoopStatusChecker(instance_id=instance_id)
    )

    from .hpc_script import build_hpc_script_services

    checker.register(
        JobType.HPC_SCRIPT,
        build_hpc_script_services()["checker"],
    )

    from .mcp_server import build_mcp_server_services

    checker.register(
        JobType.MCP_SERVER,
        build_mcp_server_services(_mcp_registry_factory())["checker"],
    )

    for value, ext_checker in (extension_checkers or {}).items():
        checker.register(JobType(value), ext_checker)

    return checker


# ── Auto-Ingestion Hook (TASK-035) ────────────────────────────────────────────

# Module-level registry: store -> callback mappings.
# Populated once during JobService startup.
_auto_ingest_callback: Any = None
_auto_ingest_failure_callback: Any = None


def register_auto_ingest_callbacks(
    job_store: Any,
) -> None:
    """Wire auto-ingest hooks into a JobStore instance."""
    global _auto_ingest_callback, _auto_ingest_failure_callback
    _auto_ingest_callback = enqueue_auto_ingest
    _auto_ingest_failure_callback = enqueue_auto_ingest_failure

    def _on_succeeded(job: Any, attempt: Any) -> None:
        _auto_ingest_callback(job, attempt)

    def _on_failed(job: Any, attempt_no: int, exit_reason: str) -> None:
        _auto_ingest_failure_callback(job, attempt_no, exit_reason)

    job_store.set_post_completion_callbacks(
        on_succeeded=_on_succeeded,
        on_failed=_on_failed,
    )


def _extract_mode_kwargs(spec: dict[str, Any]) -> dict[str, Any]:
    """ADR-116 D-2: a run may ask for ``extract_mode`` full|lite|off for the
    automatic ingest of its outputs; unset (nothing passed) = the auto mode
    (``UMRS_KNOWLEDGE_EXTRACT_AUTO_MODE``, default lite)."""
    mode = spec.get("extract_mode")
    return {"extract_mode": str(mode)} if mode else {}


def enqueue_auto_ingest(job: Any, attempt: Any) -> None:
    """Post-success handler: enqueue KNOWLEDGE_INGEST / UNDERSTAND on success.

    Only triggers when ``job.spec["ingest_results"]`` is truthy and the job
    type is one that produces knowledge artifacts (PIPELINE_RUN, WORKFLOW_RUN,
    DATA_INGESTION, or KNOWLEDGE_INGEST).
    """
    if not job or not hasattr(job, "spec"):
        return

    spec = job.spec
    if not spec.get("ingest_results"):
        return

    job_type = getattr(job, "job_type", None)
    if job_type is None:
        return

    if hasattr(job_type, "value"):
        jt_val = job_type.value
    else:
        jt_val = job_type

    productive_types = {
        "pipeline_run",
        "workflow_run",
        "data_ingestion",
        "knowledge_ingest",
    }
    if jt_val not in productive_types:
        return

    try:
        from .knowledge_adapters import enqueue_knowledge_ingest

        workflow = spec.get("workflow", "default")
        step = spec.get("step", "main")
        enqueue_knowledge_ingest(
            job=job,
            attempt=attempt,
            workflow=workflow,
            step=step,
            **_extract_mode_kwargs(spec),
        )
        logger.info(
            "Auto-ingest enqueued for job %s (workflow=%s step=%s)",
            job.job_id,
            workflow,
            step,
        )
    except Exception as exc:  # noqa: BLE001 — best-effort adapter path, reported not raised
        logger.warning(
            "Auto-ingest enqueue failed for job %s: %s",
            job.job_id,
            exc,
        )


def enqueue_auto_ingest_failure(job: Any, attempt_no: int, exit_reason: str) -> None:
    """Post-failure handler: log why ingestion was skipped.

    Best-effort — no escalation, just audit logging.
    """
    try:
        from .knowledge_adapters import enqueue_ingest_failure

        enqueue_ingest_failure(job, attempt_no=attempt_no, exit_reason=exit_reason)
        logger.info(
            "Auto-ingest skipped for failed job %s: %s",
            job.job_id,
            exit_reason,
        )
    except Exception as exc:  # noqa: BLE001 — best-effort adapter path, reported not raised
        logger.warning(
            "Auto-ingest failure logging failed for job %s: %s",
            job.job_id,
            exc,
        )
