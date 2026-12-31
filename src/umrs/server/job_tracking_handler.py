"""
Durable ZMQ bridge for job tracking commands.

This handler is the CLI-facing job path used by server_umrs.py.
It delegates JOB_* commands to a JobStore-backed durable backend.

The server prefers the process-owned durable runtime so scheduler and monitor
loops share the same store as ZMQ job commands. If that runtime cannot start,
server boot may still fall back to a command-only durable backend. In either
case, there is a single durable source of truth for job state.

Supported commands (via TaskCmd):
    JOB_SUBMIT  — submit a new job
    JOB_CANCEL  — cancel a running job
    JOB_LIST    — list tracked jobs

To query running job state, use the existing STATUS command (umrs status)
which reads from the in-memory UMRSThreads store.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any

import psycopg2  # noqa: F401 — module attribute is a public patch target for tests
from psycopg2 import pool as pg_pool  # noqa: F401
from psycopg2 import sql as pg_sql  # noqa: F401

from umrs.jobs.manifest import without_host_name
from umrs.jobs.models import JobStatus, JobType, RestartPolicy
from umrs.jobs.store import (
    DuplicateJobError,
    InvalidTransitionError,
    JobNotFoundError,
    JobStore,
)
from umrs.metrics import METRICS
from umrs.shared.workflow_execution_access import SIGNED_STEP_IMAGES_SPEC_KEY

logger = logging.getLogger(__name__)

_BRIDGE_NAME = "zmq_job_command"

# Valid job statuses (matching jobs/models.py JobStatus enum)
VALID_STATUSES = {"planned", "queued", "running", "completed", "failed", "cancelled"}
# Only job types that genuinely need explicit submission (not triggered by file uploads).
# - endpoint_provision: pre-warm Slurm/K8s service before uploads arrive
# - index_build: rebuild RAG index (pgvector IVFFlat re-cluster) after bulk inserts
# - cleanup: teardown endpoints explicitly (endpoint target only for now)
#
# Excluded because they have dedicated paths:
# - model_download → MODEL_DOWNLOAD ZMQ command
# - embedding_batch → PROCESS_OBJECTS (upload) + recompute/update maintenance
# - pipeline_run → deferred until steps framework is fully wired
VALID_JOB_TYPES = {
    "endpoint_provision",
    "index_build",
    "cleanup",
    "workflow_run",
    "data_ingestion",
}
JOB_SUBMIT = "JOB_SUBMIT"
JOB_CANCEL = "JOB_CANCEL"
JOB_LIST = "JOB_LIST"


def _parse_payload(payload_str: str) -> dict[str, Any]:
    if not payload_str:
        return {}
    return json.loads(payload_str)


def _parse_job_type(job_type: str) -> JobType:
    if not job_type:
        raise ValueError("job_type is required")
    if job_type not in VALID_JOB_TYPES:
        raise ValueError(
            f"Invalid job_type: {job_type}. Valid: {sorted(VALID_JOB_TYPES)}"
        )
    return JobType(job_type)


def _parse_job_status(status: str | None) -> JobStatus | None:
    if not status:
        return None
    if status not in VALID_STATUSES:
        raise ValueError(f"Invalid status: {status}. Valid: {sorted(VALID_STATUSES)}")
    return JobStatus(status)


def _parse_restart_policy(restart_policy: str) -> RestartPolicy:
    try:
        return RestartPolicy(restart_policy or RestartPolicy.ON_CRASH.value)
    except ValueError as exc:
        valid = sorted(policy.value for policy in RestartPolicy)
        raise ValueError(
            f"Invalid restart_policy: {restart_policy}. Valid: {valid}"
        ) from exc


def _require_string(spec: dict[str, Any], key: str, label: str) -> str:
    value = spec.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} is required")
    return value.strip()


def _validate_index_build_spec(spec: dict[str, Any]) -> None:
    _require_string(spec, "database", "index_build spec.database")
    _require_string(spec, "table", "index_build spec.table")
    if "rebuild" in spec and not isinstance(spec["rebuild"], bool):
        raise ValueError("index_build spec.rebuild must be a boolean")


def _validate_workflow_run_spec(spec: dict[str, Any]) -> None:
    _require_string(spec, "workflow_name", "workflow_run spec.workflow_name")
    _require_string(spec, "execution_id", "workflow_run spec.execution_id")
    if "params" in spec and not isinstance(spec["params"], dict):
        raise ValueError("workflow_run spec.params must be an object")


def _validate_cleanup_spec(spec: dict[str, Any]) -> None:
    target = _require_string(spec, "target", "cleanup spec.target").lower()
    if target != "endpoint":
        raise ValueError("cleanup currently supports only spec.target='endpoint'")
    _require_string(spec, "job_id", "cleanup spec.job_id")


def _validate_data_ingestion_spec(spec: dict[str, Any]) -> None:
    _require_string(spec, "bucket", "data_ingestion spec.bucket")
    _require_string(spec, "s3_key", "data_ingestion spec.s3_key")
    _require_string(spec, "project_id", "data_ingestion spec.project_id")
    if "object_etag" in spec and not isinstance(spec["object_etag"], str):
        raise ValueError("data_ingestion spec.object_etag must be a string")


# Only submittable types (VALID_JOB_TYPES) reach these validators. The
# knowledge-reindex, companion-worker and research-loop validators were
# unreachable here (U3 S1 dead code): those jobs are created server-side and
# validated on their own paths.
_JOB_SPEC_VALIDATORS = {
    JobType.INDEX_BUILD: _validate_index_build_spec,
    JobType.WORKFLOW_RUN: _validate_workflow_run_spec,
    JobType.CLEANUP: _validate_cleanup_spec,
    JobType.DATA_INGESTION: _validate_data_ingestion_spec,
}


def _validate_job_spec(job_type: JobType, spec: Any) -> dict[str, Any]:
    if not isinstance(spec, dict):
        raise ValueError("spec must be a JSON object")

    validator = _JOB_SPEC_VALIDATORS.get(job_type)
    if validator is not None:
        validator(spec)
    return spec


#: Only the server creates workflow_run jobs, from a trigger it resolved for
#: the caller (ADR-074 D-8): a caller-built spec chose another owner's
#: workflow (by name or source_path) and a live run's execution_id.
WORKFLOW_RUN_SERVER_ONLY = (
    "workflow_run jobs are created by the server from a workflow trigger "
    "(RUN_WORKFLOW or POST /umrs/workflows/{name}/trigger), never submitted "
    "directly (ADR-074 D-8)"
)


#: Operator job types: their backend acts across every tenant of the shared
#: umrs_db (session_gc archives EVERY project's research sessions older than
#: spec.max_days; SessionStore.archive_aged_sessions has no project or user
#: filter). Only an admin submits them, on both seams (review 2026-10-23).
ADMIN_ONLY_JOB_TYPES = frozenset({JobType.SESSION_GC})


#: Job types only one route makes, after checks the generic submit lacks.
ROUTE_ONLY_JOB_TYPES = {
    JobType.NATIVE_BUILD: "POST /umrs/workflows/{name}/build/commit",
    JobType.SOURCE_IMPORT: "POST /umrs/sources/{id}/import",
    JobType.STEP_IMAGE_CHECK: "POST /umrs/step-images",
}


def spec_resource_refusal(
    job_type: JobType, spec: dict[str, Any], user_id: str, is_admin: bool
) -> str | None:
    """Why *user_id* may not submit a job naming this spec's resource, or None.

    data_ingestion reads the named object with the server's S3 credentials
    and writes back into that bucket; index_build runs on the admin DB
    connection — a caller-chosen bucket or (database, table) reached any
    user's data (review 2026-10-04). An operator job type
    (``ADMIN_ONLY_JOB_TYPES``) acts on every tenant's data, so a non-admin
    may not submit one at all. A ``source_import`` is refused from everybody:
    its own route checks the source, the bucket and every key first
    (``ROUTE_ONLY_JOB_TYPES``). Shared by the ZMQ and HTTP submit paths.
    """
    if job_type in ROUTE_ONLY_JOB_TYPES:
        return f"{job_type.value} jobs are made by {ROUTE_ONLY_JOB_TYPES[job_type]}"
    if is_admin:
        return None
    if job_type in ADMIN_ONLY_JOB_TYPES:
        return (
            f"{job_type.value} is an operator job across every project: "
            "it requires admin role"
        )
    return _owned_resource_refusal(job_type, spec, user_id)


#: Job types whose backend reads (and records on) the object store bucket
#: their spec names with the server's credentials: the caller must be able
#: to use that bucket (ADR-079 owner or ADR-080 grantee).
BUCKET_SPEC_JOB_TYPES = frozenset({JobType.DATA_INGESTION, JobType.OBJECT_VERIFY})


def _owned_resource_refusal(
    job_type: JobType, spec: dict[str, Any], user_id: str
) -> str | None:
    """A data_ingestion / object_verify bucket or an index_build table the
    caller does not own."""
    from umrs.server.step_staging import bucket_owned_by, database_table_owned_by

    if job_type in BUCKET_SPEC_JOB_TYPES and not bucket_owned_by(
        str(spec.get("bucket") or ""), user_id
    ):
        return f"{job_type.value} spec.bucket is not a bucket you may use"
    if job_type == JobType.INDEX_BUILD and not database_table_owned_by(
        str(spec.get("database") or "").strip(),
        str(spec.get("table") or "").strip(),
        user_id,
    ):
        return "index_build spec.database/table is not a table of one of your buckets"
    return None


def _raise_for_spec_resources(
    job_type: JobType, spec: dict[str, Any], user_id: str, is_admin: bool
) -> None:
    refusal = spec_resource_refusal(job_type, spec, user_id, is_admin)
    if refusal:
        raise ValueError(refusal)


def _raise_for_cleanup_target(
    job_type: JobType, spec: Any, caller: tuple[str, Any, bool], job_store: Any
) -> None:
    """The ZMQ seam's cleanup admission (ADR-122 D-4): the same
    ``cleanup_target_refusal`` as POST /umrs/jobs, never two rules. A client
    may queue the removal only of an endpoint it may manage; ``caller`` is the
    verified (user_id, project_id, is_admin)."""
    from umrs.jobs.cleanup_admission import cleanup_target_refusal

    refusal = cleanup_target_refusal(job_type, spec, caller=caller, job_store=job_store)
    if refusal:
        raise ValueError(refusal)


def _raise_for_spec_project(job_type: JobType, spec: Any, project_id: Any) -> None:
    refusal = spec_project_refusal(job_type, spec, str(project_id or ""))
    if refusal:
        raise ValueError(refusal)


def _raise_for_spec_venue(spec: dict[str, Any], job_store: Any) -> None:
    """The ZMQ seam's own-site venue rule (S1a, Y-1): the same
    ``cross_site_venue_refusal`` as POST /umrs/jobs, never two rules."""
    from ..jobs.store import cross_site_venue_refusal

    refusal = cross_site_venue_refusal(
        spec.get("venue"), str(getattr(job_store, "site_name", "") or "")
    )
    if refusal:
        raise ValueError(refusal)


# Job types whose backend acts on a project's data: the job's own project,
# never another one a spec names (umrs.jobs.knowledge_adapters.job_project).
PROJECT_SCOPED_JOB_TYPES = frozenset(
    {
        JobType.KNOWLEDGE_INGEST,
        JobType.KNOWLEDGE_UNDERSTAND,
        JobType.KNOWLEDGE_EMBED,
        JobType.KNOWLEDGE_VERIFY,
        JobType.KNOWLEDGE_EXPORT,
        JobType.KNOWLEDGE_REINDEX,
        JobType.DOMAIN_BENCHMARK,
        JobType.DATA_INGESTION,
    }
)


def spec_project_refusal(job_type: JobType, spec: Any, project_id: str) -> str | None:
    """Why this spec may not be submitted in *project_id*, or None: a
    project-scoped job's ``spec.project_id`` naming another project. The
    job is stored under the caller's verified project, and every knowledge
    backend ran in the spec's (cycle-3 memfix N7). The answer never depends
    on whether the named project exists. Shared by the ZMQ and HTTP submit
    paths, admin or not: neither creates a job in another project."""
    if job_type not in PROJECT_SCOPED_JOB_TYPES or not isinstance(spec, dict):
        return None
    named = str(spec.get("project_id") or "").strip()
    if not named or named == project_id:
        return None
    return (
        f"{job_type.value} spec.project_id {named!r} is not the project this job "
        f"is submitted in ({project_id!r}): a job runs in its caller's project"
    )


#: Job types whose client-built spec may not carry a /save's tier fields or
#: ``session_turns`` sources (``session_turns.client_spec_refusal``).
SAVE_GUARDED_JOB_TYPES = frozenset(
    {JobType.KNOWLEDGE_INGEST, JobType.KNOWLEDGE_UNDERSTAND}
)


def spec_save_refusal(job_type: JobType, spec: Any) -> str | None:
    """Why a client-submitted spec may not be queued as a knowledge job, or
    None: a /save (K1.6) is built only by ``POST /umrs/k2/ingest``, which
    scans the text and takes the establisher from the caller. Shared by the
    ZMQ and HTTP submit paths, admin or not (review of K1 part B, 2026-10-24).
    A ``knowledge_embed`` is the server's alone: its sources pair an artifact
    with any object key, so a client could replace a document's text."""
    from umrs.knowledge.session_turns import client_spec_refusal

    if job_type == JobType.KNOWLEDGE_EMBED:
        return (
            "knowledge_embed is queued by the server only: submit "
            "knowledge_ingest, or knowledge_reindex to embed again"
        )
    if job_type not in SAVE_GUARDED_JOB_TYPES:
        return None
    refusal = client_spec_refusal(spec)
    return f"{job_type.value}: {refusal}" if refusal else None


#: Job types that write knowledge rows, themselves or through the automatic
#: ingest of their outputs (``jobs.adapters.enqueue_auto_ingest``).
KNOWLEDGE_WRITING_JOB_TYPES = frozenset(
    {
        JobType.KNOWLEDGE_INGEST.value,
        JobType.KNOWLEDGE_UNDERSTAND.value,
        JobType.WORKFLOW_RUN.value,
        JobType.PIPELINE_RUN.value,
        JobType.DATA_INGESTION.value,
    }
)


def stamp_origin_actor(job_type: Any, spec: dict[str, Any], actor: Any) -> None:
    """Record who submits a knowledge-writing job: ``spec.origin_actor`` is
    ``agent``, or absent for the person (ADR-118 D-7). A client's own value is
    kept only when it claims less (``agent``). Other job types get no stamp
    (the field would split their idempotency key), and a value their client
    put there is removed: ``spec.origin_actor`` is the server's word for every
    job type, because the job receipt shows it (ADR-139 D-6). Shared by the
    HTTP and ZMQ submits and the workflow run."""
    from umrs.knowledge.actors import AGENT_ACTOR, normalize_actor

    claimed = spec.pop("origin_actor", None)
    if str(getattr(job_type, "value", job_type)) not in KNOWLEDGE_WRITING_JOB_TYPES:
        return
    if AGENT_ACTOR in (normalize_actor(actor), normalize_actor(claimed)):
        spec["origin_actor"] = AGENT_ACTOR


#: The spec key of the seal a script plan's commit puts on its job
#: (``api.job_plans.commit_seal``).
COMMIT_SEAL_KEY = "plan_commit_seal"

#: Spec keys that only a plan commit writes: the verified approver, the
#: commit's seal and the step images the plan signed. The job receipt shows
#: the first two as evidence (ADR-139 D-6) and a run is checked against the
#: third, so a spec a client sent never keeps them.
COMMIT_ONLY_SPEC_KEYS = ("approved_by", COMMIT_SEAL_KEY, SIGNED_STEP_IMAGES_SPEC_KEY)


#: Every spec key the server adds to the spec a script plan described: who
#: asked (``origin_actor``, ``origin``) and the commit-only keys. The planned
#: spec is the stored one without them (:func:`planned_spec`).
SERVER_SPEC_STAMPS = ("origin_actor", "origin", *COMMIT_ONLY_SPEC_KEYS)

#: What a client's idempotency key may not begin with.
PLAN_KEY_REFUSAL = (
    "an idempotency_key that begins with the plan id prefix is the server's: "
    "a plan id keys only the job its commit starts"
)


def planned_spec(spec: dict[str, Any]) -> dict[str, Any]:
    """*spec* as its plan described it: without :data:`SERVER_SPEC_STAMPS`."""
    return {key: spec[key] for key in spec if key not in SERVER_SPEC_STAMPS}


def is_plan_key(idempotency_key: Any) -> bool:
    """*idempotency_key* is shaped like a plan id (``plan_id_for``). Only a
    plan commit keys a job so: a client that could would hold a row ready
    for a later commit of that plan to adopt (ADR-139 D-6)."""
    from umrs.workflow_plans import PLAN_ID_PREFIX

    return str(idempotency_key or "").startswith(PLAN_ID_PREFIX)


def _client_idempotency_key(payload: dict[str, Any], internal: bool) -> Any:
    """The key of a ZMQ submit. The internal submit of a workflow run may
    carry its plan's id; a client's key may not look like one."""
    key = payload.get("idempotency_key")
    if not internal and is_plan_key(key):
        raise ValueError(PLAN_KEY_REFUSAL)
    return key


def strip_commit_stamps(spec: dict[str, Any]) -> None:
    """Remove what only a plan commit may write from a spec a client sent
    (:data:`COMMIT_ONLY_SPEC_KEYS`), before the job is stored: a person who
    creates a job directly cannot name an approver for it."""
    for key in COMMIT_ONLY_SPEC_KEYS:
        spec.pop(key, None)


def _stamp_submitted_spec(job_type: Any, spec: dict[str, Any], internal: bool) -> None:
    """The stamps of the ZMQ submit. A client's spec loses the commit-only
    keys; the internal submit carries the spec the server built for a
    workflow run, whose approver the commit route verified. The ZMQ lane
    names no actor: a client may only say "agent"."""
    if not internal:
        strip_commit_stamps(spec)
    stamp_origin_actor(job_type, spec, None)


def _raise_for_spec_save(job_type: JobType, spec: Any) -> None:
    refusal = spec_save_refusal(job_type, spec)
    if refusal:
        raise ValueError(refusal)


def _check_submit_surface(job_type: JobType, internal: bool) -> None:
    if (job_type == JobType.WORKFLOW_RUN) != internal:
        raise ValueError(
            WORKFLOW_RUN_SERVER_ONLY
            if not internal
            else "the internal submit creates workflow_run jobs only"
        )


def _serialize_attempt(attempt) -> dict[str, Any]:
    data = attempt.to_dict()
    data.setdefault("exit_reason", None)
    # An older stored manifest holds the server's host name: not served
    # (ADR-139 D-6).
    data["metrics"] = without_host_name(data.get("metrics"))
    return data


def _serialize_job(job, attempts: list[Any] | None = None) -> dict[str, Any]:
    data = job.to_dict()
    data["attempts"] = [_serialize_attempt(attempt) for attempt in (attempts or [])]
    return data


def _known_user_record(client_id: str) -> Any:
    """The user's record; None for a user the store does not know (an id that
    cannot be a username is one). Raises when the store cannot be read."""
    from umrs.admin.user_store import UserStore, UserStoreError, validate_username

    try:
        validate_username(client_id)
    except UserStoreError:
        return None
    store = UserStore()
    return store.get(client_id) if store.exists(client_id) else None


def _site_name_or_none() -> str | None:
    try:
        from umrs.orchestrator.site_config import load_site_config

        return load_site_config().name
    except Exception:
        return None


class DurableJobCommandBackend:
    """PostgreSQL-backed adapter for the ZMQ job command surface."""

    def __init__(self, job_store: JobStore, db_pool=None):
        self._job_store = job_store
        self._db_pool = db_pool

    @property
    def job_store(self) -> JobStore:
        """The job store itself (a selection's verification jobs)."""
        return self._job_store

    @property
    def store_pool(self) -> Any:
        """The job store's ``umrs_db`` pool (None for a store without one):
        the RUN_WORKFLOW path reads the project's plan policy over it."""
        return getattr(self._job_store, "db_pool", None)

    def close(self) -> None:
        if self._db_pool is not None:
            self._db_pool.closeall()

    def _check_slurm_account(self, client_id: str) -> str | None:
        """Return an error message if the user may not submit Slurm jobs.

        Returns ``None`` (no error) when:
        - The backend is not Slurm (compose / k8s dev deployments).
        - The user is unknown to the UserStore (dev setups).
        - The user has a ``slurm_account`` configured (flat or per-site).

        A UserStore that cannot be read refuses the submit: with a Slurm
        backend, "no answer" is not "has an account". Only the site name may
        fail to load; the flat account field is then used.

        Users without a ``slurm_account`` can still use shared system-tier
        endpoints and local inference — they just cannot submit HPC jobs.
        """

        # Only enforce when running against a Slurm backend.
        if not os.getenv("SLURM_PARTITION") and not os.getenv("SLURM_ACCOUNT"):
            return None

        try:
            record = _known_user_record(client_id)
        except Exception:
            logger.exception("Slurm account check: user store unreadable")
            return (
                "Your Slurm account could not be checked because the user store "
                "is not available, so the job was not submitted. Try again "
                "later, or ask an admin to check the server log."
            )
        if record is None or record.resolve_slurm_account(_site_name_or_none()):
            return None
        return (
            f"User {client_id!r} has no slurm_account configured. "
            f"Ask an admin to run: "
            f"umrs-server admin user set-slurm-account {client_id} <account>"
        )

    def _submit_endpoint_cleanup(self, client_id: str, job) -> str:
        """The server's own cleanup job for a completed provision job.

        Internal path, on purpose outside the client admission
        (``cleanup_target_refusal``): ``cancel`` reaches here only after
        ``_owned_job`` (the job's own user, or an admin), the spec is built
        here from that job, and the cleanup job is stored under the job's
        user, not the caller.
        """
        cleanup_spec = {
            "target": "endpoint",
            "job_id": job.job_id,
        }

        try:
            cleanup_job_id = self._job_store.create_job(
                project_id=job.project_id,
                user_id=job.user_id,
                job_type=JobType.CLEANUP,
                spec=cleanup_spec,
                max_attempts=1,
                restart_policy=RestartPolicy.NEVER,
            )
            self._job_store.enqueue_job(cleanup_job_id)
            cleanup_job = self._job_store.get_job(cleanup_job_id)
            cleanup_attempts = self._job_store.get_attempts_for_job(cleanup_job_id)
            message = (
                f"Endpoint cleanup submitted for completed provision job {job.job_id}: "
                f"{cleanup_job_id}"
            )
        except DuplicateJobError as exc:
            cleanup_job = self._job_store.get_job(exc.existing_job_id)
            cleanup_attempts = self._job_store.get_attempts_for_job(exc.existing_job_id)
            message = (
                f"Endpoint cleanup already exists for completed provision job {job.job_id}: "
                f"{exc.existing_job_id}"
            )

        logger.info(
            "Durable endpoint cleanup requested: %s by %s", job.job_id, client_id
        )
        return json.dumps(
            {
                "status": "ok",
                "message": message,
                "target_job_id": job.job_id,
                "job": _serialize_job(cleanup_job, cleanup_attempts),
            },
            default=str,
        )

    def submit(
        self, client_id: str, payload_str: str, *, is_admin: bool = False
    ) -> str:
        """JOB_SUBMIT from a client: any job type but ``workflow_run``."""
        return self._submit(client_id, payload_str, internal=False, is_admin=is_admin)

    def submit_workflow_run(self, client_id: str, payload_str: str) -> str:
        """The server's own entry for a ``workflow_run`` job whose spec it
        built from an owner-scoped resolution (never a client payload)."""
        return self._submit(client_id, payload_str, internal=True)

    def _endpoint_policy_refusal(
        self,
        job_type: JobType,
        spec: dict,
        user_id: str,
        project_id: str,
        is_admin: bool,
        *,
        fan_out_jobs: list | None,
    ) -> str | None:
        """The ZMQ lane's provision-policy message (H-1, 2026-10-19), or None.

        Split out for the complexity budget: `_submit` stays at its baseline.
        """
        if job_type != JobType.ENDPOINT_PROVISION or is_admin:
            return None
        from fastapi import HTTPException

        from ..api.endpoint_policy import enforce_job_endpoint_policy

        try:
            enforce_job_endpoint_policy(
                job_type,
                spec,
                user_id=user_id,
                project_id=project_id,
                is_admin=is_admin,
                fan_out_jobs=fan_out_jobs,
            )
        except HTTPException as exc:
            return str(exc.detail)
        return None

    def _submit(
        self,
        client_id: str,
        payload_str: str,
        *,
        internal: bool,
        is_admin: bool = False,
    ) -> str:
        try:
            payload = _parse_payload(payload_str)
        except json.JSONDecodeError as exc:
            return json.dumps({"status": "error", "message": f"Invalid JSON: {exc}"})

        try:
            job_type = _parse_job_type((payload.get("job_type") or "").strip())
            _check_submit_surface(job_type, internal)

            # Guard: reject endpoint_provision from users without a Slurm
            # account when the execution backend requires one.
            if job_type == JobType.ENDPOINT_PROVISION:
                acct_err = self._check_slurm_account(client_id)
                if acct_err:
                    return json.dumps({"status": "error", "message": acct_err})

            project_id = payload.get("project_id", "default")
            spec = _validate_job_spec(job_type, payload.get("spec", {}))
            # H-1 (2026-10-19): the ZMQ lane applies the HTTP submit policy
            # (catalog-model ACL, admin-only recipe fields, mount sources +
            # model_path under the caller's own roots) — one shared module,
            # never two rules. Refuse before the spec lands.
            policy_err = self._endpoint_policy_refusal(
                job_type,
                spec,
                client_id,
                project_id,
                is_admin,
                fan_out_jobs=payload.get("fan_out_jobs"),
            )
            if policy_err:
                return json.dumps({"status": "error", "message": policy_err})
            _raise_for_spec_resources(job_type, spec, client_id, is_admin)
            _raise_for_cleanup_target(
                job_type, spec, (client_id, project_id, is_admin), self._job_store
            )
            _raise_for_spec_project(job_type, spec, project_id)
            _raise_for_spec_save(job_type, spec)
            _raise_for_spec_venue(spec, self._job_store)
            _stamp_submitted_spec(job_type, spec, internal)
            priority = int(payload.get("priority", 0))
            max_attempts = int(payload.get("max_attempts", 3))
            restart_policy = _parse_restart_policy(
                payload.get("restart_policy", "on_crash")
            )
            idempotency_key = _client_idempotency_key(payload, internal)

            job_id = self._job_store.create_job(
                project_id=project_id,
                user_id=client_id,
                job_type=job_type,
                spec=spec,
                idempotency_key=idempotency_key,
                priority=priority,
                max_attempts=max_attempts,
                restart_policy=restart_policy,
            )
            self._job_store.enqueue_job(job_id)
            job = self._job_store.get_job(job_id)
            attempts = self._job_store.get_attempts_for_job(job_id)
        except DuplicateJobError as exc:
            job = self._job_store.get_job(exc.existing_job_id)
            if job.user_id != client_id:
                # The key and project come from the payload: another user's
                # job behind a guessed key is never returned (review 2026-10-04).
                return json.dumps(
                    {"status": "error", "message": "idempotency_key already in use"}
                )
            attempts = self._job_store.get_attempts_for_job(exc.existing_job_id)
            return json.dumps(
                {
                    "status": "ok",
                    "message": f"Job already exists: {exc.existing_job_id}",
                    "job": _serialize_job(job, attempts),
                },
                default=str,
            )
        except (InvalidTransitionError, JobNotFoundError, ValueError) as exc:
            return json.dumps({"status": "error", "message": str(exc)})

        logger.info(
            "Durable job submitted: %s (type=%s, user=%s)",
            job.job_id,
            job.job_type.value,
            client_id,
        )
        return json.dumps(
            {
                "status": "ok",
                "message": f"Job submitted: {job.job_id}",
                "job": _serialize_job(job, attempts),
            },
            default=str,
        )

    def _owned_job(self, job_id: str, client_id: str, is_admin: bool):
        """The job when *client_id* owns it (any job for an admin).

        Another user's job reads exactly like a missing one, so a caller
        cannot probe which job ids exist.
        """
        job = self._job_store.get_job(job_id)
        if not is_admin and job.user_id != client_id:
            raise JobNotFoundError(f"Job not found: {job_id}")
        return job

    def cancel(
        self, client_id: str, payload_str: str, *, is_admin: bool = False
    ) -> str:
        try:
            payload = _parse_payload(payload_str)
        except json.JSONDecodeError as exc:
            return json.dumps({"status": "error", "message": f"Invalid JSON: {exc}"})

        job_id = (payload.get("job_id") or "").strip()
        if not job_id:
            return json.dumps({"status": "error", "message": "job_id is required"})

        try:
            job = self._owned_job(job_id, client_id, is_admin)
        except JobNotFoundError as exc:
            return json.dumps({"status": "error", "message": str(exc)})

        from umrs.jobs.cancel_record import cancel_requester
        from umrs.jobs.hpc_script_cancel import stop_scripts
        from umrs.jobs.workflow_run import cancel_job_and_run

        try:
            # A workflow_run's run is cancelled too, also when the durable job
            # had ended; never after another store error (peer review F2).
            cancelled = cancel_job_and_run(
                self._job_store, job, reason=f"cancelled by {client_id}"
            )
        except InvalidTransitionError as exc:
            if (
                job.job_type == JobType.ENDPOINT_PROVISION
                and job.status == JobStatus.COMPLETED
            ):
                return self._submit_endpoint_cleanup(client_id, job)
            return json.dumps({"status": "error", "message": str(exc)})

        logger.info("Durable job cancelled: %s by %s", job_id, client_id)
        # This runs in the server's one command loop: do not wait for a cluster.
        on_slurm = stop_scripts(
            self._job_store,
            cancelled,
            wait=False,
            requester=cancel_requester(client_id),
        )
        message = ". ".join(filter(None, [f"Job {job_id} cancelled", on_slurm]))
        return json.dumps({"status": "ok", "message": message})

    def list_jobs(
        self, client_id: str, payload_str: str, *, is_admin: bool = False
    ) -> str:
        """The caller's own jobs (every user's for an admin)."""
        try:
            payload = _parse_payload(payload_str)
        except json.JSONDecodeError:
            payload = {}

        try:
            job_id = payload.get("job_id")
            status = _parse_job_status(payload.get("status"))
            job_type = None
            if payload.get("job_type"):
                job_type = _parse_job_type(payload.get("job_type"))
            project_id = payload.get("project_id")
            limit = min(int(payload.get("limit", 200)), 1000)
            offset = max(int(payload.get("offset", 0)), 0)
        except ValueError as exc:
            return json.dumps({"status": "error", "message": str(exc)})

        if job_id:
            try:
                job = self._owned_job(str(job_id), client_id, is_admin)
            except JobNotFoundError as exc:
                return json.dumps({"status": "error", "message": str(exc)})

            attempts = self._job_store.get_attempts_for_job(job.job_id)
            return json.dumps(
                {
                    "status": "ok",
                    "jobs": [_serialize_job(job, attempts)],
                    "total": 1,
                },
                default=str,
            )

        jobs = self._job_store.list_jobs(
            project_id=project_id,
            status=status,
            job_type=job_type,
            limit=limit,
            offset=offset,
            user_id=None if is_admin else client_id,
        )
        serialized_jobs = []
        for job in jobs:
            attempts = self._job_store.get_attempts_for_job(job.job_id)
            serialized_jobs.append(_serialize_job(job, attempts))

        return json.dumps(
            {
                "status": "ok",
                "jobs": serialized_jobs,
                "total": len(serialized_jobs),
            },
            default=str,
        )


def build_durable_job_backend_from_env() -> DurableJobCommandBackend | None:
    """Best-effort bootstrap of the durable job backend from process env."""
    try:
        db_pool = build_durable_job_db_pool_from_env()
        from umrs.api.catalog_store import init_catalog_meta_store

        init_catalog_meta_store(db_pool)
        job_store = JobStore(db_pool)
        logger.info("Durable ZMQ job backend enabled")
        return DurableJobCommandBackend(job_store, db_pool=db_pool)
    except Exception:
        logger.exception("Durable ZMQ job backend unavailable")
        return None


def _backend_unavailable_response() -> str:
    return json.dumps(
        {
            "status": "error",
            "message": "Durable job backend unavailable",
        }
    )


def handle_job_command(
    cmd: str,
    client_id: str,
    payload_str: str,
    backend: DurableJobCommandBackend | None = None,
    *,
    caller_is_admin: bool = False,
) -> str:
    """
    Dispatch a job tracking command and return a JSON response string.

    Called from the server main loop when a JOB_* command is received.

    Args:
        cmd: TaskCmd value (JOB_SUBMIT, JOB_CANCEL, JOB_LIST)
        client_id: Username / client identifier
        payload_str: JSON-encoded payload
        backend: Durable backend shared with the server runtime
        caller_is_admin: From the server's own verification (the ZMQ session's
            grants), never the payload — JOB_CANCEL / JOB_LIST reach other
            users' jobs only for an admin

    Returns:
        JSON string to send back to client via ZMQ
    """
    try:
        from umrs.server.correlation import correlation_scope

        try:
            _payload = json.loads(payload_str) if payload_str else {}
        except json.JSONDecodeError:
            _payload = {}
        with correlation_scope(
            (_payload or {}).get("_request_id")
            or (_payload or {}).get("_correlation_id")
        ):
            return _handle_job_command_scoped(
                cmd, client_id, payload_str, backend, caller_is_admin
            )
    except Exception as e:
        logger.exception("Error handling job command %s", cmd)
        METRICS.bridge_event(_BRIDGE_NAME, "error")
        return json.dumps({"status": "error", "message": str(e)})


def _handle_job_command_scoped(
    cmd, client_id, payload_str, backend, caller_is_admin=False
):  # pragma: no cover - factored from handle_job_command
    """Command dispatch under a fresh correlation scope (Q-05/G-001)."""
    try:
        if backend is None:
            logger.error("Received %s but durable job backend is unavailable", cmd)
            METRICS.bridge_event(_BRIDGE_NAME, "unavailable")
            return _backend_unavailable_response()

        METRICS.bridge_command(_BRIDGE_NAME, cmd)
        METRICS.bridge_activity(_BRIDGE_NAME)

        if cmd == JOB_SUBMIT:
            return backend.submit(client_id, payload_str, is_admin=caller_is_admin)
        elif cmd == JOB_CANCEL:
            return backend.cancel(client_id, payload_str, is_admin=caller_is_admin)
        elif cmd == JOB_LIST:
            return backend.list_jobs(client_id, payload_str, is_admin=caller_is_admin)
        else:
            return json.dumps(
                {"status": "error", "message": f"Unknown job command: {cmd}"}
            )
    except Exception as e:
        logger.exception("Error handling job command %s", cmd)
        METRICS.bridge_event(_BRIDGE_NAME, "error")
        return json.dumps({"status": "error", "message": str(e)})


# ADR-053: pool builder's home is umrs.shared.pg; re-export so callers here
# stay byte-identical.
# ADR-141 slice 4: the gate's side of NATIVE_BUILD jobs registers itself with
# umrs.jobs.native_build (which may not import umrs.server) when this module,
# which every process that makes or runs durable jobs loads, is imported.
from umrs.server import native_build_lane as _native_build_lane  # noqa: F401
from umrs.shared.pg import build_durable_job_db_pool_from_env
