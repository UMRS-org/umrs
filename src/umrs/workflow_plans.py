"""Plan -> commit for workflow runs (ADR-105 D-4, slice S3).

A plan is a pure computation, never a row: ``POST /umrs/workflows/{name}/plan``
resolves what a run would use (lane, partition, account, GPU steps, a wall
bound) and signs it; ``.../commit`` verifies the signature, re-resolves and
starts the run with the plan id as the durable job's idempotency key. No
table, no job row: ``JobStatus.PLANNED`` is the status every job is created
in and may run without a commit, so it is not a plan marker.

This module holds the pure parts: the signature (:func:`sign_plan`,
:func:`verify_plan`), the quote (:func:`quote_workflow`) and the project's
plan policy (:func:`read_project_plan_policy`, migration 0131).

Signing key: HMAC-SHA256(``UMRS_SECRET_KEY``, ``b"umrs-workflow-plan-v1"``).
``UMRS_SECRET_KEY`` is server-only (the bundle-signing key); the gateway
handshake secret is not, since the gateway and cluster loop jobs hold it, so
it is never used here. Without ``UMRS_SECRET_KEY`` a per-process random key
signs: plans then do not survive a restart, nor reach another worker process.

That fallback fails loudly (slice D66-KEY, decisions 2026-11-24): readiness
reports the ``plan_key`` component degraded with ``plan_key_ephemeral``
(:func:`plan_key_readiness`), and the server refuses to start without the key
(:func:`enforce_plan_key_at_startup`) when the operator demands a key
(``UMRS_REQUIRE_PLAN_KEY=1``, for replicas behind one balancer). A single
worker without the key keeps working, with a startup warning.

Worker processes are not a mode: the HTTP sidecar runs exactly one in-thread
uvicorn worker over an app object, and uvicorn reads ``WEB_CONCURRENCY``; at
> 1 (or an unreadable value) it exits that thread and the daemon would run on
without plans or ``/readiness``. So ``WEB_CONCURRENCY`` > 1 refuses start with
or without the key (2026-11-24 refix; the first D66-KEY cut let it start when
a key was set).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import math
import os
import secrets
import threading
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any

from umrs_protocol.endpoint_policy import is_gate_step

from umrs.pipeline_sdk.topology import (
    StepTopology,
    TopologyError,
    resolve_workflow_topologies,
)

from .knowledge.actors import HUMAN_ACTOR

logger = logging.getLogger(__name__)

PLAN_TTL_SECONDS = 900
PLAN_ID_PREFIX = "plan-"
_KEY_LABEL = b"umrs-workflow-plan-v1"
_ISO_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
_DEFAULT_STEP_SECONDS = 3600.0
_TRUE_HINTS = ("1", "true", "yes")
#: A shorter ``UMRS_SECRET_KEY`` is treated as unset (never a key).
MIN_SECRET_CHARS = 16
#: Generic text for an unreadable policy: the database error is logged only.
POLICY_UNAVAILABLE_MESSAGE = "the project's plan policy is unavailable; try again"

#: The fields a plan signs, in the order the response lists them.
SIGNED_FIELDS: tuple[str, ...] = (
    "project_id",
    "user_id",
    # ADR-126 D-06: the verified request attribution, not a client-supplied
    # principal.  A null session is the canonical absent value.
    "origin_actor",
    "origin_session_id",
    "workflow_name",
    "version",
    "source_sha256",
    "parameters",
    "input_files",
    # ADR-115 D-7: the digest of the input manifest the server froze for the
    # run's selection (None when the run selects nothing).
    "input_manifest_digest",
    # Plan slice K5: the graph the run's outputs go to (None: the default).
    "graph_id",
    "lane",
    "partition",
    "account",
    "gpu_steps",
    "max_wall_seconds",
    "max_gpu_hours",
    # ADR-139 D-3: each typed step's resolved topology by step name (None
    # when no step is typed): nodes, GPUs per node, ranks, launcher and the
    # totals. The three bounds above do not tell 2 x 4 GPUs from 4 x 2.
    "step_topology",
    # ADR-139 D-3, D-4: the delegation the run would use (None when it does
    # not use the site's HPC lane): the site, the access mode, the login, the
    # Slurm account it is charged to and the one standing grant that covers
    # it. A person who approves the digest approves this identity too.
    "delegation",
    # ADR-139 D-3: the container image of each step that runs in one, by
    # step name (None when no step does): the reference as resolved and the
    # digests this site records for it (``digest`` null: none is known).
    "step_images",
    "expires_at",
)
#: A commit re-resolves these; any change refuses it as stale.
STALE_FIELDS: tuple[str, ...] = (
    "version",
    # ADR-113 D-4: the digest of the version's files (closes the ADR-105
    # known limit "signs the catalog version, not a hash").
    "source_sha256",
    # ADR-115 D-7: a selected object replaced or re-verified since the plan.
    "input_manifest_digest",
    "lane",
    "partition",
    "account",
    "gpu_steps",
    "max_wall_seconds",
    "max_gpu_hours",
    # ADR-139 D-3: another shape of the same totals is another allocation.
    "step_topology",
    # ADR-139 D-4: a plan made under one grant, without one, or for another
    # login or account does not start a run under what covers it later.
    "delegation",
    # ADR-139 D-3: the commit resolves each step's image reference and the
    # digest the site records for it again; either one differing refuses
    # the plan. Nothing after the commit compares the signed digest: the
    # step lane loads the image by its own rule when the run starts.
    "step_images",
)
#: Keys signed later than the others (the delegation since 2026-12-30, the
#: step images since 2026-12-31). A plan signed before carries no such key
#: and is not compared on it (see :func:`stale_fields`).
_ADDED_KEYS = frozenset({"delegation", "step_images"})

_process_key: bytes | None = None
_process_key_lock = threading.Lock()

#: The readiness reason for a plan key that lives only in this process.
PLAN_KEY_EPHEMERAL = "plan_key_ephemeral"
#: ``1``/``true``/``yes`` makes a missing key a startup refusal.
REQUIRE_PLAN_KEY_ENV = "UMRS_REQUIRE_PLAN_KEY"
#: uvicorn's worker count; the in-thread sidecar can run only one.
WORKERS_ENV = "WEB_CONCURRENCY"


# ── signature ─────────────────────────────────────────────────────────────


def canonical_json(value: Any) -> str:
    """The byte form a digest covers: sorted keys, no whitespace."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _per_process_key() -> bytes:
    global _process_key
    with _process_key_lock:
        if _process_key is None:
            _process_key = secrets.token_bytes(32)
            logger.warning(
                "UMRS_SECRET_KEY is not set (or shorter than %d characters): "
                "workflow plans are signed with a per-process key and do not "
                "survive a restart",
                MIN_SECRET_CHARS,
            )
        return _process_key


def _configured_secret() -> str:
    """``UMRS_SECRET_KEY`` stripped; a value under :data:`MIN_SECRET_CHARS`
    (a blank, a placeholder) counts as unset, so it never becomes the key."""
    secret = os.environ.get("UMRS_SECRET_KEY", "").strip()
    return secret if len(secret) >= MIN_SECRET_CHARS else ""


def _signing_key() -> bytes:
    secret = _configured_secret()
    if secret:
        return hmac.new(secret.encode("utf-8"), _KEY_LABEL, hashlib.sha256).digest()
    return _per_process_key()


def server_key(label: bytes) -> bytes:
    """A server-only key for *label*: HMAC-SHA256 of ``UMRS_SECRET_KEY``
    (else of the per-process key) over the label, so each use has its own
    key and none of them is the plan key."""
    secret = _configured_secret()
    base = secret.encode("utf-8") if secret else _per_process_key()
    return hmac.new(base, label, hashlib.sha256).digest()


# ── key presence (D66-KEY) ────────────────────────────────────────────────


def _env_has_key(env: Mapping[str, str]) -> bool:
    """The same rule as :func:`_configured_secret`, over *env*."""
    return len(str(env.get("UMRS_SECRET_KEY", "")).strip()) >= MIN_SECRET_CHARS


def _workers_refusal(env: Mapping[str, str]) -> str | None:
    """Why ``WEB_CONCURRENCY`` stops start, or None: unset or <= 1 passes;
    > 1 or unreadable refuses, key or no key, because the in-thread sidecar
    cannot run several workers (uvicorn exits that thread instead)."""
    raw = env.get(WORKERS_ENV)
    if raw is None:
        return None
    try:
        if int(str(raw)) <= 1:
            return None
    except ValueError:
        pass
    return (
        f"{WORKERS_ENV}={raw}: the in-thread HTTP sidecar runs exactly one "
        "uvicorn worker, and uvicorn would end that thread, leaving the server "
        "without plans or /readiness. Unset it (or set 1). For replicas behind "
        f"one balancer set {REQUIRE_PLAN_KEY_ENV}=1 and one UMRS_SECRET_KEY "
        "shared by every replica."
    )


def plan_key_refusal(environ: Mapping[str, str] | None = None) -> str | None:
    """Why this server must not start, or None: ``WEB_CONCURRENCY`` > 1
    (:func:`_workers_refusal`), or a missing (or short) ``UMRS_SECRET_KEY``
    while ``UMRS_REQUIRE_PLAN_KEY`` is set: a per-process key there makes a
    plan signed by one replica fail its commit on another."""
    env = os.environ if environ is None else environ
    workers = _workers_refusal(env)
    if workers:
        return workers
    required = str(env.get(REQUIRE_PLAN_KEY_ENV, "")).strip().lower() in _TRUE_HINTS
    if _env_has_key(env) or not required:
        return None
    return (
        f"UMRS_SECRET_KEY is not set (or shorter than {MIN_SECRET_CHARS} "
        f"characters) and {REQUIRE_PLAN_KEY_ENV}=1: workflow plans would be "
        "signed with a per-process key that other replicas cannot verify, so "
        "their commits would fail. Set UMRS_SECRET_KEY (one value shared by "
        "every replica) and restart."
    )


def plan_key_readiness(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """The ``plan_key`` readiness component: ``ok`` with a configured key,
    else ``degraded`` with reason :data:`PLAN_KEY_EPHEMERAL` (never the key)."""
    env = os.environ if environ is None else environ
    if _env_has_key(env):
        return {"status": "ok", "source": "UMRS_SECRET_KEY"}
    return {
        "status": "degraded",
        "reason": PLAN_KEY_EPHEMERAL,
        "detail": "UMRS_SECRET_KEY unset: plans are signed with a per-process key",
    }


def enforce_plan_key_at_startup(environ: Mapping[str, str] | None = None) -> None:
    """Server start: :class:`SystemExit` with :func:`plan_key_refusal`'s
    message when it refuses; else a warning when plans fall back to a
    per-process key (one worker: plans work, but not across a restart)."""
    refusal = plan_key_refusal(environ)
    if refusal:
        raise SystemExit(refusal)
    if plan_key_readiness(environ)["status"] != "ok":
        logger.warning(
            "%s: UMRS_SECRET_KEY is not set; workflow plans are signed with a "
            "per-process key (one worker only; plans do not survive a restart)",
            PLAN_KEY_EPHEMERAL,
        )


def plan_digest(signed: dict[str, Any], label: bytes | None = None) -> str:
    """Hex HMAC-SHA256 of the canonical signed dict. A *label* names another
    kind of plan and signs with that kind's own key (:func:`server_key`), so
    one kind never verifies as the other."""
    body = canonical_json(signed).encode("utf-8")
    key = _signing_key() if label is None else server_key(label)
    return hmac.new(key, body, hashlib.sha256).hexdigest()


def plan_id_for(digest: str) -> str:
    return PLAN_ID_PREFIX + digest[:24]


def expires_at_iso(now: float, ttl: int = PLAN_TTL_SECONDS) -> str:
    return datetime.fromtimestamp(now + ttl, tz=timezone.utc).strftime(_ISO_FORMAT)


def sign_plan(
    fields: dict[str, Any], *, now: float | None = None, not_after: float | None = None
) -> tuple[dict[str, Any], str, str]:
    """``(signed, digest, plan_id)`` for *fields* plus a fresh ``expires_at``.

    Attribution is always present in the canonical payload.  Older callers
    of this pure helper that do not provide it describe a human request with
    no session; the HTTP plan route supplies its verified values explicitly.
    ``not_after`` caps the usual lifetime, for example at a scope token's
    expiry, without adding another field to the signed plan.
    """
    issued = time.time() if now is None else now
    signed = {name: fields.get(name) for name in SIGNED_FIELDS[:-1]}
    signed["origin_actor"] = fields.get("origin_actor", HUMAN_ACTOR)
    signed["origin_session_id"] = fields.get("origin_session_id")
    if fields.get("scope") is not None:
        signed["scope"] = fields["scope"]
    expiry = issued + PLAN_TTL_SECONDS
    if not_after is not None:
        expiry = min(expiry, not_after)
    signed["expires_at"] = expires_at_iso(expiry, ttl=0)
    digest = plan_digest(signed)
    return signed, digest, plan_id_for(digest)


def verify_plan(signed: Any, digest: Any, label: bytes | None = None) -> bool:
    """Whether *digest* is this server's signature over *signed* (as a plan
    of the kind *label* names; a workflow plan without one)."""
    if not isinstance(signed, dict) or not isinstance(digest, str):
        return False
    try:
        return hmac.compare_digest(plan_digest(signed, label), digest)
    except (TypeError, ValueError):  # a non-ASCII digest, an unencodable dict
        return False


def plan_expired(signed: dict[str, Any], *, now: float | None = None) -> bool:
    """True past ``expires_at``; an unreadable or zone-less stamp reads as
    expired (this server writes ``...Z``)."""
    try:
        stamp = datetime.fromisoformat(str(signed.get("expires_at")))
    except ValueError:
        return True
    if stamp.tzinfo is None:
        return True
    current = time.time() if now is None else now
    return current >= stamp.timestamp()


def stale_fields(signed: dict[str, Any], fresh: dict[str, Any]) -> list[str]:
    """The :data:`STALE_FIELDS` whose re-resolved value differs.

    A plan signed before a later key was (:data:`_ADDED_KEYS`: no such key
    at all; a plan lives 15 minutes) is not compared on it, so it commits as
    it did. A plan that has the key cannot lose it without breaking its
    digest.
    """
    compared = (n for n in STALE_FIELDS if n not in _ADDED_KEYS or n in signed)
    return [name for name in compared if signed.get(name) != fresh.get(name)]


# ── quote: what a run would use, resolved without running it ─────────────


@dataclass(frozen=True)
class StepQuote:
    """One step's resolved lane, GPU request and wall bound."""

    name: str
    lane: str
    gate: bool
    gpu: bool
    gpus: int
    attempt_seconds: int
    attempts: int
    #: The step's typed topology with the totals UMRS calculated (ADR-139
    #: D-3); None for the untyped single-node request.
    topology: dict[str, Any] | None = None
    #: The container image the step runs in, as a plan signs it (ADR-139
    #: D-3): ``{"ref", "digest"}``; None for a step that runs in none.
    image: dict[str, Any] | None = None

    @property
    def max_wall_seconds(self) -> int:
        return self.attempt_seconds * self.attempts

    @property
    def gpu_seconds(self) -> int:
        return self.max_wall_seconds * self.gpus if self.gpu else 0

    def to_dict(self) -> dict[str, Any]:
        row = asdict(self)
        if self.topology is None:  # an untyped step keeps its row's shape
            del row["topology"]
        if self.image is None:  # so does a step that runs in no image
            del row["image"]
        row["max_wall_seconds"] = self.max_wall_seconds
        return row


@dataclass(frozen=True)
class WorkflowQuote:
    """The run's lane, scheduler target and bounds (or why it cannot run)."""

    lane: str | None
    partition: str | None
    account: str | None
    steps: tuple[StepQuote, ...]
    refusal: str = ""
    #: The step-refusal audit reason of *refusal* when it is not the lane's
    #: own (``""``: lane_unavailable), e.g. ``image_not_allowed``: the reason
    #: the run would record for the same step.
    refusal_reason: str = ""
    #: The endpoints the run would start (per-step endpoint policy): a
    #: listing of key, window, keep and start, not a price (the quote does
    #: not count serving GPU hours yet).
    endpoints: tuple[dict[str, Any], ...] = ()
    #: How many times the workflow runs: one per chunk of a chunked
    #: selection (ADR-115 S8). The two bounds below cover all of them.
    runs: int = 1
    #: The delegation the run would use, as a plan signs it (ADR-139 D-3):
    #: None for a run that does not use the site's HPC lane. The quote itself
    #: does not resolve it; the plan route sets it from the lane's identity.
    delegation: dict[str, Any] | None = None

    @property
    def gpu_steps(self) -> int:
        return sum(1 for step in self.steps if step.gpu)

    @property
    def max_wall_seconds(self) -> int:
        return self.runs * sum(step.max_wall_seconds for step in self.steps)

    @property
    def max_gpu_hours(self) -> float:
        seconds = self.runs * sum(step.gpu_seconds for step in self.steps)
        return round(seconds / 3600.0, 4)

    @property
    def step_topology(self) -> dict[str, dict[str, Any]] | None:
        """Each typed step's resolved topology by step name, as a plan
        signs it (ADR-139 D-3); None when no step is typed, so the plan of
        an untyped workflow says what it said before."""
        typed = {
            step.name: dict(step.topology)
            for step in self.steps
            if step.topology is not None
        }
        return typed or None

    @property
    def step_images(self) -> dict[str, dict[str, Any]] | None:
        """The image of each step that runs in one, by step name, as a plan
        signs it (ADR-139 D-3). A step that is not named runs in no image (a
        manual gate, a step in the server's own process); None when no step
        runs in one, so such a plan names no image at all."""
        images = {
            step.name: dict(step.image) for step in self.steps if step.image is not None
        }
        return images or None


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    try:
        return int(raw) if raw else default
    except ValueError:
        return default


def _default_lane(worker: str | None) -> str:
    """The executor name a run without uploaded code builds (env fallback)."""
    chosen = worker or os.environ.get("UMRS_STEP_EXECUTOR") or "inproc"
    return chosen.strip().lower()


def _run_lanes(
    workflow_json: dict[str, Any],
    steps: list[dict[str, Any]],
    source_path: str,
    run_identity: tuple[Any, ...] | None = None,
) -> tuple[str | None, str, str]:
    """(uploaded-step lane, platform-template lane, refusal), as the runner
    decides them (``_workflow_executor_name``, ``_split_step_lanes``) but
    without the legacy lane's side effects."""
    from umrs.server.step_trust import (
        HPC_LANES,
        LEGACY_IN_PROCESS,
        uploaded_code_lane,
        workflow_has_uploaded_code,
    )
    from umrs.server.workflow_runner import (
        _NO_HPC_LANE,
        _executor_name_from_execution_mode,
        _uploaded_lane_refusal,
    )

    worker = _executor_name_from_execution_mode(workflow_json.get("execution_mode"))
    template = _default_lane(worker)
    if not workflow_has_uploaded_code(steps, source_path):
        return template, template, ""
    lane = uploaded_code_lane(worker)
    if lane is None:
        return None, template, _NO_HPC_LANE
    if lane == LEGACY_IN_PROCESS:
        return template, template, ""
    if run_identity is not None and lane in HPC_LANES:
        refusal = _uploaded_lane_refusal(lane, run_identity)
        # The API checks the other identity refusals after quoting. Only the
        # lane refusal belongs here; an own-account run has no intent yet at
        # plan time and must still get its usual signature request.
        if refusal == _NO_HPC_LANE:
            return None, template, refusal
    return lane, template, ""


def _remote_submit(lane: str) -> bool:
    return (
        lane == "slurm-remote" or os.environ.get("UMRS_SLURM_STEP_SUBMIT") == "remote"
    )


def _hpc_attempt_seconds(step_timeout: float | None, lane: str) -> float:
    """The ``--time`` one attempt of a step gets on an HPC lane."""
    from umrs.server.slurm_step_executor import slurm_duration_seconds

    site = slurm_duration_seconds(os.environ.get("UMRS_SLURM_TIME", "01:00:00"))
    site_limit = site or _DEFAULT_STEP_SECONDS
    if not _remote_submit(lane):
        # Local sbatch: the executor timeout is --time; 0 falls to the site's.
        return float(_env_int("UMRS_STEP_EXECUTOR_TIMEOUT", 3600) or site_limit)
    limits = [
        site_limit,
        float(_env_int("UMRS_STEP_EXECUTOR_TIMEOUT", 0) or site_limit),
    ]
    if step_timeout:
        limits.append(step_timeout)
    return min(limits)


def _attempt_seconds(step_timeout: float | None, lane: str) -> int:
    from umrs.server.step_trust import HPC_LANES, PODMAN_STAGED_LANE

    if lane in HPC_LANES:
        return math.ceil(_hpc_attempt_seconds(step_timeout, lane))
    # No scheduler bounds these lanes: a step without timeout_seconds
    # counts the 3600 s default.
    seconds = float(step_timeout or _DEFAULT_STEP_SECONDS)
    if lane == PODMAN_STAGED_LANE:
        # The staged podman lane (ADR-091) also stops the container at the
        # site's executor timeout, as PodmanStagedStepExecutor does.
        executor_limit = _env_int("UMRS_STEP_EXECUTOR_TIMEOUT", 0)
        seconds = min(seconds, executor_limit) if executor_limit > 0 else seconds
    return math.ceil(seconds)


def _truthy_hint(hint: Any) -> bool:
    return hint is True or str(hint).strip().lower() in _TRUE_HINTS


def _hint_and_switch(lane: str) -> bool:
    """The lanes on which a GPU needs the site's switch AND the step's hint:
    the remote HPC lane and the staged podman lane (ADR-091)."""
    from umrs.server.step_trust import HPC_LANES, PODMAN_STAGED_LANE

    if lane == PODMAN_STAGED_LANE:
        return True
    return lane in HPC_LANES and _remote_submit(lane)


def _step_needs_gpu(spec: dict[str, Any], lane: str) -> bool:
    """As the executors decide: the remote lane and the staged podman lane
    need the site's GPU switch AND the step's ``routing_hints.gpu``;
    elsewhere the hint, else the switch."""
    hints = spec.get("routing_hints")
    hint = hints.get("gpu") if isinstance(hints, dict) else None
    site_gpu = os.environ.get("UMRS_STEP_GPU", "0").strip() == "1"
    if _hint_and_switch(lane):
        return site_gpu and _truthy_hint(hint)
    return site_gpu if hint is None else _truthy_hint(hint)


def _gpu_request(
    spec: dict[str, Any], lane: str, topology: StepTopology | None
) -> tuple[bool, int]:
    """(needs a GPU, GPUs of one attempt). A typed step asks for its own
    total across its nodes; an untyped one for the site's default count."""
    if topology is not None:
        return topology.total_gpus > 0, topology.total_gpus
    gpu = _step_needs_gpu(spec, lane)
    return gpu, max(1, _env_int("UMRS_SLURM_GPUS", 1)) if gpu else 0


def step_attempts(spec: Mapping[str, Any]) -> int:
    """How many times the run may start *spec*: once, and once more for each
    retry its policy allows (``max_retries``). A manual gate runs no code and
    is never retried. On an HPC lane every attempt is its own allocation, so
    the quote and the budget check both count this many (ADR-139 D-4)."""
    from umrs.pipeline_sdk.step import StepPolicy

    if is_gate_step(spec):
        return 1
    return 1 + StepPolicy.from_mapping(spec).max_retries


def _known_image_digests() -> dict[str, Any]:
    """The step image digests this site records, by image reference: the
    server-local file the site's ``step_executor.image_digests`` names
    (``{ref: {arch: {"image_id", "archive_sha256"}}}``). Empty when the site
    names none or it cannot be read: a plan then signs that no digest is
    known. Nothing is asked of a registry or a cluster.

    An unreadable file does not refuse the plan: it is logged, the plan
    signs a null digest, and once the file reads again a commit of that
    plan is stale, since the digest it resolves is no longer null."""
    from umrs.shared.hpc_user_work_access import current_site

    executor = getattr(current_site(), "step_executor", None)
    path = getattr(executor, "image_digests", "")
    if not isinstance(path, str) or not path:
        return {}
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError) as exc:
        logger.warning("step image digests %r are unreadable: %s", path, exc)
        return {}
    return data if isinstance(data, dict) else {}


#: What a plan signs of one architecture's entry in the site's digest file.
_DIGEST_KEYS = ("image_id", "archive_sha256")


def _arch_digest(entry: Any) -> dict[str, str]:
    """The digests of one architecture's *entry*: its non-empty text values
    under :data:`_DIGEST_KEYS` and nothing else. An empty value identifies
    no image, so it is not a digest."""
    if not isinstance(entry, dict):
        return {}
    found = {key: entry.get(key) for key in _DIGEST_KEYS}
    return {key: value for key, value in found.items() if _is_text(value)}


def _is_text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _recorded_digest(recorded: Any) -> dict[str, dict[str, str]] | None:
    """What the site's file records for one image reference, by node
    architecture, reduced to the digests. The file is the server's own: a
    plan is returned to its caller, so no other key of it is signed. None
    when it records no digest for the reference."""
    if not isinstance(recorded, dict):
        return None
    by_arch = {str(arch): _arch_digest(entry) for arch, entry in recorded.items()}
    return {arch: kept for arch, kept in by_arch.items() if kept} or None


#: Lanes whose workers were started before the run and run what they were
#: started with (``RemotePoolExecutor``, ``RouterPoolExecutor``): the server
#: resolves no image for a step there.
_STARTED_WORKER_LANES = frozenset({"remote", "router"})


def _takes_image(lane: str) -> bool:
    """Whether the server resolves a container image for a step on *lane*."""
    from umrs.server.step_trust import IMAGELESS_LANES

    return lane not in IMAGELESS_LANES and lane not in _STARTED_WORKER_LANES


def _routed_image(spec: dict[str, Any]) -> tuple[Any, str]:
    """``(hint, reference)`` of *spec* by the runner's own resolution
    (``workflow_runner._apply_routing_overrides``): the step's
    ``routing_hints.image`` as written (None: absent) and the image the run
    records for the step, the hint else the site's platform step image. One
    function decides it for the run and for the plan."""
    from umrs.server.workflow_runner import _apply_routing_overrides

    decision: dict[str, Any] = {}
    hint, _gpu = _apply_routing_overrides(spec, decision)
    resolved = decision.get("image")
    return hint, resolved.strip() if isinstance(resolved, str) else ""


def _step_image(
    spec: dict[str, Any], lane: str, known: Mapping[str, Any]
) -> dict[str, Any] | None:
    """The image *spec* runs in on *lane*, as a plan signs it: the reference
    the runner resolves (the step's ``routing_hints.image``, else the site's
    platform step image) and what the site records for that reference, by
    node architecture. ``digest`` is null when the site records nothing for
    it, so the plan says that the image is bound by its name only.

    None when the server resolves no image for the step, so that a plan
    never signs an empty reference: a lane that runs no image, a lane whose
    workers run the image they were started with
    (:data:`_STARTED_WORKER_LANES`; an image hint is still checked there, by
    :func:`_image_refusal`, but it selects nothing), and a step without a
    hint on a site that names no platform step image. A hint the site does
    not allow never reaches a plan: :func:`_image_refusal` refuses the quote
    first, so a signed reference is a non-empty one the site allows."""
    if not _takes_image(lane):
        return None
    _hint, ref = _routed_image(spec)
    if not ref:
        return None
    return {"ref": ref, "digest": _recorded_digest(known.get(ref))}


def _image_refusal(specs: list[dict[str, Any]], steps: tuple[StepQuote, ...]) -> str:
    """The first step whose ``routing_hints.image`` the run would refuse, in
    the run's own words, or "". It is the runner's rule
    (``step_trust.step_image_refusal`` over the hint as the runner reads
    it), so a disallowed, empty or non-text hint is refused when planned and
    nobody approves a plan whose first step then fails. A manual gate runs
    no step code and is not checked, as in the run."""
    from umrs.server.step_trust import step_image_refusal

    pairs = zip(specs, steps, strict=True)
    refusals = (
        step_image_refusal(_routed_image(spec)[0], step.lane)
        for spec, step in pairs
        if not step.gate
    )
    return next((refusal for refusal in refusals if refusal), "")


def _step_quote(
    spec: dict[str, Any],
    lane: str,
    topology: StepTopology | None = None,
    known: Mapping[str, Any] | None = None,
) -> StepQuote:
    from umrs.pipeline_sdk.step import StepPolicy

    name = str(spec.get("name") or "")
    if is_gate_step(spec):  # either spelling (manual_gate was a compute step here)
        return StepQuote(name, lane, True, False, 0, 0, 1)
    policy = StepPolicy.from_mapping(spec)
    gpu, gpus = _gpu_request(spec, lane, topology)
    return StepQuote(
        name=name,
        lane=lane,
        gate=False,
        gpu=gpu,
        gpus=gpus,
        attempt_seconds=_attempt_seconds(policy.timeout_seconds, lane),
        attempts=step_attempts(spec),
        topology=None if topology is None else topology.resolved(),
        image=_step_image(spec, lane, known or {}),
    )


def _step_quotes(
    specs: list[dict[str, Any]],
    topologies: dict[str, StepTopology | None],
    lanes: tuple[str, str, str],
) -> tuple[StepQuote, ...]:
    """Each step on its lane (*lanes*: source path, uploaded-code lane,
    template lane) with its resolved topology and its image. The site's
    digest file is read once, and only when some step's lane takes an image:
    a workflow of in-process steps does not load the site for it."""
    placed = [(spec, _step_lane(spec, *lanes)) for spec in specs]
    wanted = any(_takes_image(lane) for _spec, lane in placed)
    known = _known_image_digests() if wanted else {}
    return tuple(
        _step_quote(spec, lane, topologies.get(str(spec.get("name") or "")), known)
        for spec, lane in placed
    )


def _topology_refusal(steps: tuple[StepQuote, ...]) -> str:
    """The first typed step whose lane does not run a topology, or ""."""
    from umrs.server.step_trust import topology_lane_refusal

    typed = (step for step in steps if step.topology is not None)
    refusals = (topology_lane_refusal(step.name, step.lane) for step in typed)
    return next((refusal for refusal in refusals if refusal), "")


def _step_lane(
    spec: dict[str, Any], source_path: str, uploaded: str, template: str
) -> str:
    from umrs.server.step_trust import is_uploaded_step

    entrypoint = str(spec.get("entrypoint") or "")
    return uploaded if is_uploaded_step(entrypoint, source_path) else template


def _scheduler_target(steps: tuple[StepQuote, ...]) -> tuple[str | None, str | None]:
    """(partition, account) when any step goes to an HPC lane."""
    from umrs.server.step_trust import HPC_LANES

    if not any(step.lane in HPC_LANES for step in steps):
        return None, None
    partition = os.environ.get("UMRS_SLURM_PARTITION", "gpu")
    return partition, os.environ.get("UMRS_SLURM_ACCOUNT", "")


def quote_workflow(
    workflow_json: dict[str, Any],
    source_path: str,
    *,
    run_identity: tuple[Any, ...] | None = None,
) -> WorkflowQuote:
    """Resolve the run's lanes, GPU steps and wall bound from the site config.

    Reads the site's step settings (``load_site_env``) and the workflow's
    steps; imports no step code and starts nothing.
    """
    from umrs.shared.uploaded_code import load_site_env

    load_site_env()
    specs = [s for s in workflow_json.get("steps") or [] if isinstance(s, dict)]
    try:
        topologies = resolve_workflow_topologies(workflow_json)
    except TopologyError as exc:
        return WorkflowQuote(None, None, None, (), f"invalid resources: {exc}")
    uploaded, template, refusal = _run_lanes(
        workflow_json, specs, source_path, run_identity
    )
    if refusal or uploaded is None:
        return WorkflowQuote(None, None, None, (), refusal or "no lane")
    steps = _step_quotes(specs, topologies, (source_path, uploaded, template))
    refused = _refused_steps(specs, steps)
    if refused is not None:
        return refused
    partition, account = _scheduler_target(steps)
    return WorkflowQuote(
        uploaded, partition, account, steps, endpoints=_endpoint_listing(specs)
    )


def _refused_steps(
    specs: list[dict[str, Any]], steps: tuple[StepQuote, ...]
) -> WorkflowQuote | None:
    """The refused quote of a workflow one of whose steps its lane would not
    run (typed resources the lane does not render, then an image the site
    does not allow), or None. An image refusal carries the audit reason the
    run records for it."""
    from umrs.audit.step_events import IMAGE_NOT_ALLOWED

    refusal = _topology_refusal(steps)
    if refusal:
        return WorkflowQuote(None, None, None, (), refusal)
    refusal = _image_refusal(specs, steps)
    if not refusal:
        return None
    return WorkflowQuote(
        None, None, None, (), refusal, refusal_reason=IMAGE_NOT_ALLOWED
    )


def _endpoint_listing(specs: list[dict[str, Any]]) -> tuple[dict[str, Any], ...]:
    from umrs.server.run_endpoint_listing import endpoint_listing

    return tuple(endpoint_listing(specs))


# ── project plan policy (project_budgets, migration 0131) ─────────────────


class PlanPolicyUnavailable(RuntimeError):
    """The project's plan policy could not be read (fail closed)."""


@dataclass(frozen=True)
class PlanPolicy:
    """A project's plan settings; the defaults are a project without a row."""

    auto_commit_max_gpu_hours: float | None = None
    require_plan: bool = False

    def auto_commit_allows(self, max_gpu_hours: float) -> bool:
        """Fail closed: no threshold refuses every ``auto`` commit."""
        limit = self.auto_commit_max_gpu_hours
        return limit is not None and max_gpu_hours <= limit


_POLICY_SQL = (
    "SELECT auto_commit_max_gpu_hours, require_plan"
    " FROM project_budgets WHERE project_id = %s"
)


def _policy_from_row(row: Any) -> PlanPolicy:
    if not row:
        return PlanPolicy()
    limit = None if row[0] is None else float(row[0])
    return PlanPolicy(auto_commit_max_gpu_hours=limit, require_plan=bool(row[1]))


def _fetch_policy_row(pool: Any, project_id: str) -> Any:
    conn = pool.getconn()
    try:
        with conn:  # commits or rolls back: the read never stays open
            with conn.cursor() as cur:
                cur.execute(_POLICY_SQL, (project_id,))
                return cur.fetchone()
    finally:
        pool.putconn(conn)


def read_project_plan_policy(pool: Any, project_id: str) -> PlanPolicy:
    """The project's policy over the shared ``umrs_db`` pool.

    No pool (a process without the durable store) answers the defaults; a
    database error raises :class:`PlanPolicyUnavailable`.
    """
    if pool is None or not project_id:
        return PlanPolicy()
    try:
        row = _fetch_policy_row(pool, project_id)
    except Exception as exc:  # any database failure fails closed
        # The database text stays in the log, never in a reply.
        logger.warning("plan policy of project %r is unreadable: %s", project_id, exc)
        raise PlanPolicyUnavailable(POLICY_UNAVAILABLE_MESSAGE) from exc
    if not isinstance(row, (tuple, list)) and row is not None:
        logger.warning("plan policy of project %r: unexpected row %r", project_id, row)
        raise PlanPolicyUnavailable(POLICY_UNAVAILABLE_MESSAGE)
    return _policy_from_row(row)


def plan_required_message(project_id: str, workflow_name: str) -> str:
    return (
        f"project '{project_id}' requires a plan: use POST "
        f"/umrs/workflows/{workflow_name}/plan then POST "
        f"/umrs/workflows/{workflow_name}/commit"
    )


__all__ = [
    "PLAN_TTL_SECONDS",
    "SIGNED_FIELDS",
    "STALE_FIELDS",
    "PlanPolicy",
    "PlanPolicyUnavailable",
    "StepQuote",
    "WorkflowQuote",
    "canonical_json",
    "plan_digest",
    "plan_expired",
    "plan_id_for",
    "plan_required_message",
    "quote_workflow",
    "read_project_plan_policy",
    "sign_plan",
    "stale_fields",
    "step_attempts",
    "verify_plan",
]
