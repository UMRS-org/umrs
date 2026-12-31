"""The server's side of a typed native build (ADR-141 slice 4, gate v6).

A build compiles the source tree of a registered workflow version on a
compute node, under the person's own HPC account, inside a namespace the
gate's job script makes. The person signs one build message; their gate
verifies the signature and writes the job. The server never verifies the
signature. It decides whether a build may be planned at all, composes the
message the person signs, and at commit requires that the signed message is
byte for byte the one it would compose now.

Three stages share one resolution (:class:`BuildTarget`):

- **plan**: the refusals below, then a server-signed plan of the typed
  build, its resources and the capability record it was checked against.
  Nothing is written.
- **proposal**: the same resolution again, then the build message
  (``hpc_gate.validate_build``) with a server-issued ``run_id``.
- **commit**: the same resolution again; the signed payload must equal the
  canonical bytes of the message composed from it with the payload's own
  ``nonce`` and ``issued`` (:func:`check_signed_build`).

Refusals (:data:`REFUSALS`) are fixed sentences keyed by a closed set of
names. No message quotes a module name, a path, a profile value or anything
a cluster answered.
"""

from __future__ import annotations

import base64
import hashlib
import secrets
import time
from dataclasses import dataclass
from typing import Any

from umrs.hpc_accounts.intents import (
    INTENT_MAX_BYTES,
    IntentInvalid,
    _check_signature_text,
    _decode_b64,
    issued_run_id,
)

#: A build plan is signed with its own key, so it never verifies as a
#: workflow plan or a job plan (``workflow_plans.server_key``).
BUILD_PLAN_KEY_LABEL = b"umrs-build-plan-v1"
#: ``expires - issued`` of a proposed build (the gate's ``INTENT_MAX_WINDOW``).
BUILD_WINDOW = 3600
#: The ``--time`` of a build that names none, capped by the partition's.
DEFAULT_BUILD_SECONDS = 3600
_MIN_TIME = 60
_RUN_MAX_SECONDS = 604800
#: A plan digest is not known while a plan is being checked.
_NO_PLAN = "0" * 64
_COMPILER_KEYS = ("c", "cxx", "fortran")
_FLAG_KEYS = ("c", "cxx", "fortran", "ld")

REFUSALS: dict[str, str] = {
    "not_user_account": (
        "a build runs only under your own HPC account through your gate; "
        "nothing was planned"
    ),
    "grant_not_allowed": (
        "a build is never started under a grant: you sign each build; nothing ran"
    ),
    "auto_not_allowed": (
        "a build is never committed unattended: you sign each build; nothing ran"
    ),
    "build_not_offered": ("this site offers no build on that partition; nothing ran"),
    "resource_not_allowed": (
        "the build asks for more than that build partition allows; nothing ran"
    ),
    "record_unavailable": (
        "the site's capability record cannot be read now; try again later; nothing ran"
    ),
    "isolation_not_measured": (
        "the site's check-up has not measured a working build isolation on "
        "that partition; nothing ran"
    ),
    "module_not_listed": (
        "a module of this build is not in the module list the site's check-up "
        "measured; nothing ran"
    ),
    "compiler_not_listed": (
        "a compiler of this build is not among the tools the site's check-up "
        "measured; nothing ran"
    ),
    "bad_build": (
        "the build request, or the registered source tree, does not make a "
        "valid build message; nothing ran"
    ),
    "bad_envelope": (
        "the signed build is not a base64 build message with an armored SSH "
        "signature; nothing ran"
    ),
    "expired": "the signed build has expired: ask for a new proposal; nothing ran",
}


class BuildRefused(ValueError):
    """A build refused by name: ``<reason>: <the fixed sentence>``."""

    def __init__(self, reason: str) -> None:
        super().__init__(f"{reason}: {REFUSALS[reason]}")
        self.reason = reason


@dataclass(frozen=True)
class BuildTarget:
    """One resolved build: who, where, which version, and what the site
    publishes and measured. ``build`` and ``resources`` are complete (every
    key of the gate's schema)."""

    workflow: str
    version: str
    source_sha256: str
    source_path: str
    project: str
    principal: str
    login: str
    account: str
    site: str
    profile: dict[str, Any]
    profile_sha256: str
    record: dict[str, Any]
    build: dict[str, Any]
    resources: dict[str, Any]
    surveyable: bool = True  # whether a check-up here can survey compute nodes


def _gate() -> Any:
    from umrs_protocol import hpc_gate

    return hpc_gate


# ── what the site offers ─────────────────────────────────────────────────────


def build_offer(profile: dict[str, Any]) -> dict[str, Any] | None:
    """The published profile's ``build`` block when it is enabled."""
    offer = profile.get("build")
    if not isinstance(offer, dict) or offer.get("enabled") is not True:
        return None
    return offer


def build_partition(profile: dict[str, Any], partition: Any) -> dict[str, Any]:
    """The build partition's limits; ``build_not_offered`` when the profile
    offers no build or not on *partition*."""
    offer = build_offer(profile)
    part = (offer or {}).get("partitions", {}).get(partition)
    if not isinstance(partition, str) or not isinstance(part, dict):
        raise BuildRefused("build_not_offered")
    return part


def _default_cpus(site: Any, part: dict[str, Any]) -> int:
    lane = getattr(getattr(site, "step_executor", None), "cpus", None)
    wanted = lane if isinstance(lane, int) and not isinstance(lane, bool) else 1
    return max(1, min(wanted, int(part["max_cpus"])))


def complete_resources(
    asked: dict[str, Any], part: dict[str, Any], site: Any
) -> dict[str, Any]:
    """*asked* with the server's values where it names none: the lane's
    ``cpus`` and one hour, each capped by the build partition; no ``--mem``."""
    cpus, seconds = asked.get("cpus"), asked.get("time")
    default_time = max(_MIN_TIME, min(DEFAULT_BUILD_SECONDS, int(part["max_time"])))
    return {
        "partition": asked.get("partition"),
        "cpus": _default_cpus(site, part) if cpus is None else cpus,
        "mem": "" if asked.get("mem") is None else asked.get("mem"),
        "time": default_time if seconds is None else seconds,
    }


def complete_build(asked: dict[str, Any]) -> dict[str, Any]:
    """*asked* with every key of the gate's ``build`` object. Nothing the
    person named is changed or reordered: what they typed is what they sign."""
    compilers = dict(asked.get("compilers") or {})
    flags = dict(asked.get("flags") or {})
    return {
        "system": asked.get("system"),
        "source_dir": asked.get("source_dir", "."),
        "modules": list(asked.get("modules") or []),
        "compilers": {**dict.fromkeys(_COMPILER_KEYS, ""), **compilers},
        "flags": {**{key: [] for key in _FLAG_KEYS}, **flags},
        "defines": list(asked.get("defines") or []),
        "targets": list(asked.get("targets") or []),
        "install": asked.get("install", True),
    }


# ── the refusals of a resolved build ─────────────────────────────────────────


def _is_count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def resource_refusal(resources: dict[str, Any], part: dict[str, Any]) -> str | None:
    """The gate's own build limits (``_build_resource_problem``), so no plan
    exists for a build the gate would refuse ``resource_not_allowed``."""
    cpus, seconds = resources["cpus"], resources["time"]
    if not _is_count(cpus) or not _is_count(seconds):
        return "bad_build"
    if cpus > part["max_cpus"] or seconds > part["max_time"]:
        return "resource_not_allowed"
    if resources["mem"] and not part["mem"]:
        return "resource_not_allowed"
    return None


def _measured_facts(record: Any, partition: str) -> dict[str, Any] | None:
    """The facts the record holds for *partition* when its entry is in state
    ``measured`` (``site_checkup._entry``); None otherwise."""
    compute = record.get("compute") if isinstance(record, dict) else None
    entry = compute.get(partition) if isinstance(compute, dict) else None
    if not isinstance(entry, dict) or entry.get("state") != "measured":
        return None
    facts = entry.get("facts")
    return facts if isinstance(facts, dict) else None


def site_surveys_compute(site: Any) -> bool:
    """Whether a check-up at *site* can survey compute nodes at all: the
    survey job runs under the service account only (ADR-141 D-2), so a site
    that runs only under people's own accounts cannot measure isolation."""
    from umrs.server.site_checkup import _remote_lane, _service_account_runs

    return site is not None and _remote_lane(site) and _service_account_runs(site)


def _measured_isolation(record: Any, partition: str) -> dict[str, Any] | None:
    """The partition's ``isolation`` part when the record measured it whole
    (entry measured, part not named in errors, two booleans); else None."""
    facts = _measured_facts(record, partition)
    if facts is None or "isolation" in (facts.get("errors") or []):
        return None
    part = facts.get("isolation")
    if not isinstance(part, dict):
        return None
    whole = all(isinstance(part.get(tool), bool) for tool in ("bwrap", "unshare"))
    return part if whole else None


def isolation_refusal(
    profile_build: dict[str, Any],
    record: Any,
    partition: str,
    *,
    surveyable: bool = True,
) -> str | None:
    """``isolation_not_measured`` when a build on *partition* may not be
    planned for want of a working build isolation; None when it may.

    The rule of ADR-141's amendment and its addition of 2026-12-31, and the
    only place it lives (nothing else reads ``facts["isolation"]`` to admit
    a build):

    1. Where the record measured the partition's isolation, the measurement
       decides: the build is admitted only if a tool the profile's
       ``build.isolation`` lists measured ``true``. A measured no refuses
       everywhere.
    2. Where it did not, a site that can survey its compute nodes
       (*surveyable*) refuses: the operator runs a check-up first.
    3. Where it did not and the site cannot survey (own accounts only), the
       profile's declaration admits the plan. The job's own check when it
       starts is then the control: it stops before any user command if no
       namespace can be made.
    """
    declared = profile_build.get("isolation") or []
    measured = _measured_isolation(record, partition)
    if measured is not None:
        admitted = any(measured.get(tool) is True for tool in declared)
        return None if admitted else "isolation_not_measured"
    if surveyable or not declared:
        return "isolation_not_measured"
    return None


def _login(record: Any) -> dict[str, Any]:
    login = record.get("login") if isinstance(record, dict) else None
    return login if isinstance(login, dict) else {}


def module_refusal(modules: list[Any], record: Any) -> str | None:
    """``module_not_listed`` unless every module is a name of the record's
    login module list. A list the survey cut (``dropped`` above 0) never
    confirms a name it does not hold."""
    listed = _login(record).get("modules")
    names = listed.get("names") if isinstance(listed, dict) else None
    known = set(names) if isinstance(names, list) else set()
    if all(isinstance(name, str) and name in known for name in modules):
        return None
    return "module_not_listed"


def _login_tool_names(record: Any) -> set[Any]:
    rows = _login(record).get("tools")
    rows = rows if isinstance(rows, list) else []
    return {row.get("name") for row in rows if isinstance(row, dict)}


def compiler_refusal(
    compilers: dict[str, Any], record: Any, modules: list[Any] | None = None
) -> str | None:
    """``compiler_not_listed`` when a named compiler cannot be there.

    The login survey lists the tools on the bare PATH (``login.tools[].name``).
    A build that loads no module must name compilers from that list. A build
    that loads modules may name any compiler of the gate's closed list: a
    module may provide it, the survey cannot see inside modules, and the job
    stops at its first stage when the compiler is not found."""
    named = [name for name in compilers.values() if name != ""]
    if not all(isinstance(name, str) for name in named):
        return "compiler_not_listed"
    if modules or set(named) <= _login_tool_names(record):
        return None
    return "compiler_not_listed"


def build_refusal(target: BuildTarget) -> str | None:
    """The first refusal of 5.3 that applies to *target*, else None."""
    part = build_partition(target.profile, target.resources["partition"])
    offer = build_offer(target.profile) or {}
    build = target.build
    modules, compilers = build.get("modules"), build.get("compilers")
    if not isinstance(modules, list) or not isinstance(compilers, dict):
        return "bad_build"
    return (
        resource_refusal(target.resources, part)
        or isolation_refusal(
            offer,
            target.record,
            target.resources["partition"],
            surveyable=target.surveyable,
        )
        or module_refusal(modules, target.record)
        or compiler_refusal(compilers, target.record, modules)
    )


def check_build(target: BuildTarget) -> None:
    """:class:`BuildRefused` for the first refusal of *target*."""
    reason = build_refusal(target)
    if reason is not None:
        raise BuildRefused(reason)


# ── the record ───────────────────────────────────────────────────────────────


def record_digest_hex(record: Any) -> str:
    """The record's digest as the 64 hex the build message signs
    (``site_checkup.record_digest`` writes ``sha256:<hex>``)."""
    digest = record.get("digest") if isinstance(record, dict) else None
    text = digest if isinstance(digest, str) else ""
    return text.removeprefix("sha256:")


def site_record() -> dict[str, Any]:
    """This site's capability record. ``record_unavailable`` when the store
    cannot be read; ``isolation_not_measured`` when the site has no record
    (nothing was measured)."""
    from umrs.server.site_capability_store import get_site_capability_store

    try:
        store = get_site_capability_store()
        record = store.get() if store is not None else None
    except Exception as exc:  # the driver's own error: refused by name
        raise BuildRefused("record_unavailable") from exc
    if not isinstance(record, dict):
        raise BuildRefused("isolation_not_measured")
    return record


# ── the plan ─────────────────────────────────────────────────────────────────

#: What a build plan signs beside ``expires_at``.
PLAN_FIELDS = (
    "kind",
    "project_id",
    "user_id",
    "site",
    "login",
    "account",
    "workflow_name",
    "version",
    "source_sha256",
    "build",
    "resources",
    "record_digest",
    "site_profile_sha256",
)


def plan_fields(target: BuildTarget) -> dict[str, Any]:
    """The values a build plan signs (:data:`PLAN_FIELDS`)."""
    return {
        "kind": "build",
        "project_id": target.project,
        "user_id": target.principal,
        "site": target.site,
        "login": target.login,
        "account": target.account,
        "workflow_name": target.workflow,
        "version": target.version,
        "source_sha256": target.source_sha256,
        "build": target.build,
        "resources": target.resources,
        "record_digest": record_digest_hex(target.record),
        "site_profile_sha256": target.profile_sha256,
    }


def sign_build_plan(
    fields: dict[str, Any], *, now: float | None = None
) -> tuple[dict[str, Any], str, str]:
    """``(signed, digest, plan_id)`` for *fields* plus a fresh ``expires_at``."""
    from umrs.workflow_plans import expires_at_iso, plan_digest, plan_id_for

    issued = time.time() if now is None else now
    signed = {**{name: fields[name] for name in PLAN_FIELDS}}
    signed["expires_at"] = expires_at_iso(issued)
    digest = plan_digest(signed, BUILD_PLAN_KEY_LABEL)
    return signed, digest, plan_id_for(digest)


def verify_build_plan(signed: Any, digest: Any) -> bool:
    """Whether *digest* is this server's signature over *signed* as a build
    plan (never as a workflow or job plan)."""
    from umrs.workflow_plans import verify_plan

    if not isinstance(signed, dict) or signed.get("kind") != "build":
        return False
    return verify_plan(signed, digest, BUILD_PLAN_KEY_LABEL)


def stale_fields(signed: dict[str, Any], fresh: dict[str, Any]) -> list[str]:
    """The :data:`PLAN_FIELDS` whose value resolves differently now."""
    return [name for name in PLAN_FIELDS if signed.get(name) != fresh.get(name)]


# ── the build message ────────────────────────────────────────────────────────


def output_bucket() -> str:
    """The bucket a build's log and artefact go to: the run default (a run
    that names no ``bucket`` param). A build request cannot name another."""
    from umrs.server.intent_proposal import _buckets

    return _buckets({})[1]


def _manifest(source_path: str) -> dict[str, Any]:
    """``{"files": [...]}`` of the registered tree, as an intent lists them
    (``workflow_export._walk_source``), without entrypoints."""
    from umrs.server.intent_proposal import src_manifest

    try:
        files = src_manifest(source_path, {})["files"]
    except (IntentInvalid, OSError) as exc:
        raise BuildRefused("bad_build") from exc
    return {"files": files}


def _max_run(seconds: Any, profile: dict[str, Any]) -> int:
    queue = int(profile["slurm"]["queue_seconds"])
    total = (seconds if _is_count(seconds) else 0) + queue
    return max(_MIN_TIME, min(_RUN_MAX_SECONDS, total))


def build_body(
    target: BuildTarget,
    plan_digest: str,
    *,
    now: int | None = None,
    nonce: str | None = None,
) -> dict[str, Any]:
    """The build message for *target*, committed from the plan *plan_digest*.
    *now* and *nonce* are fresh unless given (commit gives the signed
    message's own, and gets the one message the server would have issued)."""
    issued = int(time.time() if now is None else now)
    nonce = secrets.token_hex(16) if nonce is None else nonce
    return {
        "v": 1,
        "type": "build",
        "site": target.site,
        "principal": target.principal,
        "login": target.login,
        "account": target.account,
        "project": target.project,
        "workflow": target.workflow,
        "version": target.version,
        "source_sha256": target.source_sha256,
        "run_id": issued_run_id(target.principal, nonce, issued),
        "output_bucket": output_bucket(),
        "site_profile_sha256": target.profile_sha256,
        "record_digest": record_digest_hex(target.record),
        "plan_digest": plan_digest,
        "src_manifest": _manifest(target.source_path),
        "resources": target.resources,
        "build": target.build,
        "nonce": nonce,
        "issued": issued,
        "expires": issued + BUILD_WINDOW,
        "max_run_seconds": _max_run(target.resources["time"], target.profile),
    }


def encode_build(body: dict[str, Any]) -> tuple[bytes, str]:
    """``(payload bytes, build_id)``; ``bad_build`` for what the gate's
    ``validate_build`` refuses. The gate's own text is not passed on: it
    can quote a value."""
    gate = _gate()
    try:
        payload = gate.canonical_bytes(body)
        gate.validate_build(gate.parse_strict(payload))
    except (ValueError, TypeError, gate.GateError) as exc:
        raise BuildRefused("bad_build") from exc
    if len(payload) > INTENT_MAX_BYTES:
        raise BuildRefused("bad_build")
    return payload, gate.intent_id(payload)


def check_plannable(target: BuildTarget) -> None:
    """A build that cannot run gets no plan: the refusals, then the whole
    message checked by the gate's schema with a placeholder plan digest."""
    check_build(target)
    encode_build(build_body(target, _NO_PLAN))


def summary(body: dict[str, Any]) -> dict[str, Any]:
    """Advisory (r4 reads the message itself): what a person reads first."""
    return {
        "run_id": body["run_id"],
        "site": body["site"],
        "login": body["login"],
        "account": body["account"],
        "workflow": body["workflow"],
        "version": body["version"],
        "system": body["build"]["system"],
        "modules": list(body["build"]["modules"]),
        "partition": body["resources"]["partition"],
        "cpus": body["resources"]["cpus"],
        "time": body["resources"]["time"],
        "files": len(body["src_manifest"]["files"]),
        "expires": body["expires"],
    }


def proposal_answer(body: dict[str, Any], entry: dict[str, Any]) -> dict[str, Any]:
    """The proposal route's answer; *entry* is the version's catalog row."""
    payload, build_id = encode_build(body)
    return {
        "build_b64": base64.b64encode(payload).decode("ascii"),
        "build_id": build_id,
        "site_profile_sha256": body["site_profile_sha256"],
        "summary": summary(body),
        "registered_by": str(entry.get("user_id") or ""),
        "registered_at": str(entry.get("registered_at") or ""),
    }


# ── the signed message at commit ─────────────────────────────────────────────


@dataclass(frozen=True)
class SignedBuild:
    """A decoded build message: its exact bytes, its body and the signature
    text (shape-checked only: the gate verifies it)."""

    payload: bytes
    body: dict[str, Any]
    signature: str

    @property
    def build_id(self) -> str:
        return hashlib.sha256(self.payload).hexdigest()

    @property
    def b64(self) -> str:
        return base64.b64encode(self.payload).decode("ascii")


def decode_signed_build(build_b64: Any, signature: Any) -> SignedBuild:
    """Decode and shape-check a signed build: base64, the size cap, one
    armored signature block, canonical bytes and ``validate_build``."""
    gate = _gate()
    try:
        payload = _decode_b64(build_b64)
        text = _check_signature_text(signature)
    except IntentInvalid as exc:
        raise BuildRefused("bad_envelope") from exc
    if len(payload) > INTENT_MAX_BYTES:
        raise BuildRefused("bad_envelope")
    try:
        body = gate.validate_build(gate.parse_strict(payload))
    except (ValueError, gate.GateError) as exc:
        raise BuildRefused("bad_build") from exc
    return SignedBuild(payload, body, text)


def differing_fields(
    signed: SignedBuild, target: BuildTarget, plan_digest: str
) -> list[str]:
    """The top-level keys of the signed message that are not the server's
    own fresh resolution (empty: the payload is exactly the message the
    server composes for this plan with the payload's ``nonce`` and
    ``issued``). ``run_id`` is among them unless the server issued it."""
    body = signed.body
    expected = build_body(target, plan_digest, now=body["issued"], nonce=body["nonce"])
    differing = [key for key in expected if body.get(key) != expected[key]]
    if not differing and _gate().canonical_bytes(expected) != signed.payload:
        differing = ["payload"]
    return differing


def check_not_expired(signed: SignedBuild, *, now: float | None = None) -> None:
    current = time.time() if now is None else now
    if current > int(signed.body["expires"]):
        raise BuildRefused("expired")


__all__ = [
    "BUILD_PLAN_KEY_LABEL",
    "PLAN_FIELDS",
    "REFUSALS",
    "BuildRefused",
    "BuildTarget",
    "SignedBuild",
    "build_body",
    "build_offer",
    "build_partition",
    "build_refusal",
    "check_build",
    "check_not_expired",
    "check_plannable",
    "compiler_refusal",
    "complete_build",
    "complete_resources",
    "decode_signed_build",
    "differing_fields",
    "encode_build",
    "isolation_refusal",
    "module_refusal",
    "plan_fields",
    "proposal_answer",
    "record_digest_hex",
    "resource_refusal",
    "sign_build_plan",
    "site_record",
    "site_surveys_compute",
    "stale_fields",
    "summary",
    "verify_build_plan",
]
