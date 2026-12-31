"""A toolchain sweep: several native builds planned as one (ADR-141 D-6).

A sweep is 2 to 16 ordinary builds of one registered workflow version that
differ only in their toolchain (``modules``, ``compilers``, ``flags``,
``defines``). The gate knows nothing of a sweep: each member is a build plan,
a build message and a signature of its own (:mod:`umrs.server.build_proposal`
decides every one of them; this module adds no rule about a build).

What a sweep adds:

- the rules of its variants (how many, their labels, no two alike);
- one bound for the whole set (ADR-105 D-4): builds, cpus of each, seconds of
  each, and their product in cpu seconds;
- a server signature over the set of member plans, made with its own key, so
  a sweep never verifies as a build plan or a workflow plan and a build plan
  never verifies as a sweep;
- one table of results, read from each member's stored build receipt. The
  receipt's three classes stay apart under the receipt's own keys. No variant
  is called fastest: build seconds are not run speed (:data:`TABLE_NOTE`).

Every refusal is a fixed sentence. It names a variant by its index only,
never by its label or by a value of it.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any

from . import build_proposal as bp

#: A sweep is signed with its own key (``workflow_plans.server_key``).
SWEEP_KEY_LABEL = b"umrs-build-sweep-v1"
SWEEP_KIND = "build_sweep"
SWEEP_ID_PREFIX = "bsw-"
MIN_VARIANTS = 2
MAX_VARIANTS = 16
#: The keys of the base build a variant may replace, each as a whole.
VARIANT_KEYS = ("modules", "compilers", "flags", "defines")
#: What a sweep signs beside ``expires_at``.
SWEEP_FIELDS = (
    "kind",
    "sweep_id",
    "project_id",
    "user_id",
    "workflow_name",
    "version",
    "members",
    "bound",
)
BOUND_KEYS = ("builds", "cpus", "seconds_each", "cpu_seconds_total")
TABLE_NOTE = (
    "build seconds are the job's own report of how long each build stage took; "
    "they are not the speed of the built code, and no variant is ranked here"
)
#: The stored output of a build that is its artefact.
ARTEFACT_SUFFIX = "/artefact.tar"
_LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]{0,31}")

#: The refusals of a sweep itself. Each is answered under the build reason
#: ``bad_build``.
SWEEP_REFUSALS: dict[str, str] = {
    "variant_count": "a sweep takes 2 to 16 variants; nothing was planned",
    "variant_label": (
        "a variant's label must be 1 to 32 letters, digits, '.', '_', '+' or "
        "'-', starting with a letter or a digit; nothing was planned"
    ),
    "duplicate_label": "two variants carry the same label; nothing was planned",
    "duplicate_build": "two variants resolve to the same build; nothing was planned",
}


def refusal_text(reason: str, index: int | None = None, word: str = "") -> str:
    """``<reason>: <fixed sentence>`` and, for one variant, its index. *word*
    picks a sentence of :data:`SWEEP_REFUSALS`; without one the sentence is
    the build's own (``build_proposal.REFUSALS``)."""
    sentence = SWEEP_REFUSALS[word] if word else bp.REFUSALS[reason]
    where = "" if index is None else f" (variant {index})"
    return f"{reason}: {sentence}{where}"


class SweepRefused(ValueError):
    """A sweep refused by a rule of its own; ``reason`` is ``bad_build``."""

    reason = "bad_build"

    def __init__(self, word: str, index: int | None = None) -> None:
        super().__init__(refusal_text(self.reason, index, word))
        self.word = word
        self.index = index


# ── the variants ─────────────────────────────────────────────────────────────


def _bad_label(variants: list[dict[str, Any]]) -> int | None:
    """The index of the first variant whose label is not one."""
    for index, variant in enumerate(variants):
        label = variant.get("label")
        if not isinstance(label, str) or not _LABEL.fullmatch(label):
            return index
    return None


def repeated_index(values: list[Any]) -> int | None:
    """The index of the first value that an earlier one equals."""
    for index, value in enumerate(values):
        if value in values[:index]:
            return index
    return None


def check_variants(variants: list[dict[str, Any]]) -> None:
    """:class:`SweepRefused` unless *variants* are 2 to 16 with a valid label
    each, no label twice."""
    if not MIN_VARIANTS <= len(variants) <= MAX_VARIANTS:
        raise SweepRefused("variant_count")
    bad = _bad_label(variants)
    if bad is not None:
        raise SweepRefused("variant_label", bad)
    twice = repeated_index([variant["label"] for variant in variants])
    if twice is not None:
        raise SweepRefused("duplicate_label", twice)


def variant_build(base: dict[str, Any], variant: dict[str, Any]) -> dict[str, Any]:
    """*base* with the toolchain keys *variant* names, each replaced whole.
    Everything else of the build is the base's."""
    named = {key: variant[key] for key in VARIANT_KEYS if variant.get(key) is not None}
    return {**base, **named}


def check_distinct(digests: list[str]) -> None:
    """:class:`SweepRefused` when two member plans are one plan. Members are
    signed at one time, so two variants that resolve to the same build have
    the same plan digest."""
    twice = repeated_index(digests)
    if twice is not None:
        raise SweepRefused("duplicate_build", twice)


# ── the bound and the signature ──────────────────────────────────────────────


def sweep_bound(resources: dict[str, Any], builds: int) -> dict[str, int]:
    """The one bound of the set: every member asks for the same resources."""
    cpus, seconds = int(resources["cpus"]), int(resources["time"])
    return {
        "builds": builds,
        "cpus": cpus,
        "seconds_each": seconds,
        "cpu_seconds_total": builds * cpus * seconds,
    }


def sweep_id_for(digests: list[str]) -> str:
    """The sweep's id: a hash of its member plan digests, sorted."""
    joined = "\n".join(sorted(digests)).encode("ascii")
    return SWEEP_ID_PREFIX + hashlib.sha256(joined).hexdigest()[:24]


def sweep_fields(
    target: bp.BuildTarget, labels: list[str], digests: list[str]
) -> dict[str, Any]:
    """The values a sweep signs (:data:`SWEEP_FIELDS`); *target* is any
    member (who, which version and the resources are the same for all)."""
    members = [{"label": a, "digest": b} for a, b in zip(labels, digests, strict=True)]
    return {
        "kind": SWEEP_KIND,
        "sweep_id": sweep_id_for(digests),
        "project_id": target.project,
        "user_id": target.principal,
        "workflow_name": target.workflow,
        "version": target.version,
        "members": members,
        "bound": sweep_bound(target.resources, len(digests)),
    }


def sign_sweep(fields: dict[str, Any], expires_at: str) -> tuple[dict[str, Any], str]:
    """``(sweep_signed, sweep_digest)``; *expires_at* is the members' own."""
    from umrs.workflow_plans import plan_digest

    signed = {name: fields[name] for name in SWEEP_FIELDS}
    signed["expires_at"] = expires_at
    return signed, plan_digest(signed, SWEEP_KEY_LABEL)


def verify_sweep(signed: Any, digest: Any) -> bool:
    """Whether *digest* is this server's signature over *signed* as a sweep
    (never as a build plan or a workflow plan)."""
    from umrs.workflow_plans import verify_plan

    if not isinstance(signed, dict) or signed.get("kind") != SWEEP_KIND:
        return False
    return verify_plan(signed, digest, SWEEP_KEY_LABEL)


def members_are(signed: dict[str, Any], digests: list[str]) -> bool:
    """Whether *digests* are exactly the member plans of a verified sweep:
    each once, none missing, none added."""
    own = [member["digest"] for member in signed["members"]]
    return len(digests) == len(own) and set(digests) == set(own)


# ── the table ────────────────────────────────────────────────────────────────


def _part(value: Any, key: str) -> dict[str, Any]:
    held = value.get(key) if isinstance(value, dict) else None
    return held if isinstance(held, dict) else {}


def toolchain(build: Any) -> dict[str, Any] | None:
    """The four toolchain keys of a signed build; None without a build."""
    if not isinstance(build, dict):
        return None
    return {key: build.get(key) for key in VARIANT_KEYS}


def _artefact(receipt: dict[str, Any]) -> dict[str, Any]:
    """The hash and size this server took of the artefact's bytes."""
    outputs = _part(receipt, "recorded_by_umrs").get("outputs")
    rows = outputs if isinstance(outputs, list) else []
    held = [row for row in rows if str(row.get("key", "")).endswith(ARTEFACT_SUFFIX)]
    found = held[0] if held else {}
    return {
        "artefact_sha256": found.get("sha256"),
        "artefact_size": found.get("size"),
    }


def _reported(receipt: dict[str, Any]) -> dict[str, Any] | None:
    """The job's own word, under the receipt's label; None without a report."""
    report = receipt.get("reported_by_job")
    if not isinstance(report, dict):
        return None
    return {key: report.get(key) for key in ("label", "compilers", "seconds")}


def table_row(
    member: dict[str, Any],
    status: str | None,
    receipt: dict[str, Any] | None,
    build: Any = None,
) -> dict[str, Any]:
    """One row of the sweep's table. *receipt* is the job's stored build
    receipt (None: the job has none yet, or cannot be read); *build* is the
    signed build of the job's own message, shown while no receipt exists."""
    held = receipt if isinstance(receipt, dict) else None
    signed = _part(held, "signed").get("build") if held else build
    return {
        "label": member["label"],
        "job_id": member["job_id"],
        "status": status,
        "outcome": held.get("outcome") if held else None,
        "signed": toolchain(signed),
        "recorded_by_umrs": _artefact(held) if held else None,
        "reported_by_job": _reported(held) if held else None,
    }


__all__ = [
    "BOUND_KEYS",
    "MAX_VARIANTS",
    "MIN_VARIANTS",
    "SWEEP_FIELDS",
    "SWEEP_KEY_LABEL",
    "SWEEP_REFUSALS",
    "TABLE_NOTE",
    "VARIANT_KEYS",
    "SweepRefused",
    "check_distinct",
    "check_variants",
    "members_are",
    "refusal_text",
    "repeated_index",
    "sign_sweep",
    "sweep_bound",
    "sweep_fields",
    "sweep_id_for",
    "table_row",
    "toolchain",
    "verify_sweep",
]
