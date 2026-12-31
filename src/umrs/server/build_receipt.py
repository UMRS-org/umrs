"""The receipt of a native build (ADR-141 slice 4; contract 1.4).

A build's receipt keeps three classes of statement apart, each under its own
key, so that a reader can never take one for another:

- ``signed``: what the person signed, copied from the build message;
- ``recorded_by_umrs``: what this server did or received itself (the job, the
  outputs it hashed over the bytes that arrived, the site's capability
  record), and inside it ``gate_reported``: what the person's gate answered;
- ``reported_by_job``: the job's own report. The job runs the build's code
  under the person's account, so nothing in it was observed by UMRS.

:func:`checked_build_report` never copies a value of the job's report. It
builds each one again from a closed set, a bounded integer or a short
pattern; what does not fit is left out and counted in ``rejected``. A host
name, a path or an environment value fits none of them.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable
from typing import Any

from umrs_protocol import hpc_gate

RECEIPT_VERSION = 1
JOB_LABEL = "reported by the job; UMRS did not observe it"
GATE_LABEL = "answered by your gate, not checked by UMRS"
ARTEFACT_NOTE = (
    "this file came out of the job; UMRS did not check that it was built "
    "from the source above"
)
ISOLATION = hpc_gate.BUILD_ISOLATION
OUTCOMES = ("built", "failed")
STAGES = ("modules", "configure", "build", "install", "package", "done")
TIMED_STAGES = ("configure", "build", "install", "package")
#: Fixed lines the gate's build script ends with when it could not start
#: (``_step_fatal``), by the closed word the receipt and the error text use.
FATALS = {
    "no_isolated_namespace": "no isolated build namespace could be made",
    "source_not_signed": "the staged source is not the signed source",
    "no_build_directories": "the build directories could not be made",
    "no_report": "the build report could not be written",
    "wrong_login": "this job does not run as the signed login",
}
MAX_REPORT_BYTES = 64 * 1024
MAX_MODULES = 64
_MAX_SECONDS = 10_000_000
_MAX_COUNT = 1_000_000
_VERSION = re.compile(r"[0-9A-Za-z.+_-]{0,40}")
_CPU_MODEL = re.compile(r"[A-Za-z0-9 ()@.+_-]{0,80}")
_ARCH = re.compile(r"[A-Za-z0-9_]{0,16}")
_HEX64 = re.compile(r"[0-9a-f]{64}")
_ELAPSED = re.compile(r"(?:[0-9]{1,4}-)?[0-9]{1,3}:[0-9]{2}:[0-9]{2}")
_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z")
_JOB_ID = re.compile(r"[0-9]{1,18}")
_SIGNED_KEYS = (
    "plan_digest",
    "source_sha256",
    "record_digest",
    "site_profile_sha256",
    "site",
    "account",
    "resources",
    "build",
)


class BuildReportInvalid(ValueError):
    """The job's report is not a build report at all (fixed text)."""


class _Tally:
    """How many values of the report were left out."""

    def __init__(self) -> None:
        self.rejected = 0

    def drop(self, count: int = 1) -> None:
        self.rejected += max(0, count)


def _obj(value: Any, tally: _Tally) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    tally.drop()
    return {}


def _word(value: Any, allowed: Iterable[str], tally: _Tally) -> str:
    if isinstance(value, str) and value in tuple(allowed):
        return value
    tally.drop()
    return ""


def _text(value: Any, pattern: re.Pattern[str], tally: _Tally) -> str:
    if isinstance(value, str) and pattern.fullmatch(value):
        return value
    tally.drop()
    return ""


def _int(value: Any, high: int, tally: _Tally) -> int:
    if isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= high:
        return value
    tally.drop()
    return 0


def _module(value: Any, allowed: frozenset[str] | None) -> bool:
    if not isinstance(value, str) or len(value) > 120:
        return False
    if not hpc_gate.BUILD_MODULE_RE.fullmatch(value):
        return False
    return allowed is None or value in allowed


def _modules(value: Any, allowed: frozenset[str] | None, tally: _Tally) -> list[str]:
    rows = value if isinstance(value, list) else []
    tally.drop(0 if isinstance(value, list) else 1)
    kept = [row for row in rows if _module(row, allowed)][:MAX_MODULES]
    tally.drop(len(rows) - len(kept))
    return kept


def _compiler(value: Any, tally: _Tally) -> dict[str, str]:
    row = _obj(value, tally)
    return {
        "name": _word(row.get("name"), ("", *hpc_gate.BUILD_COMPILERS), tally),
        "version": _text(row.get("version"), _VERSION, tally),
    }


def _compilers(value: Any, tally: _Tally) -> dict[str, dict[str, str]]:
    rows = _obj(value, tally)
    return {key: _compiler(rows.get(key), tally) for key in ("c", "cxx", "fortran")}


def _cpu(value: Any, tally: _Tally) -> dict[str, Any]:
    row = _obj(value, tally)
    return {
        "arch": _text(row.get("arch"), _ARCH, tally),
        "model": _text(row.get("model"), _CPU_MODEL, tally),
        "cores": _int(row.get("cores"), 1 << 20, tally),
    }


def _decoded(raw: Any) -> dict[str, Any]:
    if isinstance(raw, (bytes, bytearray, str)):
        if len(raw) > MAX_REPORT_BYTES:
            raise BuildReportInvalid("the job's report is too large")
        try:
            raw = json.loads(raw)
        except (ValueError, RecursionError):
            raise BuildReportInvalid("the job's report is not JSON") from None
    if not isinstance(raw, dict) or raw.get("type") != "build-report":
        raise BuildReportInvalid("the job's report is not a build report")
    return raw


def checked_build_report(
    raw: Any, allowed_modules: Iterable[str] | None = None
) -> dict[str, Any]:
    """The job's report built again from checked values only.

    *raw* is the bytes of ``reply/output.json`` (or the object). Every key of
    the answer is always there. A value that is not of its closed set, range
    or pattern is replaced by ``""``, ``0`` or left out of its list, and
    counted in ``rejected``; unknown keys are not read. Module names are
    kept only when *allowed_modules* (the signed modules and the names of
    the site's record) holds them. ``dropped`` is the job's own count.
    Raises :class:`BuildReportInvalid`, whose text is fixed, when *raw* is
    not a build report."""
    data = _decoded(raw)
    tally = _Tally()
    allowed = None if allowed_modules is None else frozenset(allowed_modules)
    seconds, tools = _obj(data.get("seconds"), tally), _obj(data.get("tools"), tally)
    report = {
        "v": 1,
        "type": "build-report",
        "isolation": _word(data.get("isolation"), ISOLATION, tally),
        "node": _int(data.get("node"), 999_999, tally),
        "outcome": _word(data.get("outcome"), OUTCOMES, tally),
        "stage": _word(data.get("stage"), STAGES, tally),
        "exit_status": _int(data.get("exit_status"), 255, tally),
        "seconds": {s: _int(seconds.get(s), _MAX_SECONDS, tally) for s in TIMED_STAGES},
        "modules_loaded": _modules(data.get("modules_loaded"), allowed, tally),
        "compilers": _compilers(data.get("compilers"), tally),
        "tools": {t: _text(tools.get(t), _VERSION, tally) for t in ("cmake", "make")},
        "cpu": _cpu(data.get("cpu"), tally),
        "module_init_sha256": _text(data.get("module_init_sha256"), _HEX64, tally),
        "dropped": _int(data.get("dropped"), _MAX_COUNT, tally),
    }
    return {**report, "rejected": tally.rejected}


def report_built(report: dict[str, Any] | None) -> bool:
    """Whether a checked report says every stage ran to its end."""
    if not report:
        return False
    facts = (report["outcome"], report["stage"], report["exit_status"])
    return facts == ("built", "done", 0)


def fatal_word(tail: Any) -> str:
    """The closed word of a fixed gate line found in a log tail, else ''.
    Only the word leaves this function, never the tail."""
    text = tail if isinstance(tail, str) else ""
    for word, line in FATALS.items():
        if f"FATAL: {line}" in text:
            return word
    return ""


# ── the three classes ────────────────────────────────────────────────────────


def signed_part(body: dict[str, Any], build_id: str) -> dict[str, Any]:
    """What the person signed (*body* passed the gate's ``validate_build``)."""
    listed = hpc_gate.build_src_list(body)
    part = {key: body[key] for key in _SIGNED_KEYS}
    return {
        "build_id": build_id,
        **part,
        "src_manifest_sha256": hashlib.sha256(listed).hexdigest(),
    }


def _gate_part(
    slurm_job_id: str, state: str, usage: dict[str, Any], gate_sha256: str
) -> dict[str, Any]:
    tally = _Tally()
    cpus = usage.get("alloc_cpus")
    cpus = int(cpus) if isinstance(cpus, str) and cpus.isdigit() else cpus
    return {
        "label": GATE_LABEL,
        "slurm_job_id": _text(slurm_job_id, _JOB_ID, tally),
        "state": _word(state, sorted(_states()), tally),
        "elapsed": _text(usage.get("elapsed"), _ELAPSED, tally),
        "alloc_cpus": _int(cpus, 1 << 20, tally),
        "gate_sha256": _text(gate_sha256, _HEX64, tally),
    }


def _states() -> frozenset[str]:
    from umrs.shared.slurm_accounting import TERMINAL_STATES

    return frozenset(TERMINAL_STATES)


def _isolation_facts(entry: Any) -> dict[str, Any]:
    """The partition's measured isolation facts and their date."""
    entry = entry if isinstance(entry, dict) else {}
    facts = entry.get("facts") if isinstance(entry.get("facts"), dict) else {}
    measured = (
        facts.get("isolation") if isinstance(facts.get("isolation"), dict) else {}
    )
    tally = _Tally()
    return {
        "measured_at": _text(entry.get("measured_at"), _DATE, tally),
        **{tool: measured.get(tool) is True for tool in ISOLATION},
    }


def record_part(record: Any, body: dict[str, Any]) -> dict[str, Any] | None:
    """What the site's capability record says about this build, read when
    the job ended; None when the server holds no record. ``current`` tells
    whether it is still the record the message was checked against."""
    if not isinstance(record, dict):
        return None
    login = record.get("login") if isinstance(record.get("login"), dict) else {}
    modules = login.get("modules") if isinstance(login.get("modules"), dict) else {}
    names = modules.get("names") if isinstance(modules.get("names"), list) else []
    compute = record.get("compute") if isinstance(record.get("compute"), dict) else {}
    digest = str(record.get("digest") or "").removeprefix("sha256:")
    return {
        "measured_at": _text(record.get("measured_at"), _DATE, _Tally()),
        "current": digest == body["record_digest"],
        "modules": [
            {"name": m, "listed": m in names} for m in body["build"]["modules"]
        ],
        "isolation": _isolation_facts(compute.get(body["resources"]["partition"])),
    }


def record_modules(record: Any) -> list[str]:
    """The module names of the site's record ([] without one)."""
    part = record.get("login") if isinstance(record, dict) else None
    modules = part.get("modules") if isinstance(part, dict) else None
    names = modules.get("names") if isinstance(modules, dict) else None
    return [n for n in names if isinstance(n, str)] if isinstance(names, list) else []


def _note(state: str, report: dict[str, Any] | None, fatal: str) -> str:
    if report is not None:
        return ""
    why = f" ({fatal})" if fatal in FATALS else ""
    return (
        f"the job ended {state}{why}: it left no report and no outputs, so "
        "nothing below is reported by the job"
    )


def _outcome(report: dict[str, Any] | None) -> str:
    if report is None:
        return "no_report"
    return "built" if report_built(report) else "failed"


def compose_receipt(
    body: dict[str, Any],
    build_id: str,
    *,
    job_id: str,
    slurm_job_id: str,
    state: str,
    report: dict[str, Any] | None = None,
    outputs: Iterable[dict[str, Any]] = (),
    usage: dict[str, Any] | None = None,
    gate_sha256: str = "",
    record: Any = None,
    fatal: str = "",
) -> dict[str, Any]:
    """The build's receipt (module docstring). *report* is a
    :func:`checked_build_report` answer, or None for a job that did not end
    COMPLETED or whose report could not be read: such a receipt has no
    ``reported_by_job`` and no outputs, and ``note`` says so."""
    gate = _gate_part(slurm_job_id, state, usage or {}, gate_sha256)
    kept = [
        {"key": str(o["key"]), "sha256": str(o["sha256"]), "size": int(o["size"])}
        for o in (outputs if report is not None else ())
    ]
    job_part = None if report is None else {"label": JOB_LABEL, **report}
    return {
        "v": RECEIPT_VERSION,
        "outcome": _outcome(report),
        "note": _note(gate["state"], report, fatal),
        "artefact_note": ARTEFACT_NOTE,
        "signed": signed_part(body, build_id),
        "recorded_by_umrs": {
            "job_id": job_id,
            "run_id": body["run_id"],
            "outputs": kept,
            "record": record_part(record, body),
            "gate_reported": {**gate, "fatal": fatal if fatal in FATALS else ""},
        },
        "reported_by_job": job_part,
    }


__all__ = [
    "ARTEFACT_NOTE",
    "FATALS",
    "GATE_LABEL",
    "JOB_LABEL",
    "BuildReportInvalid",
    "checked_build_report",
    "compose_receipt",
    "fatal_word",
    "record_modules",
    "record_part",
    "report_built",
    "signed_part",
]
