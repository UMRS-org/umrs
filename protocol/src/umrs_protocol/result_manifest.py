"""One result manifest: what a run produced, as references to native files.

The manifest describes the results of one run (a workflow run today). It
names objects where they already are. It never copies a file, never carries
file content, and never carries a credential or a presigned URL.

The server derives it on every read from what it already stores. ``status``
comes from the run and its durable job, not from the files. A value UMRS does
not know is ``None``; it is never guessed. ``warnings`` says which part could
not be read, and why.

Not the same as ``provenance.ExecutionManifest``, which records the software
environment of one job attempt.

Wire rules: ``schema_version`` goes up only for an incompatible change. New
fields may appear at any time, so ``from_dict`` ignores names it does not know.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields
from typing import Any, TypeVar

__all__ = [
    "CHECKSUM_STATES",
    "KIND_WORKFLOW_RUN",
    "ROLE_FINAL",
    "ROLE_STEP_OUTPUT",
    "SCHEMA_VERSION",
    "STORAGE_OBJECT_STORE",
    "STORAGE_RUN_RECORD",
    "Checksum",
    "InputReference",
    "ManifestWarning",
    "ModelIdentity",
    "OutputEntry",
    "ResultManifest",
    "SourceIdentity",
    "StepOutcome",
]

SCHEMA_VERSION = 1

KIND_WORKFLOW_RUN = "workflow_run"

#: ``OutputEntry.role``: an output of the last step of a run that succeeded.
ROLE_FINAL = "final"
#: ``OutputEntry.role``: any other output of a step.
ROLE_STEP_OUTPUT = "step_output"

#: ``OutputEntry.storage``: the object is in the named bucket.
STORAGE_OBJECT_STORE = "object_store"
#: ``OutputEntry.storage``: the run had no bucket; UMRS holds the bytes in the
#: run's own record, so ``bucket`` is a label and not a real bucket.
STORAGE_RUN_RECORD = "run_record"

#: ``Checksum.state``: ``verified`` (the server hashed the stored bytes),
#: ``pending`` (a hash is recorded, the stored object was not proven to match
#: it), ``mismatch`` (the stored object does not match it).
CHECKSUM_STATES = frozenset({"pending", "verified", "mismatch"})

_T = TypeVar("_T")

# The durable attempt record is already a JSON object. Keep its known envelope
# bounded at this client-facing boundary; nested records retain their own
# compatibility rules.
_EXECUTION_MANIFEST_KEYS = frozenset(
    {
        "pipeline_name",
        "pipeline_version",
        "trigger",
        "tags",
        "created_at",
        "trace_ids",
        "provenance",
        "model_pins",
        "environment",
        "code_versions",
    }
)


def _known(cls: type[_T], value: Mapping[str, Any]) -> _T:
    """``cls`` from the keys it knows; a newer server may send more."""
    names = {f.name for f in fields(cls)}  # type: ignore[arg-type]
    return cls(**{k: v for k, v in value.items() if k in names})


def _each(cls: type[_T], values: Any) -> list[_T]:
    return [_known(cls, value) for value in values or []]


def _execution_manifest(value: Any) -> dict[str, Any] | None:
    """The known durable execution-manifest record, or no record."""
    if not isinstance(value, Mapping):
        return None
    return {key: item for key, item in value.items() if key in _EXECUTION_MANIFEST_KEYS}


@dataclass(frozen=True)
class SourceIdentity:
    """The code that ran: the workflow's name, version and file digest."""

    name: str | None = None
    version: str | None = None
    sha256: str | None = None


@dataclass(frozen=True)
class ModelIdentity:
    """A model the run used."""

    id: str
    version: str | None = None


@dataclass(frozen=True)
class StepOutcome:
    """How one step ended, or where it is now."""

    name: str
    status: str | None = None
    error: str | None = None
    #: The container image the step ran in; None when it ran in none or UMRS
    #: did not record it.
    image: str | None = None
    #: ``ModelIdentity.id`` of the model the step was given; None when it was
    #: given none or UMRS did not record it (then ``warnings`` says so).
    model: str | None = None


@dataclass(frozen=True)
class InputReference:
    """An object, or a prefix of objects, that the run was given."""

    bucket: str
    #: The object; None when a whole prefix or bucket was given.
    key: str | None = None
    prefix: str | None = None
    #: The run parameter that named it.
    parameter: str | None = None
    #: The step that declared it.
    step: str | None = None
    version: str | None = None
    etag: str | None = None
    size_bytes: int | None = None


@dataclass(frozen=True)
class Checksum:
    """A recorded hash and whether the stored object was checked against it."""

    value: str
    state: str
    algorithm: str = "sha256"


@dataclass(frozen=True)
class OutputEntry:
    """One result object in its native place."""

    bucket: str
    key: str
    step: str | None = None
    role: str = ROLE_STEP_OUTPUT
    #: True when the step that wrote it did not succeed (failed, still
    #: running); None when UMRS does not know how the step ended.
    partial: bool | None = None
    storage: str | None = None
    version: str | None = None
    etag: str | None = None
    size_bytes: int | None = None
    media_type: str | None = None
    checksum: Checksum | None = None

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> OutputEntry:
        checksum = value.get("checksum")
        return _known(cls, {**value, "checksum": _known(Checksum, checksum) if checksum else None})


@dataclass(frozen=True)
class ManifestWarning:
    """A part of the manifest that is incomplete, and why."""

    section: str
    reason: str


@dataclass(frozen=True)
class ResultManifest:
    """The results of one run.

    ``outputs`` is one page: ``outputs_total`` counts them all, and
    ``next_cursor`` (None on the last page) reads the next page. ``truncated``
    names any other list that was cut.
    """

    execution_id: str
    status: str
    schema_version: int = SCHEMA_VERSION
    kind: str = KIND_WORKFLOW_RUN
    #: True until the run succeeded: the outputs may not be all of them.
    partial: bool = True
    project_id: str | None = None
    job_id: str | None = None
    attempt_id: str | None = None
    attempt_no: int | None = None
    started_at: str | None = None
    finished_at: str | None = None
    error: str | None = None
    execution_manifest: dict[str, Any] | None = None
    source: SourceIdentity = field(default_factory=SourceIdentity)
    models: list[ModelIdentity] = field(default_factory=list)
    steps: list[StepOutcome] = field(default_factory=list)
    inputs: list[InputReference] = field(default_factory=list)
    outputs: list[OutputEntry] = field(default_factory=list)
    outputs_total: int = 0
    next_cursor: str | None = None
    truncated: list[str] = field(default_factory=list)
    warnings: list[ManifestWarning] = field(default_factory=list)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "execution_manifest", _execution_manifest(self.execution_manifest)
        )

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON-serializable wire form."""
        return asdict(self)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ResultManifest:
        """Build a manifest from its wire form; unknown names are ignored."""
        return _known(
            cls,
            {
                **value,
                "source": _known(SourceIdentity, value.get("source") or {}),
                "models": _each(ModelIdentity, value.get("models")),
                "steps": _each(StepOutcome, value.get("steps")),
                "inputs": _each(InputReference, value.get("inputs")),
                "outputs": [OutputEntry.from_dict(o) for o in value.get("outputs") or []],
                "warnings": _each(ManifestWarning, value.get("warnings")),
            },
        )
