"""
ModelScript — the contract of a model that is one Python script.

Stored as JSONB in ``model_catalog_entries.script`` of a ``science`` entry.
Such a model is not served. It runs once inside a workflow step: files in,
the script runs, files out. The block says which script runs, where its input
is and which files it writes. The model files are in the entry's folder: the
path ``storage_ref`` or the bucket folder ``model_ref``. ``file`` is a path
inside that folder::

    script:
      file: run_model.py
      input: {prefix: "inputs/"}
      output: {globs: ["outputs/*.npy"]}
      image: ""                  # "" = the platform step image
      resources: {gpu_count: 0, timeout_seconds: 3600}
      parameters: {type: object} # optional JSON Schema of the run parameters

This module only reads and checks the block. It runs nothing and reads no
file. The step lane decides at run time whether ``image`` is allowed
(ADR-074 D-7).

A block is checked once, when it is written (:meth:`ModelScript.from_dict`).
A stored block is read back without a check (:meth:`ModelScript.from_stored`):
a name lookup reads hundreds of rows.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any

from jsonschema import Draft202012Validator, SchemaError

MAX_PATH_CHARS = 512
MAX_OUTPUT_GLOBS = 32
MAX_IMAGE_CHARS = 512
MAX_GPU_COUNT = 64
MAX_TIMEOUT_SECONDS = 7 * 24 * 3600
#: Checking a schema takes time that grows with its size; keep it small.
MAX_PARAMETERS_BYTES = 16 * 1024

#: The built-in shell step collects files under this folder of its work dir.
OUTPUT_ROOT = "outputs/"
#: The same default as the built-in shell step.
DEFAULT_TIMEOUT_SECONDS = 3600

_FIELDS = ("file", "input", "output", "image", "resources", "parameters")
_IMAGE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/@-]*")
#: Half of a surrogate pair. JSON can carry one; UTF-8 and Postgres cannot.
_SURROGATES = r"\ud800-\udfff"
_UNSAFE_CHARS_RE = re.compile(rf"[\x00-\x1f\x7f\\{_SURROGATES}]")
#: What a Postgres JSONB string cannot hold.
_UNSTORABLE_RE = re.compile(rf"[\x00{_SURROGATES}]")
_GLOB_CHARS_RE = re.compile(r"[*?\[\]]")


def _mapping(
    raw: Any, name: str, *, allowed: Iterable[str], required: Iterable[str] = ()
) -> Mapping[str, Any]:
    """*raw* as an object that holds every required and no unknown key."""
    if not isinstance(raw, Mapping):
        raise ValueError(f"{name} must be an object")  # noqa: TRY004 — routes map ValueError to 400
    unknown = sorted(str(key) for key in set(raw) - set(allowed))
    if unknown:
        raise ValueError(
            f"{name} has unknown key(s): {', '.join(unknown)} "
            f"(allowed: {', '.join(allowed)})"
        )
    missing = [key for key in required if raw.get(key) is None]
    if missing:
        raise ValueError(f"{name} needs: {', '.join(missing)}")
    return raw


def _relative_path(raw: Any, name: str) -> str:
    """A bounded relative path with no ``..`` and no empty part."""
    if not isinstance(raw, str) or not raw:
        raise ValueError(f"{name} must be a non-empty string")
    if len(raw) > MAX_PATH_CHARS:
        raise ValueError(f"{name} is longer than {MAX_PATH_CHARS} characters")
    if _UNSAFE_CHARS_RE.search(raw):
        raise ValueError(
            f"{name} must not hold a backslash, a control character "
            "or half of a surrogate pair"
        )
    if raw.startswith(("/", "~")):
        raise ValueError(f"{name} must be a relative path, not {raw!r}")
    if any(part in ("", ".", "..") for part in raw.removesuffix("/").split("/")):
        raise ValueError(f"{name} must not hold '..', '.' or an empty part: {raw!r}")
    return raw


def _literal_path(raw: Any, name: str) -> str:
    path = _relative_path(raw, name)
    if _GLOB_CHARS_RE.search(path):
        raise ValueError(f"{name} must not hold a wildcard: {path!r}")
    return path


def folder_prefix(raw: Any, name: str) -> str:
    """A literal relative path that ends with ``/``."""
    prefix = _literal_path(raw, name)
    if not prefix.endswith("/"):
        raise ValueError(f"{name} must end with '/': write {prefix + '/'!r}")
    return prefix


def _script_file(raw: Any) -> str:
    path = _literal_path(raw, "script.file")
    if not path.endswith(".py"):
        raise ValueError(f"script.file must name a Python file (*.py), not {path!r}")
    return path


def _input_prefix(raw: Any) -> str:
    block = _mapping(raw, "script.input", allowed=("prefix",), required=("prefix",))
    return folder_prefix(block["prefix"], "script.input.prefix")


def _output_glob(raw: Any) -> str:
    pattern = _relative_path(raw, "script.output.globs entry")
    if not pattern.startswith(OUTPUT_ROOT) or pattern.endswith("/"):
        raise ValueError(
            f"script.output.globs entry must name files under {OUTPUT_ROOT!r}, "
            f"not {pattern!r}"
        )
    return pattern


def _output_globs(raw: Any) -> tuple[str, ...]:
    block = _mapping(raw, "script.output", allowed=("globs",), required=("globs",))
    globs = block["globs"]
    if not isinstance(globs, (list, tuple)) or not 1 <= len(globs) <= MAX_OUTPUT_GLOBS:
        raise ValueError(
            f"script.output.globs must be a list of 1 to {MAX_OUTPUT_GLOBS} patterns"
        )
    return tuple(_output_glob(item) for item in globs)


def _image(raw: Any) -> str:
    if raw is None or raw == "":
        return ""
    if (
        not isinstance(raw, str)
        or len(raw) > MAX_IMAGE_CHARS
        or not _IMAGE_RE.fullmatch(raw)
    ):
        raise ValueError(
            "script.image must be a container image name, or empty for the "
            "platform step image"
        )
    return raw


def _bounded_int(raw: Any, name: str, *, low: int, high: int) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int) or not low <= raw <= high:
        raise ValueError(f"{name} must be a whole number from {low} to {high}")
    return raw


def _strings(value: Any) -> Iterator[str]:
    """Every key and every string value inside a decoded JSON *value*."""
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, str):
            yield item
        elif isinstance(item, dict):
            pending.extend((*item, *item.values()))
        elif isinstance(item, list):
            pending.extend(item)


#: Keywords whose value is data, not a schema: a "$ref" in it names nothing.
_DATA_KEYWORDS = frozenset({"const", "enum", "default", "examples"})
#: Keywords whose value maps names to schemas: a name is never a keyword.
_SCHEMA_MAPS = frozenset(
    {"properties", "patternProperties", "$defs", "definitions", "dependentSchemas"}
)


def _schemas(value: Any) -> Iterator[dict[str, Any]]:
    """Every schema inside the schema *value*, itself included."""
    pending: list[tuple[Any, bool]] = [(value, True)]
    while pending:
        item, is_schema = pending.pop()
        if isinstance(item, dict) and is_schema:
            yield item
        pending.extend(_parts(item, is_schema))


def _parts(item: Any, is_schema: bool) -> list[tuple[Any, bool]]:
    """What *item* holds, each with whether it is a schema."""
    if isinstance(item, list):
        return [(part, is_schema) for part in item]
    if not isinstance(item, dict):
        return []
    if not is_schema:  # a map of names to schemas
        return [(part, True) for part in item.values()]
    return [
        (part, key not in _SCHEMA_MAPS)
        for key, part in item.items()
        if key not in _DATA_KEYWORDS
    ]


def _refuse_outside_references(schema: dict[str, Any]) -> None:
    """A reference to another document: the server must not open it."""
    for item in _schemas(schema):
        for key in ("$ref", "$dynamicRef"):
            target = item.get(key)
            if isinstance(target, str) and not target.startswith("#"):
                raise ValueError(
                    f"script.parameters: {key} {target[:80]!r} must start with '#'; "
                    "only a part of the same schema can be named"
                )


def _plain_json(raw: Mapping[str, Any]) -> dict[str, Any]:
    """A JSON copy of *raw*. The size is checked here, before the costly check."""
    try:
        text = json.dumps(raw, allow_nan=False)
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError(f"script.parameters is not plain JSON: {exc}") from exc
    if len(text) > MAX_PARAMETERS_BYTES:
        raise ValueError(
            f"script.parameters is larger than {MAX_PARAMETERS_BYTES} bytes"
        )
    schema = json.loads(text)
    if any(_UNSTORABLE_RE.search(part) for part in _strings(schema)):
        raise ValueError(
            "script.parameters must not hold a NUL character or half of a "
            "surrogate pair: the database cannot store it"
        )
    return schema


def _parameters(raw: Any) -> dict[str, Any] | None:
    """A bounded JSON Schema of an object, or None when there is none."""
    if raw is None:
        return None
    if not isinstance(raw, Mapping) or raw.get("type") != "object":
        raise ValueError(
            'script.parameters must be a JSON Schema with "type": "object"'
        )
    schema = _plain_json(raw)
    try:
        Draft202012Validator.check_schema(schema)
    except (SchemaError, RecursionError) as exc:
        detail = getattr(exc, "message", exc)
        raise ValueError(
            f"script.parameters is not a valid JSON Schema: {detail}"
        ) from exc
    _refuse_outside_references(schema)
    return schema


@dataclass(frozen=True)
class ScriptResources:
    """What one run of the script needs."""

    gpu_count: int = 0
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON storage."""
        return {
            "gpu_count": self.gpu_count,
            "timeout_seconds": self.timeout_seconds,
        }

    @classmethod
    def from_dict(cls, data: Any) -> ScriptResources:
        """Read and check the ``resources`` block; None means the defaults."""
        block = _mapping(
            {} if data is None else data,
            "script.resources",
            allowed=("gpu_count", "timeout_seconds"),
        )
        return cls(
            gpu_count=_bounded_int(
                block.get("gpu_count", 0),
                "script.resources.gpu_count",
                low=0,
                high=MAX_GPU_COUNT,
            ),
            timeout_seconds=_bounded_int(
                block.get("timeout_seconds", DEFAULT_TIMEOUT_SECONDS),
                "script.resources.timeout_seconds",
                low=1,
                high=MAX_TIMEOUT_SECONDS,
            ),
        )


@dataclass(frozen=True)
class ModelScript:
    """The ``script`` block of a science model entry.

    Build a new one with :meth:`from_dict`, which checks every value.
    """

    #: The script, relative to the folder of the entry.
    file: str
    #: Where the input files are, as a prefix in the run's input bucket.
    input_prefix: str
    #: Which files the script writes, under ``outputs/``.
    output_globs: tuple[str, ...]
    #: Container image of the step; empty = the platform step image.
    image: str = ""
    resources: ScriptResources = field(default_factory=ScriptResources)
    #: JSON Schema of the run parameters; None = the script takes none.
    parameters: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON storage."""
        block: dict[str, Any] = {
            "file": self.file,
            "input": {"prefix": self.input_prefix},
            "output": {"globs": list(self.output_globs)},
            "image": self.image,
            "resources": self.resources.to_dict(),
        }
        if self.parameters is not None:
            block["parameters"] = self.parameters
        return block

    @classmethod
    def from_dict(cls, data: Any) -> ModelScript:
        """Read and check a ``script`` block. Raises ValueError naming the defect."""
        block = _mapping(
            data, "script", allowed=_FIELDS, required=("file", "input", "output")
        )
        return cls(
            file=_script_file(block["file"]),
            input_prefix=_input_prefix(block["input"]),
            output_globs=_output_globs(block["output"]),
            image=_image(block.get("image")),
            resources=ScriptResources.from_dict(block.get("resources")),
            parameters=_parameters(block.get("parameters")),
        )

    @classmethod
    def from_stored(cls, data: Mapping[str, Any]) -> ModelScript:
        """Read back what :meth:`to_dict` wrote. Nothing is checked again."""
        return cls(
            file=data["file"],
            input_prefix=data["input"]["prefix"],
            output_globs=tuple(data["output"]["globs"]),
            image=data["image"],
            resources=ScriptResources(**data["resources"]),
            parameters=data.get("parameters"),
        )


def model_script_or_none(data: Any) -> ModelScript | None:
    """The checked block of a request, or None when it has none."""
    return None if data is None else ModelScript.from_dict(data)


def stored_script_or_none(data: Any) -> ModelScript | None:
    """The stored block of an entry, or None when it has none."""
    return None if data is None else ModelScript.from_stored(data)
