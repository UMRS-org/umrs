"""What a workflow reads, and where the local files of a run go.

A workflow declares its inputs in ``stage_inputs`` of each step: ``prefixes``
(folders of the input bucket) and ``params`` (parameters that name objects).
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from umrs.client.errors import UMRSError

PathLike = str | os.PathLike[str]
#: One path, some paths, or ``{destination: path or paths}``.
DataArgument = (
    PathLike | Iterable[PathLike] | Mapping[str, PathLike | Iterable[PathLike]]
)


@dataclass(frozen=True)
class Declared:
    """The inputs that the steps of one workflow declare."""

    prefixes: tuple[str, ...] = ()
    params: tuple[str, ...] = ()
    single_value_params: frozenset[str] = field(default_factory=frozenset)
    s3_prefixes: tuple[str, ...] = ()


@dataclass(frozen=True)
class InputGroup:
    """Local paths for one destination: a folder of the bucket, or a parameter."""

    paths: tuple[PathLike, ...]
    prefix: str
    param: str | None = None


def _strings(value: Any) -> list[str]:
    return (
        [item for item in value if isinstance(item, str) and item]
        if isinstance(value, list)
        else []
    )


def _stage_inputs(definition: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    steps = definition.get("steps")
    rows = (
        [step for step in steps if isinstance(step, dict)]
        if isinstance(steps, list)
        else []
    )
    return [
        row["stage_inputs"] for row in rows if isinstance(row.get("stage_inputs"), dict)
    ]


def _single_value_params(definition: Mapping[str, Any]) -> frozenset[str]:
    schema = definition.get("parameter_schema")
    properties = schema.get("properties") if isinstance(schema, dict) else None
    if not isinstance(properties, dict):
        return frozenset()
    return frozenset(
        name for name, rule in properties.items() if _takes_one_text(_types(rule))
    )


def _takes_one_text(types: set[str]) -> bool:
    return "string" in types and "array" not in types


def _types(rule: Any) -> set[str]:
    """The JSON types a rule allows, also as a list or in ``anyOf``/``oneOf``."""
    if not isinstance(rule, dict):
        return set()
    named = rule.get("type")
    types = {named} if isinstance(named, str) else set(_strings(named))
    for branch in [*(rule.get("anyOf") or []), *(rule.get("oneOf") or [])]:
        types |= _types(branch)
    return types


def declared_inputs(definition: Mapping[str, Any]) -> Declared:
    """Read the declarations, retaining the bucket of qualified prefixes."""
    staged = _stage_inputs(definition)
    prefixes = [p for row in staged for p in _strings(row.get("prefixes"))]
    params = [p for row in staged for p in _strings(row.get("params"))]
    return Declared(
        prefixes=tuple(dict.fromkeys(p for p in prefixes if not p.startswith("s3://"))),
        params=tuple(dict.fromkeys(params)),
        single_value_params=_single_value_params(definition),
        s3_prefixes=tuple(dict.fromkeys(p for p in prefixes if p.startswith("s3://"))),
    )


def as_paths(value: PathLike | Iterable[PathLike]) -> tuple[PathLike, ...]:
    return (value,) if isinstance(value, (str, os.PathLike)) else tuple(value)


def input_groups(
    data: DataArgument, declared: Declared, bucket: str | None = None
) -> list[InputGroup]:
    """Give every path its destination. ``""`` means the only declared one."""
    named = data if isinstance(data, Mapping) else {"": data}
    groups: dict[str, list[PathLike]] = {}
    for destination, paths in named.items():
        place = destination.strip() or _only_destination(declared)
        groups.setdefault(place, []).extend(as_paths(paths))
    return [
        _group(place, tuple(paths), declared, bucket)
        for place, paths in groups.items()
        if paths
    ]


def _split_prefix(prefix: str) -> tuple[str | None, str]:
    """The bucket and key of a prefix, using the server's S3 reference rules."""
    if not prefix.startswith("s3://"):
        return None, prefix
    bucket, _, key = prefix[len("s3://") :].partition("/")
    return bucket, key


def _group(
    place: str,
    paths: tuple[PathLike, ...],
    declared: Declared,
    bucket: str | None = None,
) -> InputGroup:
    if place in declared.params:
        return InputGroup(paths, f"{place}/", place)
    name = place.strip("/")
    if declared.s3_prefixes:
        name = _split_prefix(place)[1].strip("/")
    folder = f"{name}/" if name else ""
    _refuse_undeclared(place, folder, declared, bucket)
    return InputGroup(paths, folder)


def _folder_candidates(
    place: str, declared: Declared, bucket: str | None
) -> list[str]:
    """Keys whose declaration can describe this destination and run bucket."""
    place_bucket, _ = _split_prefix(place)
    candidates = []
    for prefix in (*declared.prefixes, *declared.s3_prefixes):
        declared_bucket, key = _split_prefix(prefix)
        if place_bucket is not None:
            if declared_bucket != place_bucket:
                continue
            if bucket is not None and place_bucket != bucket:
                continue
        elif declared_bucket is not None and bucket is not None:
            if declared_bucket != bucket:
                continue
        candidates.append(key)
    return candidates


def _refuse_undeclared(
    place: str, folder: str, declared: Declared, bucket: str | None = None
) -> None:
    """A mistyped name would start the run on old input, or on none.

    A folder above or below a declared one is fine. A workflow that declares
    nothing may read any folder.
    """
    names = [*declared.prefixes, *declared.s3_prefixes, *declared.params]
    related = (
        folder.startswith(prefix) or prefix.startswith(folder)
        for prefix in _folder_candidates(place, declared, bucket)
    )
    if names and not any(related):
        raise UMRSError(
            f"The workflow has no input {place!r}. It declares: {', '.join(names)}",
            code="destination_unknown",
        )


def _only_destination(declared: Declared) -> str:
    choices = [*declared.prefixes, *declared.s3_prefixes, *declared.params]
    if len(choices) == 1:
        return choices[0]
    listed = f"it declares {', '.join(choices)}" if choices else "it declares no input"
    raise UMRSError(
        f"Say where the data goes: the workflow has no single input ({listed}). "
        'Python: data={"DEST": path}. Command: --data DEST=PATH',
        code="destination_missing",
    )


def refuse_param_conflicts(
    groups: Iterable[InputGroup], params: Mapping[str, Any]
) -> None:
    for group in groups:
        if group.param and params.get(group.param):
            raise UMRSError(
                f"The parameter {group.param!r} and data for it are both given: use one",
                code="parameter_conflict",
            )


def param_value(
    group: InputGroup, keys: list[str], declared: Declared
) -> str | list[str]:
    """The uploaded keys as the workflow's parameter wants them."""
    if group.param not in declared.single_value_params:
        return keys
    if len(keys) != 1:
        raise UMRSError(
            f"The parameter {group.param!r} takes one file, and {len(keys)} were given",
            code="parameter_conflict",
        )
    return keys[0]
