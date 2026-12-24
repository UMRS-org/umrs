"""``src/requirements.txt`` carries every runtime dependency of the server.

``docker/Dockerfile``, ``setup_server.sh`` and the README install from this
hand-kept list, and it drifted from ``src/pyproject.toml`` more than once:
``asyncpg`` until 2026-12-14, then ``defusedxml``, without which
``umrs.sources`` does not import and the HTTP app is not created.

Runtime means the base dependencies plus the ``server`` extra, with the extras
it names. Whatever is left out on purpose is in ``LEFT_OUT``, with the reason.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.specifiers import Specifier
from packaging.utils import canonicalize_name
from packaging.version import Version

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - 3.10 runners
    import tomli as tomllib

SRC = Path(__file__).resolve().parents[1] / "src"

_INGEST = "optional ingest family (ADR-116): large, imported lazily, not in the server-lean extra"
LEFT_OUT = {
    "umrs-protocol": "not published; installed from this repository's protocol/",
    "docling": _INGEST,
    "gliner": _INGEST,
    "protobuf": _INGEST,
}


def _expand(lines: list[str], extras: dict[str, list[str]]) -> Iterator[Requirement]:
    """The requirements, with ``umrs[extra]`` replaced by what the extra lists."""
    for requirement in map(Requirement, lines):
        if requirement.name != "umrs":
            yield requirement
            continue
        for extra in requirement.extras:
            yield from _expand(extras[extra], extras)


def _declared() -> list[Requirement]:
    project = tomllib.loads((SRC / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    lines = [*project["dependencies"], "umrs[server]"]
    return list(_expand(lines, project["optional-dependencies"]))


def _listed() -> dict[str, list[Requirement]]:
    """The lines of requirements.txt per package (pillow has two)."""
    listed: dict[str, list[Requirement]] = {}
    for line in (SRC / "requirements.txt").read_text(encoding="utf-8").splitlines():
        text = line.split("#", 1)[0].strip()
        if text:
            requirement = Requirement(text)
            listed.setdefault(canonicalize_name(requirement.name), []).append(requirement)
    return listed


def _keeps(bound: Specifier, lines: list[Requirement]) -> bool:
    """One line has this bound, or a higher floor where the bound is a floor."""
    specifiers = [spec for line in lines for spec in line.specifier]
    if bound.operator != ">=":
        return bound in specifiers
    floors = [Version(spec.version) for spec in specifiers if spec.operator == ">="]
    return any(floor >= Version(bound.version) for floor in floors)


def _problems(wanted: Requirement, lines: list[Requirement]) -> list[str]:
    """What requirements.txt lacks for one declared dependency ([] if nothing)."""
    if not lines:
        return [f"{wanted} is not listed"]
    problems = [f"{wanted}: no {bound}" for bound in wanted.specifier if not _keeps(bound, lines)]
    if not any(wanted.extras <= line.extras for line in lines):
        problems.append(f"{wanted}: no extra {sorted(wanted.extras)}")
    return problems


def test_requirements_txt_lists_every_runtime_dependency_with_its_bounds():
    listed = _listed()
    problems = {
        problem
        for wanted in _declared()
        if (name := canonicalize_name(wanted.name)) not in LEFT_OUT
        for problem in _problems(wanted, listed.get(name, []))
    }
    assert sorted(problems) == []


def test_every_exception_is_still_declared_and_still_left_out():
    declared = {canonicalize_name(requirement.name) for requirement in _declared()}
    assert set(LEFT_OUT) <= declared
    assert not set(LEFT_OUT) & set(_listed())


@pytest.mark.parametrize(
    ("wanted", "line", "ok"),
    [
        ("a>=2", "a>=2", True),
        ("a>=2", "a>=3", True),
        ("a>=2", "a>=1", False),
        ("a>=2", "a", False),
        ("a!=2", "a", False),
        ("a!=2", "a!=2", True),
        ("a[x]", "a", False),
        ("a", "a[x]>=1", True),
    ],
)
def test_a_looser_line_is_a_problem(wanted, line, ok):
    assert (_problems(Requirement(wanted), [Requirement(line)]) == []) is ok
