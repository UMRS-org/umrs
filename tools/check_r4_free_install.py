#!/usr/bin/env python3
"""Accept a client or server installation only when UMRS is completely R4-free.

Run from the UMRS checkout root::

    python tools/check_r4_free_install.py client
    python tools/check_r4_free_install.py server

Metadata and source checks always finish before a temporary environment is
created. Each acceptance uses a fresh venv, scratch HOME and cache below
``TMPDIR`` (or the platform temporary directory), and cleans them up on success
or failure. ``PYTHON`` selects the interpreter used to create the venv.

This complements, rather than replaces, ``scripts/check_source_install.sh``:
that script executes the README command; this tool additionally proves both
install profiles, collection imports and server app construction without a
lifespan or database.
"""

from __future__ import annotations

import argparse
import ast
import importlib
import importlib.metadata
import importlib.util
import inspect
import os
import re
import shlex
import subprocess
import sys
import tempfile
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import tomllib

FORBIDDEN_DISTRIBUTIONS = frozenset({"r4", "r4-contracts", "r4-mcp", "umrs-r4"})
FORBIDDEN_IMPORT_ROOTS = frozenset({"r4", "r4_contracts", "r4_mcp", "umrs_r4"})
DYNAMIC_IMPORTERS = frozenset({"importorskip", "import_module", "__import__"})
SCAN_DIRECTORIES = (Path("src"), Path("docker/server-image"))
MOVED_PROTOCOL_MODULES = (
    "a2l",
    "ask_policy",
    "context_pack",
    "endpoint_policy",
    "errors",
    "handshake_hmac",
    "hpc_gate",
    "models",
    "provenance",
    "protocol",
    "recipes",
    "research",
    "retrieval",
    "security",
    "skills",
    "workflow_package",
    "workflows",
)
CLIENT_IMPORTS = (
    "umrs.client.cli",
    "umrs.client.session",
    "umrs.jobs.provenance",
    "umrs.recipes",
    "umrs.security.scanner",
    "umrs.skills",
)
SERVER_IMPORTS = (
    "server_umrs",
    "umrs.server.main",
    "umrs.server.http_sidecar",
    "umrs.server.durable_job_runtime",
    "umrs.api.loop",
    "umrs.api.traces",
    "umrs.api.admin_usage",
    "umrs.api.admin_session_policy",
    "umrs.companion_trust.approval_inbox",
    "umrs.session_policy.model",
    "umrs.hosts.inline",
    "umrs.jobs.lanes",
    "umrs.jobs.reconciler",
)
REQUIREMENT_NAME = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")


def normalize_distribution(name: str) -> str:
    """Return the PEP 503 normalized distribution name."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _assert_no_r4_install_artifacts() -> None:
    """Reject forbidden distributions and import roots in this environment."""
    installed = {
        normalize_distribution(dist.metadata["Name"])
        for dist in importlib.metadata.distributions()
        if dist.metadata["Name"]
    }
    forbidden = FORBIDDEN_DISTRIBUTIONS
    assert not installed & forbidden, f"forbidden distributions installed: {installed & forbidden}"
    assert {"umrs", "umrs-protocol"} <= installed, "UMRS distributions were not installed"
    for name in FORBIDDEN_IMPORT_ROOTS:
        assert importlib.util.find_spec(name) is None, f"forbidden import root visible: {name}"


# Keep the subprocess probe and its mocked unit tests on the same executable
# guard without using exec() in the tests.
_INSTALLED_DISTRIBUTION_HELPERS = "\n".join(
    (
        inspect.getsource(normalize_distribution),
        inspect.getsource(_assert_no_r4_install_artifacts),
    )
)
INSTALLED_PROBE = (
    r"""
import importlib
import importlib.metadata
import importlib.util
import re
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
required = sys.argv[2:]
"""
    + f"FORBIDDEN_DISTRIBUTIONS = {FORBIDDEN_DISTRIBUTIONS!r}\n"
    + f"FORBIDDEN_IMPORT_ROOTS = {FORBIDDEN_IMPORT_ROOTS!r}\n"
    + _INSTALLED_DISTRIBUTION_HELPERS
    + r"""
_assert_no_r4_install_artifacts()
for name in ("umrs", "umrs_protocol", *required):
    module = importlib.import_module(name)
    expected = root / ("protocol/src" if name.startswith("umrs_protocol") else "src")
    module_file = Path(module.__file__).resolve()
    assert module_file.is_relative_to(expected), (
        f"{name} imported from {module_file}, outside checkout path {expected}"
    )
print(f"verified {len(required)} required imports and no R4 distributions/import roots")
"""
)

SERVER_APP_PROBE = r"""
from umrs.extensions import load_extensions
from umrs.server.http_sidecar import _create_app

context = load_extensions(())
assert not context.active and not context.routers and not context.job_types
app = _create_app()
assert app.routes, "server application has no routes"
print(f"constructed UMRS server app with {len(app.routes)} routes; lifespan not entered")
"""


def requirement_distribution(requirement: object) -> str | None:
    """Extract and normalize a PEP 508 requirement's distribution name."""
    if not isinstance(requirement, str):
        return None
    match = REQUIREMENT_NAME.match(requirement)
    return normalize_distribution(match.group(1)) if match else None


def _requirement_problems(requirements: object, location: str, pyproject: Path) -> list[str]:
    if not isinstance(requirements, list):
        return [f"{pyproject}: {location} must be an array of dependency strings"]
    problems = []
    for requirement in requirements:
        name = requirement_distribution(requirement)
        if name in FORBIDDEN_DISTRIBUTIONS:
            problems.append(
                f"{pyproject}: {location}: forbidden dependency {requirement!r} "
                f"normalizes to {name!r}; remove the R4 dependency"
            )
        elif name is None:
            problems.append(f"{pyproject}: {location}: cannot parse dependency {requirement!r}")
    return problems


def _dependency_groups(project: dict[str, Any]) -> Iterable[tuple[str, object]]:
    yield "project.dependencies", project.get("dependencies", [])
    optional = project.get("optional-dependencies", {})
    if not isinstance(optional, dict):
        yield "project.optional-dependencies", None
        return
    for extra, requirements in optional.items():
        yield f"project.optional-dependencies.{extra}", requirements


def metadata_problems(pyproject: Path) -> list[str]:
    """Report every forbidden base or extra dependency in ``pyproject``."""
    try:
        with pyproject.open("rb") as stream:
            document = tomllib.load(stream)
    except (OSError, tomllib.TOMLDecodeError) as error:
        return [f"{pyproject}: cannot read project metadata: {error}"]
    project = document.get("project", {})
    if not isinstance(project, dict):
        return [f"{pyproject}: [project] must be a table"]
    return [
        problem
        for location, requirements in _dependency_groups(project)
        for problem in _requirement_problems(requirements, location, pyproject)
    ]


def _target_problem(node: ast.AST, path: Path, target: str, kind: str) -> list[str]:
    if target.partition(".")[0] not in FORBIDDEN_IMPORT_ROOTS:
        return []
    return [
        (
            f"{path}:{getattr(node, 'lineno', 0)}:{getattr(node, 'col_offset', 0) + 1}: "
            f"forbidden {kind} {target!r}; use umrs_protocol or the extension boundary"
        )
    ]


def _dynamic_import_target(node: ast.Call) -> str | None:
    function = node.func
    if isinstance(function, ast.Name):
        name = function.id
    elif isinstance(function, ast.Attribute):
        name = function.attr
    else:
        return None
    if name not in DYNAMIC_IMPORTERS or not node.args:
        return None
    argument = node.args[0]
    if isinstance(argument, ast.Constant) and isinstance(argument.value, str):
        return argument.value
    return None


def _node_problems(node: ast.AST, path: Path) -> list[str]:
    if isinstance(node, ast.Import):
        return [
            problem
            for alias in node.names
            for problem in _target_problem(node, path, alias.name, "import")
        ]
    if isinstance(node, ast.ImportFrom):
        if node.level == 0 and node.module:
            return _target_problem(node, path, node.module, "import")
        return []
    if isinstance(node, ast.Call):
        target = _dynamic_import_target(node)
        if target is not None:
            return _target_problem(node, path, target, "dynamic import")
    return []


def source_import_problems(source: str, path: Path) -> list[str]:
    """Find forbidden static, lazy and literal dynamic imports in Python source."""
    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError as error:
        return [f"{path}:{error.lineno}:{error.offset}: invalid Python: {error.msg}"]
    return sorted(problem for node in ast.walk(tree) for problem in _node_problems(node, path))


def source_tree_problems(root: Path) -> list[str]:
    """Scan core source and every Python file copied into the core image."""
    problems = []
    for relative_directory in SCAN_DIRECTORIES:
        directory = root / relative_directory
        if not directory.is_dir():
            problems.append(f"{directory}: required source directory is missing")
            continue
        for path in sorted(directory.rglob("*.py")):
            try:
                source = path.read_text(encoding="utf-8")
            except (OSError, UnicodeError) as error:
                problems.append(f"{path}: cannot scan Python source: {error}")
            else:
                problems.extend(source_import_problems(source, path))
    return problems


def preflight_problems(root: Path) -> list[str]:
    """Return all acceptance-blocking metadata and source problems."""
    return metadata_problems(root / "src" / "pyproject.toml") + source_tree_problems(root)


def _run_step(command: Sequence[str], label: str, root: Path, env: dict[str, str]) -> None:
    print(f"\n==> {label}\n$ {shlex.join(command)}", flush=True)
    try:
        result = subprocess.run(command, cwd=root, env=env, check=False)
    except OSError as error:
        raise RuntimeError(f"{label}: cannot execute {command[0]}: {error}") from error
    if result.returncode:
        raise RuntimeError(f"{label} failed with exit status {result.returncode}")


def _scratch_environment(scratch: Path) -> dict[str, str]:
    home = scratch / "home"
    temporary = scratch / "tmp"
    cache = scratch / "cache"
    for directory in (home, temporary, cache):
        directory.mkdir()
    env = os.environ.copy()
    for name in ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV"):
        env.pop(name, None)
    env.update(
        HOME=str(home),
        USERPROFILE=str(home),
        TMPDIR=str(temporary),
        TMP=str(temporary),
        TEMP=str(temporary),
        PIP_CACHE_DIR=str(cache / "pip"),
        PIP_DISABLE_PIP_VERSION_CHECK="1",
        PIP_NO_INPUT="1",
        XDG_CONFIG_HOME=str(home / ".config"),
        XDG_CACHE_HOME=str(cache / "xdg"),
    )
    return env


def _venv_program(venv: Path, name: str) -> Path:
    directory = "Scripts" if os.name == "nt" else "bin"
    suffix = ".exe" if os.name == "nt" else ""
    return venv / directory / f"{name}{suffix}"


def run_client_acceptance(root: Path, interpreter: str, scratch: Path) -> None:
    """Create a clean client installation and run every installed-state probe."""
    env = _scratch_environment(scratch)
    venv = scratch / "venv"
    _run_step([interpreter, "-m", "venv", str(venv)], "create fresh venv", root, env)
    python = str(_venv_program(venv, "python"))
    _run_step(
        [python, "-m", "pip", "install", "-e", "./protocol", "-e", "./src[client]"],
        "install protocol and UMRS client",
        root,
        env,
    )
    _run_step([python, "-m", "pip", "check"], "check installed dependencies", root, env)
    _run_step([str(_venv_program(venv, "umrs")), "--help"], "run umrs --help", root, env)
    imports = [*CLIENT_IMPORTS, *(f"umrs_protocol.{name}" for name in MOVED_PROTOCOL_MODULES)]
    _run_step(
        [python, "-I", "-c", INSTALLED_PROBE, str(root.resolve()), *imports],
        "verify isolated imports and absent R4 artifacts",
        root,
        env,
    )


def _server_app_environment(env: dict[str, str]) -> dict[str, str]:
    """Keep app construction isolated from ambient service configuration."""
    names = (
        "HOME",
        "USERPROFILE",
        "TMPDIR",
        "TMP",
        "TEMP",
        "XDG_CONFIG_HOME",
        "XDG_CACHE_HOME",
        "PATH",
        "SYSTEMROOT",
    )
    isolated = {name: env[name] for name in names if name in env}
    isolated.update(UMRS_EXTENSIONS="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    return isolated


def run_server_acceptance(root: Path, interpreter: str, scratch: Path) -> None:
    """Create a clean server installation and run every installed-state probe."""
    env = _scratch_environment(scratch)
    venv = scratch / "venv"
    _run_step([interpreter, "-m", "venv", str(venv)], "create fresh venv", root, env)
    python = str(_venv_program(venv, "python"))
    _run_step(
        [
            python,
            "-m",
            "pip",
            "install",
            "--no-deps",
            "--index-url",
            "https://download.pytorch.org/whl/cpu",
            "-r",
            "./docker/server-image/torch-cpu.lock.txt",
        ],
        "install the locked CPU torch wheels",
        root,
        env,
    )
    _run_step(
        [python, "-m", "pip", "install", "-e", "./protocol", "-e", "./src[server]"],
        "install protocol and UMRS server",
        root,
        env,
    )
    _run_step([python, "-m", "pip", "check"], "check installed dependencies", root, env)
    _run_step(
        [str(_venv_program(venv, "umrs-server")), "--help"],
        "run umrs-server --help",
        root,
        env,
    )
    imports = [
        *CLIENT_IMPORTS,
        *SERVER_IMPORTS,
        *(f"umrs_protocol.{name}" for name in MOVED_PROTOCOL_MODULES),
    ]
    _run_step(
        [python, "-I", "-c", INSTALLED_PROBE, str(root.resolve()), *imports],
        "verify isolated server imports and absent R4 artifacts",
        root,
        env,
    )
    _run_step(
        [python, "-I", "-c", SERVER_APP_PROBE],
        "construct server app without starting services",
        root,
        _server_app_environment(env),
    )


def _argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("client", "server"), help="installation profile to accept")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run preflight checks, then the selected isolated acceptance if clean."""
    args = _argument_parser().parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    problems = preflight_problems(root)
    if problems:
        print("R4-free preflight FAILED; no venv was created.", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        print("Fix every reported path and rerun this acceptance tool.", file=sys.stderr)
        return 1
    print("R4-free metadata and source preflight passed.")
    try:
        with tempfile.TemporaryDirectory(
            prefix="umrs-r4-free-", dir=os.environ.get("TMPDIR") or None
        ) as directory:
            print(f"Temporary acceptance environment: {directory}")
            interpreter = os.environ.get("PYTHON") or sys.executable
            runner = run_server_acceptance if args.mode == "server" else run_client_acceptance
            runner(root, interpreter, Path(directory))
    except (OSError, RuntimeError) as error:
        print(f"R4-free installation acceptance FAILED: {error}", file=sys.stderr)
        return 1
    print(f"R4-free {args.mode} installation acceptance PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
