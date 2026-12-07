"""Read and export the curated, text-only Agent Skills in this wheel."""

from __future__ import annotations

from importlib import resources
from pathlib import Path
from typing import Any

_SKILL_ROOT = "skills"


def _root() -> Any:
    return resources.files("umrs_mcp").joinpath(_SKILL_ROOT)


def skill_names() -> list[str]:
    """Names of the curated skills, in deterministic order."""
    return sorted(item.name for item in _root().iterdir() if item.is_dir())


def _copy_tree(source: Any, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=False)
    for item in source.iterdir():
        target = destination / item.name
        if item.is_dir():
            _copy_tree(item, target)
        else:
            target.write_bytes(item.read_bytes())


def export_skills(destination: Path) -> list[Path]:
    """Export every skill without overwriting any existing skill directory."""
    names = skill_names()
    targets = [destination / name for name in names]
    existing = [str(path) for path in targets if path.exists()]
    if existing:
        raise FileExistsError(f"refusing to overwrite existing skills: {', '.join(existing)}")
    destination.mkdir(parents=True, exist_ok=True)
    root = _root()
    for name, target in zip(names, targets, strict=True):
        _copy_tree(root.joinpath(name), target)
    return targets
