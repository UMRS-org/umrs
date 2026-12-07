"""Read and export curated, text-only Agent Skills and MCP resources."""

from __future__ import annotations

from importlib import resources
from pathlib import Path
from typing import Any

SKILL_TOPICS = ("platform", "workflows", "knowledge", "compute")


def _root() -> Any:
    return resources.files("umrs.agent_mcp").joinpath("skills")


def skill_names() -> list[str]:
    """Curated resource-directory names in deterministic order."""
    return sorted(SKILL_TOPICS)


def read_skill(topic: str) -> str:
    if topic not in SKILL_TOPICS:
        raise ValueError(f"Unknown UMRS skill {topic!r}; choose from {SKILL_TOPICS}")
    return _root().joinpath(topic, "SKILL.md").read_text(encoding="utf-8")


def skill_resources() -> list[dict[str, str]]:
    return [
        {
            "uri": f"umrs://skills/{topic}",
            "name": f"UMRS {topic} procedure",
            "description": read_skill(topic)
            .split("description:", 1)[1]
            .splitlines()[0]
            .strip(),
            "mimeType": "text/markdown",
        }
        for topic in SKILL_TOPICS
    ]


def platform_guide(topic: str = "all") -> str:
    if topic == "all":
        return "\n\n---\n\n".join(read_skill(name) for name in SKILL_TOPICS)
    return read_skill(topic)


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
        raise FileExistsError(
            f"refusing to overwrite existing skills: {', '.join(existing)}"
        )
    destination.mkdir(parents=True, exist_ok=True)
    root = _root()
    for name, target in zip(names, targets, strict=True):
        _copy_tree(root.joinpath(name), target)
    return targets
