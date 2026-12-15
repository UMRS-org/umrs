"""Read and export curated, text-only Agent Skills and MCP resources."""

from __future__ import annotations

import hashlib
from importlib import resources
from pathlib import Path
from typing import Any

SKILL_TOPICS = ("platform", "workflows", "knowledge", "compute")
SKILL_PAGE_SIZE = 50
SKILL_CACHE_TTL_MS = 300_000
SKILL_CACHE_SCOPE = "public"


def _root() -> Any:
    return resources.files("umrs.agent_mcp").joinpath("skills")


def skill_names() -> list[str]:
    """Curated resource-directory names in deterministic order."""
    return sorted(SKILL_TOPICS)


def read_skill(topic: str) -> str:
    if topic not in SKILL_TOPICS:
        raise ValueError(f"Unknown UMRS skill {topic!r}; choose from {SKILL_TOPICS}")
    return _root().joinpath(topic, "SKILL.md").read_text(encoding="utf-8")


def _skill_files(directory: Any, relative: str = "") -> list[tuple[str, bytes]]:
    files = []
    for item in sorted(directory.iterdir(), key=lambda entry: entry.name):
        path = f"{relative}/{item.name}" if relative else item.name
        if item.is_dir():
            files.extend(_skill_files(item, path))
        elif item.is_file():
            files.append((path, item.read_bytes()))
    return files


def _frontmatter(content: bytes, topic: str) -> dict[str, Any]:
    import yaml

    text = content.decode("utf-8")
    parts = text.split("---", 2)
    if len(parts) != 3 or parts[0].strip():
        raise ValueError(f"Invalid frontmatter in UMRS skill {topic!r}")
    frontmatter = yaml.safe_load(parts[1])
    if (
        not isinstance(frontmatter, dict)
        or frontmatter.get("name") != topic
        or not isinstance(frontmatter.get("description"), str)
    ):
        raise ValueError(f"Invalid skill name or description in {topic!r}")
    return frontmatter


def skill_entries() -> list[dict[str, Any]]:
    entries = []
    for topic in skill_names():
        files = _skill_files(_root().joinpath(topic))
        content_by_path = dict(files)
        frontmatter = _frontmatter(content_by_path["SKILL.md"], topic)
        entries.append(
            {
                "uri": f"skill://{topic}/SKILL.md",
                "frontmatter": frontmatter,
                "resources": [
                    {
                        "uri": f"skill://{topic}/{path}",
                        "digest": f"sha256:{hashlib.sha256(content).hexdigest()}",
                        "size": len(content),
                    }
                    for path, content in files
                ],
            }
        )
    return entries


def list_skills(cursor: str | None = None) -> dict[str, Any]:
    entries = skill_entries()
    offset = _cursor_offset(cursor, len(entries))
    result: dict[str, Any] = {
        "resultType": "complete",
        "skills": entries[offset : offset + SKILL_PAGE_SIZE],
        "ttlMs": SKILL_CACHE_TTL_MS,
        "cacheScope": SKILL_CACHE_SCOPE,
    }
    next_offset = offset + SKILL_PAGE_SIZE
    if next_offset < len(entries):
        result["nextCursor"] = str(next_offset)
    return result


def _cursor_offset(cursor: str | None, entry_count: int) -> int:
    if cursor is None:
        return 0
    if not isinstance(cursor, str) or not cursor.isdecimal():
        raise ValueError("Invalid skills/list cursor")
    offset = int(cursor)
    if offset <= 0 or offset >= entry_count or offset % SKILL_PAGE_SIZE:
        raise ValueError("Invalid skills/list cursor")
    return offset


def get_skill(uri: str) -> dict[str, Any]:
    for entry in skill_entries():
        if entry["uri"] == uri:
            return {
                "resultType": "complete",
                "skill": entry,
                "ttlMs": SKILL_CACHE_TTL_MS,
                "cacheScope": SKILL_CACHE_SCOPE,
            }
    raise ValueError(f"Unknown UMRS skill URI {uri!r}")


def read_skill_resource(uri: str) -> str:
    for topic in skill_names():
        for path, content in _skill_files(_root().joinpath(topic)):
            if uri == f"skill://{topic}/{path}":
                return content.decode("utf-8")
    raise ValueError(f"Unknown UMRS skill resource URI {uri!r}")


def skill_resources() -> list[dict[str, str]]:
    legacy_resources = [
        {
            "uri": f"umrs://skills/{topic}",
            "name": f"UMRS {topic} procedure",
            "description": _frontmatter(
                read_skill(topic).encode("utf-8"), topic
            )["description"],
            "mimeType": "text/markdown",
        }
        for topic in SKILL_TOPICS
    ]
    skill_file_resources = []
    for entry in skill_entries():
        for item in entry["resources"]:
            name = entry["frontmatter"]["name"]
            if item["uri"] != entry["uri"]:
                name = item["uri"].rsplit("/", 1)[-1]
            skill_file_resources.append(
                {"uri": item["uri"], "name": name, "mimeType": "text/markdown"}
            )
    return legacy_resources + skill_file_resources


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
