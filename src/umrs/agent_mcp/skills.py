"""Packaged procedural Agent Skills exposed as MCP resources."""

from __future__ import annotations

from importlib import resources

SKILL_TOPICS = ("platform", "workflows", "knowledge", "compute")


def read_skill(topic: str) -> str:
    if topic not in SKILL_TOPICS:
        raise ValueError(f"Unknown UMRS skill {topic!r}; choose from {SKILL_TOPICS}")
    skill = resources.files("umrs.agent_mcp").joinpath("skills", topic, "SKILL.md")
    return skill.read_text(encoding="utf-8")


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
