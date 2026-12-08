"""Curated native skills export byte-exactly and never overwrite user data."""

from __future__ import annotations

import filecmp
from importlib import resources

import pytest
from umrs.agent_mcp.skills import SKILL_TOPICS, export_skills, skill_names


def test_curated_catalog_uses_the_native_resource_paths():
    assert skill_names() == ["compute", "knowledge", "platform", "workflows"]
    assert set(SKILL_TOPICS) == set(skill_names())


def test_export_is_byte_exact_for_skill_documents_and_references(tmp_path):
    exported = export_skills(tmp_path / "skills")
    packaged = resources.files("umrs.agent_mcp").joinpath("skills")
    for target in exported:
        source = packaged.joinpath(target.name, "SKILL.md")
        assert filecmp.cmp(source, target / "SKILL.md", shallow=False)
    reference = packaged.joinpath("workflows", "references", "workflow-bundle.md")
    exported_reference = tmp_path / "skills" / "workflows" / "references" / "workflow-bundle.md"
    assert filecmp.cmp(reference, exported_reference, shallow=False)


def test_export_refuses_to_overwrite_a_skill(tmp_path):
    destination = tmp_path / "skills"
    export_skills(destination)
    before = (destination / "platform" / "SKILL.md").read_bytes()
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        export_skills(destination)
    assert (destination / "platform" / "SKILL.md").read_bytes() == before


def test_skills_name_real_tools_and_keep_human_commit_out_of_mcp():
    texts = {
        topic: resources.files("umrs.agent_mcp")
        .joinpath("skills", topic, "SKILL.md")
        .read_text(encoding="utf-8")
        for topic in SKILL_TOPICS
    }
    required = (
        ("compute", "model_get"),
        ("compute", "job_receipt"),
        ("platform", "workflow_commit"),
        ("platform", "not an MCP tool"),
        ("knowledge", "knowledge_propose"),
        ("workflows", "UMRS_MCP_UPLOAD_ROOTS"),
    )
    assert (
        all(term in texts[topic] for topic, term in required),
        all("BEGIN PRIVATE KEY" not in text and "://home/" not in text for text in texts.values()),
    ) == (True, True)
