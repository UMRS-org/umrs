"""Packaged skills export deterministically without overwriting user data."""

import filecmp
from importlib import resources

import pytest

from umrs_mcp.skills import export_skills, skill_names


def test_curated_catalog_is_explicit():
    assert skill_names() == ["umrs", "umrs-hpc", "umrs-knowledge", "umrs-workflows"]


def test_export_is_byte_exact_for_skill_documents(tmp_path):
    exported = export_skills(tmp_path / "skills")
    packaged = resources.files("umrs_mcp").joinpath("skills")
    for target in exported:
        source = packaged.joinpath(target.name, "SKILL.md")
        assert filecmp.cmp(source, target / "SKILL.md", shallow=False)
    reference = packaged.joinpath("umrs-workflows", "references", "workflow-bundle.md")
    exported_reference = (
        tmp_path / "skills" / "umrs-workflows" / "references" / "workflow-bundle.md"
    )
    assert filecmp.cmp(reference, exported_reference, shallow=False)


def test_export_refuses_to_overwrite_a_skill(tmp_path):
    destination = tmp_path / "skills"
    export_skills(destination)
    before = (destination / "umrs" / "SKILL.md").read_bytes()
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        export_skills(destination)
    assert (destination / "umrs" / "SKILL.md").read_bytes() == before
