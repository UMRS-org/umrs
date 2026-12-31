"""D-22/D-21 core validator defaults and named refusal classes.

The tests over real public hatch manifests live with that registry in
``mcp-servers/tests``; this standalone core suite needs no parent checkout.
"""

from __future__ import annotations

import pytest
from umrs.mcp.manifest import ManifestError, validate_manifest


def test_defaults_and_minimal_manifest():
    view = validate_manifest({"name": "x", "version": "0.1.0", "tools": ["t"]})
    caps = view["capabilities"]
    assert caps["transport"] == "stdio"
    assert caps["risk"] == "standard"
    assert caps["egress_allowlist"] == []
    assert caps["readonly_mounts"] == []
    assert caps["dangerous_tools"] == []


@pytest.mark.parametrize(
    "field,entries",
    [
        ("tools", [" t ", "t"]),
        ("capabilities.requires", [" site-cert ", "site-cert"]),
        (
            "capabilities.network.outbound",
            [" api.example.org ", "api.example.org"],
        ),
        ("capabilities.filesystem.readonly", [" /data ", "/data"]),
        ("capabilities.approval.dangerous_tools", [" t ", "t"]),
    ],
)
def test_duplicate_capability_entries_are_refused(field, entries):
    manifest = {"name": "x", "version": "1", "tools": ["t"]}
    target = manifest
    parts = field.split(".")
    for part in parts[:-1]:
        target = target.setdefault(part, {})
    target[parts[-1]] = entries

    with pytest.raises(ManifestError) as error:
        validate_manifest(manifest)

    assert field in str(error.value)


@pytest.mark.parametrize(
    "bad,reason",
    [
        ("not-a-dict", "JSON object"),
        ({}, "name"),
        ({"name": "x"}, "version"),
        ({"name": "x", "version": "1"}, "at least one tool"),
        (
            {"name": "x", "version": "1", "tools": ["t"], "capabilities": {"transport": "grpc"}},
            "transport",
        ),
        (
            {"name": "x", "version": "1", "tools": ["t"], "capabilities": {"risk": "wild"}},
            "risk",
        ),
        (
            {
                "name": "x",
                "version": "1",
                "tools": ["t"],
                "capabilities": {"approval": {"dangerous_tools": ["ghost"]}},
            },
            "absent from tools",
        ),
        (
            {
                "name": "x",
                "version": "1",
                "tools": ["t"],
                "capabilities": {"network": "not-an-object"},
            },
            "network must be an object",
        ),
    ],
)
def test_malformed_manifests_refuse_by_name(bad, reason):
    with pytest.raises(ManifestError, match=reason):
        validate_manifest(bad)


@pytest.mark.parametrize("section", ["capabilities", "network", "filesystem", "approval"])
@pytest.mark.parametrize("value", [[], ["not-an-object"]])
def test_capability_sections_must_be_objects(section, value):
    manifest = {"name": "x", "version": "1", "tools": ["t"]}
    if section == "capabilities":
        manifest["capabilities"] = value
    else:
        manifest["capabilities"] = {section: value}

    with pytest.raises(ManifestError, match=rf"{section} must be an object"):
        validate_manifest(manifest)


@pytest.mark.parametrize("field", ["transport", "risk"])
@pytest.mark.parametrize("value", [False, 0, [], {}, None])
def test_capability_choices_must_be_strings(field, value):
    manifest = {
        "name": "x",
        "version": "1",
        "tools": ["t"],
        "capabilities": {field: value},
    }

    with pytest.raises(ManifestError, match=rf"{field} must be a string"):
        validate_manifest(manifest)
