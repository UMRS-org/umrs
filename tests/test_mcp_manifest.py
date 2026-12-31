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


def _manifest_with(path, entries):
    manifest = {"name": "x", "version": "1", "tools": ["t"]}
    target = manifest
    for part in path[:-1]:
        target = target.setdefault(part, {})
    target[path[-1]] = entries
    return manifest


def _assert_refused(manifest, field, limit):
    with pytest.raises(ManifestError) as refused:
        validate_manifest(manifest)
    assert field in str(refused.value)
    assert str(limit) in str(refused.value)


def _check_list_limits(path):
    field = ".".join(path)
    entries = [f"entry-{index}" for index in range(257)]
    _assert_refused(_manifest_with(path, entries), field, 256)
    _assert_refused(_manifest_with(path, ["é" * 2048 + "x"]), field, 4096)


def _check_scalar_limit(field, limit):
    manifest = {"name": "x", "version": "1", "tools": ["t"], "capabilities": {}}
    target = manifest if field in ("name", "version") else manifest["capabilities"]
    target[field] = "é" * (limit // 2) + "x"
    _assert_refused(manifest, field, limit)


def _check_boundary_normalization():
    tools, requires, outbound, readonly = _boundary_lists()
    manifest = {
        "name": " " + "é" * 128 + " ",
        "version": " " + "é" * 128 + " ",
        "tools": [f" {entry} " for entry in tools],
        "capabilities": {
            "requires": [f" {entry} " for entry in requires],
            "network": {"outbound": [f" {entry} " for entry in outbound]},
            "filesystem": {"readonly": [f" {entry} " for entry in readonly]},
            "approval": {"dangerous_tools": [f" {entry} " for entry in tools]},
        },
    }
    view = validate_manifest(manifest)
    _assert_boundary_view(view, tools, requires, outbound, readonly)


def _boundary_lists():
    long_string = "é" * 2048
    tools = [f"tool-{i}" for i in range(256)]
    requires = [f"requirement-{i}" for i in range(256)]
    outbound = [f"domain-{i}" for i in range(256)]
    readonly = [f"/data/{i}" for i in range(256)]
    for entries in (tools, requires, outbound, readonly):
        entries[0] = long_string
    return tools, requires, outbound, readonly


def _assert_boundary_view(view, tools, requires, outbound, readonly):
    assert view["name"] == "é" * 128
    assert view["version"] == "é" * 128
    assert view["tools"] == tools
    assert view["capabilities"]["requires"] == requires
    assert view["capabilities"]["egress_allowlist"] == outbound
    assert view["capabilities"]["readonly_mounts"] == readonly
    assert view["capabilities"]["dangerous_tools"] == tools


def test_manifest_collection_and_string_limits():
    fields = (
        ("tools",),
        ("capabilities", "requires"),
        ("capabilities", "network", "outbound"),
        ("capabilities", "filesystem", "readonly"),
        ("capabilities", "approval", "dangerous_tools"),
    )
    for path in fields:
        _check_list_limits(path)
    for field in ("name", "version"):
        _check_scalar_limit(field, 256)
    for field in ("transport", "risk"):
        _check_scalar_limit(field, 4096)
    _check_boundary_normalization()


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
