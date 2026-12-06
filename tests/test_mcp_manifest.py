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
