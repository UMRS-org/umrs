"""Artifact-route caller-scope binding (M10 MED-HIGH).

Pre-fix every artifact route was anonymous: project filter honored
verbatim, mutations executed by UUID alone — any sidecar-reachable caller
could enumerate/read/overwrite/delete any project's artifacts (same
pattern family as '''wave-1 artifact-routes conn-pool fix post-state''').
"""

from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from umrs.api import artifact_routes as ar
from umrs.artifact_registry.models import ArtifactLineageEdge


def _art(project_id, artifact_id=None):
    from umrs.artifact_registry.models import Artifact

    return Artifact(
        id=artifact_id,
        artifact_type="file",
        name="x",
        owner_id=None,
        project_id=project_id,
        uri="s3://b/k",
        bucket="b",
        s3_key="k",
        size_bytes=1,
        checksum=None,
        metadata={},
        execution_id=None,
        workflow_id=None,
        job_id=None,
        version=1,
    )


class TestScopeCheckedProject:
    def test_caller_project_forced_for_non_admin(self):
        assert ar._scope_checked_project("proj-a", False, "evil-proj") == "proj-a"

    def test_requested_filter_honored_when_admin(self):
        assert ar._scope_checked_project("proj-a", True, "other-proj") == "other-proj"

    def test_admin_may_unscope(self):
        assert ar._scope_checked_project("proj-a", True, None) is None


class TestArtifactScope:
    def test_matching_project_allows(self):
        ar._require_artifact_scope(_art("proj-a"), "proj-a", False)

    def test_other_project_denied_as_404(self):
        with pytest.raises(HTTPException) as exc:
            ar._require_artifact_scope(_art("proj-b"), "proj-a", False)
        assert exc.value.status_code == 404

    def test_admin_permitted_everywhere(self):
        ar._require_artifact_scope(_art("proj-b"), "proj-a", True)

    def test_none_artifact_forces_404(self):
        with pytest.raises(HTTPException) as exc:
            ar._require_artifact_scope(None, "proj-a", False)
        assert exc.value.status_code == 404


def test_lineage_does_not_cross_project_boundary(monkeypatch):
    names = (
        "root",
        "parent",
        "grandparent",
        "foreign_parent",
        "foreign_child",
        "foreign_intermediate",
        "hidden_descendant",
    )
    ids = {name: uuid.UUID(int=index) for index, name in enumerate(names, 1)}
    projects = {
        "root": "proj-a",
        "parent": "proj-a",
        "grandparent": "proj-a",
        "foreign_parent": "proj-b",
        "foreign_child": "proj-b",
        "foreign_intermediate": "proj-b",
        "hidden_descendant": "proj-a",
    }
    artifacts = {ids[name]: _art(projects[name], ids[name]) for name in names}
    edges = [
        ArtifactLineageEdge(ids["root"], ids["parent"], "derived_from"),
        ArtifactLineageEdge(ids["root"], ids["foreign_parent"], "derived_from"),
        ArtifactLineageEdge(ids["parent"], ids["grandparent"], "copied_from"),
        ArtifactLineageEdge(ids["foreign_parent"], ids["foreign_child"], "imported_from"),
        ArtifactLineageEdge(ids["grandparent"], ids["foreign_intermediate"], "derived_from"),
        ArtifactLineageEdge(ids["foreign_intermediate"], ids["hidden_descendant"], "derived_from"),
    ]
    depths = []

    def lineage(_artifact_id, depth=3):
        depths.append(depth)
        return list(edges if depth == 3 else edges[:2])

    store = SimpleNamespace(
        get=artifacts.get,
        lineage=lineage,
        close=lambda: None,
    )
    pool = SimpleNamespace(getconn=lambda: None, putconn=lambda _conn: None)
    monkeypatch.setattr(ar, "get_optional_job_store", lambda: SimpleNamespace(db_pool=pool))
    monkeypatch.setattr(ar, "ArtifactStore", lambda *_args, **_kwargs: store)

    def serialized(selected_edges):
        return [
            {
                "artifact_id": str(edge.artifact_id),
                "parent_artifact_id": str(edge.parent_artifact_id),
                "relation": edge.relation,
            }
            for edge in selected_edges
        ]

    shallow = asyncio.run(ar.get_lineage(str(ids["root"]), 1, "proj-a", False))
    assert shallow == serialized([edges[0]])

    result = asyncio.run(ar.get_lineage(str(ids["root"]), 3, "proj-a", False))
    assert result == serialized([edges[0], edges[2]])

    admin_result = asyncio.run(ar.get_lineage(str(ids["root"]), 3, "proj-a", True))
    assert admin_result == serialized(edges)
    assert depths == [1, 3, 3]
