from __future__ import annotations

import io
from datetime import datetime, timedelta, timezone

import pytest
from catalog_store_fake import FakeCatalogMetaStore
from umrs.data_catalog.query import list_catalog_regions, read_catalog_object, search_catalog
from umrs.data_catalog.schema import CatalogObjectMeta, CatalogRegion, CatalogState

# NOTE (ADR-053): this file no longer registers module shadows — plain
# imports only. The historical _restore_sys_modules teardown was removed
# with the shadow harness: evicting real umrs.api entries is itself the
# non-idempotent-reimport poison class (prometheus double-register).


def _meta(
    s3_key: str,
    *,
    acl_scope: str,
    summary: str = "",
) -> CatalogObjectMeta:
    return CatalogObjectMeta(
        s3_key=s3_key,
        object_etag="etag",
        state=CatalogState.READY,
        owner="user-a",
        acl_scope=acl_scope,
        updated_at="2026-06-30T00:00:00Z",
        summary=summary or s3_key.rsplit("/", 1)[-1],
    )


def _store_with(*metas: CatalogObjectMeta) -> FakeCatalogMetaStore:
    store = FakeCatalogMetaStore()
    for meta in metas:
        project_id = meta.acl_scope or meta.s3_key.split("/", 1)[0]
        store.upsert(meta, project_id)
    return store


def _region(**overrides: object) -> CatalogRegion:
    payload = {
        "region_id": "region-1",
        "node_id": None,
        "content_sha256": "a" * 64,
        "region_kind": "media",
        "region_index": 0,
        "time_start_s": 1.25,
        "time_end_s": 4.5,
        "bbox": [10.0, 20.0, 30.0, 40.0],
        "page": 2,
        "polygon": [[10.0, 20.0], [30.0, 20.0], [30.0, 40.0]],
        "derived_from_key": "proj-1/media.mp4",
    }
    payload.update(overrides)
    return CatalogRegion.from_dict(payload)


class _AclS3Client:
    """Minimal S3 stub for catalog read ACL tests."""

    def __init__(
        self,
        *,
        object_bodies: dict[str, bytes] | None = None,
    ):
        self._object_bodies = object_bodies or {}
        self.calls = []

    def get_object(self, *, Bucket: str, Key: str, Range: str | None = None):
        self.calls.append(("get_object", Key))
        body = self._object_bodies.get(Key, b"")
        if Range is None:
            return {"Body": io.BytesIO(body)}
        start_raw, end_raw = Range.removeprefix("bytes=").split("-", 1)
        start = int(start_raw)
        end = int(end_raw)
        return {"Body": io.BytesIO(body[start : end + 1])}

    def head_object(self, *, Bucket: str, Key: str):
        self.calls.append(("head_object", Key))
        body = self._object_bodies.get(Key, b"")
        return {"ContentLength": len(body), "ETag": '"etag"'}


# ── search_catalog ACL ───────────────────────────────────────────────


def test_search_catalog_returns_only_callers_project():
    proj1 = _meta("proj-1/uploads/protein.csv", acl_scope="proj-1", summary="protein yield")
    proj2 = _meta("proj-2/uploads/secret.csv", acl_scope="proj-2", summary="protein secret")
    store = _store_with(proj1, proj2)

    hits = search_catalog(store, query="protein", project_id="proj-1")

    assert len(hits) == 1
    assert hits[0].meta.s3_key == "proj-1/uploads/protein.csv"


def test_search_catalog_empty_for_unrelated_project():
    other = _meta("proj-2/uploads/data.csv", acl_scope="proj-2", summary="batch results")
    store = _store_with(other)

    hits = search_catalog(store, query="batch", project_id="proj-1")

    assert hits == []


def test_search_catalog_allows_prefix_match_when_acl_scope_differs():
    """Objects under proj-1/ prefix are visible to proj-1 even if acl_scope is stale."""
    meta = _meta("proj-1/uploads/stale-acl.csv", acl_scope="legacy-scope", summary="stale acl")
    store = FakeCatalogMetaStore()
    store.upsert(meta, "proj-1")

    hits = search_catalog(store, query="stale", project_id="proj-1")

    assert len(hits) == 1
    assert hits[0].meta.s3_key == "proj-1/uploads/stale-acl.csv"


# ── read_catalog_object ACL ──────────────────────────────────────────


def test_read_catalog_object_denied_for_other_project():
    meta = _meta("proj-2/private.csv", acl_scope="proj-2")
    store = _store_with(meta)
    client = _AclS3Client()

    with pytest.raises(PermissionError, match="access denied"):
        read_catalog_object(
            client,
            "bucket",
            store,
            s3_key="proj-2/private.csv",
            project_id="proj-1",
        )


def test_read_catalog_object_denied_when_acl_scope_matches_but_key_prefix_does_not():
    """acl_scope alone is not enough — object key must live under project prefix."""
    meta = _meta("proj-2/mis-tagged.csv", acl_scope="proj-1")
    store = _store_with(meta)
    client = _AclS3Client()

    with pytest.raises(PermissionError, match="access denied"):
        read_catalog_object(
            client,
            "bucket",
            store,
            s3_key="proj-2/mis-tagged.csv",
            project_id="proj-1",
        )


def test_read_catalog_object_allowed_for_own_project():
    meta = _meta("proj-1/uploads/readable.csv", acl_scope="proj-1")
    store = _store_with(meta)
    client = _AclS3Client(object_bodies={"proj-1/uploads/readable.csv": b"hello"})

    payload = read_catalog_object(
        client,
        "bucket",
        store,
        s3_key="proj-1/uploads/readable.csv",
        project_id="proj-1",
    )

    assert payload["text"] == "hello"
    assert payload["meta"]["acl_scope"] == "proj-1"


def test_read_catalog_object_denied_when_meta_missing():
    store = FakeCatalogMetaStore()
    client = _AclS3Client()

    with pytest.raises(PermissionError, match="access denied"):
        read_catalog_object(
            client,
            "bucket",
            store,
            s3_key="proj-1/uploads/missing.csv",
            project_id="proj-1",
        )


# ── HTTP API ACL ─────────────────────────────────────────────────────


def _catalog_api_deps():
    pytest.importorskip("fastapi")

    # Plain imports (ADR-053): umrs.api.__init__ is a lazy __getattr__ shim
    # since Phase 1.3, so the spec-load shadow harness — whose stale module
    # objects poisoned sibling suites once, per the wave-13 comment below —
    # is obsolete and itself harmful. One canonical module object per name.
    import umrs.api.catalog as catalog_module
    import umrs.api.catalog_store as catalog_store_module
    import umrs.api.files as files_module
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    catalog_module.CatalogReadResponse.model_rebuild()
    catalog_router = catalog_module.router
    S3Config = files_module.S3Config
    get_s3_config = files_module.get_s3_config
    set_catalog_meta_store = catalog_store_module.set_catalog_meta_store

    class _StubS3Config(S3Config):
        def __init__(self, client: _AclS3Client):
            super().__init__()
            self._client = client
            self.bucket = "test-bucket"

        def get_client(self):
            return self._client

    def _catalog_test_app(
        s3_client: _AclS3Client,
        store: FakeCatalogMetaStore,
        project_s3_config=None,
    ) -> FastAPI:
        app = FastAPI()
        app.include_router(catalog_router)
        default_config = _StubS3Config(s3_client)
        app.dependency_overrides[get_s3_config] = lambda: default_config
        if project_s3_config is not None:
            app.dependency_overrides[files_module.get_project_s3_config] = (
                lambda: project_s3_config
            )
        set_catalog_meta_store(store)
        return app

    return FastAPI, TestClient, _catalog_test_app


def test_api_catalog_search_scoped_by_x_project_id_header():
    FastAPI, TestClient, _catalog_test_app = _catalog_api_deps()
    proj1 = _meta("proj-1/uploads/a.csv", acl_scope="proj-1", summary="alpha dataset")
    proj2 = _meta("proj-2/uploads/b.csv", acl_scope="proj-2", summary="alpha secret")
    store = _store_with(proj1, proj2)
    app = _catalog_test_app(_AclS3Client(), store)

    with TestClient(app) as client:
        response = client.get(
            "/umrs/catalog/search",
            params={"q": "alpha"},
            headers={"X-Project-ID": "proj-1"},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["project_id"] == "proj-1"
    assert len(body["results"]) == 1
    assert body["results"][0]["s3_key"] == "proj-1/uploads/a.csv"


def test_api_catalog_regions_scoped_by_project():
    _, TestClient, _catalog_test_app = _catalog_api_deps()
    own = _meta("proj-1/media.mp4", acl_scope="proj-1")
    other = _meta("proj-2/private.mp4", acl_scope="proj-2")
    store = _store_with(own, other)
    store.upsert_region(_region(), "proj-1")
    store.upsert_region(
        _region(region_id="other-region", derived_from_key=other.s3_key),
        "proj-2",
    )
    s3_client = _AclS3Client()
    app = _catalog_test_app(s3_client, store)

    with TestClient(app) as client:
        response = client.get(
            "/umrs/catalog/regions",
            params={
                "s3_key": own.s3_key,
                "time_start_s": 2.0,
                "time_end_s": 3.0,
                "bbox": "0,0,20,30",
                "limit": 1,
            },
            headers={"X-Project-ID": "proj-1"},
        )
        denied = client.get(
            "/umrs/catalog/regions",
            params={"s3_key": other.s3_key},
            headers={"X-Project-ID": "proj-1"},
        )

    assert response.status_code == 200
    body = response.json()
    assert body == {
        "project_id": "proj-1",
        "s3_key": own.s3_key,
        "regions": [_region().to_dict()],
    }
    assert store.region_calls == [
        {
            "project_id": "proj-1",
            "s3_key": own.s3_key,
            "limit": 1,
            "time_start_s": 2.0,
            "time_end_s": 3.0,
            "bbox": [0.0, 0.0, 20.0, 30.0],
        }
    ]
    assert (denied.status_code, denied.headers["x-platform-error-code"]) == (
        403,
        "catalog.forbidden",
    )
    assert s3_client.calls == []


def test_api_catalog_regions_forwards_region_kind():
    _, TestClient, _catalog_test_app = _catalog_api_deps()
    own = _meta("proj-1/media.mp4", acl_scope="proj-1")
    other = _meta("proj-2/private.mp4", acl_scope="proj-2")
    store = _store_with(own, other)
    media = _region(region_id="media", region_kind="media", region_index=0)
    text = _region(region_id="text", region_kind="text_span", region_index=1)
    store.upsert_region(media, "proj-1")
    store.upsert_region(text, "proj-1")
    store.upsert_region(_region(region_id="other", derived_from_key=other.s3_key), "proj-2")
    s3_client = _AclS3Client()
    app = _catalog_test_app(s3_client, store)

    with TestClient(app) as client:
        response = client.get(
            "/umrs/catalog/regions",
            params={"s3_key": own.s3_key, "region_kind": "text_span"},
            headers={"X-Project-ID": "proj-1"},
        )
        denied = client.get(
            "/umrs/catalog/regions",
            params={"s3_key": other.s3_key, "region_kind": "text_span"},
            headers={"X-Project-ID": "proj-1"},
        )

    assert response.status_code == 200
    assert response.json() == {
        "project_id": "proj-1",
        "s3_key": own.s3_key,
        "regions": [text.to_dict()],
    }
    assert store.region_calls == [
        {
            "project_id": "proj-1",
            "s3_key": own.s3_key,
            "limit": 100,
            "time_start_s": None,
            "time_end_s": None,
            "bbox": None,
            "region_kind": "text_span",
        }
    ]
    assert (denied.status_code, denied.headers["x-platform-error-code"]) == (
        403,
        "catalog.forbidden",
    )
    assert s3_client.calls == []


def test_api_catalog_regions_wall_clock_filters_and_normalizes_utc():
    _, TestClient, _catalog_test_app = _catalog_api_deps()
    own = _meta("proj-1/media.mp4", acl_scope="proj-1")
    store = _store_with(own)
    origin = datetime(2026, 1, 1, tzinfo=timezone.utc)
    regions = [
        _region(
            region_id="start-touch",
            region_index=0,
            time_start_s=10.0,
            time_end_s=20.0,
            time_origin=origin.isoformat(),
        ),
        _region(
            region_id="end-touch",
            region_index=1,
            time_start_s=-10.0,
            time_end_s=0.0,
            time_origin=origin.isoformat(),
        ),
        _region(
            region_id="disjoint",
            region_index=2,
            time_start_s=30.0,
            time_end_s=40.0,
            time_origin=origin.isoformat(),
        ),
        _region(region_id="null-origin", region_index=3, time_origin=None),
        _region(region_id="raw-t", region_index=4, time_origin="raw_t"),
        _region(
            region_id="naive-origin",
            region_index=5,
            time_origin="2026-01-01T00:00:00",
        ),
        _region(
            region_id="malformed-origin",
            region_index=6,
            time_origin="not-a-timestamp",
        ),
        _region(region_id="unknown-origin", region_index=7, time_origin="media_start"),
        _region(
            region_id="incomplete",
            region_index=8,
            time_origin=origin.isoformat(),
            time_start_s=None,
            time_end_s=None,
        ),
    ]
    for region in regions:
        store.upsert_region(region, "proj-1")
    app = _catalog_test_app(_AclS3Client(), store)
    wall_params = {
        "wall_start": "2026-01-01T02:00:00+02:00",
        "wall_end": "2026-01-01T02:00:10+02:00",
    }

    with TestClient(app) as client:
        response = client.get(
            "/umrs/catalog/regions",
            params={
                "s3_key": own.s3_key,
                "time_start_s": 0.0,
                "time_end_s": 10.0,
                "bbox": "0,0,20,30",
            }
            | wall_params,
            headers={"X-Project-ID": "proj-1"},
        )
        denied = client.get(
            "/umrs/catalog/regions",
            params={"s3_key": own.s3_key} | wall_params,
            headers={"X-Project-ID": "proj-2"},
        )

    assert response.status_code == 200
    payload = response.json()
    assert set(payload) == {"project_id", "s3_key", "regions"}
    assert payload["regions"] == [regions[0].to_dict(), regions[1].to_dict()]
    assert store.region_calls == [
        {
            "project_id": "proj-1",
            "s3_key": own.s3_key,
            "limit": 100,
            "time_start_s": 0.0,
            "time_end_s": 10.0,
            "bbox": [0.0, 0.0, 20.0, 30.0],
            "wall_start": origin,
            "wall_end": origin + timedelta(seconds=10),
        }
    ]
    assert (denied.status_code, denied.headers["x-platform-error-code"]) == (
        403,
        "catalog.forbidden",
    )


@pytest.mark.parametrize(
    "wall_params",
    [
        {"wall_start": "2026-01-01T00:00:00Z"},
        {"wall_end": "2026-01-01T00:00:00Z"},
        {"wall_start": "2026-01-01T00:00:00", "wall_end": "2026-01-01T00:00:10Z"},
        {"wall_start": "2026-01-01T00:00:00Z", "wall_end": "2026-01-01T00:00:10"},
        {"wall_start": "2026-01-01T00:00:10Z", "wall_end": "2026-01-01T00:00:00Z"},
    ],
)
def test_api_catalog_regions_wall_clock_rejects_invalid_bounds_before_store_read(
    wall_params, monkeypatch
):
    _, TestClient, _catalog_test_app = _catalog_api_deps()
    own = _meta("proj-1/media.mp4", acl_scope="proj-1")
    store = _store_with(own)
    app = _catalog_test_app(_AclS3Client(), store)

    def unexpected_read(*args, **kwargs):
        raise AssertionError("invalid wall-clock bounds reached the store")

    monkeypatch.setattr(store, "get", unexpected_read)
    monkeypatch.setattr(store, "list_regions", unexpected_read)

    with TestClient(app) as client:
        response = client.get(
            "/umrs/catalog/regions",
            params={"s3_key": own.s3_key} | wall_params,
            headers={"X-Project-ID": "proj-1"},
        )

    assert (response.status_code, response.headers["x-platform-error-code"]) == (
        422,
        "catalog.unprocessable",
    )
    assert store.region_calls == []


@pytest.mark.parametrize(
    "wall_range",
    [
        {"wall_start": datetime(2026, 1, 1, tzinfo=timezone.utc)},
        {"wall_end": datetime(2026, 1, 1, tzinfo=timezone.utc)},
        {
            "wall_start": datetime(2026, 1, 1),
            "wall_end": datetime(2026, 1, 1, tzinfo=timezone.utc),
        },
        {
            "wall_start": datetime(2026, 1, 1, tzinfo=timezone.utc),
            "wall_end": datetime(2026, 1, 1),
        },
        {
            "wall_start": datetime(2026, 1, 1, 0, 0, 10, tzinfo=timezone.utc),
            "wall_end": datetime(2026, 1, 1, tzinfo=timezone.utc),
        },
    ],
)
def test_list_catalog_regions_wall_clock_validation_precedes_store_read(
    monkeypatch, wall_range
):
    store = FakeCatalogMetaStore()

    def unexpected_read(*args, **kwargs):
        raise AssertionError("invalid wall-clock bounds reached the store")

    monkeypatch.setattr(store, "get", unexpected_read)
    monkeypatch.setattr(store, "list_regions", unexpected_read)

    with pytest.raises(ValueError, match="wall"):
        list_catalog_regions(
            store,
            project_id="proj-1",
            s3_key="proj-1/media.mp4",
            **wall_range,
        )


def test_list_catalog_regions_without_wall_clock_keeps_legacy_store_call():
    own = _meta("proj-1/media.mp4", acl_scope="proj-1")
    store = _store_with(own)
    region = _region()
    store.upsert_region(region, "proj-1")

    assert list_catalog_regions(store, project_id="proj-1", s3_key=own.s3_key) == [region]
    assert store.region_calls == [
        {
            "project_id": "proj-1",
            "s3_key": own.s3_key,
            "limit": 100,
            "time_start_s": None,
            "time_end_s": None,
            "bbox": None,
        }
    ]


def test_api_catalog_regions_rejects_invalid_filters_without_raw_reads():
    _, TestClient, _catalog_test_app = _catalog_api_deps()
    own = _meta("proj-1/media.mp4", acl_scope="proj-1")
    store = _store_with(own)
    store.upsert_region(_region(), "proj-1")
    s3_client = _AclS3Client()
    app = _catalog_test_app(s3_client, store)

    with TestClient(app) as client:
        responses = [
            client.get(
                "/umrs/catalog/regions",
                params={"s3_key": own.s3_key, **params},
                headers={"X-Project-ID": "proj-1"},
            )
            for params in (
                {"time_start_s": 2.0},
                {"time_start_s": 5.0, "time_end_s": 1.0},
                {"time_start_s": "nan", "time_end_s": 2.0},
                {"bbox": "1,2,3"},
                {"bbox": "1,2,not-a-number,4"},
                {"bbox": "4,2,3,5"},
                {"bbox": "0,0,inf,4"},
            )
        ]
        missing = client.get(
            "/umrs/catalog/regions",
            params={"s3_key": "proj-1/missing.mp4"},
            headers={"X-Project-ID": "proj-1"},
        )

    assert [(r.status_code, r.headers["x-platform-error-code"]) for r in responses] == [
        (422, "catalog.unprocessable")
    ] * 7
    assert (missing.status_code, missing.headers["x-platform-error-code"]) == (
        403,
        "catalog.forbidden",
    )
    assert s3_client.calls == []


def test_api_catalog_read_returns_403_for_cross_project_key():
    _, TestClient, _catalog_test_app = _catalog_api_deps()
    meta = _meta("proj-2/private.csv", acl_scope="proj-2")
    store = _store_with(meta)
    app = _catalog_test_app(_AclS3Client(), store)

    with TestClient(app) as client:
        response = client.get(
            "/umrs/catalog/read",
            params={"s3_key": "proj-2/private.csv"},
            headers={"X-Project-ID": "proj-1"},
        )

    assert response.status_code == 403
    assert "access denied" in response.json()["detail"].lower()


def test_api_catalog_read_returns_200_for_own_project_key():
    _, TestClient, _catalog_test_app = _catalog_api_deps()
    meta = _meta("proj-1/uploads/ok.csv", acl_scope="proj-1")
    store = _store_with(meta)
    app = _catalog_test_app(
        _AclS3Client(object_bodies={"proj-1/uploads/ok.csv": b"ok-data"}),
        store,
    )

    with TestClient(app) as client:
        response = client.get(
            "/umrs/catalog/read",
            params={"s3_key": "proj-1/uploads/ok.csv"},
            headers={"X-Project-ID": "proj-1"},
        )

    assert response.status_code == 200
    assert response.json()["text"] == "ok-data"


def test_api_catalog_read_uses_project_bound_storage(monkeypatch):
    _, TestClient, _catalog_test_app = _catalog_api_deps()

    import boto3
    import umrs.api.catalog as catalog_module
    from umrs.shared.storage.project_storage import ProjectS3Config, parse_s3_url

    bound_config = ProjectS3Config(
        parse_s3_url(
            "http://bound-access:bound-secret@bound-store.test:9000/bound-bucket"
        )
    )
    bound_client = _AclS3Client(
        object_bodies={"proj-1/uploads/ok.csv": b"bound-data"}
    )
    store = _store_with(_meta("proj-1/uploads/ok.csv", acl_scope="proj-1"))
    app = _catalog_test_app(
        _AclS3Client(object_bodies={}), store, project_s3_config=bound_config
    )
    client_calls = []
    read_calls = []
    real_read = catalog_module.read_catalog_object

    def fake_boto3_client(service_name, **kwargs):
        client_calls.append((service_name, kwargs))
        return bound_client

    def recording_read(*args, **kwargs):
        read_calls.append((args, kwargs))
        return real_read(*args, **kwargs)

    monkeypatch.setattr(boto3, "client", fake_boto3_client)
    monkeypatch.setattr(catalog_module, "read_catalog_object", recording_read)

    with TestClient(app) as client:
        response = client.get(
            "/umrs/catalog/read",
            params={"s3_key": "proj-1/uploads/ok.csv"},
            headers={"X-Project-ID": "proj-1"},
        )

    assert response.status_code == 200
    assert response.json()["text"] == "bound-data"
    assert len(client_calls) == 1
    service_name, client_kwargs = client_calls[0]
    assert service_name == "s3"
    assert client_kwargs["endpoint_url"] == "http://bound-store.test:9000"
    assert client_kwargs["aws_access_key_id"] == "bound-access"
    assert client_kwargs["aws_secret_access_key"] == "bound-secret"
    assert read_calls[0][0][:2] == (bound_client, "bound-bucket")


def test_api_catalog_read_uses_default_storage_for_unbound_project(monkeypatch):
    _, TestClient, _catalog_test_app = _catalog_api_deps()

    import umrs.api.catalog as catalog_module
    from umrs.shared.storage import project_storage

    default_client = _AclS3Client(
        object_bodies={"proj-1/uploads/ok.csv": b"default-data"}
    )
    store = _store_with(_meta("proj-1/uploads/ok.csv", acl_scope="proj-1"))
    app = _catalog_test_app(default_client, store)
    resolve_calls = []
    read_calls = []
    real_read = catalog_module.read_catalog_object

    def resolve_unbound(bucket, project_id, *, default):
        resolve_calls.append((bucket, project_id, default))
        return None

    def recording_read(*args, **kwargs):
        read_calls.append((args, kwargs))
        return real_read(*args, **kwargs)

    monkeypatch.setattr(project_storage, "resolve_bucket_store", resolve_unbound)
    monkeypatch.setattr(catalog_module, "read_catalog_object", recording_read)

    with TestClient(app) as client:
        response = client.get(
            "/umrs/catalog/read",
            params={"s3_key": "proj-1/uploads/ok.csv"},
            headers={"X-Project-ID": "proj-1"},
        )

    assert response.status_code == 200
    assert response.json()["text"] == "default-data"
    assert len(resolve_calls) == 1
    assert resolve_calls[0][:2] == (None, "proj-1")
    assert read_calls[0][0][:2] == (default_client, "test-bucket")


def test_api_catalog_read_refuses_unreadable_project_storage(monkeypatch):
    _, TestClient, _catalog_test_app = _catalog_api_deps()

    import umrs.api.catalog as catalog_module
    from umrs.shared.storage import project_storage
    from umrs.shared.storage.project_storage import ProjectStorageUnavailable
    from umrs.shared.storage.s3_config import get_s3_config

    default_client = _AclS3Client(
        object_bodies={"proj-1/uploads/ok.csv": b"default-data"}
    )
    store = _store_with(_meta("proj-1/uploads/ok.csv", acl_scope="proj-1"))
    app = _catalog_test_app(default_client, store)
    default_config = app.dependency_overrides[get_s3_config]()
    default_client_calls = []
    read_calls = []

    def resolve_unreadable(bucket, project_id, *, default):
        raise ProjectStorageUnavailable("registry unreadable")

    def recording_default_client():
        default_client_calls.append(default_config)
        return default_client

    def unexpected_read(*args, **kwargs):
        read_calls.append((args, kwargs))
        raise AssertionError("catalog read must not use the default store")

    monkeypatch.setattr(project_storage, "resolve_bucket_store", resolve_unreadable)
    monkeypatch.setattr(default_config, "get_client", recording_default_client)
    monkeypatch.setattr(catalog_module, "read_catalog_object", unexpected_read)

    with TestClient(app) as client:
        response = client.get(
            "/umrs/catalog/read",
            params={"s3_key": "proj-1/uploads/ok.csv"},
            headers={"X-Project-ID": "proj-1"},
        )

    assert response.status_code == 503
    assert response.headers["x-platform-error-code"] == "projects.unavailable"
    assert "registry unreadable" in response.json()["detail"]
    assert default_client_calls == []
    assert read_calls == []


def test_api_catalog_stats_returns_counts_by_state_and_modality():
    _, TestClient, _catalog_test_app = _catalog_api_deps()
    proj1_csv = _meta(
        "proj-1/uploads/a.csv",
        acl_scope="proj-1",
        summary="alpha dataset",
    )
    proj1_csv.detected_modality = "structured"
    proj1_png = _meta(
        "proj-1/uploads/b.png",
        acl_scope="proj-1",
        summary="microscopy",
    )
    proj1_png.detected_modality = "image"
    proj1_png.state = CatalogState.PENDING
    store = _store_with(proj1_csv, proj1_png)
    app = _catalog_test_app(_AclS3Client(), store)

    with TestClient(app) as client:
        response = client.get(
            "/umrs/catalog/stats",
            headers={"X-Project-ID": "proj-1"},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["project_id"] == "proj-1"
    assert body["object_count"] == 2
    assert body["states"]["ready"] == 1
    assert body["states"]["pending"] == 1
    assert body["modalities"]["structured"] == 1
    assert body["modalities"]["image"] == 1


def test_api_catalog_search_returns_503_when_store_uninitialized():
    pytest.importorskip("fastapi")

    import umrs.api.catalog as catalog_module
    import umrs.api.catalog_store as catalog_store_module
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    prior_store = catalog_store_module.get_optional_catalog_meta_store()
    catalog_store_module.set_catalog_meta_store(None)
    try:
        app = FastAPI()
        app.include_router(catalog_module.router)

        with TestClient(app) as client:
            response = client.get(
                "/umrs/catalog/search",
                params={"q": "alpha"},
                headers={"X-Project-ID": "proj-1"},
            )

        assert response.status_code == 503
        assert "not initialized" in response.json()["detail"].lower()
    finally:
        # Hand state back honestly.
        catalog_store_module.set_catalog_meta_store(prior_store)
