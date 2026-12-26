-- 0182 (ADR-082 D-2): data-only media, page, polygon and time regions.
--
-- Regions are catalogue sub-objects.  They may point at an existing
-- knowledge_nodes row, but this migration neither creates graph nodes nor
-- starts media-probe execution.  derived_from_key identifies the source
-- catalog_objects row; content_sha256 and the extractor fields retain the
-- provenance of the region extraction.  Existing catalog_objects rows are
-- not read, updated or backfilled.

CREATE TABLE IF NOT EXISTS catalog_regions (
    region_id         TEXT PRIMARY KEY,
    project_id        TEXT NOT NULL,
    node_id           TEXT,
    content_sha256    TEXT NOT NULL,
    region_kind       TEXT NOT NULL,
    region_index      INTEGER NOT NULL,
    time_start_s      DOUBLE PRECISION,
    time_end_s        DOUBLE PRECISION,
    time_origin       TEXT,
    time_basis        TEXT,
    bbox              JSONB,
    page              INTEGER,
    polygon           JSONB,
    confidence        DOUBLE PRECISION,
    extractor         TEXT,
    extractor_version TEXT,
    derived_from_key  TEXT,
    attrs             JSONB NOT NULL DEFAULT '{}'::jsonb,
    CONSTRAINT catalog_regions_node_fk
        FOREIGN KEY (node_id) REFERENCES knowledge_nodes(node_id)
        ON DELETE SET NULL,
    CONSTRAINT catalog_regions_asset_fk
        FOREIGN KEY (project_id, derived_from_key)
        REFERENCES catalog_objects(project_id, s3_key)
        ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_catalog_regions_project
    ON catalog_regions (project_id);

CREATE INDEX IF NOT EXISTS idx_catalog_regions_asset
    ON catalog_regions (project_id, derived_from_key);

CREATE INDEX IF NOT EXISTS idx_catalog_regions_content_sha256
    ON catalog_regions (content_sha256);

CREATE INDEX IF NOT EXISTS idx_catalog_regions_node
    ON catalog_regions (node_id) WHERE node_id IS NOT NULL;

COMMENT ON TABLE catalog_regions IS
    'ADR-082 D-2 data-only catalog media, page, polygon and time anchors with extractor provenance; not graph nodes.';
