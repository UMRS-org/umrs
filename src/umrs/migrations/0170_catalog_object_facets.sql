-- 0170 (ADR-082 D-1): scalar content identity and media facets for catalog objects.
--
-- These columns describe the existing catalog object plane. Regions, graph
-- nodes and typed predicates remain separate planes; node_id is only an
-- optional anchor and deliberately has no graph write or foreign key here.
-- ADD COLUMN with a constant default leaves existing rows readable without a
-- data backfill.

ALTER TABLE catalog_objects
    ADD COLUMN IF NOT EXISTS content_sha256 TEXT;

ALTER TABLE catalog_objects
    ADD COLUMN IF NOT EXISTS checksum_basis TEXT NOT NULL DEFAULT 'raw_bytes';

ALTER TABLE catalog_objects
    ADD COLUMN IF NOT EXISTS size_bytes BIGINT;

ALTER TABLE catalog_objects
    ADD COLUMN IF NOT EXISTS mime_type TEXT;

ALTER TABLE catalog_objects
    ADD COLUMN IF NOT EXISTS storage_ref TEXT;

ALTER TABLE catalog_objects
    ADD COLUMN IF NOT EXISTS asset_class TEXT NOT NULL DEFAULT 'unknown';

ALTER TABLE catalog_objects
    ADD COLUMN IF NOT EXISTS facets JSONB NOT NULL DEFAULT '{}'::jsonb;

ALTER TABLE catalog_objects
    ADD COLUMN IF NOT EXISTS facets_extractor TEXT;

ALTER TABLE catalog_objects
    ADD COLUMN IF NOT EXISTS node_id TEXT;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conrelid = 'catalog_objects'::regclass
          AND conname = 'catalog_objects_checksum_basis_check'
    ) THEN
        ALTER TABLE catalog_objects
            ADD CONSTRAINT catalog_objects_checksum_basis_check
            CHECK (checksum_basis IN ('raw_bytes', 'normalized_text'));
    END IF;
END $$;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conrelid = 'catalog_objects'::regclass
          AND conname = 'catalog_objects_storage_ref_check'
    ) THEN
        ALTER TABLE catalog_objects
            ADD CONSTRAINT catalog_objects_storage_ref_check
            CHECK (storage_ref IS NULL OR storage_ref ~ '^s3://[^/]+/.+');
    END IF;
END $$;
