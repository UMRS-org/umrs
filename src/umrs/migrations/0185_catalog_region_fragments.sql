-- 0185 (ADR-082 D-2): canonical W3C media-fragment addresses for regions.
--
-- NULL is retained for legacy rows and incomplete anchors. CatalogRegion
-- derives the canonical address from complete coordinates when reading NULL;
-- this additive migration does not rewrite existing region records.

ALTER TABLE catalog_regions
    ADD COLUMN IF NOT EXISTS fragment TEXT;

COMMENT ON COLUMN catalog_regions.fragment IS
    'Canonical ADR-082 W3C #t=/#xywh= region address; NULL for legacy or incomplete anchors.';
