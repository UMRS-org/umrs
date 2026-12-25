-- 0180 (ADR-110 I2d): retain the registered object identity after checking.
-- archive_sha256 becomes the measured archive digest; object_version remains
-- the immutable S3 VersionId/ETag token used for idempotent registration.
ALTER TABLE step_images ADD COLUMN IF NOT EXISTS object_version TEXT;
UPDATE step_images SET object_version = archive_sha256 WHERE object_version IS NULL;
