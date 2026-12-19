-- 0158 (alpha plan 2026-12-20, wave I-2): the S3 multipart upload of an
-- intake upload record.
--
-- Relay parts (PUT /umrs/uploads/manifests/{id}/parts/{n}, at most 64 MiB,
-- header X-Part-SHA256) stream through UMRS into one native S3 multipart
-- upload in the record's own bucket (ADR-115 D-5, ADR-128 D-2). The upload is
-- created with the first part and its id kept here; it is set once, and an
-- abort (DELETE) aborts it. parts_detail holds, per part number, the ETag S3
-- returned, the size and the SHA-256 UMRS computed while receiving the part.

ALTER TABLE intake_upload_manifests
    ADD COLUMN IF NOT EXISTS s3_upload_id TEXT;
