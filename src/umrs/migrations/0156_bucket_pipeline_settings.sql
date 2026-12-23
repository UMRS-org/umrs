-- 0156 (parent ADR-128, step A3): pipeline settings of a bucket made through
-- the API.
--
-- The object pipeline knew a bucket only from a user config file. The owner of
-- a `user_buckets` row can now set `{"modality", "task", "model"}` with
-- `PUT /umrs/buckets/{bucket}/pipeline`; the server reads the rows again at
-- start and at every configuration reload. `model` names a preset of the
-- server, never a path or a URL. NULL: the pipeline does not index the bucket.

ALTER TABLE user_buckets
    ADD COLUMN IF NOT EXISTS pipeline JSONB;

COMMENT ON COLUMN user_buckets.pipeline IS
    'Object pipeline settings set through the API: modality, task, model (preset name). NULL = not indexed. A user config file entry for the same bucket wins.';
