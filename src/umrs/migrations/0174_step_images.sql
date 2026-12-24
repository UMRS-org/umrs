-- 0174 (ADR-110 D-3, slice I2b): registered self-service step images.
--
-- One row belongs to one owner and one immutable (name, tag). The archive
-- SHA-256 identifies the uploaded bytes; image_id, diff_ids and base_image_id
-- are the identities found by archive inspection. Repeating a registration
-- with the same archive SHA-256 changes nothing; a tag never moves to another
-- archive. size_bytes is the archive size charged to the owner's caps.
--
-- status is pending until archive verification records verified or rejected;
-- reasons keeps that decision's findings. pinned and last_used_at are registry
-- metadata for later retention. This table is not an execution allow-list:
-- registering or verifying a row does not make an image trusted by a site
-- (ADR-110 D-8).
--
-- Down (manual):
--   DROP TABLE IF EXISTS step_images;

CREATE TABLE IF NOT EXISTS step_images (
    owner           TEXT        NOT NULL,
    name            TEXT        NOT NULL,
    tag             TEXT        NOT NULL,
    image_id        TEXT        NOT NULL,
    archive_sha256  TEXT        NOT NULL,
    diff_ids        JSONB       NOT NULL DEFAULT '[]'::jsonb,
    base_image_id   TEXT,
    size_bytes      BIGINT      NOT NULL CHECK (size_bytes >= 0),
    status          TEXT        NOT NULL DEFAULT 'pending',
    reasons         JSONB       NOT NULL DEFAULT '[]'::jsonb,
    pinned          BOOLEAN     NOT NULL DEFAULT FALSE,
    last_used_at    TIMESTAMPTZ,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (owner, name, tag),
    CONSTRAINT step_images_status_check
        CHECK (status IN ('pending', 'verified', 'rejected'))
);

COMMENT ON TABLE step_images IS
    'ADR-110 D-3: owner-scoped registered step-image metadata; not an execution allow-list.';
