-- 0157 (alpha plan 2026-12-20, wave I-1): the intake upload record.
--
-- An intake manifest becomes the one upload record (ADR-115 D-5, ADR-128 D-2):
-- the owned bucket (target_bucket, 0065) and raw key (target_key), the
-- declared size and SHA-256, the part size, an optional batch, the transfer
-- mode (relay | direct, by site policy), the origin of the bytes (ADR-131
-- D-4: {kind, source_id, lane, remote_path, remote_version, remote_checksum})
-- and the bytes it reserved in the disk ledger (decision A6: reserve at
-- create, release on abort or TTL, settle at completion). Rows of the legacy
-- form keep sha256_declared NULL.

ALTER TABLE intake_upload_manifests
    ADD COLUMN IF NOT EXISTS size_declared BIGINT,
    ADD COLUMN IF NOT EXISTS sha256_declared TEXT,
    ADD COLUMN IF NOT EXISTS part_size BIGINT,
    ADD COLUMN IF NOT EXISTS content_type TEXT,
    ADD COLUMN IF NOT EXISTS batch_id TEXT,
    ADD COLUMN IF NOT EXISTS mode TEXT NOT NULL DEFAULT 'relay',
    ADD COLUMN IF NOT EXISTS origin JSONB,
    ADD COLUMN IF NOT EXISTS reserved_bytes BIGINT NOT NULL DEFAULT 0,
    ADD COLUMN IF NOT EXISTS client_relpath TEXT,
    ADD COLUMN IF NOT EXISTS root_label TEXT,
    ADD COLUMN IF NOT EXISTS client_mtime DOUBLE PRECISION;

-- The states of the record: the 0065 ones, `aborted` (owner DELETE, this
-- wave), and the ones completion, verification and the TTL janitor write
-- (waves I-3: verifying, verified, mismatch, expired).
DO $$ BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_constraint
                 WHERE conname = 'intake_upload_manifests_status_check') THEN
    ALTER TABLE intake_upload_manifests ADD CONSTRAINT intake_upload_manifests_status_check
      CHECK (status IN ('uploading', 'assembled', 'failed', 'aborted',
                        'verifying', 'verified', 'mismatch', 'expired'));
  END IF;
  IF NOT EXISTS (SELECT 1 FROM pg_constraint
                 WHERE conname = 'intake_upload_manifests_mode_check') THEN
    ALTER TABLE intake_upload_manifests ADD CONSTRAINT intake_upload_manifests_mode_check
      CHECK (mode IN ('relay', 'direct'));
  END IF;
  IF NOT EXISTS (SELECT 1 FROM pg_constraint
                 WHERE conname = 'intake_upload_manifests_reserved_check') THEN
    ALTER TABLE intake_upload_manifests ADD CONSTRAINT intake_upload_manifests_reserved_check
      CHECK (reserved_bytes >= 0);
  END IF;
END $$;

-- The list route filters by owner (and bucket, status, batch).
CREATE INDEX IF NOT EXISTS intake_upload_manifests_owner_idx
    ON intake_upload_manifests (owner, status, created_at DESC);

CREATE INDEX IF NOT EXISTS intake_upload_manifests_batch_idx
    ON intake_upload_manifests (batch_id)
    WHERE batch_id IS NOT NULL;

-- Disk-ledger reservations: one row per open upload, keyed by its manifest
-- id. A reservation counts against the limit of later reservations; it is
-- deleted when the upload is aborted or expires, or settled into
-- user_disk_usage at completion.
CREATE TABLE IF NOT EXISTS user_disk_reservations (
    reservation_id  TEXT PRIMARY KEY,
    user_id         TEXT NOT NULL,
    bytes           BIGINT NOT NULL CHECK (bytes >= 0),
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS user_disk_reservations_user_idx
    ON user_disk_reservations (user_id);

COMMENT ON TABLE user_disk_reservations IS
    'Bytes held by open intake uploads (alpha plan decision A6): reserved at create, released on abort or TTL, settled into user_disk_usage at completion.';
