-- 0159 (alpha plan 2026-12-20, wave I-3): provenance of imported bytes.
--
-- ADR-131 D-4: every import lands through the intake, and provenance records
-- its origin in source_ref ({kind, source_id, lane, remote_path,
-- remote_version, remote_checksum}) under the generic source_kind
-- 'source_import'. Intake completion writes it for an upload record that
-- carries an origin. The old values stay allowed ('nextcloud' rows stay
-- readable). Idempotent: the CHECK is replaced only while it lacks the value.

DO $$ BEGIN
  IF NOT EXISTS (
    SELECT 1 FROM pg_constraint
    WHERE conname = 'object_provenance_source_kind_check'
      AND position('source_import' IN pg_get_constraintdef(oid)) > 0
  ) THEN
    ALTER TABLE object_provenance
      DROP CONSTRAINT IF EXISTS object_provenance_source_kind_check;
    ALTER TABLE object_provenance ADD CONSTRAINT object_provenance_source_kind_check
      CHECK (source_kind IN (
        'local_upload', 'nextcloud', 'source_import', 'step_output',
        'review_record', 'legacy'
      ));
  END IF;
END $$;
