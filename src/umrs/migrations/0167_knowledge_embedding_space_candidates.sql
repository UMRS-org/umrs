-- 0167: candidate embedding spaces (ADR-126 D-15).
--
-- An administrator may register a benchmark candidate before making it
-- writer-eligible. Candidates appear in registry listings, but the existing
-- writer guard resolves only active rows. Activation remains a separate verb.
--
-- Additive: existing active and retired rows are unchanged. Idempotent: the
-- CHECK is replaced only while it does not already allow 'candidate'.

DO $$ BEGIN
  IF NOT EXISTS (
    SELECT 1 FROM pg_constraint
    WHERE conrelid = 'knowledge_embedding_spaces'::regclass
      AND conname = 'knowledge_embedding_spaces_status_check'
      AND position('candidate' IN pg_get_constraintdef(oid)) > 0
  ) THEN
    ALTER TABLE knowledge_embedding_spaces
      DROP CONSTRAINT IF EXISTS knowledge_embedding_spaces_status_check;
    ALTER TABLE knowledge_embedding_spaces
      ADD CONSTRAINT knowledge_embedding_spaces_status_check
      CHECK (status IN ('active', 'candidate', 'retired'));
  END IF;
END $$;
