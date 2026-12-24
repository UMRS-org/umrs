-- 0168: the 'deleted' knowledge event (ADR-118 D-4).
--
-- Every knowledge artifact delete records one event in the transaction that
-- deletes. 0056 allowed only the ingestion types and required a job, and a
-- delete is a person's request, not a job's. So the type list gains
-- 'deleted', and job_id and attempt_id may be NULL for that type alone.
--
-- artifact_id is a foreign key (ON DELETE SET NULL), so a deleted artifact's
-- event names it in details: {artifact_id, project_id, scope, graph_ids,
-- actor}; scope is 'artifact', or 'contribution' when only the actor's own
-- contribution was removed. graph_ids may name a graph the reader of an event
-- may not read: a reader filters on it.
--
-- Additive: every existing row and every older writer stays valid.
-- Idempotent: each CHECK is replaced only while it lacks the new rule.

ALTER TABLE knowledge_events ALTER COLUMN job_id DROP NOT NULL;
ALTER TABLE knowledge_events ALTER COLUMN attempt_id DROP NOT NULL;

DO $$ BEGIN
  IF NOT EXISTS (
    SELECT 1 FROM pg_constraint
    WHERE conrelid = 'knowledge_events'::regclass
      AND conname = 'knowledge_events_event_type_check'
      AND position('deleted' IN pg_get_constraintdef(oid)) > 0
  ) THEN
    ALTER TABLE knowledge_events
      DROP CONSTRAINT IF EXISTS knowledge_events_event_type_check;
    ALTER TABLE knowledge_events ADD CONSTRAINT knowledge_events_event_type_check
      CHECK (event_type IN (
        'parsed', 'extracted', 'embedded', 'indexed',
        'archived', 'failed', 'resumed', 'deleted'
      ));
  END IF;
  IF NOT EXISTS (
    SELECT 1 FROM pg_constraint
    WHERE conrelid = 'knowledge_events'::regclass
      AND conname = 'knowledge_events_job_check'
  ) THEN
    ALTER TABLE knowledge_events ADD CONSTRAINT knowledge_events_job_check
      CHECK (event_type = 'deleted' OR (job_id IS NOT NULL AND attempt_id IS NOT NULL));
  END IF;
END $$;
