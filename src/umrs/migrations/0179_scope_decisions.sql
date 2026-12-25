-- 0179 (ADR-108 D-5, S-W3c): merging and discarding a work level.
--
-- umrs.knowledge.scope_decisions moves a level's proposals to its parent, or
-- archives them. A discarded row stays, with the id of the knowledge_events
-- row that says who discarded it, when and why; umrs.scopes.visibility leaves
-- it out of every answer and of the review inbox. Establishing the row, or
-- ingesting its document again, brings it back.
--
-- scope_owners: a scope path is only a name, and any member of the project
-- can ask for a token for it. The user who was first issued a token beneath a
-- root (the path's first segment) decides about everything under it.
--
-- Idempotent.

ALTER TABLE knowledge_artifacts ADD COLUMN IF NOT EXISTS discard_event TEXT;
ALTER TABLE knowledge_nodes     ADD COLUMN IF NOT EXISTS discard_event TEXT;
ALTER TABLE knowledge_edges     ADD COLUMN IF NOT EXISTS discard_event TEXT;

COMMENT ON COLUMN knowledge_artifacts.discard_event IS
    'ADR-108 D-5: the knowledge_events row that discarded this proposal with its scope; NULL = current.';
COMMENT ON COLUMN knowledge_nodes.discard_event IS
    'ADR-108 D-5: the knowledge_events row that discarded this proposal with its scope; NULL = current.';
COMMENT ON COLUMN knowledge_edges.discard_event IS
    'ADR-108 D-5: the knowledge_events row that discarded this proposal with its scope; NULL = current.';

CREATE TABLE IF NOT EXISTS scope_owners (
    project_id TEXT        NOT NULL,
    root       TEXT        NOT NULL,
    user_id    TEXT        NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (project_id, root)
);

-- The levels that worked before: a job's scope_path comes only from a
-- verified token, so the first job under a root names its owner.
INSERT INTO scope_owners (project_id, root, user_id, created_at)
SELECT DISTINCT ON (project_id, split_part(spec->>'scope_path', '/', 1))
       project_id, split_part(spec->>'scope_path', '/', 1), user_id, created_at
  FROM jobs
 WHERE coalesce(spec->>'scope_path', '') <> ''
 ORDER BY project_id, split_part(spec->>'scope_path', '/', 1), created_at
ON CONFLICT DO NOTHING;

ALTER TABLE knowledge_events DROP CONSTRAINT IF EXISTS knowledge_events_event_type_check;
ALTER TABLE knowledge_events ADD CONSTRAINT knowledge_events_event_type_check
    CHECK (event_type IN (
        'parsed', 'extracted', 'embedded', 'indexed',
        'archived', 'failed', 'resumed', 'deleted', 'redacted',
        'scope_merged', 'scope_discarded'));
ALTER TABLE knowledge_events DROP CONSTRAINT IF EXISTS knowledge_events_job_check;
ALTER TABLE knowledge_events ADD CONSTRAINT knowledge_events_job_check
    CHECK (event_type IN ('deleted', 'redacted', 'scope_merged', 'scope_discarded')
           OR (job_id IS NOT NULL AND attempt_id IS NOT NULL));
