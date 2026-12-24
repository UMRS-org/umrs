-- 0173 (ADR-118 D-6): declined knowledge proposals are purged after 90 days.
--
-- declined_proposal_retention_days is a project's own number of days. NULL
-- means the default of 90 (umrs.knowledge.proposal_retention).
--
-- purged_declined_proposals counts the declined proposals the purge deleted
-- from a graph, in the transaction that deletes them. The acceptance rate
-- (GET /umrs/knowledge/proposals/stats) adds it, so a purge never raises it.
--
-- Down (manual, and the count of purged proposals is lost):
--   ALTER TABLE projects DROP COLUMN IF EXISTS declined_proposal_retention_days;
--   ALTER TABLE knowledge_graphs DROP COLUMN IF EXISTS purged_declined_proposals;

ALTER TABLE projects
    ADD COLUMN IF NOT EXISTS declined_proposal_retention_days INTEGER
        CHECK (declined_proposal_retention_days BETWEEN 1 AND 36500);

ALTER TABLE knowledge_graphs
    ADD COLUMN IF NOT EXISTS purged_declined_proposals BIGINT NOT NULL DEFAULT 0;

COMMENT ON COLUMN projects.declined_proposal_retention_days IS
    'ADR-118 D-6: days a declined knowledge proposal of this project is kept. NULL means 90.';
COMMENT ON COLUMN knowledge_graphs.purged_declined_proposals IS
    'ADR-118 D-6: declined proposals of this graph that the retention pass deleted.';
