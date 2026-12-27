-- 0184 (ADR-081 D-7): durable claims with currency and supersession history.
--
-- A claim is the durable record behind a Claim-subclass node.  Claims are
-- never cascade-deleted with their graph, claim node, or successor: the
-- lifecycle and the two self-references retain the history of a claim.
-- Supersession and revision writes belong to the later claim store slice;
-- this migration only establishes the durable schema and its read indexes.
--
-- The empty qualifier is significant: it is the ordinary functional-property
-- claim, while r4:states uses sha1(statement)[:12] as its qualifier.  The
-- partial unique index therefore permits many candidates and historical rows
-- but only one current row for each claim coordinate.
-- property is a functional-attribute CURIE or r4:states, not necessarily a
-- knowledge_terms row; node_id is the explicit Claim-node linkage.

CREATE TABLE IF NOT EXISTS knowledge_claims (
    claim_id        TEXT PRIMARY KEY,
    project_id      TEXT NOT NULL,
    graph_id        TEXT NOT NULL,
    node_id         TEXT NOT NULL UNIQUE,
    kind            TEXT NOT NULL
                    CHECK (kind IN (
                        'finding', 'decision', 'negative_result',
                        'parameter_effect', 'measurement', 'retraction',
                        'assumption', 'open_question')),
    subject         TEXT NOT NULL,
    property        TEXT NOT NULL,
    qualifier       TEXT NOT NULL DEFAULT '',
    value           JSONB,
    unit            TEXT,
    polarity        TEXT NOT NULL DEFAULT 'positive',
    statement       TEXT NOT NULL DEFAULT '',
    stated_at       TIMESTAMPTZ NOT NULL,
    source_section  TEXT,
    source_span     JSONB,
    method          TEXT NOT NULL DEFAULT '',
    lifecycle       TEXT NOT NULL DEFAULT 'candidate'
                    CHECK (lifecycle IN (
                        'current', 'candidate', 'superseded', 'retracted')),
    superseded_by   TEXT,
    revision_of     TEXT,
    evidence_refs   JSONB NOT NULL DEFAULT '[]'::jsonb
                    CHECK (jsonb_typeof(evidence_refs) = 'array'),
    created_by      TEXT NOT NULL DEFAULT '',
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT knowledge_claims_project_fk
        FOREIGN KEY (project_id) REFERENCES projects(project_id)
        ON DELETE RESTRICT,
    CONSTRAINT knowledge_claims_graph_fk
        FOREIGN KEY (graph_id) REFERENCES knowledge_graphs(graph_id)
        ON DELETE RESTRICT,
    CONSTRAINT knowledge_claims_node_fk
        FOREIGN KEY (node_id) REFERENCES knowledge_nodes(node_id)
        ON DELETE RESTRICT,
    CONSTRAINT knowledge_claims_superseded_by_fk
        FOREIGN KEY (superseded_by) REFERENCES knowledge_claims(claim_id)
        ON DELETE RESTRICT,
    CONSTRAINT knowledge_claims_revision_of_fk
        FOREIGN KEY (revision_of) REFERENCES knowledge_claims(claim_id)
        ON DELETE RESTRICT
);

-- One current claim per functional coordinate; candidates and history coexist.
CREATE UNIQUE INDEX IF NOT EXISTS uq_knowledge_claims_current
    ON knowledge_claims (graph_id, subject, property, qualifier)
    WHERE lifecycle = 'current';

-- Current claims in a graph, newest statement first.
CREATE INDEX IF NOT EXISTS idx_knowledge_claims_current
    ON knowledge_claims (graph_id, subject, property, qualifier, stated_at DESC)
    WHERE lifecycle = 'current';

CREATE INDEX IF NOT EXISTS idx_knowledge_claims_project_graph
    ON knowledge_claims (project_id, graph_id);

-- Evidence references are a JSONB array of durable evidence identifiers.
CREATE INDEX IF NOT EXISTS idx_knowledge_claims_evidence_refs
    ON knowledge_claims USING GIN (evidence_refs);

CREATE INDEX IF NOT EXISTS idx_knowledge_claims_superseded_by
    ON knowledge_claims (superseded_by)
    WHERE superseded_by IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_knowledge_claims_revision_of
    ON knowledge_claims (revision_of)
    WHERE revision_of IS NOT NULL;

COMMENT ON TABLE knowledge_claims IS
    'ADR-081 D-7 typed knowledge claims with current/candidate/superseded/retracted currency, evidence and supersession history.';
