-- 0175 (ADR-088 W3 precondition, D-61): human labels on Security Watch
-- shadow actions.
--
-- An admin of the venue says whether one would-be action was correct, wrong
-- or unclear. The table is append-only: a second label on the same action
-- supersedes the first for the precision read, and both rows are kept. A
-- trigger refuses UPDATE, DELETE and TRUNCATE.
--
-- A label is a measurement only. No column of security_incidents or
-- security_watch_actions changes when one is written, the mode CHECK
-- ('shadow') of 0153 is untouched, and nothing here switches an action on.
--
-- The watch's own model must never learn a verdict: the audit-reader role the
-- watch reads through gets no privilege on this table (revoked by name below
-- in case a site granted that role table-wide rights).
--
-- Down (manual): DROP TABLE IF EXISTS security_watch_action_labels;
--                DROP FUNCTION IF EXISTS security_watch_action_labels_refuse_change();

CREATE TABLE IF NOT EXISTS security_watch_action_labels (
    label_seq BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    label_id TEXT NOT NULL UNIQUE,
    action_id TEXT NOT NULL
        REFERENCES security_watch_actions(action_id) ON DELETE RESTRICT,
    incident_id TEXT NOT NULL
        REFERENCES security_incidents(incident_id) ON DELETE RESTRICT,
    verdict TEXT NOT NULL CHECK (verdict IN ('correct', 'wrong', 'unclear')),
    labelled_by TEXT NOT NULL CHECK (labelled_by <> ''),
    labelled_ts DOUBLE PRECISION NOT NULL,
    note TEXT NOT NULL DEFAULT '' CHECK (char_length(note) <= 500)
);

CREATE INDEX IF NOT EXISTS idx_security_watch_action_labels_action
    ON security_watch_action_labels (action_id, label_seq DESC);
CREATE INDEX IF NOT EXISTS idx_security_watch_action_labels_incident
    ON security_watch_action_labels (incident_id, label_seq);

CREATE OR REPLACE FUNCTION security_watch_action_labels_refuse_change()
RETURNS trigger AS $$
BEGIN
    RAISE EXCEPTION 'security_watch_action_labels is append-only: % refused', TG_OP;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS security_watch_action_labels_append_only
    ON security_watch_action_labels;
CREATE TRIGGER security_watch_action_labels_append_only
    BEFORE UPDATE OR DELETE ON security_watch_action_labels
    FOR EACH ROW EXECUTE FUNCTION security_watch_action_labels_refuse_change();

DROP TRIGGER IF EXISTS security_watch_action_labels_no_truncate
    ON security_watch_action_labels;
CREATE TRIGGER security_watch_action_labels_no_truncate
    BEFORE TRUNCATE ON security_watch_action_labels
    FOR EACH STATEMENT EXECUTE FUNCTION security_watch_action_labels_refuse_change();

DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'umrs_audit_reader') THEN
        EXECUTE 'REVOKE ALL ON TABLE security_watch_action_labels FROM umrs_audit_reader';
    END IF;
END
$$;
