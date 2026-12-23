-- 0160 (alpha plan 2026-12-20, H-4a): request venue on gateway and UMRS audits.
--
-- The gateway sidecar writes gateway_audit_log; UMRS writes audit_events.
-- Both rows carry the venue resolved from the trusted edge identity.  Empty
-- remains the pre-venue/shared-lane value for existing rows.

ALTER TABLE gateway_audit_log
    ADD COLUMN IF NOT EXISTS venue VARCHAR(64) NOT NULL DEFAULT '';

ALTER TABLE audit_events
    ADD COLUMN IF NOT EXISTS venue VARCHAR(64) NOT NULL DEFAULT '';

CREATE INDEX IF NOT EXISTS idx_gateway_audit_log_venue
    ON gateway_audit_log (venue);

CREATE INDEX IF NOT EXISTS idx_audit_events_venue
    ON audit_events (venue);

COMMENT ON COLUMN gateway_audit_log.venue IS
    'Request venue from the trusted edge (X-UMRS-Venue); empty for the shared lane.';

COMMENT ON COLUMN audit_events.venue IS
    'Request venue resolved by UMRS from the trusted edge identity; empty outside HTTP requests.';
