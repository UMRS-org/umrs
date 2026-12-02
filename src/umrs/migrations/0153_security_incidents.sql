-- 0153 (ADR-088 W1, slice S-D61b): the Security Watch incident of record
-- and its append-only shadow-T1 proposals.
--
-- Deliberately no free text, actor address, prompt, object key, token, model
-- input or model output. Detectors emit ids and counts only. Notifications use
-- the incident id and counts; the full ids-only row is visible to UMRS admins.
-- mode CHECK ('shadow') is intentional: real containment requires the later
-- W3 migration, per-site threshold evidence and a separate owner decision.
--
-- Down (manual): DROP TABLE IF EXISTS security_watch_actions,
--                security_incidents;

CREATE TABLE IF NOT EXISTS security_incidents (
    incident_id TEXT PRIMARY KEY,
    venue TEXT NOT NULL,
    rule_id TEXT NOT NULL,
    rules_version TEXT NOT NULL,
    severity TEXT NOT NULL CHECK (severity IN ('info', 'low', 'medium', 'high', 'critical')),
    group_by TEXT NOT NULL,
    group_key TEXT NOT NULL,
    event_count BIGINT NOT NULL CHECK (event_count >= 0),
    observation_count BIGINT NOT NULL DEFAULT 1 CHECK (observation_count >= 1),
    first_seen DOUBLE PRECISION NOT NULL,
    last_seen DOUBLE PRECISION NOT NULL,
    evidence_ids JSONB NOT NULL DEFAULT '[]'::jsonb
        CHECK (jsonb_typeof(evidence_ids) = 'array'),
    incident_day DATE NOT NULL,
    created_ts DOUBLE PRECISION NOT NULL,
    tier TEXT NOT NULL DEFAULT 'T0' CHECK (tier = 'T0'),
    UNIQUE (venue, rule_id, group_by, group_key, incident_day)
);

CREATE INDEX IF NOT EXISTS idx_security_incidents_recent
    ON security_incidents (last_seen DESC, incident_id);
CREATE INDEX IF NOT EXISTS idx_security_incidents_rule
    ON security_incidents (rule_id, severity, last_seen DESC);

CREATE TABLE IF NOT EXISTS security_watch_actions (
    action_id TEXT PRIMARY KEY,
    incident_id TEXT NOT NULL REFERENCES security_incidents(incident_id) ON DELETE RESTRICT,
    rule_id TEXT NOT NULL,
    action TEXT NOT NULL CHECK (action IN (
        'revoke_zmq_session',
        'revoke_job_leases',
        'disable_trigger',
        'narrow_endpoint_access',
        'revoke_companion_trust'
    )),
    target_id TEXT NOT NULL,
    mode TEXT NOT NULL DEFAULT 'shadow' CHECK (mode = 'shadow'),
    created_ts DOUBLE PRECISION NOT NULL,
    UNIQUE (incident_id, action, target_id)
);

CREATE INDEX IF NOT EXISTS idx_security_watch_actions_incident
    ON security_watch_actions (incident_id, created_ts, action_id);
