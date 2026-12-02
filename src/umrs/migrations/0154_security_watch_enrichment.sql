-- 0154 (ADR-088 W2, slice S-D61c): optional model assessment and one
-- bounded investigation on the existing Security Watch incident of record.
--
-- Enrichment never changes the deterministic response tier. triage_severity
-- may raise severity only; investigation_recommended_tier is report metadata,
-- not an executed or approved action. Started states are deliberately sticky:
-- an interrupted attempt remains visible and is not repeated automatically.
-- No model input, tool arguments, raw evidence or external notification body
-- is stored here. The bounded, redacted report is visible to UMRS admins only.

ALTER TABLE security_incidents
    ADD COLUMN IF NOT EXISTS triage_state TEXT NOT NULL DEFAULT 'not_started'
        CHECK (triage_state IN ('not_started', 'started', 'completed', 'rules_only', 'failed')),
    ADD COLUMN IF NOT EXISTS triage_misuse TEXT
        CHECK (triage_misuse IS NULL OR triage_misuse IN ('yes', 'no', 'unknown')),
    ADD COLUMN IF NOT EXISTS triage_severity TEXT
        CHECK (triage_severity IS NULL OR triage_severity IN
            ('info', 'low', 'medium', 'high', 'critical')),
    ADD COLUMN IF NOT EXISTS triage_needs_human BOOLEAN,
    ADD COLUMN IF NOT EXISTS triage_scores JSONB NOT NULL DEFAULT '{}'::jsonb
        CHECK (jsonb_typeof(triage_scores) = 'object'),
    ADD COLUMN IF NOT EXISTS triage_model_role TEXT,
    ADD COLUMN IF NOT EXISTS triage_model_id TEXT,
    ADD COLUMN IF NOT EXISTS triage_error TEXT,
    ADD COLUMN IF NOT EXISTS triaged_ts DOUBLE PRECISION,
    ADD COLUMN IF NOT EXISTS investigation_state TEXT NOT NULL DEFAULT 'not_started'
        CHECK (investigation_state IN
            ('not_started', 'started', 'completed', 'failed', 'unavailable')),
    ADD COLUMN IF NOT EXISTS investigation_source TEXT
        CHECK (investigation_source IS NULL OR investigation_source IN
            ('audit_events', 'gateway_audit_log')),
    ADD COLUMN IF NOT EXISTS investigation_summary TEXT
        CHECK (investigation_summary IS NULL OR char_length(investigation_summary) <= 2000),
    ADD COLUMN IF NOT EXISTS investigation_who_ids JSONB NOT NULL DEFAULT '[]'::jsonb
        CHECK (jsonb_typeof(investigation_who_ids) = 'array'),
    ADD COLUMN IF NOT EXISTS investigation_evidence_ids JSONB NOT NULL DEFAULT '[]'::jsonb
        CHECK (jsonb_typeof(investigation_evidence_ids) = 'array'),
    ADD COLUMN IF NOT EXISTS investigation_limitations JSONB NOT NULL DEFAULT '[]'::jsonb
        CHECK (jsonb_typeof(investigation_limitations) = 'array'),
    ADD COLUMN IF NOT EXISTS investigation_recommended_tier TEXT
        CHECK (investigation_recommended_tier IS NULL OR
            investigation_recommended_tier IN ('T0', 'T1', 'T2')),
    ADD COLUMN IF NOT EXISTS investigation_model_role TEXT,
    ADD COLUMN IF NOT EXISTS investigation_model_id TEXT,
    ADD COLUMN IF NOT EXISTS investigation_error TEXT,
    ADD COLUMN IF NOT EXISTS investigated_ts DOUBLE PRECISION;

-- Enrichment is loaded by security_incidents' existing primary key: no index.
