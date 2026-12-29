-- 0186: one measured capability record per site (ADR-141 D-3).
--
-- One row per venue: what the site's check-up measured on the cluster (the
-- login-node survey), the execution flags of ADR-139 D-7 as the server
-- derived them, the collector that measured, and a digest over both. A new
-- check-up replaces the row: a record is never merged with an earlier one.
--
-- Keyed by venue: every umrs-front shares this database, and each front
-- reads and writes only its own venue's row (as site_accounts, 0134).
--
-- record:      the whole record as it is served (format, site, measured_at,
--              collector, digest, login, flags). Names, versions and counts
--              only: no hostnames, paths, file contents or credentials.
-- digest:      "sha256:<hex>" over the record's login and flags parts.
-- measured_at: when the survey ran; a reader compares it with the site's
--              stated age to mark the record stale (ADR-141 D-4).

CREATE TABLE IF NOT EXISTS site_capabilities (
    venue       VARCHAR(32) PRIMARY KEY,
    record      JSONB       NOT NULL,
    digest      TEXT        NOT NULL,
    measured_at TIMESTAMPTZ NOT NULL,
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
