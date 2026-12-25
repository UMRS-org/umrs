-- 0176 (slice SH-H3b, ADR-098 D-3..D-6): work for agent hosts.
--
-- host_assignments: one row per sandbox the server placed on an agent host.
-- The host pulls it (POST /umrs/hosts/claim), reports on it and confirms a
-- stop. References only: the worker's lease token is issued at the claim and
-- handed over once in that answer; no token, credential or key is stored here.
--
--   offered -> claimed -> running -> ended
--              claimed | running -> stopping -> ended
--   offered -> ended (withdrawn, offer_expired, host_lost)
--
-- host_token_nonces: the nonce of every work token (claim, report, ack-stop)
-- a host spent, kept past the token's expiry, so each token opens one call.
-- A heartbeat keeps its own marker (host_keys.last_token_iat, 0171).
--
-- Number: assigned at land time in merge-train order; nothing hard-codes it.
--
-- Down (manual):
--   DROP TABLE IF EXISTS host_assignments;
--   DROP TABLE IF EXISTS host_token_nonces;

CREATE TABLE IF NOT EXISTS host_assignments (
    assignment_id     TEXT PRIMARY KEY,
    venue             TEXT NOT NULL DEFAULT '',
    host_id           TEXT NOT NULL,
    role              TEXT NOT NULL DEFAULT 'session',
    session_id        TEXT NOT NULL,
    job_id            TEXT NOT NULL DEFAULT '',
    owner             TEXT NOT NULL DEFAULT '',
    project           TEXT NOT NULL DEFAULT '',
    state             TEXT NOT NULL DEFAULT 'offered'
                      CHECK (state IN ('offered', 'claimed', 'running',
                                       'stopping', 'ended')),
    sandbox           JSONB NOT NULL DEFAULT '{}'::jsonb,
    worker            JSONB NOT NULL DEFAULT '{}'::jsonb,
    lease_id          TEXT NOT NULL DEFAULT '',
    stop_reason       TEXT NOT NULL DEFAULT '',
    end_reason        TEXT NOT NULL DEFAULT '',
    offered_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    claimed_at        TIMESTAMPTZ,
    started_at        TIMESTAMPTZ,
    reported_at       TIMESTAMPTZ,
    stop_requested_at TIMESTAMPTZ,
    ended_at          TIMESTAMPTZ
);

COMMENT ON TABLE host_assignments IS
    'Sandboxes placed on agent hosts (ADR-098 D-3): what the host claims, '
    'reports on and stops. References only - no token, no credential.';

-- A session has at most one assignment that has not ended.
CREATE UNIQUE INDEX IF NOT EXISTS idx_host_assignments_live_session
    ON host_assignments (venue, session_id) WHERE state <> 'ended';

CREATE INDEX IF NOT EXISTS idx_host_assignments_host
    ON host_assignments (venue, host_id, state, offered_at);

CREATE TABLE IF NOT EXISTS host_token_nonces (
    venue       TEXT NOT NULL DEFAULT '',
    host_id     TEXT NOT NULL,
    nonce       TEXT NOT NULL,
    expires_at  TIMESTAMPTZ NOT NULL,
    PRIMARY KEY (venue, host_id, nonce)
);

COMMENT ON TABLE host_token_nonces IS
    'Spent work-token nonces of agent hosts (ADR-098 D-5). No token text.';
