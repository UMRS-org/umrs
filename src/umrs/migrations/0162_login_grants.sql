-- 0162: the login issuer's tables (ADR-137 D-1, D-6, D-8, D-17).
--
-- The issuer (umrs/issuer/) proves a login once and then hands out short
-- tokens per site. It keeps hashes only: a reader of these tables can neither
-- finish a login nor use a grant. The hash columns accept nothing but a
-- SHA-256 in hex, so a raw value cannot be stored by mistake.
--
--   login_starts       a login that was begun: the hash of its nonce. The row
--                      is deleted by the one request that completes it.
--   login_grants       what a completed login gave: whose it is, how it was
--                      proven, when it ends. A revoked row stays until some
--                      time after its expiry, for the refusal's own word.
--   login_used_tokens  older platform tokens accepted once as proof of login.
--                      Never pruned: a pruned row would accept its token again.
--
-- No foreign key to users: its key is (venue, username), a grant is good for
-- every site, and the issuer reads the target site's row at each exchange.

CREATE TABLE IF NOT EXISTS login_starts (
    nonce_hash  TEXT        PRIMARY KEY
                CONSTRAINT login_starts_hash_check CHECK (nonce_hash ~ '^[0-9a-f]{64}$'),
    expires_at  TIMESTAMPTZ NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_login_starts_expires_at
    ON login_starts (expires_at);

CREATE TABLE IF NOT EXISTS login_grants (
    grant_hash     TEXT        PRIMARY KEY
                   CONSTRAINT login_grants_hash_check CHECK (grant_hash ~ '^[0-9a-f]{64}$'),
    username       TEXT        NOT NULL,
    subject        TEXT        NOT NULL DEFAULT '',
    method         TEXT        NOT NULL,
    second_factor  BOOLEAN     NOT NULL,
    proven_at      TIMESTAMPTZ NOT NULL,
    created_at     TIMESTAMPTZ NOT NULL,
    expires_at     TIMESTAMPTZ NOT NULL,
    revoked_at     TIMESTAMPTZ,
    revoked_reason TEXT        NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_login_grants_live_user
    ON login_grants (username) WHERE revoked_at IS NULL;

CREATE INDEX IF NOT EXISTS idx_login_grants_expires_at
    ON login_grants (expires_at);

CREATE TABLE IF NOT EXISTS login_used_tokens (
    token_hash  TEXT        PRIMARY KEY
                CONSTRAINT login_used_tokens_hash_check CHECK (token_hash ~ '^[0-9a-f]{64}$'),
    used_at     TIMESTAMPTZ NOT NULL
);

COMMENT ON TABLE login_grants IS
    'ADR-137: login grants of the issuer, by SHA-256; the grant itself is only with its holder.';
