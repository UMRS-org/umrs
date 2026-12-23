-- 0165: codes that bring a login at the issuer to a site's web console
-- (ADR-137 D-3 to D-5).
--
-- A browser that logged in at the issuer returns to the site with a code. The
-- site's gateway redeems it once for a token of that site. The row holds the
-- code's hash and what it is good for: one grant (login_grants), one site, that
-- site's one callback address, and the PKCE challenge of the browser that began.
--
-- The row is deleted by the first request that names the code, and otherwise
-- soon after its expiry, about a minute after it was made.

CREATE TABLE IF NOT EXISTS login_console_codes (
    code_hash   TEXT        PRIMARY KEY
                CONSTRAINT login_console_codes_hash_check CHECK (code_hash ~ '^[0-9a-f]{64}$'),
    grant_hash  TEXT        NOT NULL
                CONSTRAINT login_console_codes_grant_check CHECK (grant_hash ~ '^[0-9a-f]{64}$'),
    site        TEXT        NOT NULL,
    callback    TEXT        NOT NULL,
    challenge   TEXT        NOT NULL,
    expires_at  TIMESTAMPTZ NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_login_console_codes_expires_at
    ON login_console_codes (expires_at);

COMMENT ON TABLE login_console_codes IS
    'ADR-137: codes for one use that bring a login to a site''s web console, by SHA-256.';
