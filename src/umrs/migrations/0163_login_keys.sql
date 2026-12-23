-- 0163: security keys for a login at the issuer (ADR-137 D-11).
--
-- A FIDO2 security key with its PIN proves a login without the institution's
-- provider. The row holds no key: a signature brings the public key along, and
-- its SHA-256 fingerprint finds the row. A key belongs to one account at a
-- time.
--
--   subject     the provider's subject of the login that added the key, or of
--               the account's records when the operator added it. The key opens
--               what a login by that subject would open.
--   sign_count  the key's own counter at its last use. It has to rise, except
--               for keys that always say 0.
--
-- Challenges use login_starts: the hash of the text that is to be signed.

CREATE TABLE IF NOT EXISTS login_keys (
    fingerprint    TEXT        PRIMARY KEY
                   CONSTRAINT login_keys_fingerprint_check
                   CHECK (fingerprint ~ '^SHA256:[A-Za-z0-9+/]{43}$'),
    username       TEXT        NOT NULL,
    subject        TEXT        NOT NULL DEFAULT '',
    sign_count     BIGINT      NOT NULL DEFAULT 0,
    added_by       TEXT        NOT NULL
                   CONSTRAINT login_keys_added_by_check CHECK (added_by IN ('person', 'operator')),
    added_at       TIMESTAMPTZ NOT NULL,
    last_used_at   TIMESTAMPTZ,
    revoked_at     TIMESTAMPTZ,
    revoked_reason TEXT        NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_login_keys_live_user
    ON login_keys (username) WHERE revoked_at IS NULL;

COMMENT ON TABLE login_keys IS
    'ADR-137 D-11: security keys that prove a login at the issuer, by fingerprint.';
