-- 0165: external data sources (one record for every kind).
--
-- One row per external data source a user or a project connected: its kind,
-- the base URL and root path that bound everything it may read, the one
-- host it may reach, and its lane ('server': the site's transfer worker
-- fetches; 'client': the researcher's own machine fetches and the
-- credential never leaves it).
--
-- A server-lane row may hold a credential. It is sealed at create with the
-- PUBLIC half of the transfer recipient's keypair (security/source_seal.py);
-- only the transfer worker holds the private half. The API role gets no
-- SELECT on dek_wrapped / nonce / ciphertext (grants below) and the API code
-- never names them in a read. has_credential says whether a row holds one,
-- so a metadata read needs none of the sealed columns.
--
-- Delete is a tombstone that also erases the sealed columns: a deleted
-- source's credential is gone, not kept.

CREATE TABLE IF NOT EXISTS data_sources (
    id             text PRIMARY KEY,               -- 'src-' || 16 hex, made by the API (bound into the AAD)
    kind           text NOT NULL,                  -- adapter kind, e.g. 'webdav'
    scope          text NOT NULL CHECK (scope IN ('user', 'project')),
    owner          text NOT NULL,                  -- verified caller who created it, never client-supplied
    project_id     text NOT NULL DEFAULT '',       -- the project of a project-scope row, else ''
    name           text NOT NULL,
    base_url       text NOT NULL,                  -- https, no user name, no query
    root_path      text NOT NULL,                  -- everything read stays under it
    host           text NOT NULL,                  -- 'host:port', the one host it may reach
    lane           text NOT NULL CHECK (lane IN ('server', 'client')),
    has_credential boolean NOT NULL DEFAULT false,
    seal_key_id    text,                           -- recipient keypair version ('v1:<sha256(pub)[:6]>')
    dek_wrapped    bytea,                          -- X25519 envelope per security/seal.py
    nonce          bytea,
    ciphertext     bytea,                          -- AES-256-GCM(DEK, credential JSON, AAD)
    created_at     timestamptz NOT NULL DEFAULT now(),
    updated_at     timestamptz NOT NULL DEFAULT now(),
    tombstoned_at  timestamptz,
    CONSTRAINT data_sources_scope_project CHECK (
        (scope = 'user' AND project_id = '') OR (scope = 'project' AND project_id <> '')
    ),
    -- A client-lane source never holds a credential.
    CONSTRAINT data_sources_client_lane_unsealed CHECK (
        lane = 'server' OR NOT has_credential
    ),
    -- The sealed columns are all present exactly when has_credential says so.
    CONSTRAINT data_sources_sealed_whole CHECK (
        (has_credential AND dek_wrapped IS NOT NULL AND nonce IS NOT NULL
            AND ciphertext IS NOT NULL AND seal_key_id IS NOT NULL)
        OR (NOT has_credential AND dek_wrapped IS NULL AND nonce IS NULL
            AND ciphertext IS NULL)
    )
);

COMMENT ON TABLE data_sources IS
    'External data sources (one record for every kind). A credential is sealed to the transfer recipient; the API never reads dek_wrapped/nonce/ciphertext (grants + code).';

CREATE UNIQUE INDEX IF NOT EXISTS idx_data_sources_user_name
    ON data_sources (owner, name) WHERE scope = 'user' AND tombstoned_at IS NULL;
CREATE UNIQUE INDEX IF NOT EXISTS idx_data_sources_project_name
    ON data_sources (project_id, name) WHERE scope = 'project' AND tombstoned_at IS NULL;

-- Column grants, where the roles exist (0086 creates umrs_api). The transfer
-- worker's own role is granted its read with the worker.
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'umrs_api') THEN
        EXECUTE 'GRANT SELECT (id, kind, scope, owner, project_id, name, base_url, root_path, host, lane, has_credential, seal_key_id, created_at, updated_at, tombstoned_at) ON TABLE data_sources TO umrs_api';
        EXECUTE 'GRANT INSERT (id, kind, scope, owner, project_id, name, base_url, root_path, host, lane, has_credential, seal_key_id, dek_wrapped, nonce, ciphertext) ON TABLE data_sources TO umrs_api';
        EXECUTE 'GRANT UPDATE (tombstoned_at, updated_at, has_credential, dek_wrapped, nonce, ciphertext) ON TABLE data_sources TO umrs_api';
    END IF;
END
$$;
