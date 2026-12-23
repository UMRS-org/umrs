-- 0164: a project's own list of allowed provider hosts.
--
-- A sensitive project (0107 data_class) may use a public provider when the
-- provider's exact host is on this list. Only the project's owner or an
-- admin changes it (PATCH /umrs/projects/{id}, actions allow_provider and
-- remove_provider); each change is an audit event. The class itself is not
-- changed by an entry, and every host not listed stays refused.
--
-- host is one exact, lowercase host name or IP literal: no scheme, port,
-- path, userinfo or wildcard (the API normalizes and refuses the rest; the
-- CHECK below keeps a hand-written row from holding one). Every server gate
-- reads this table through umrs.shared.project_providers; a list that
-- cannot be read allows nothing.

CREATE TABLE IF NOT EXISTS project_allowed_providers (
    project_id TEXT NOT NULL REFERENCES projects (project_id) ON DELETE CASCADE,
    host       TEXT NOT NULL
        CHECK (host = lower(host) AND host !~ '[^a-z0-9._:-]' AND length(host) BETWEEN 1 AND 253),
    added_by   TEXT NOT NULL DEFAULT '',
    added_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (project_id, host)
);

COMMENT ON TABLE project_allowed_providers IS
    'Provider hosts a project''s owner allowed for its data (exact host match; a sensitive project reaches a public provider only when its host is listed here or on the site''s institutional list).';
