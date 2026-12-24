-- 0171 (slice SH-H3a, ADR-098 D-5): a heartbeat's host token is spent once.
--
-- host_keys.last_token_iat is the issue time (unix seconds) of the newest
-- host token this host spent on a heartbeat. A heartbeat is accepted only
-- with a token issued later (compare-and-set), so a captured one cannot keep a
-- dead host alive. (That token is signed for heartbeats and for one body, so no
-- captured token changes what the host reported.) 0 = none yet.
--
-- Number: assigned at land time in merge-train order; nothing hard-codes it.
--
-- Down (manual):
--   ALTER TABLE host_keys DROP COLUMN IF EXISTS last_token_iat;

ALTER TABLE host_keys
    ADD COLUMN IF NOT EXISTS last_token_iat BIGINT NOT NULL DEFAULT 0;
