-- 0181 (D-52): retain the companion session that answered an approval.
-- Existing rows have no deciding session and read as an empty string.

ALTER TABLE companion_approval_inbox
    ADD COLUMN IF NOT EXISTS deciding_session_id TEXT NOT NULL DEFAULT '';
