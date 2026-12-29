-- 0187: the private progress of a site check-up round (ADR-141 slice 2).
--
-- A check-up round surveys one compute node of each declared partition with
-- a short batch job. What the round must keep across a server restart sits
-- in this column of the venue's row: the round's id, who started it and
-- when, and per partition the phase, the workdir, the job id and the
-- wall-clock times its deadlines count from.
--
-- The column is private: the capabilities route serves only `record`. It is
-- NULL until the venue's first round. One row per venue holds the record and
-- the progress, so one row lock orders the writes of both.

ALTER TABLE site_capabilities ADD COLUMN IF NOT EXISTS checkup JSONB;
