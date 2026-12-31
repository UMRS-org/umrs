-- 0190: the record of a toolchain sweep (ADR-141 D-6, slice 5).
--
-- A sweep is 2 to 16 native builds of one workflow version that a person
-- planned together and committed with one confirmation. One row per sweep
-- says which build jobs belong together, so that one table of results can
-- be read from the jobs' own receipts.
--
-- Not a job store: a row holds ids only. The state of a job, its attempts
-- and its build receipt stay in the job store and are read from there.
--
-- sweep_id:  derived from the member plan digests; the same sweep committed
--            again finds its row.
-- bound:     the one bound the person confirmed: builds, cpus,
--            seconds_each, cpu_seconds_total (integers).
-- members:   [{label, job_id, plan_id, build_id}] in the planned order;
--            job_id is null for a member whose job was not queued.

CREATE TABLE IF NOT EXISTS build_sweeps (
    sweep_id      TEXT        PRIMARY KEY,
    project_id    TEXT        NOT NULL,
    user_id       TEXT        NOT NULL,
    workflow_name TEXT        NOT NULL,
    version       TEXT        NOT NULL,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    bound         JSONB       NOT NULL,
    members       JSONB       NOT NULL
);

CREATE INDEX IF NOT EXISTS build_sweeps_owner_idx
    ON build_sweeps (project_id, user_id, created_at DESC);
