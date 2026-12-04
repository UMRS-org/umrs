-- 0155 (ADR-123 slice 2): release and lease state of run-started endpoints.
--
-- A workflow step's `endpoint.keep: run` asks that the endpoint its run
-- started stops when the run no longer needs it. The registry row's
-- metadata is upserted whole (endpoint_registry.save), so another process's
-- mark_used or status write would erase state kept there: release and lease
-- state live in these two tables instead, keyed by the PHYSICAL job (a
-- co-served row's primary), venue-scoped like the hub registry.
--
-- endpoint_run_release: one row per run-started job whose run asked for
--   keep=run. state: run (released when its run is done), kept (a person
--   kept it; never released by a run), releasing (claimed by the janitor).
-- endpoint_run_lease: one row per (run dispatch, job) still interested in
--   the job. Only a lease of the release row's project blocks its release.
--
-- Every mutation of one job's state locks its release row first
-- (SELECT ... FOR UPDATE), so lease, claim and keep serialize across
-- processes. No foreign key to endpoint_registry: that table is created by
-- the registry backend at boot and is keyed differently on older stores.

CREATE TABLE IF NOT EXISTS endpoint_run_release (
    venue TEXT NOT NULL DEFAULT '',
    job_id TEXT NOT NULL,
    started_by_run TEXT NOT NULL,
    dispatch_token TEXT NOT NULL,
    owner_id TEXT NOT NULL,
    project_id TEXT NOT NULL,
    state TEXT NOT NULL CHECK (state IN ('run', 'kept', 'releasing')),
    kept_by TEXT,
    reason TEXT,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (venue, job_id)
);

CREATE TABLE IF NOT EXISTS endpoint_run_lease (
    venue TEXT NOT NULL DEFAULT '',
    job_id TEXT NOT NULL,
    execution_id TEXT NOT NULL,
    dispatch_token TEXT NOT NULL,
    project_id TEXT NOT NULL,
    leased_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    unknown_since TIMESTAMPTZ,
    PRIMARY KEY (venue, job_id, execution_id, dispatch_token)
);

-- drop_leases_of(execution_id, dispatch_token): the run-end release.
CREATE INDEX IF NOT EXISTS idx_endpoint_run_lease_run
    ON endpoint_run_lease (venue, execution_id, dispatch_token);
