-- 0167: the transfer worker's read of data_sources (wave S-5 of ADR-131).
--
-- 0165 gave the API role no SELECT on the sealed columns. The transfer worker
-- (python -m umrs.transfer) is the process that reads them. It writes nothing
-- in this table. As with umrs_infer (0086), a site that runs the worker under
-- its own login role grants it umrs_transfer; the worker's other tables (jobs,
-- intake uploads, provenance, disk ledger) are granted there too.
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'umrs_transfer') THEN
        CREATE ROLE umrs_transfer NOLOGIN;
    END IF;
    EXECUTE 'GRANT SELECT ON TABLE data_sources TO umrs_transfer';
EXCEPTION WHEN insufficient_privilege THEN
    RAISE NOTICE 'umrs_transfer role not created (insufficient privilege); grant SELECT on data_sources to the worker''s role by hand';
END
$$;
