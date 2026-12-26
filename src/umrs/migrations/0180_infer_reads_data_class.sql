-- 0180: the inference proxy's read of a project's data class.
--
-- The proxy decides per request whether a project's data may go to a public
-- provider (0107 data_class, 0164 the project's own provider list). 0086 gave
-- its role umrs_infer neither table, so under that role the read failed and
-- the check passed silently. A failed read now refuses the request; this
-- grant lets the role read what it needs, and nothing else of a project.
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'umrs_infer') THEN
        EXECUTE 'GRANT SELECT (project_id, data_class) ON projects TO umrs_infer';
        EXECUTE 'GRANT SELECT (project_id, host) ON project_allowed_providers TO umrs_infer';
    END IF;
END
$$;
