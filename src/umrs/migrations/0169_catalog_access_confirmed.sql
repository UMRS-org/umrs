-- 0169 (ADR-118 D-3/D-8): which entries of a catalog's access list the owner
-- of its project, or an admin, decided.
--
-- A shared catalog grants read on its member graphs (D-3). Before the D-8
-- gate reached catalogs, any project writer could store an outside entry,
-- and it exposed the catalog row only. access_confirmed holds the entries
-- set through PUT /umrs/scientific-catalogs/{id}/access by the project owner
-- or an admin while the project was non_sensitive. Only these grant graph
-- read outside the project (umrs.api._access). It is a subset of access.
--
-- Rows that exist now start with '[]': their lists keep their readers on the
-- catalog row and grant no graph read outside the project until the owner or
-- an admin sends the list again.
--
-- Down (manual):
--   ALTER TABLE scientific_catalogs DROP COLUMN IF EXISTS access_confirmed;

ALTER TABLE scientific_catalogs
    ADD COLUMN IF NOT EXISTS access_confirmed JSONB NOT NULL DEFAULT '[]'::jsonb;

COMMENT ON COLUMN scientific_catalogs.access_confirmed IS
    'ADR-118 D-8: the entries of access that the project owner or an admin set '
    'while the project was non_sensitive. Only these grant read on the member '
    'graphs outside the project.';
