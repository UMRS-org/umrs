-- 0178 (ADR-118 D-6, K-8): erased knowledge stays erased.
--
-- umrs.knowledge.redaction replaces content and identifiers with '[redacted]'
-- and leaves tombstones:
--
--   knowledge_artifacts.status = 'redacted'      the document was erased
--   knowledge_artifacts.metadata ? 'redacted'    the document names an erased
--                                                person: its derived rows are
--                                                final (the stored file is not)
--   knowledge_nodes.invalid_reason = 'redacted'  the node was erased
--
-- Many writers reach these tables (ingest, understand, embed, bundle import,
-- the rag mints, backfills), so the rules are triggers:
--
--   * the bytes, or the id, of an erased document are not stored again in the
--     project, and no OCR text of it (SQLSTATE UR001);
--   * no node, IR, vector or edge is written for an erased or held document or
--     for an erased node; the write is skipped, and existing text is kept;
--   * a tombstone is not deleted.
--
-- A redaction switches them off for its own transactions with
-- set_config('umrs.redacting', 'on', true).
--
-- 'redacted' joins the event types: one event per run, without the text.
--
-- Down (manual, and erased knowledge may then return): DROP the five triggers
-- named keep_redacted and the functions of this file.

CREATE INDEX IF NOT EXISTS idx_knowledge_artifacts_redacted
    ON knowledge_artifacts (project_id) WHERE status = 'redacted';

-- The id of an erased node. Ids made of a document id and a number are kept.
-- Other ids hold a name taken from the text, so they are replaced.
CREATE OR REPLACE FUNCTION knowledge_redacted_id(id text) RETURNS text AS $$
    SELECT CASE
        WHEN id ~ '^(node-file-|node-chunk-|node-redacted-|ragdoc-|prod-job-|fail-|art-|artifact-)'
            THEN id
        ELSE 'node-redacted-'
            || left(encode(sha256(convert_to(id, 'UTF8')), 'hex'), 32)
    END
$$ LANGUAGE sql IMMUTABLE STRICT PARALLEL SAFE;

-- What identifies a document's bytes: 12 hex digits of their SHA-256. A rag
-- upload keeps them only in its document id (doc-<12 hex>-<random>).
CREATE OR REPLACE FUNCTION knowledge_bytes_key(artifact_id text, content_hash text)
RETURNS text AS $$
    SELECT CASE
        WHEN content_hash ~ '^[0-9a-f]{64}$' THEN left(content_hash, 12)
        ELSE substring(artifact_id FROM '^artifact-rag-doc-([0-9a-f]{12})-')
    END
$$ LANGUAGE sql IMMUTABLE PARALLEL SAFE;

-- A JSON value with every match of the pattern replaced, in every string and
-- in every key.
CREATE OR REPLACE FUNCTION knowledge_redact_json(value jsonb, pattern text)
RETURNS jsonb AS $$
BEGIN
    CASE jsonb_typeof(value)
        WHEN 'string' THEN
            RETURN to_jsonb(regexp_replace(value #>> '{}', pattern, '[redacted]', 'g'));
        WHEN 'array' THEN
            RETURN coalesce((
                SELECT jsonb_agg(knowledge_redact_json(e.v, pattern) ORDER BY e.n)
                FROM jsonb_array_elements(value) WITH ORDINALITY AS e(v, n)), '[]'::jsonb);
        WHEN 'object' THEN
            RETURN coalesce((
                SELECT jsonb_object_agg(
                    regexp_replace(e.k, pattern, '[redacted]', 'g'),
                    knowledge_redact_json(e.v, pattern))
                FROM jsonb_each(value) AS e(k, v)), '{}'::jsonb);
        ELSE
            RETURN value;
    END CASE;
END;
$$ LANGUAGE plpgsql IMMUTABLE PARALLEL SAFE;

CREATE OR REPLACE FUNCTION knowledge_redacting() RETURNS boolean AS $$
    SELECT coalesce(current_setting('umrs.redacting', true), '') = 'on'
$$ LANGUAGE sql STABLE;

-- Whether nothing more may be derived from the document. The lock makes the
-- answer wait for a redaction that is marking the row.
CREATE OR REPLACE FUNCTION knowledge_artifact_held(wanted text) RETURNS boolean AS $$
DECLARE held boolean;
BEGIN
    SELECT a.status = 'redacted' OR coalesce(a.metadata, '{}'::jsonb) ? 'redacted'
      INTO held FROM knowledge_artifacts a WHERE a.artifact_id = wanted FOR KEY SHARE;
    RETURN coalesce(held, false);
END;
$$ LANGUAGE plpgsql;

CREATE OR REPLACE FUNCTION knowledge_nodes_redacted(ids text[]) RETURNS boolean AS $$
    SELECT EXISTS (
        SELECT 1 FROM knowledge_nodes n
         WHERE n.node_id = ANY(ids || ARRAY(SELECT knowledge_redacted_id(i) FROM unnest(ids) i))
           AND n.invalid_reason = 'redacted')
$$ LANGUAGE sql STABLE;

-- The document a node was derived from. A chunk of a rag upload has only its
-- document id (knowledge/rag_upload_mint.py).
CREATE OR REPLACE FUNCTION knowledge_node_artifact(content jsonb, source_ir text)
RETURNS text AS $$
    SELECT coalesce(content->>'artifact_id',
                    (SELECT i.artifact_id FROM knowledge_ir i WHERE i.ir_id = source_ir),
                    'artifact-rag-' || (content->>'document_id'))
$$ LANGUAGE sql STABLE;

-- Whether a new row of the project would bring an erased document back: the
-- same id or bytes, or a text read from an erased or held scan.
CREATE OR REPLACE FUNCTION knowledge_document_erased(
    in_project text, new_id text, new_hash text, scan text) RETURNS boolean AS $$
BEGIN
    RETURN EXISTS (
        SELECT 1 FROM knowledge_artifacts a
         WHERE a.project_id = in_project AND a.status = 'redacted'
           AND (a.artifact_id = new_id
                OR a.content_hash = nullif(new_hash, '')
                OR knowledge_bytes_key(a.artifact_id, a.content_hash)
                   = knowledge_bytes_key(new_id, new_hash))
    ) OR knowledge_artifact_held(scan);
END;
$$ LANGUAGE plpgsql;

CREATE OR REPLACE FUNCTION knowledge_artifacts_keep_redacted() RETURNS trigger AS $$
BEGIN
    IF knowledge_redacting() THEN
        RETURN CASE WHEN TG_OP = 'DELETE' THEN OLD ELSE NEW END;
    END IF;
    IF TG_OP = 'DELETE' THEN
        IF OLD.status = 'redacted' THEN
            RAISE EXCEPTION USING ERRCODE = 'UR001', MESSAGE =
                'knowledge redacted: the record of erased document ' || OLD.artifact_id
                || ' is kept, so that its bytes are not stored again';
        END IF;
        RETURN OLD;
    END IF;
    IF TG_OP = 'UPDATE' THEN
        IF OLD.status = 'redacted' THEN
            RETURN OLD;
        END IF;
        IF OLD.metadata ? 'redacted' THEN
            NEW.metadata := coalesce(NEW.metadata, '{}'::jsonb)
                || jsonb_build_object('redacted', OLD.metadata->'redacted');
        END IF;
        RETURN NEW;
    END IF;
    -- Wait for a redaction of the same bytes, then read what it committed.
    PERFORM 1 FROM knowledge_artifacts a
      WHERE a.project_id = NEW.project_id
        AND (a.artifact_id = NEW.artifact_id
             OR (NEW.content_hash <> '' AND a.content_hash = NEW.content_hash))
        FOR KEY SHARE;
    IF knowledge_document_erased(NEW.project_id, NEW.artifact_id, NEW.content_hash,
                                 NEW.metadata->'ocr'->>'artifact_id') THEN
        RAISE EXCEPTION USING ERRCODE = 'UR001', MESSAGE =
            'knowledge redacted: this document was erased from project '
            || NEW.project_id || ' on request and is not stored again';
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE OR REPLACE FUNCTION knowledge_nodes_keep_redacted() RETURNS trigger AS $$
DECLARE erased boolean;
BEGIN
    IF knowledge_redacting() THEN
        RETURN CASE WHEN TG_OP = 'DELETE' THEN OLD ELSE NEW END;
    END IF;
    IF TG_OP = 'DELETE' THEN
        IF OLD.invalid_reason = 'redacted' THEN
            RETURN NULL;
        END IF;
        RETURN OLD;
    END IF;
    IF TG_OP = 'INSERT' THEN
        IF knowledge_nodes_redacted(ARRAY[NEW.node_id])
           OR knowledge_artifact_held(knowledge_node_artifact(NEW.content, NEW.source_ir)) THEN
            RETURN NULL;
        END IF;
        RETURN NEW;
    END IF;
    erased := OLD.invalid_reason IS NOT DISTINCT FROM 'redacted';
    IF erased OR knowledge_artifact_held(
            knowledge_node_artifact(OLD.content, OLD.source_ir)) THEN
        NEW.label := OLD.label;
        NEW.search_text := OLD.search_text;
        NEW.attrs := OLD.attrs;
        NEW.natural_key := OLD.natural_key;
        NEW.content_hash := OLD.content_hash;
        NEW.invalidated_at := OLD.invalidated_at;
        NEW.invalid_reason := OLD.invalid_reason;
        -- A person may still review a node of a held document.
        IF erased OR jsonb_typeof(NEW.content) IS DISTINCT FROM 'object'
           OR NEW.content - 'review' IS DISTINCT FROM OLD.content - 'review' THEN
            NEW.content := OLD.content;
        END IF;
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE OR REPLACE FUNCTION knowledge_edges_keep_redacted() RETURNS trigger AS $$
BEGIN
    IF NOT knowledge_redacting()
       AND knowledge_nodes_redacted(ARRAY[NEW.source_id, NEW.target_id]) THEN
        IF TG_OP = 'INSERT' THEN
            RETURN NULL;
        END IF;
        NEW.content := OLD.content;
        NEW.relation_type := OLD.relation_type;
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE OR REPLACE FUNCTION knowledge_ir_keep_redacted() RETURNS trigger AS $$
BEGIN
    IF NOT knowledge_redacting() AND knowledge_artifact_held(NEW.artifact_id) THEN
        RETURN CASE WHEN TG_OP = 'UPDATE' THEN OLD END;
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE OR REPLACE FUNCTION knowledge_vectors_keep_redacted() RETURNS trigger AS $$
BEGIN
    IF NOT knowledge_redacting() AND EXISTS (
        SELECT 1 FROM knowledge_nodes n
         WHERE n.node_id = NEW.node_id
           AND (n.invalid_reason = 'redacted' OR knowledge_artifact_held(
                    knowledge_node_artifact(n.content, n.source_ir)))
    ) THEN
        RETURN NULL;
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS keep_redacted ON knowledge_artifacts;
CREATE TRIGGER keep_redacted BEFORE INSERT OR UPDATE OR DELETE ON knowledge_artifacts
    FOR EACH ROW EXECUTE FUNCTION knowledge_artifacts_keep_redacted();
DROP TRIGGER IF EXISTS keep_redacted ON knowledge_nodes;
CREATE TRIGGER keep_redacted BEFORE INSERT OR UPDATE OR DELETE ON knowledge_nodes
    FOR EACH ROW EXECUTE FUNCTION knowledge_nodes_keep_redacted();
DROP TRIGGER IF EXISTS keep_redacted ON knowledge_edges;
CREATE TRIGGER keep_redacted BEFORE INSERT OR UPDATE ON knowledge_edges
    FOR EACH ROW EXECUTE FUNCTION knowledge_edges_keep_redacted();
DROP TRIGGER IF EXISTS keep_redacted ON knowledge_ir;
CREATE TRIGGER keep_redacted BEFORE INSERT OR UPDATE ON knowledge_ir
    FOR EACH ROW EXECUTE FUNCTION knowledge_ir_keep_redacted();
DROP TRIGGER IF EXISTS keep_redacted ON knowledge_node_embeddings;
CREATE TRIGGER keep_redacted BEFORE INSERT OR UPDATE ON knowledge_node_embeddings
    FOR EACH ROW EXECUTE FUNCTION knowledge_vectors_keep_redacted();

ALTER TABLE knowledge_events DROP CONSTRAINT IF EXISTS knowledge_events_event_type_check;
ALTER TABLE knowledge_events ADD CONSTRAINT knowledge_events_event_type_check
    CHECK (event_type IN (
        'parsed', 'extracted', 'embedded', 'indexed',
        'archived', 'failed', 'resumed', 'deleted', 'redacted'));
ALTER TABLE knowledge_events DROP CONSTRAINT IF EXISTS knowledge_events_job_check;
ALTER TABLE knowledge_events ADD CONSTRAINT knowledge_events_job_check
    CHECK (event_type IN ('deleted', 'redacted')
           OR (job_id IS NOT NULL AND attempt_id IS NOT NULL));
