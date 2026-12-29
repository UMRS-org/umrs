-- 0188 (ADR-083 D-1): identify the modality of canonical node embeddings.
-- Existing rows and callers remain text embeddings unless a writer supplies
-- another modality explicitly.

ALTER TABLE knowledge_node_embeddings
    ADD COLUMN IF NOT EXISTS modality TEXT NOT NULL DEFAULT 'text';

COMMENT ON COLUMN knowledge_node_embeddings.modality IS
    'Embedding modality (ADR-083 D-1); text for rows written before migration 0188.';
