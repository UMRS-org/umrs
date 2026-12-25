-- 0177 (ADR-108 D-4, S-W3b): the artifact of an established document.
--
-- An artifact a work level ingested lands proposed and tagged (0151), and no
-- statement ever promoted it: after a person had established the whole
-- document, the artifact lists, the counts and the lineage still left it out
-- for everybody outside that level. KnowledgeStore.establish_node now promotes
-- the artifact with its file node or one of its chunks; this does it for the
-- documents established before.
--
-- Idempotent; touches only proposed artifacts (written under a scope token).

UPDATE knowledge_artifacts a
   SET tier = 'established'
 WHERE a.tier = 'proposed'
   AND EXISTS (
       SELECT 1 FROM knowledge_nodes n
        WHERE n.project_id = a.project_id
          AND n.content->>'artifact_id' = a.artifact_id
          AND n.status = 'established'
          AND (n.node_type = 'file' OR n.content->>'kind' = 'chunk'));
