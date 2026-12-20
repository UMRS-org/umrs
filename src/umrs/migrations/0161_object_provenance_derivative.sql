-- 0161 (alpha M-3): indexed lookup of playable derivatives by source SHA-256.
--
-- The route reads both pending and verified candidates so it can explain why
-- a copy is not playable; verification is still enforced before returning one.

CREATE INDEX IF NOT EXISTS object_provenance_derivative_of_idx
    ON object_provenance (derivative_of)
    WHERE derivative_of IS NOT NULL;
