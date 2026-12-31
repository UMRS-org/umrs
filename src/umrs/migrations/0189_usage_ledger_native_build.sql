-- 0189: the usage ledger's lane of a native build (ADR-141 slice 4).
--
-- A signed native build (gate v6) runs under the person's own account
-- through their gate, like a gated step, and is ledgered the same way:
-- pending before the submit, submitted after it, settled from the gate's
-- usage. Its rows carry lane 'native_build'. The old values stay allowed.
-- No new table and no new column. Idempotent: the CHECK is replaced only
-- while it lacks the value.

DO $$ BEGIN
  IF NOT EXISTS (
    SELECT 1 FROM pg_constraint
    WHERE conname = 'hpc_usage_ledger_lane_check'
      AND position('native_build' IN pg_get_constraintdef(oid)) > 0
  ) THEN
    ALTER TABLE hpc_usage_ledger
      DROP CONSTRAINT IF EXISTS hpc_usage_ledger_lane_check;
    ALTER TABLE hpc_usage_ledger ADD CONSTRAINT hpc_usage_ledger_lane_check
      CHECK (lane IN ('staged_step', 'hpc_script', 'cluster_loop', 'native_build'));
  END IF;
END $$;
