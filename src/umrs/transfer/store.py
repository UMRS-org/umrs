"""The transfer worker's read of ``data_sources``: the metadata every process
may read, and the sealed columns only this one may (its role's grant is in
migration 0172). Nothing here opens an envelope."""

from __future__ import annotations

from umrs.security.seal import SealedBlob
from umrs.sources.records import PgSourceStore

_SEALED_SQL = """
SELECT seal_key_id, dek_wrapped, nonce, ciphertext
  FROM data_sources
 WHERE id = %s AND tombstoned_at IS NULL AND lane = 'server' AND has_credential
"""


class TransferSourceStore(PgSourceStore):
    """``PgSourceStore`` plus the sealed credential of one live source."""

    def sealed(self, source_id: str) -> SealedBlob | None:
        rows = self._run(_SEALED_SQL, (source_id,))
        if not rows:
            return None
        row = rows[0]
        return SealedBlob(
            seal_key_id=str(row["seal_key_id"]),
            dek_wrapped=bytes(row["dek_wrapped"]),
            nonce=bytes(row["nonce"]),
            ciphertext=bytes(row["ciphertext"]),
        )


__all__ = ["TransferSourceStore"]
