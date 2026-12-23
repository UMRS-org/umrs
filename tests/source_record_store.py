"""An in-memory stand-in for ``PgSourceStore``, for route tests.

It keeps what the table keeps, the sealed envelope included, so a test can
ask whether a credential was stored, sealed or erased. ``PgSourceStore``'s
own statements are tested in ``test_source_records.py``.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import replace

from umrs.security.seal import SealedBlob
from umrs.sources.records import (
    SCOPE_PROJECT,
    SourceNameTaken,
    SourceRecord,
    visible_to,
)


class InMemorySourceStore:
    def __init__(self) -> None:
        self.rows: dict[str, SourceRecord] = {}
        self.sealed: dict[str, SealedBlob] = {}
        self.tombstoned: set[str] = set()

    def _live(self) -> list[SourceRecord]:
        return [r for r in self.rows.values() if r.id not in self.tombstoned]

    def _same_owner(self, a: SourceRecord, b: SourceRecord) -> bool:
        return a.principal == b.principal

    def insert(self, record: SourceRecord, sealed: SealedBlob | None) -> SourceRecord:
        if any(self._same_owner(r, record) and r.name == record.name for r in self._live()):
            raise SourceNameTaken(record.name)
        now = dt.datetime(2026, 12, 24, tzinfo=dt.timezone.utc)
        stored = replace(
            record,
            has_credential=sealed is not None,
            seal_key_id=sealed.seal_key_id if sealed else None,
            created_at=now,
            updated_at=now,
        )
        self.rows[record.id] = stored
        if sealed is not None:
            self.sealed[record.id] = sealed
        return stored

    def list_visible(self, user_id: str, project_id: str) -> list[SourceRecord]:
        return [r for r in self._live() if visible_to(r, user_id, project_id)]

    def get(self, source_id: str) -> SourceRecord | None:
        row = self.rows.get(source_id)
        return row if row is not None and row.id not in self.tombstoned else None

    def count_live(self, scope: str, owner: str, project_id: str) -> int:
        if scope == SCOPE_PROJECT:
            return sum(1 for r in self._live() if r.scope == scope and r.project_id == project_id)
        return sum(1 for r in self._live() if r.scope == scope and r.owner == owner)

    def tombstone(self, source_id: str) -> bool:
        if self.get(source_id) is None:
            return False
        self.tombstoned.add(source_id)
        self.sealed.pop(source_id, None)
        return True
