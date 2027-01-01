"""Connector sync runner (P2) — durable, isolated, deduplicating intake.

Executes one connector sync run end-to-end:

1. Load durable checkpoint (``SyncCheckpoint.cursor`` + metadata) from the
   sync-state store (migration 0063) — survives restart.
2. Stream ``Connector.fetch`` documents, applying **content-hash dedup**
   (``sha256(length-prefixed source_id + content)`` against
   ``connector_seen_hashes``).
3. Forward unseen documents to the ingest callback (knowledge ingestion or
   an operator-provided sink; default collects without side effects).
4. Persist cursor, stats, errors, and dead letters (DLQ JSONB) — one
   failing connector never blocks others; failures are replayable rows.

No knowledge-job dependency: the runner is usable stand-alone and by the
future durable connector_sync job executor (I2).
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable, Iterator
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from typing import Any

from . import Connector, ConnectorConfig, Document, SyncCheckpoint
from .intake_gate import IntakeGate, IntakePolicy
from .sync_state import SyncStateRecord

logger = logging.getLogger(__name__)

_DEAD_LETTER_CAP = 500  # keep DLQ rows bounded; oldest dropped first


@dataclass
class SyncRunReport:
    """Outcome of one connector sync run."""

    connector_name: str
    status: str  # "ok" | "error"
    docs_seen: int = 0
    docs_synced: int = 0
    docs_skipped_dup: int = 0
    docs_failed: int = 0
    docs_blocked: int = 0
    new_cursor: str | None = None
    dead_letters: list[dict[str, str]] = field(default_factory=list)
    scan_patterns: dict[str, int] = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "connector_name": self.connector_name,
            "status": self.status,
            "docs_seen": self.docs_seen,
            "docs_synced": self.docs_synced,
            "docs_skipped_dup": self.docs_skipped_dup,
            "docs_failed": self.docs_failed,
            "docs_blocked": self.docs_blocked,
            "new_cursor": self.new_cursor,
            "dead_letters": list(self.dead_letters),
            "scan_patterns": dict(self.scan_patterns),
            "error": self.error,
        }


def _doc_hash(doc: Document) -> str:
    """Deterministic dedup key with an unambiguous field boundary."""
    source_id = doc.source_id.encode()
    content = doc.content.encode()
    return hashlib.sha256(
        len(source_id).to_bytes(8, "big") + source_id + content
    ).hexdigest()


def _emit_metrics(
    config: ConnectorConfig, report: SyncRunReport, elapsed: float
) -> None:
    """Record X1 connector metrics; instrumentation never breaks a sync."""
    try:
        from ..metrics import METRICS

        ctype = config.connector_type.value
        METRICS.connector_sync(ctype, report.status, elapsed)
        METRICS.connector_docs(
            ctype,
            synced=report.docs_synced,
            dup=report.docs_skipped_dup,
            failed=report.docs_failed,
            blocked=report.docs_blocked,
        )
    except Exception:
        logger.debug("connector metrics emission failed", exc_info=True)


class ConnectorSyncRunner:
    """Executes connector syncs with durable checkpoints and dedup."""

    def __init__(self, store, policy: IntakePolicy | None = None) -> None:
        self._store = store
        self._gate = IntakeGate(policy)

    def run(
        self,
        connector: Connector,
        config: ConnectorConfig,
        *,
        ingest: Callable[[Document], None] | None = None,
        docs_iter: Iterator[Document] | None = None,
    ) -> SyncRunReport:
        """Run one sync; ingest callback receives unseen docs only.

        ``docs_iter`` is a test seam: when provided it is used instead of
        ``connector.fetch`` (avoids mocking connector internals).
        """
        name = config.name
        report = SyncRunReport(connector_name=name, status="running")
        prior = self._store.get(name)
        checkpoint = _checkpoint_from(prior, name)
        ingest_fn = ingest or (lambda doc: None)

        if config.enabled is False:
            report.status = "skipped_disabled"
            _emit_metrics(config, report, 0.0)
            return report

        import time as _time

        start = _time.monotonic()

        # Provisional row first: seen-hashFK requires the state row to exist
        # before any dedup insert lands (also makes the run visible mid-sync).
        self._persist(name, config, checkpoint, prior, report)

        try:
            source = (
                docs_iter
                if docs_iter is not None
                else connector.fetch(config, checkpoint)
            )
            self._consume(connector, source, name, ingest_fn, report)
        except Exception as exc:  # noqa: BLE001 — isolation: mark, don't raise
            logger.warning("connector %s sync failed: %s", name, exc)
            report.status = "error"
            report.error = f"{exc.__class__.__name__}: {exc}"
        else:
            report.status = "ok"

        elapsed = _time.monotonic() - start
        self._persist(name, config, checkpoint, prior, report)
        _emit_metrics(config, report, elapsed)
        return report

    # ── internals ─────────────────────────────────────────────────────────

    def _consume(
        self,
        connector: Connector,
        source,
        name: str,
        ingest_fn,
        report: SyncRunReport,
    ) -> None:
        """Stream documents; dedup first, then gate, ingest, collect DLQ."""
        cursor = None
        cursor_hook = getattr(connector, "document_checkpoint_cursor", None)
        unseen_doc_index = 0
        for doc in source:
            report.docs_seen += 1
            try:
                digest = _doc_hash(doc)
                duplicate = self._store.seen(name, digest)
            except Exception as exc:  # noqa: BLE001 — dead-letter and continue
                report.docs_failed += 1
                _append_dead_letter(
                    report,
                    {
                        "source_id": doc.source_id,
                        "error": f"{exc.__class__.__name__}: {exc}",
                    }
                )
                continue
            if duplicate:
                report.docs_skipped_dup += 1
                cursor = _advance_cursor(cursor_hook, doc, cursor, report)
                continue
            decision = self._gate.inspect(doc, doc_index=unseen_doc_index)
            unseen_doc_index += 1
            if decision.action != "allow":
                # Only the contiguous admitted prefix may advance the cursor.
                cursor_hook = None
                report.docs_blocked += 1
                pat = decision.pattern or "gate:block"
                report.scan_patterns[pat] = report.scan_patterns.get(pat, 0) + 1
                _append_dead_letter(
                    report,
                    {
                        "source_id": doc.source_id,
                        "blocked_by": pat,
                        "reason": decision.reason,
                    }
                )
                continue
            cursor = _advance_cursor(cursor_hook, doc, cursor, report)
            try:
                ingest_fn(doc)
                self._store.mark_seen(name, digest)
                report.docs_synced += 1
            except Exception as exc:  # noqa: BLE001 — dead-letter and continue
                report.docs_failed += 1
                _append_dead_letter(
                    report,
                    {
                        "source_id": doc.source_id,
                        "error": f"{exc.__class__.__name__}: {exc}",
                    }
                )

    def _persist(
        self,
        name: str,
        config: ConnectorConfig,
        checkpoint: SyncCheckpoint,
        prior: SyncStateRecord | None,
        report: SyncRunReport,
    ) -> None:
        """Write cursor + stats + DLQ back to the durable store."""
        dlq = ((prior.dlq if prior else []) + report.dead_letters)[_DLQ_CAP_DROP:]
        checkpoint_payload = _checkpoint_payload(prior, checkpoint, report)
        if report.docs_blocked:
            checkpoint_payload["last_scan"] = {
                "blocked": report.docs_blocked,
                "patterns": dict(report.scan_patterns),
            }
        last_sync_at = prior.last_sync_at if prior else None
        if report.status == "ok" and not report.docs_failed:
            last_sync_at = datetime.now(timezone.utc).isoformat()
        self._store.put(
            SyncStateRecord(
                name=name,
                connector_type=config.connector_type.value,
                cursor=_cursor_for_persistence(checkpoint, prior, report),
                last_sync_at=last_sync_at,
                last_status=report.status,
                docs_synced=(prior.docs_synced if prior else 0) + report.docs_synced,
                errors_count=(prior.errors_count if prior else 0) + report.docs_failed,
                dlq=dlq,
                checkpoint_json=checkpoint_payload,
                last_error=report.error,
            )
        )


_DLQ_CAP_DROP = -_DEAD_LETTER_CAP


def _append_dead_letter(report: SyncRunReport, entry: dict[str, str]) -> None:
    """Retain the newest report entries without limiting failure processing."""
    report.dead_letters.append(entry)
    del report.dead_letters[:_DLQ_CAP_DROP]


def _checkpoint_from(prior: SyncStateRecord | None, name: str) -> SyncCheckpoint:
    """Reconstruct the SyncCheckpoint a connector expects."""
    if prior is None:
        return SyncCheckpoint(connector_name=name)
    metadata = deepcopy(prior.checkpoint_json or {})
    if prior.connector_type == "slack":
        # A rolled-back retry bookmark must not rewind the preserved snapshot.
        _discard_stale_retry_bookmarks(metadata, prior.errors_count)
    return SyncCheckpoint(
        connector_name=prior.name,
        last_sync=_parse_dt(prior.last_sync_at),
        cursor=prior.cursor,
        docs_synced=prior.docs_synced,
        errors=prior.errors_count,
        # Connectors may mutate nested resume state in place.  Keep that
        # state detached from the store's prior record for failed-run restore.
        metadata=metadata,
    )


def _discard_stale_retry_bookmarks(metadata: dict[str, Any], errors: int) -> None:
    """Ignore retry hints from runs whose resume metadata was rolled back."""
    retries = metadata.get("history_retry")
    if not isinstance(retries, dict):
        return
    stale = [
        channel
        for channel, retry in retries.items()
        if isinstance(retry, dict) and errors > _retry_error_count(retry)
    ]
    for channel in stale:
        retries.pop(channel, None)
    if not retries:
        metadata.pop("history_retry", None)


def _retry_error_count(retry: dict[str, Any]) -> int:
    value = retry.get("errors", 0)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return 0
    return value


def _checkpoint_payload(
    prior: SyncStateRecord | None,
    checkpoint: SyncCheckpoint,
    report: SyncRunReport,
) -> dict[str, Any]:
    """Keep connector resume metadata unchanged when a document fails ingest."""
    payload = deepcopy(prior.checkpoint_json if prior else {})
    if not report.docs_failed:
        payload.update(checkpoint.metadata)
    return payload


def _advance_cursor(cursor_hook, doc: Document, cursor: str | None, report: SyncRunReport):
    """Advance only through the contiguous admitted prefix."""
    if cursor_hook is None:
        return cursor
    candidate = cursor_hook(doc)
    if candidate and _cursor_is_newer(candidate, cursor):
        report.new_cursor = candidate
        return candidate
    return cursor


def _cursor_for_persistence(
    checkpoint: SyncCheckpoint,
    prior: SyncStateRecord | None,
    report: SyncRunReport,
) -> str | None:
    """Select a derived cursor only after a completely successful ingest."""
    if report.docs_failed:
        return prior.cursor if prior else None
    cursor = checkpoint.cursor or (prior.cursor if prior else None)
    # DLQ'd ingest failures retain their historical ``ok`` report status,
    # but must not commit a cursor past documents that were not ingested.
    if (
        report.status == "ok"
        and not report.docs_failed
        and report.new_cursor
        and _cursor_is_newer(report.new_cursor, cursor)
    ):
        return report.new_cursor
    return cursor


def _parse_dt(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def _cursor_dt(value: str) -> datetime | None:
    """Parse an ISO cursor, interpreting a naive value as UTC."""
    parsed = _parse_dt(value)
    if parsed is not None and parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed


def _cursor_is_newer(candidate: str, current: str | None) -> bool:
    """Compare finite numeric and ISO source cursors without losing precision."""
    candidate_number = _decimal_cursor(candidate)
    if _is_non_finite_number(candidate_number):
        return False
    if current is None:
        return True
    current_number = _decimal_cursor(current)
    if candidate_number is not None and current_number is not None:
        return candidate_number > current_number
    if candidate_number is not None:
        return True
    if current_number is not None:
        return False
    candidate_dt = _cursor_dt(candidate)
    current_dt = _cursor_dt(current)
    if candidate_dt is not None and current_dt is not None:
        return candidate_dt > current_dt
    return candidate > current


def _is_non_finite_number(value: Decimal | None) -> bool:
    return value is not None and not value.is_finite()


def _decimal_cursor(value: str) -> Decimal | None:
    try:
        return Decimal(value)
    except (InvalidOperation, ValueError):
        return None


__all__ = ["ConnectorSyncRunner", "SyncRunReport"]
