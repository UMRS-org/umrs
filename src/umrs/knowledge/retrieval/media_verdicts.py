"""Pure, per-modality calibrated verdicts for media retrieval (ADR-083 D-5).

The media lane supplies hits and the exact top-1 null for each modality in its
resolved graph scope. This module only applies the existing ``z_null`` bands;
it never queries a database, resolves a scope, or invokes an encoder. A null
from another graph or modality is not evidence, so missing calibration fails
closed instead of falling back to rank or raw cosine.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from umrs_protocol.retrieval import RetrievalSufficiency

from . import cutoff
from .calibrate import NullStats

_MAX_REASON = 300


def _insufficient(basis: str, reason: str) -> RetrievalSufficiency:
    return RetrievalSufficiency(
        status="insufficient", basis=basis, detail=reason[:_MAX_REASON]
    )


def z_null_verdict(cosine: Any, null: NullStats | None) -> RetrievalSufficiency:
    """Apply the shared partial/sufficient bands to one media cosine.

    ``null`` must be the exact top-1 null for this hit's graph and modality;
    scope validation belongs to :func:`summarize_media_hits`, which has that
    context. Invalid or absent calibration is never promoted to evidence.
    """
    return _verdict_and_z(cosine, null)[0]


def _verdict_and_z(
    cosine: Any, null: NullStats | None
) -> tuple[RetrievalSufficiency, float | None]:
    """Build the public rounded verdict and retain its exact z for ranking."""
    high = cutoff.constant("UMRS_RAG_Z_SUFFICIENT")
    low = cutoff.constant("UMRS_RAG_Z_PARTIAL")
    if null is None:
        return _insufficient("no_null", "no calibrated media null"), None
    if not math.isfinite(null.sigma) or null.sigma < 0:
        return _insufficient("no_null", "invalid calibrated media null"), None
    try:
        value = (float(cosine) - null.mu) / max(float(null.sigma), 1e-6)
    except (TypeError, ValueError, OverflowError):
        return _insufficient("invalid_score", "media cosine is not numeric"), None
    if not math.isfinite(value):
        return _insufficient("invalid_score", "media cosine is not finite"), None
    status = (
        "sufficient" if value >= high else "partial" if value >= low else "insufficient"
    )
    threshold = low if status == "insufficient" else high
    return (
        RetrievalSufficiency(
            status=status,
            basis="z_null",
            value=round(value, 4),
            threshold=threshold,
            detail=f"z_null {value:.4f} vs {threshold:g}",
        ),
        value,
    )


def _scope_reason(scope_counts: Mapping[str, int] | None) -> tuple[str, str] | None:
    if scope_counts is None:
        return None
    if not scope_counts:
        return "no_vectors", "empty media scope"
    if all(count == 0 for count in scope_counts.values()):
        return "no_vectors", "empty media scope: no media vectors"
    return None


def _null_for(
    modality: str,
    nulls: Mapping[str, NullStats | None],
    scope_counts: Mapping[str, int] | None,
) -> tuple[NullStats | None, RetrievalSufficiency | None]:
    if scope_counts is not None and modality not in scope_counts:
        return None, _insufficient(
            "no_null", f"no calibrated null for modality {modality}"
        )
    if scope_counts is not None and scope_counts[modality] == 0:
        return None, _insufficient(
            "no_vectors", f"empty media scope for modality {modality}"
        )
    if modality not in nulls or nulls[modality] is None:
        return None, _insufficient(
            "no_null", f"no calibrated null for modality {modality}"
        )
    return nulls[modality], None


def _lane_verdict(
    out: Sequence[Mapping[str, Any]],
    calibrated: Sequence[tuple[Mapping[str, Any], float]],
    empty_reason: tuple[str, str] | None,
) -> tuple[RetrievalSufficiency, str]:
    if calibrated:
        best = max(calibrated, key=lambda item: item[1])[0]
        verdict = RetrievalSufficiency.from_dict(best["sufficiency"])
        reason = (
            ""
            if verdict.status == "sufficient"
            else f"no sufficient media hit ({verdict.detail})"
        )
        return verdict, reason
    if empty_reason is not None:
        basis, detail = empty_reason
        return _insufficient(basis, detail), detail
    if out:
        verdict = RetrievalSufficiency.from_dict(out[0]["sufficiency"])
        return verdict, verdict.detail
    verdict = _insufficient("no_hits", "no media hits")
    return verdict, verdict.detail


def summarize_media_hits(
    hits: Sequence[Mapping[str, Any]],
    nulls: Mapping[str, NullStats | None],
    scope_counts: Mapping[str, int] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return copied hits with calibrated verdicts and a bounded lane summary.

    ``nulls`` and optional ``scope_counts`` are keyed by modality and describe
    the already-resolved graph scope. Every input mapping is shallow-copied:
    source/page provenance and all other fields survive unchanged, and only
    ``sufficiency`` is added or replaced. The summary's verdict describes the
    highest-z hit, never merely the first or highest-cosine hit.
    """
    empty_reason = _scope_reason(scope_counts)
    calibrated: list[tuple[dict[str, Any], float]] = []
    out: list[dict[str, Any]] = []
    for hit in hits:
        item = dict(hit)
        modality = str(item.get("modality", ""))
        null, missing = _null_for(modality, nulls, scope_counts)
        if missing is None:
            verdict, z_value = _verdict_and_z(item.get("score"), null)
        else:
            verdict, z_value = missing, None
        item["sufficiency"] = verdict.to_dict()
        if z_value is not None:
            calibrated.append((item, z_value))
        out.append(item)

    lane_verdict, reason = _lane_verdict(out, calibrated, empty_reason)

    report: dict[str, Any] = {
        "status": "ok",
        "calibrated": bool(out) and len(calibrated) == len(out),
        "sufficiency": lane_verdict.to_dict(),
        "n": len(out),
    }
    if reason:
        report["reason"] = reason[:_MAX_REASON]
    return out, report


# Short aliases for callers that already operate in a media-specific module.
media_verdict = z_null_verdict
calibrate_media_hits = summarize_media_hits

__all__ = [
    "calibrate_media_hits",
    "media_verdict",
    "summarize_media_hits",
    "z_null_verdict",
]
