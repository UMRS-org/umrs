"""Pure media verdicts use the exact modality null and fail closed (D-60.4)."""

from __future__ import annotations

import copy

import pytest
from umrs.knowledge.retrieval import cutoff
from umrs.knowledge.retrieval.calibrate import NullStats
from umrs.knowledge.retrieval.media_verdicts import summarize_media_hits, z_null_verdict

NULL = NullStats(mu=0.40, sigma=0.02, n=30, model="omni-encoder")


@pytest.fixture(autouse=True)
def _defaults(monkeypatch):
    for name in cutoff._DEFAULTS:
        monkeypatch.delenv(name, raising=False)


def _hit(node_id: str, score: float, modality: str = "image") -> dict:
    return {
        "node_id": node_id,
        "modality": modality,
        "page": 7,
        "source_name": "figure.png",
        "source_ref": "artifact/figure.png",
        "score": score,
    }


def test_nonsense_query_has_no_sufficient_media_hit():
    """Null-like cosines are insufficient even when one is ranked first."""
    hits = [_hit("n1", 0.401), _hit("n2", 0.399), _hit("n3", 0.400)]

    calibrated, report = summarize_media_hits(hits, {"image": NULL}, {"image": 30})

    assert not any(hit["sufficiency"]["status"] == "sufficient" for hit in calibrated)
    assert all(hit["sufficiency"]["status"] == "insufficient" for hit in calibrated)
    assert report["sufficiency"]["status"] == "insufficient"
    assert report["sufficiency"]["basis"] == "z_null"
    assert "no sufficient media hit" in report["reason"]
    assert "z_null" in report["reason"]


def test_high_z_is_sufficient_but_partial_band_is_not_promoted():
    high = z_null_verdict(NULL.mu + 3.0 * NULL.sigma, NULL)
    partial = z_null_verdict(NULL.mu + 2.5 * NULL.sigma, NULL)

    assert (high.status, high.basis, high.value) == ("sufficient", "z_null", 3.0)
    assert (partial.status, partial.basis, partial.value) == ("partial", "z_null", 2.5)
    assert high.threshold == cutoff.constant("UMRS_RAG_Z_SUFFICIENT")

    hits, report = summarize_media_hits(
        [_hit("partial", NULL.mu + 2.5 * NULL.sigma)], {"image": NULL}
    )
    assert hits[0]["sufficiency"]["status"] == "partial"
    assert report["sufficiency"]["status"] == "partial"
    assert "no sufficient media hit" in report["reason"]


def test_lane_uses_unrounded_z_when_verdict_values_tie():
    null = NullStats(mu=0.0, sigma=1.0, n=30, model="omni-encoder")
    hits = [_hit("partial", 2.99999), _hit("sufficient", 3.0)]

    calibrated, report = summarize_media_hits(hits, {"image": null})

    assert calibrated[0]["sufficiency"]["status"] == "partial"
    assert calibrated[0]["sufficiency"]["value"] == 3.0
    assert calibrated[1]["sufficiency"]["status"] == "sufficient"
    assert calibrated[1]["sufficiency"]["value"] == 3.0
    assert report["sufficiency"]["status"] == "sufficient"
    assert "reason" not in report


def test_z_null_uses_the_shared_sigma_floor_and_band_threshold():
    tiny_spread = NullStats(mu=0.0, sigma=1e-9, n=30, model="omni-encoder")

    partial = z_null_verdict(0.0000025, tiny_spread)
    insufficient = z_null_verdict(0.401, NULL)

    assert partial.status == "partial"
    assert partial.value == 2.5
    assert partial.threshold == cutoff.constant("UMRS_RAG_Z_SUFFICIENT")
    assert insufficient.status == "insufficient"
    assert insufficient.threshold == cutoff.constant("UMRS_RAG_Z_PARTIAL")


def test_zero_sigma_uses_the_shared_floor_for_a_high_z_hit():
    zero_spread = NullStats(mu=0.0, sigma=0.0, n=30, model="omni-encoder")

    verdict = z_null_verdict(0.000003, zero_spread)

    assert (verdict.status, verdict.basis, verdict.value) == ("sufficient", "z_null", 3.0)


def test_missing_null_and_empty_scope_fail_closed():
    missing, missing_report = summarize_media_hits([_hit("n1", 0.99)], {})
    empty, empty_report = summarize_media_hits([_hit("n1", 0.99)], {}, {"image": 0})

    assert missing[0]["sufficiency"]["status"] == "insufficient"
    assert missing[0]["sufficiency"]["basis"] == "no_null"
    assert missing_report["reason"] == "no calibrated null for modality image"
    assert empty[0]["sufficiency"]["status"] == "insufficient"
    assert empty[0]["sufficiency"]["basis"] == "no_vectors"
    assert "empty media scope" in empty_report["reason"]


def test_mixed_modalities_never_borrow_a_null():
    hits = [_hit("image", 0.99), _hit("audio", 0.99, "audio")]
    original = copy.deepcopy(hits)

    calibrated, report = summarize_media_hits(hits, {"image": NULL}, {"image": 30, "audio": 30})

    assert calibrated[0]["sufficiency"]["status"] == "sufficient"
    assert calibrated[1]["sufficiency"]["status"] == "insufficient"
    assert calibrated[1]["sufficiency"]["basis"] == "no_null"
    assert "audio" in calibrated[1]["sufficiency"]["detail"]
    assert report["calibrated"] is False
    assert hits == original


def test_only_verdict_data_changes_and_provenance_is_preserved():
    hit = _hit("n1", 0.46)
    hit["sufficiency"] = {"status": "unknown", "basis": "stale"}
    original = copy.deepcopy(hit)

    calibrated, _report = summarize_media_hits([hit], {"image": NULL})

    assert hit == original
    expected = dict(original)
    expected["sufficiency"] = calibrated[0]["sufficiency"]
    assert calibrated[0] == expected
    assert calibrated[0]["source_name"] == original["source_name"]
    assert calibrated[0]["source_ref"] == original["source_ref"]
    assert calibrated[0]["page"] == original["page"]


def test_empty_scope_with_no_hits_has_an_explicit_lane_reason():
    hits, report = summarize_media_hits([], {}, {})

    assert hits == []
    assert report["sufficiency"]["status"] == "insufficient"
    assert report["sufficiency"]["basis"] == "no_vectors"
    assert report["reason"] == "empty media scope"
