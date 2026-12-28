"""ADR-082 D-2 catalog media-region records and their additive migration."""

from __future__ import annotations

import re
from pathlib import Path

from umrs.data_catalog.schema import CatalogRegion

MIGRATION = (
    Path(__file__).resolve().parents[1] / "src" / "umrs" / "migrations" / "0183_catalog_regions.sql"
)


def _sql_code() -> str:
    """Read SQL without comments, so contract checks inspect executable text."""
    return "\n".join(
        line for line in MIGRATION.read_text().splitlines() if not line.lstrip().startswith("--")
    )


def _assert_migration_contract() -> None:
    code = _sql_code()
    required = [
        r"CREATE\s+TABLE\s+IF\s+NOT\s+EXISTS\s+catalog_regions\b",
        r"\bregion_id\s+TEXT\s+PRIMARY\s+KEY\b",
        r"\bproject_id\s+TEXT\s+NOT\s+NULL\b",
        r"\bnode_id\s+TEXT\b",
        r"\bcontent_sha256\s+TEXT\s+NOT\s+NULL\b",
        r"\bregion_kind\s+TEXT\s+NOT\s+NULL\b",
        r"\bregion_index\s+INTEGER\s+NOT\s+NULL\b",
        r"\btime_start_s\s+DOUBLE\s+PRECISION\b",
        r"\btime_end_s\s+DOUBLE\s+PRECISION\b",
        r"\btime_origin\s+TEXT\b",
        r"\btime_basis\s+TEXT\b",
        r"\bbbox\s+JSONB\b",
        r"\bpage\s+INTEGER\b",
        r"\bpolygon\s+JSONB\b",
        r"\bconfidence\s+DOUBLE\s+PRECISION\b",
        r"\bextractor\s+TEXT\b",
        r"\bextractor_version\s+TEXT\b",
        r"\bderived_from_key\s+TEXT\b",
        r"\battrs\s+JSONB\s+NOT\s+NULL\s+DEFAULT\s+'\{\}'::jsonb\b",
        r"FOREIGN\s+KEY\s*\(node_id\)\s+REFERENCES\s+knowledge_nodes\s*\(node_id\)",
        r"FOREIGN\s+KEY\s*\(project_id,\s*derived_from_key\)\s+"
        r"REFERENCES\s+catalog_objects\s*\(project_id,\s*s3_key\)",
        r"CREATE\s+INDEX\s+IF\s+NOT\s+EXISTS\s+idx_catalog_regions_project\s+"
        r"ON\s+catalog_regions\s*\(project_id\)",
        r"CREATE\s+INDEX\s+IF\s+NOT\s+EXISTS\s+idx_catalog_regions_asset\s+"
        r"ON\s+catalog_regions\s*\(project_id,\s*derived_from_key\)",
        r"CREATE\s+INDEX\s+IF\s+NOT\s+EXISTS\s+idx_catalog_regions_content_sha256\s+"
        r"ON\s+catalog_regions\s*\(content_sha256\)",
    ]
    missing = [pattern for pattern in required if not re.search(pattern, code, re.I)]
    assert not missing, f"migration contract is missing: {missing}"

    forbidden = [
        r"ALTER\s+TABLE\s+catalog_objects\b",
        r"(?:INSERT|UPDATE|DELETE)\s+(?:INTO\s+|FROM\s+)?catalog_objects\b",
        r"(?:INSERT|UPDATE|DELETE)\s+(?:INTO\s+|FROM\s+)?knowledge_nodes\b",
    ]
    assert not any(re.search(pattern, code, re.I) for pattern in forbidden)


def test_catalog_region_record_and_migration() -> None:
    payload = {
        "region_id": "region-0001",
        "node_id": "node-media",
        "content_sha256": "a" * 64,
        "region_kind": "media",
        "region_index": 2,
        "time_start_s": 1.25,
        "time_end_s": 4.5,
        "time_origin": "media_start",
        "time_basis": "seconds",
        "bbox": [0.1, 0.2, 0.7, 0.8],
        "page": 3,
        "polygon": [[0.1, 0.2], [0.7, 0.2], [0.7, 0.8]],
        "confidence": 0.87,
        "extractor": "media-extractor",
        "extractor_version": "1.2.0",
        "derived_from_key": "project/media.mp4",
        "attrs": {"label": "speaker", "nested": {"source": "frame"}},
        "fragment": "#t=1.25,4.5&xywh=0.1,0.2,0.6,0.6",
    }

    region = CatalogRegion.from_dict(payload)
    assert region.to_dict() == payload
    assert CatalogRegion.from_dict(region.to_dict()) == region
    _assert_migration_contract()
