"""Pin exactly one SHA-256 digest to each version of the HPC gate."""

from __future__ import annotations

import hashlib
from pathlib import Path

from umrs_protocol import hpc_gate

GATE_FILE = (
    Path(__file__).resolve().parents[1]
    / "protocol"
    / "src"
    / "umrs_protocol"
    / "hpc_gate.py"
)
GATE_SHA256_BY_VERSION = {
    "5": "1dc01dfe4c048c6980671e8fa90c348c603a6b1b0723329e42a54b648f2d3c47",
    "6": "bfe1f88ed943ede4266675381b52e3691aa61bb304bf0956cbb71f83a72a8ae9",
}


def test_gate_sha256_is_pinned_to_gate_version() -> None:
    actual_sha256 = hashlib.sha256(GATE_FILE.read_bytes()).hexdigest()
    expected_sha256 = GATE_SHA256_BY_VERSION.get(hpc_gate.GATE_VERSION)

    assert actual_sha256 == expected_sha256, (
        f"hpc_gate.py has sha256 {actual_sha256} for gate version "
        f"{hpc_gate.GATE_VERSION}, but the pin table records {expected_sha256}. "
        "Bump GATE_VERSION and update the GATE_SHA256_BY_VERSION table when "
        "hpc_gate.py changes; keep exactly one sha256 per version."
    )
