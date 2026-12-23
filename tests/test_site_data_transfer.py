"""The site declares which file-transfer modes it allows."""

from __future__ import annotations

from pathlib import Path

import pytest
from umrs.orchestrator.site_config import load_site_config


def _load(tmp_path: Path, block: str = ""):
    path = tmp_path / "site.yaml"
    path.write_text("name: transfer-test\n" + block)
    return load_site_config(str(path))


def test_absent_block_defaults_to_relay_only(tmp_path: Path) -> None:
    cfg = _load(tmp_path)
    assert cfg.data_transfer.modes_allowed == ["relay"]
    assert cfg.data_transfer.default_mode == "relay"
    assert cfg.data_transfer.allows("relay")
    assert not cfg.data_transfer.allows("direct")


def test_both_modes_with_direct_default(tmp_path: Path) -> None:
    cfg = _load(
        tmp_path,
        "data_transfer:\n  modes_allowed: [relay, direct]\n  default_mode: direct\n",
    )
    assert cfg.data_transfer.modes_allowed == ["relay", "direct"]
    assert cfg.data_transfer.default_mode == "direct"
    assert cfg.data_transfer.allows("direct")


def test_single_mode_infers_omitted_default(tmp_path: Path) -> None:
    cfg = _load(tmp_path, "data_transfer:\n  modes_allowed: [direct]\n")
    assert cfg.data_transfer.modes_allowed == ["direct"]
    assert cfg.data_transfer.default_mode == "direct"


@pytest.mark.parametrize(
    "block",
    [
        "data_transfer:\n  modes_allowed: [relay]\n  unknown: true\n",
        "data_transfer:\n  modes_allowed: [relay, other]\n  default_mode: relay\n",
        "data_transfer:\n  modes_allowed: []\n  default_mode: relay\n",
        "data_transfer:\n  modes_allowed: [relay, relay]\n  default_mode: relay\n",
        "data_transfer:\n  modes_allowed: [relay]\n  default_mode: direct\n",
        "data_transfer:\n  modes_allowed: [direct]\n  default_mode: null\n",
        "data_transfer:\n  modes_allowed: [relay, '']\n  default_mode: relay\n",
    ],
)
def test_invalid_blocks_are_refused(tmp_path: Path, block: str) -> None:
    with pytest.raises(ValueError, match=r"^site\.yaml data_transfer"):
        _load(tmp_path, block)
