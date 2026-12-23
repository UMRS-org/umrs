"""D-37: connect-info advertises the public-provider relay configuration."""

from __future__ import annotations

from umrs.api import ops


def test_public_via_proxy_is_true_when_the_relay_is_configured(monkeypatch) -> None:
    monkeypatch.setenv("UMRS_INFER_HOST", "infer.example.test")

    result = ops.ops_connect_info(x_user_id=None)

    assert result["public_via_proxy"] is True
    assert ops.ConnectInfoResponse(**result).public_via_proxy is True


def test_public_via_proxy_is_false_without_the_relay(monkeypatch) -> None:
    monkeypatch.delenv("UMRS_INFER_HOST", raising=False)

    result = ops.ops_connect_info(x_user_id=None)

    assert result["public_via_proxy"] is False
    assert ops.ConnectInfoResponse(**result).public_via_proxy is False
