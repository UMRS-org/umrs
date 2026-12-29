"""Rate-based cost estimates on usage summary rows."""

import asyncio
from types import SimpleNamespace

from umrs.api import usage
from umrs.billing import cost_model
from umrs.billing.cost_model import ModelPricing, TokenRates, compute_cost


def _tokens(row: dict) -> dict:
    return {
        "prompt_tokens": int(row.get("total_prompt_tokens") or 0),
        "completion_tokens": int(row.get("total_completion_tokens") or 0),
        "cached_read_tokens": int(row.get("total_cached_read_tokens") or 0),
        "cached_write_tokens": int(row.get("total_cached_write_tokens") or 0),
        "reasoning_tokens": int(row.get("total_reasoning_tokens") or 0),
        "audio_tokens": int(row.get("total_audio_tokens") or 0),
    }


def _assert_costed_row(row: dict, original_aggregates: dict, rates: TokenRates) -> None:
    expected = compute_cost(**_tokens(row), rates=rates)
    assert row["estimated_cost_usd"] == expected["total_cost"]
    assert row["cost_breakdown"] == expected
    assert {
        key: value for key, value in row.items() if key.startswith("total_")
    } == original_aggregates


def test_summary_rows_include_rate_based_cost_estimates(monkeypatch):
    defaults = TokenRates(
        prompt=2.0,
        completion=4.0,
        cached_read=0.2,
        cached_write=2.5,
        reasoning=5.0,
        audio=6.0,
    )
    override = TokenRates(
        prompt=1.0,
        completion=3.0,
        cached_read=0.1,
        cached_write=1.25,
        reasoning=3.5,
        audio=2.0,
    )
    monkeypatch.setattr(
        cost_model,
        "load_pricing",
        lambda: ModelPricing(defaults=defaults, overrides={"priced-model": override}),
    )
    rows = [
        {
            "model": "priced-model",
            "total_prompt_tokens": 1_000_000,
            "total_completion_tokens": 500_000,
            "total_cached_read_tokens": 200_000,
            "total_cached_write_tokens": 100_000,
            "total_reasoning_tokens": 50_000,
            "total_audio_tokens": 10_000,
        },
        {
            "day": "2026-01-02",
            "total_prompt_tokens": 2_000_000,
            "total_completion_tokens": 1_000_000,
            "total_cached_read_tokens": 500_000,
            "total_cached_write_tokens": 0,
            "total_reasoning_tokens": 100_000,
            "total_audio_tokens": 0,
        },
    ]
    original_aggregates = [
        {key: value for key, value in row.items() if key.startswith("total_")} for row in rows
    ]

    decorated = usage._decorate_summary_rows(rows)

    _assert_costed_row(decorated[0], original_aggregates[0], override)
    _assert_costed_row(decorated[1], original_aggregates[1], defaults)
    assert decorated[0]["cost_breakdown"]["prompt_cost"] == 0.8
    assert decorated[0]["cost_breakdown"]["completion_cost"] == 1.35
    assert decorated[0]["cost_breakdown"]["reasoning_cost"] == 0.175


def test_missing_and_null_optional_token_classes_cost_zero(monkeypatch):
    rates = TokenRates()
    monkeypatch.setattr(cost_model, "load_pricing", lambda: ModelPricing(defaults=rates))
    row = {
        "project_id": "project-a",
        "total_prompt_tokens": 100,
        "total_completion_tokens": 50,
        "total_cached_read_tokens": None,
        "total_reasoning_tokens": None,
    }
    original = row.copy()

    decorated = usage._decorate_summary_rows([row])[0]

    expected = compute_cost(prompt_tokens=100, completion_tokens=50, rates=rates)
    assert decorated["estimated_cost_usd"] == expected["total_cost"]
    assert decorated["cost_breakdown"] == expected
    assert decorated["cost_breakdown"]["cached_read_cost"] == 0
    assert decorated["cost_breakdown"]["cached_write_cost"] == 0
    assert decorated["cost_breakdown"]["reasoning_cost"] == 0
    assert decorated["cost_breakdown"]["audio_cost"] == 0
    assert all(decorated[key] == value for key, value in original.items())


def test_both_summary_routes_decorate_rows(monkeypatch):
    request = SimpleNamespace()
    monkeypatch.setattr(usage, "_get_pool", lambda _request: object())
    monkeypatch.setattr(usage, "_caller", lambda _request: ("user-a", True))
    monkeypatch.setattr(usage, "_query_summary", lambda *_args, **_kwargs: [{}])
    monkeypatch.setattr(
        usage,
        "_decorate_summary_rows",
        lambda rows: [{**row, "estimated_cost_usd": 0.0} for row in rows],
    )

    own = asyncio.run(usage.my_usage(request, group_by="model"))
    admin = asyncio.run(usage.usage_summary(request, group_by="day"))

    assert own["rows"] == [{"estimated_cost_usd": 0.0}]
    assert admin["rows"] == [{"estimated_cost_usd": 0.0}]
