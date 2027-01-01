"""Rate-based cost estimates on usage summary and record rows."""

import asyncio
from datetime import date
from types import SimpleNamespace

import pytest
from umrs.api import usage
from umrs.billing import cost_model
from umrs.billing.cost_model import ModelPricing, TokenRates, compute_cost


def _pricing() -> tuple[TokenRates, TokenRates]:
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
    return defaults, override


def _tokens(row: dict) -> dict:
    return {
        "prompt_tokens": int(row.get("total_prompt_tokens") or 0),
        "completion_tokens": int(row.get("total_completion_tokens") or 0),
        "cached_read_tokens": int(row.get("total_cached_read_tokens") or 0),
        "cached_write_tokens": int(row.get("total_cached_write_tokens") or 0),
        "reasoning_tokens": int(row.get("total_reasoning_tokens") or 0),
        "audio_tokens": int(row.get("total_audio_tokens") or 0),
    }


def _record_tokens(row: dict) -> dict:
    return {
        "prompt_tokens": int(row.get("prompt_tokens") or 0),
        "completion_tokens": int(row.get("completion_tokens") or 0),
        "cached_read_tokens": int(row.get("cached_read_tokens") or 0),
        "cached_write_tokens": int(row.get("cached_write_tokens") or 0),
        "reasoning_tokens": int(row.get("reasoning_tokens") or 0),
        "audio_tokens": int(row.get("audio_tokens") or 0),
    }


def _assert_record_costed_row(record: dict, original: dict, rates: TokenRates) -> None:
    expected = compute_cost(**_record_tokens(original), rates=rates)
    assert record["estimated_cost_usd"] == expected["total_cost"]
    assert record["cost_breakdown"] == expected
    assert {
        key: value
        for key, value in record.items()
        if key not in {"estimated_cost_usd", "cost_breakdown"}
    } == original


def _assert_costed_row(row: dict, original_aggregates: dict, rates: TokenRates) -> None:
    expected = compute_cost(**_tokens(row), rates=rates)
    assert row["estimated_cost_usd"] == expected["total_cost"]
    assert row["cost_breakdown"] == expected
    assert {
        key: value for key, value in row.items() if key.startswith("total_")
    } == original_aggregates


def _assert_billing_costed_row(row: dict, original: dict, rates: TokenRates) -> None:
    expected = compute_cost(**_tokens(original), rates=rates)
    assert row == {
        **original,
        "estimated_cost_usd": expected["total_cost"],
        "cost_breakdown": expected,
    }


def test_summary_rows_include_rate_based_cost_estimates(monkeypatch):
    defaults, override = _pricing()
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


def test_record_export_includes_rate_based_cost_estimates(monkeypatch):
    defaults, override = _pricing()
    monkeypatch.setattr(
        cost_model,
        "load_pricing",
        lambda: ModelPricing(defaults=defaults, overrides={"priced-model": override}),
    )
    rows = [
        {
            "id": 11,
            "event_time": "2026-01-02T03:04:05+00:00",
            "user_id": "user-a",
            "project_id": "project-a",
            "model": "priced-model",
            "prompt_tokens": 1_000_000,
            "completion_tokens": 500_000,
            "total_tokens": 1_500_000,
            "cached_read_tokens": 200_000,
            "cached_write_tokens": 100_000,
            "reasoning_tokens": 50_000,
            "audio_tokens": 10_000,
            "accepted_prediction_tokens": 7,
            "rejected_prediction_tokens": 3,
            "is_streaming": True,
            "duration_ms": 123,
            "status_code": 200,
        },
        {
            "id": 12,
            "model": "unknown-model",
            "prompt_tokens": 2_000_000,
            "completion_tokens": 1_000_000,
            "cached_read_tokens": 500_000,
            "cached_write_tokens": 0,
            "reasoning_tokens": 100_000,
            "audio_tokens": 0,
        },
        {
            "id": 13,
            "model": None,
            "prompt_tokens": 0,
            "completion_tokens": None,
            "cached_read_tokens": None,
        },
    ]
    originals = [row.copy() for row in rows]
    request = SimpleNamespace()
    pool = object()
    query_calls = []

    def query_records(*args, **kwargs):
        query_calls.append((args, kwargs))
        assert all("estimated_cost_usd" not in row for row in rows)
        return rows

    monkeypatch.setattr(usage, "_get_pool", lambda _request: pool)
    monkeypatch.setattr(usage, "_caller", lambda _request: ("user-a", True))
    monkeypatch.setattr(usage, "_query_records", query_records)

    result = asyncio.run(
        usage.usage_records(
            request,
            user_id="user-a",
            project_id="project-a",
            model=None,
            since=None,
            until=None,
            limit=25,
            offset=50,
        )
    )

    assert query_calls == [
        (
            (pool,),
            {
                "user_id": "user-a",
                "project_id": "project-a",
                "model": None,
                "since": None,
                "until": None,
                "limit": 25,
                "offset": 50,
            },
        )
    ]
    assert result["limit"] == 25
    assert result["offset"] == 50
    for record, original, rates in zip(
        result["records"], originals, (override, defaults, defaults), strict=True
    ):
        _assert_record_costed_row(record, original, rates)
    assert result["records"][2]["estimated_cost_usd"] == 0
    assert all(value == 0 for value in result["records"][2]["cost_breakdown"].values())


class _RecordPageCursor:
    description = [("id",), ("event_time",)]

    def __init__(self, source_rows):
        self.source_rows = source_rows
        self.calls = []
        self.page = []

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def execute(self, sql, params):
        normalized_sql = " ".join(sql.split())
        limit, offset = params[-2:]
        self.calls.append((normalized_sql, list(params)))
        ordered_rows = sorted(
            self.source_rows,
            key=lambda row: row[0],
            reverse="ORDER BY event_time DESC, id DESC" in normalized_sql,
        )
        self.page = ordered_rows[offset : offset + limit]

    def fetchall(self):
        return self.page


def test_query_records_orders_ties_by_id():
    event_time = "2026-01-02T03:04:05+00:00"
    source_rows = [
        (1, event_time),
        (2, event_time),
        (3, event_time),
        (4, event_time),
    ]
    cursor = _RecordPageCursor(source_rows)
    connection = SimpleNamespace(cursor=lambda: cursor)
    returned = []
    pool = SimpleNamespace(getconn=lambda: connection, putconn=returned.append)

    first_page = usage._query_records(pool, limit=2, offset=0)
    second_page = usage._query_records(pool, limit=2, offset=2)

    assert first_page == [
        {"id": 4, "event_time": event_time},
        {"id": 3, "event_time": event_time},
    ]
    assert second_page == [
        {"id": 2, "event_time": event_time},
        {"id": 1, "event_time": event_time},
    ]
    assert cursor.calls[0][1] == [2, 0]
    assert cursor.calls[1][1] == [2, 2]
    expected_order = "ORDER BY event_time DESC, id DESC LIMIT %s OFFSET %s"
    assert expected_order in cursor.calls[0][0]
    assert expected_order in cursor.calls[1][0]
    assert returned == [connection, connection]


class _BillingCursor:
    aggregate_columns = [
        "request_count",
        "total_prompt_tokens",
        "total_completion_tokens",
        "total_tokens",
        "total_cached_read_tokens",
        "total_cached_write_tokens",
        "total_reasoning_tokens",
        "total_audio_tokens",
        "total_accepted_prediction_tokens",
        "total_rejected_prediction_tokens",
        "avg_duration_ms",
    ]
    aggregate_values = (1, 40, 60, 100, 0, 0, 0, 0, 0, 0, 12.5)

    def __init__(self, group_columns, source_keys, expected_order):
        self.group_columns = group_columns
        self.description = [(column,) for column in self.group_columns + self.aggregate_columns]
        self.source_rows = [tuple(keys) + self.aggregate_values for keys in source_keys]
        self.expected_order = expected_order
        self.calls = []
        self.rows = []

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def execute(self, sql, params):
        self.calls.append((sql, list(params)))
        normalized_sql = " ".join(sql.split())
        total_tokens_index = len(self.group_columns) + self.aggregate_columns.index("total_tokens")
        if self.expected_order in normalized_sql:
            self.rows = sorted(
                self.source_rows,
                key=lambda row: (
                    -row[total_tokens_index],
                    row[: len(self.group_columns)],
                ),
            )
        else:
            self.rows = sorted(self.source_rows, key=lambda row: -row[total_tokens_index])

    def fetchall(self):
        return self.rows


@pytest.mark.parametrize(
    ("group_by", "group_sql", "group_columns", "source_keys"),
    [
        (
            "user_model",
            "user_id, model",
            ["user_id", "model"],
            [
                ("user-b", "model-b"),
                ("user-b", "model-a"),
                ("user-a", "model-b"),
                ("user-a", "model-a"),
            ],
        ),
        (
            "model",
            "model",
            ["model"],
            [("model-d",), ("model-c",), ("model-b",), ("model-a",)],
        ),
        (
            "day",
            "event_time::date",
            ["date"],
            [
                (date(2027, 1, 4),),
                (date(2027, 1, 3),),
                (date(2027, 1, 2),),
                (date(2027, 1, 1),),
            ],
        ),
        (
            "user",
            "user_id",
            ["user_id"],
            [("user-d",), ("user-c",), ("user-b",), ("user-a",)],
        ),
        (
            "project",
            "project_id",
            ["project_id"],
            [("project-d",), ("project-c",), ("project-b",), ("project-a",)],
        ),
        (
            "model_day",
            "model, event_time::date",
            ["model", "date"],
            [
                ("model-b", date(2027, 1, 2)),
                ("model-b", date(2027, 1, 1)),
                ("model-a", date(2027, 1, 2)),
                ("model-a", date(2027, 1, 1)),
            ],
        ),
    ],
)
def test_billing_rows_have_deterministic_tie_order(group_by, group_sql, group_columns, source_keys):
    expected_order = f"ORDER BY total_tokens DESC, {group_sql}"
    cursor = _BillingCursor(group_columns, source_keys, expected_order)
    connection = SimpleNamespace(cursor=lambda: cursor)
    returned = []
    pool = SimpleNamespace(getconn=lambda: connection, putconn=returned.append)

    rows = usage._query_billing(pool, group_by=group_by)

    expected_rows = [
        dict(
            zip(
                [column[0] for column in cursor.description],
                tuple(keys) + cursor.aggregate_values,
                strict=True,
            )
        )
        for keys in sorted(source_keys)
    ]
    first_page = rows[:2]
    second_page = rows[2:4]
    assert first_page == expected_rows[:2]
    assert second_page == expected_rows[2:4]
    normalized_sql = " ".join(cursor.calls[0][0].split())
    assert expected_order in normalized_sql
    assert returned == [connection]


def test_billing_rows_include_rate_based_cost_estimates(monkeypatch):
    defaults, override = _pricing()
    monkeypatch.setattr(
        cost_model,
        "load_pricing",
        lambda: ModelPricing(defaults=defaults, overrides={"priced-model": override}),
    )
    rows = [
        {
            "user_id": "user-a",
            "model": "priced-model",
            "request_count": 3,
            "total_prompt_tokens": 1_000_000,
            "total_completion_tokens": 500_000,
            "total_tokens": 1_500_000,
            "total_cached_read_tokens": 200_000,
            "total_cached_write_tokens": 100_000,
            "total_reasoning_tokens": 50_000,
            "total_audio_tokens": 10_000,
            "total_accepted_prediction_tokens": 7,
            "total_rejected_prediction_tokens": 3,
            "avg_duration_ms": 123.0,
        },
        {
            "user_id": "user-a",
            "model": "default-model",
            "request_count": 2,
            "total_prompt_tokens": 2_000_000,
            "total_completion_tokens": 1_000_000,
            "total_tokens": 3_000_000,
            "total_cached_read_tokens": 500_000,
            "total_cached_write_tokens": 0,
            "total_reasoning_tokens": 100_000,
            "total_audio_tokens": 0,
            "total_accepted_prediction_tokens": 11,
            "total_rejected_prediction_tokens": 5,
            "avg_duration_ms": 456.0,
        },
    ]
    originals = [row.copy() for row in rows]
    request = SimpleNamespace()
    pool = object()
    query_calls = []

    def query_billing(*args, **kwargs):
        query_calls.append((args, kwargs))
        return rows

    monkeypatch.setattr(usage, "_get_pool", lambda _request: pool)
    monkeypatch.setattr(usage, "_caller", lambda _request: ("user-a", True))
    monkeypatch.setattr(usage, "_query_billing", query_billing)

    result = asyncio.run(
        usage.usage_billing(
            request,
            project_id="project-a",
            model=None,
            since=date(2026, 1, 1),
            until=date(2026, 2, 1),
        )
    )

    assert query_calls == [
        (
            (pool,),
            {
                "project_id": "project-a",
                "model": None,
                "since": date(2026, 1, 1),
                "until": date(2026, 2, 1),
                "group_by": "user_model",
            },
        )
    ]
    assert result["group_by"] == "user"
    for row, original, rates in zip(result["rows"], originals, (override, defaults), strict=True):
        _assert_billing_costed_row(row, original, rates)
    assert result["rows"][0]["cost_breakdown"]["prompt_cost"] == 0.8


class _SummaryPageCursor:
    description = [("model",), ("total_tokens",)]

    def __init__(self, source_rows):
        self.source_rows = source_rows
        self.calls = []
        self.page = []

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def execute(self, sql, params):
        limit, offset = params[-2:]
        self.calls.append((sql, list(params)))
        self.page = self.source_rows[offset : offset + limit]

    def fetchall(self):
        return self.page


def test_usage_rollups_paginate_without_hard_cap():
    """Reuse the old 200-row cap as an internal page size, not API pagination.

    The routes still return one complete ``rows`` list, preserving their response
    schema while every individual database read remains bounded.
    """
    row_count = 10_001
    page_size = 200
    source_rows = [
        (f"model-{index:05d}", row_count - index) for index in range(row_count)
    ]
    cursor = _SummaryPageCursor(source_rows)
    connection = SimpleNamespace(cursor=lambda: cursor)
    returned = []
    pool = SimpleNamespace(getconn=lambda: connection, putconn=returned.append)

    rows = usage._query_summary(pool, group_by="model")

    assert rows == [
        {"model": model, "total_tokens": total_tokens}
        for model, total_tokens in source_rows
    ]
    assert (returned, [params for _sql, params in cursor.calls]) == (
        [connection],
        [[page_size, offset] for offset in range(0, row_count, page_size)],
    )
    for sql, _params in cursor.calls:
        normalized_sql = " ".join(sql.split())
        assert "ORDER BY total_tokens DESC, model LIMIT %s OFFSET %s" in normalized_sql


def test_usage_rollups_reject_non_progressing_pages():
    class RepeatedPageCursor(_SummaryPageCursor):
        def execute(self, sql, params):
            self.calls.append((sql, list(params)))
            if len(self.calls) > 2:
                raise AssertionError("a third page must not be requested")
            self.page = self.source_rows[: params[-2]]

    source_rows = [(f"model-{index:03d}", 200 - index) for index in range(200)]
    cursor = RepeatedPageCursor(source_rows)
    connection = SimpleNamespace(cursor=lambda: cursor)
    returned = []
    pool = SimpleNamespace(getconn=lambda: connection, putconn=returned.append)

    with pytest.raises(RuntimeError, match="same full page"):
        usage._query_summary(pool, group_by="model")

    assert [params[-1] for _sql, params in cursor.calls] == [0, 200]
    assert returned == [connection]
