"""Tests for federated search result limits and source isolation."""

from __future__ import annotations

from typing import Any

import pytest
from umrs.connectors.federated import FederatedResult, FederatedSearcher, FederatedSource


class _FakeSource(FederatedSource):
    def __init__(
        self,
        name: str,
        scores: list[float],
        error: Exception | None = None,
        ignore_limit: bool = False,
    ) -> None:
        self._name = name
        self._scores = scores
        self._error = error
        self._ignore_limit = ignore_limit
        self.limits: list[int] = []
        self.received_filters: list[dict[str, Any] | None] = []

    @property
    def name(self) -> str:
        return self._name

    def search(
        self,
        query: str,
        credentials: dict[str, str],
        limit: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> list[FederatedResult]:
        del query, credentials
        self.limits.append(limit)
        self.received_filters.append(filters)
        if self._error is not None:
            raise self._error
        scores = self._scores if self._ignore_limit else self._scores[:limit]
        return [
            FederatedResult(
                source_name=self.name,
                title=f"{self.name}-{index}",
                snippet="local fake result",
                score=score,
            )
            for index, score in enumerate(scores)
        ]


def test_federated_search_honors_empty_source_selection() -> None:
    searcher = FederatedSearcher()
    first = _FakeSource("first", [6, 4, 2])
    second = _FakeSource("second", [5, 3, 1])
    searcher.register(first)
    searcher.register(second)

    results = searcher.search("query", {}, sources=[])

    assert results == []
    assert first.limits == []
    assert second.limits == []


def test_federated_search_enforces_global_max_results() -> None:
    searcher = FederatedSearcher()
    first = _FakeSource("first", [6, 4, 2])
    second = _FakeSource("second", [5, 3, 1])
    searcher.register(first)
    searcher.register(second)

    results = searcher.search("query", {}, limit=3, total_max_results=4)

    assert len(results) == 4
    assert [result.score for result in results] == [6, 5, 4, 3]
    assert first.limits == [3]
    assert second.limits == [3]


def test_federated_search_caps_each_source_result_count() -> None:
    searcher = FederatedSearcher()
    first = _FakeSource("first", [4, 3, 100], ignore_limit=True)
    second = _FakeSource("second", [2, 1])
    searcher.register(first)
    searcher.register(second)

    results = searcher.search("query", {}, limit=2, total_max_results=3)

    assert [result.title for result in results] == ["first-0", "first-1", "second-0"]
    assert first.limits == [2]
    assert second.limits == [2]


def test_federated_search_without_global_max_results_returns_all() -> None:
    searcher = FederatedSearcher()
    searcher.register(_FakeSource("first", [6, 4, 2]))
    searcher.register(_FakeSource("second", [5, 3, 1]))

    results = searcher.search("query", {}, limit=3)

    assert len(results) == 6
    assert [result.score for result in results] == [6, 5, 4, 3, 2, 1]


def test_federated_search_defaults_to_bounded_total_results() -> None:
    searcher = FederatedSearcher()
    sources = [
        _FakeSource(f"source-{index}", list(range(index * 10 + 10, index * 10, -1)))
        for index in range(11)
    ]
    for source in sources:
        searcher.register(source)

    results = searcher.search("query", {}, limit=10)

    assert len(results) == 100
    scores = [result.score for result in results]
    assert scores == list(range(110, 10, -1))
    assert [source.limits for source in sources] == [[10]] * 11

    unbounded_results = searcher.search("query", {}, limit=10, total_max_results=None)

    assert len(unbounded_results) == 110


def test_federated_search_global_max_results_isolates_source_failure() -> None:
    searcher = FederatedSearcher()
    searcher.register(_FakeSource("broken", [3, 2, 1], error=RuntimeError("offline")))
    first = _FakeSource("first", [6, 4, 2])
    second = _FakeSource("second", [5, 3, 1])
    searcher.register(first)
    searcher.register(second)

    results = searcher.search("query", {}, limit=3, total_max_results=4)

    assert len(results) == 4
    assert [result.score for result in results] == [6, 5, 4, 3]
    assert {result.source_name for result in results} == {"first", "second"}
    assert first.limits == [3]
    assert second.limits == [3]


def test_federated_search_forwards_filters_to_selected_sources() -> None:
    searcher = FederatedSearcher()
    first = _FakeSource("first", [6])
    second = _FakeSource("second", [5])
    searcher.register(first)
    searcher.register(second)
    filters = {"format": "netcdf", "variables": ["temperature"]}

    searcher.search("query", {}, sources=["first", "second"], filters=filters)

    assert len(first.received_filters) == 1
    assert len(second.received_filters) == 1
    assert first.received_filters[0] is filters
    assert second.received_filters[0] is filters


def test_federated_search_omitted_filters_passes_none() -> None:
    searcher = FederatedSearcher()
    first = _FakeSource("first", [6])
    second = _FakeSource("second", [5])
    searcher.register(first)
    searcher.register(second)

    searcher.search("query", {}, sources=["first", "second"])

    assert first.received_filters == [None]
    assert second.received_filters == [None]


@pytest.mark.parametrize(
    "search_kwargs",
    [
        pytest.param({"limit": -1}, id="per-source"),
        pytest.param({"total_max_results": -1}, id="combined"),
    ],
)
def test_federated_search_rejects_negative_result_limits(
    search_kwargs: dict[str, int],
) -> None:
    searcher = FederatedSearcher()
    first = _FakeSource("first", [6, 4, 2])
    second = _FakeSource("second", [5, 3, 1])
    searcher.register(first)
    searcher.register(second)

    with pytest.raises(ValueError, match="must be non-negative"):
        searcher.search("query", {}, sources=["first", "second"], **search_kwargs)

    assert first.limits == []
    assert second.limits == []


def test_federated_search_accepts_zero_result_limits() -> None:
    searcher = FederatedSearcher()
    source = _FakeSource("source", [3, 2, 1])
    searcher.register(source)

    assert searcher.search("query", {}, limit=0) == []
    assert source.limits == [0]

    assert searcher.search("query", {}, total_max_results=0) == []
    assert source.limits == [0, 10]
