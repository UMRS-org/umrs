"""Federated connector — search without indexing.

For data sources that cannot be fully indexed (NDA, PHI, ephemeral),
this module provides a "search-through" interface that queries the
source API in real time and returns results without persisting them.

No dependency on r4.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

# An omitted combined-result limit defaults to a finite cap.
_DEFAULT_TOTAL_MAX_RESULTS = 100


@dataclass
class FederatedResult:
    """A single result from a federated search."""

    source_name: str
    title: str
    snippet: str
    url: str | None = None
    score: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


class FederatedSource(ABC):
    """Abstract base for a federated (search-only) source."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable source name."""

    @abstractmethod
    def search(
        self,
        query: str,
        credentials: dict[str, str],
        limit: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> list[FederatedResult]:
        """Search the source without indexing any data."""

    def available(self, credentials: dict[str, str]) -> bool:
        """Check if the source is reachable."""
        return True


class FederatedSearcher:
    """Fan-out search across multiple federated sources.

    Results are merged and ranked by score, then returned.
    No data is persisted — this is purely a query-time operation.
    """

    def __init__(self) -> None:
        self._sources: dict[str, FederatedSource] = {}

    def register(self, source: FederatedSource) -> None:
        self._sources[source.name] = source

    def list_sources(self) -> list[str]:
        return list(self._sources.keys())

    def search(
        self,
        query: str,
        credentials: dict[str, dict[str, str]],
        sources: list[str] | None = None,
        limit: int = 10,
        total_max_results: int | None = _DEFAULT_TOTAL_MAX_RESULTS,
        filters: dict[str, Any] | None = None,
    ) -> list[FederatedResult]:
        """Search across registered sources.

        Args:
            query: The search query.
            credentials: Mapping of source_name → credentials dict.
            sources: Subset of sources to search. None = all; [] = none.
            limit: Max results per source.
            total_max_results: Max combined results (default: 100).
                None = unbounded.
            filters: Source-specific filters forwarded to each selected source.
        """
        if limit < 0:
            raise ValueError("limit must be non-negative")
        if total_max_results is not None and total_max_results < 0:
            raise ValueError("total_max_results must be non-negative")

        target_sources = sources if sources is not None else list(self._sources.keys())
        all_results: list[FederatedResult] = []

        for src_name in target_sources:
            source = self._sources.get(src_name)
            if source is None:
                logger.warning("Unknown federated source: %s", src_name)
                continue
            creds = credentials.get(src_name, {})
            try:
                results = source.search(query, creds, limit=limit, filters=filters)
                all_results.extend(results[:limit])
            except Exception as exc:
                logger.warning("Federated search failed for %s: %s", src_name, exc)

        # Sort by score descending
        all_results.sort(key=lambda r: r.score, reverse=True)
        if total_max_results is not None:
            return all_results[:total_max_results]
        return all_results


# Global instance
_searcher = FederatedSearcher()


def get_federated_searcher() -> FederatedSearcher:
    return _searcher


def register_federated_source(source: FederatedSource) -> None:
    _searcher.register(source)
