"""
ORGANON - Reranker Interface

Defines the abstract contract for candidate result rerankers.
"""

from abc import ABC, abstractmethod
from collections.abc import Sequence

from core.vectorstores.base import VectorSearchResult


class Reranker(ABC):
    """Abstract interface for reranking retrieved candidate chunks."""

    async def connect(self) -> None:
        """Initialize reranker resources when required."""
        pass

    async def close(self) -> None:
        """Release reranker resources when required."""
        pass

    @abstractmethod
    async def rerank(
        self,
        query: str,
        results: Sequence[VectorSearchResult],
        top_n: int | None = None,
    ) -> list[VectorSearchResult]:
        """Reorder retrieved results by relevance to the query."""
        pass
