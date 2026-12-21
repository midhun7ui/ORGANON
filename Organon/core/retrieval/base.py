"""
ORGANON - Retriever Interface

Defines the abstract contract for dense, sparse, and hybrid retrievers.
"""

from abc import ABC, abstractmethod
from typing import Any

from core.vectorstores.base import VectorSearchResult


class Retriever(ABC):
    """Abstract interface for ORGANON retrieval strategies."""

    @abstractmethod
    async def retrieve(
        self,
        query: str,
        *,
        query_vector: list[float] | None = None,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        tenant_id: str,
    ) -> list[VectorSearchResult]:
        """Retrieve relevant documents scoped to a single tenant."""
        pass
