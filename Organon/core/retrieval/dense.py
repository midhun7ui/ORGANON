"""
ORGANON - Dense Retriever

Retrieves candidate chunks using dense vector similarity via a VectorStore.
"""

from typing import Any

from core.exceptions import RetrievalError
from core.retrieval.base import Retriever
from core.vectorstores.base import VectorSearchResult, VectorStore


class DenseRetriever(Retriever):
    """Dense vector retriever backed by a VectorStore."""

    def __init__(self, vector_store: VectorStore) -> None:
        self.vector_store = vector_store

    async def retrieve(
        self,
        query: str,
        *,
        query_vector: list[float] | None = None,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        tenant_id: str,
    ) -> list[VectorSearchResult]:
        """Perform dense similarity search inside the tenant boundary."""

        if query_vector is None:
            raise RetrievalError("DenseRetriever requires a query_vector.")

        return await self.vector_store.search(
            query_vector=query_vector,
            top_k=top_k,
            filters=filters,
            tenant_id=tenant_id,
        )
