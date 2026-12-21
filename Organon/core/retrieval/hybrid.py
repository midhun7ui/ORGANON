"""
ORGANON - Hybrid Retriever

Combines dense vector search and sparse BM25 retrieval via result fusion.
"""

import asyncio
from typing import Any

from core.exceptions import ConfigurationError
from core.retrieval.base import Retriever
from core.retrieval.bm25 import BM25Retriever
from core.retrieval.dense import DenseRetriever
from core.retrieval.fusion import reciprocal_rank_fusion
from core.vectorstores.base import VectorSearchResult


class HybridRetriever(Retriever):
    """Run dense and sparse retrievers concurrently and fuse their results."""

    def __init__(
        self,
        dense_retriever: DenseRetriever,
        sparse_retriever: BM25Retriever,
        *,
        rrf_k: int = 60,
    ) -> None:
        if isinstance(rrf_k, bool) or not isinstance(rrf_k, int) or rrf_k <= 0:
            raise ConfigurationError("rrf_k must be a positive integer.")

        self.dense_retriever = dense_retriever
        self.sparse_retriever = sparse_retriever
        self.rrf_k = rrf_k

    async def retrieve(
        self,
        query: str,
        *,
        query_vector: list[float] | None = None,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        tenant_id: str,
    ) -> list[VectorSearchResult]:
        """Execute dense and sparse retrieval concurrently and fuse rankings."""

        dense_results, sparse_results = await asyncio.gather(
            self.dense_retriever.retrieve(
                query,
                query_vector=query_vector,
                top_k=top_k,
                filters=filters,
                tenant_id=tenant_id,
            ),
            self.sparse_retriever.retrieve(
                query,
                query_vector=query_vector,
                top_k=top_k,
                filters=filters,
                tenant_id=tenant_id,
            ),
        )

        # If sparse index has no matches, return dense results with original cosine scores
        # so downstream relevance thresholds remain calibrated.
        if not sparse_results:
            return dense_results[:top_k]

        return reciprocal_rank_fusion(
            [dense_results, sparse_results],
            k=self.rrf_k,
            top_k=top_k,
        )
