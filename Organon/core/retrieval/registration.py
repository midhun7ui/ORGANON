"""
ORGANON - Retriever Registration

Registers built-in retriever strategies with the ORGANON registry.
"""

from typing import Any

from core.exceptions import ConfigurationError
from core.registry import Registry
from core.retrieval.base import Retriever
from core.retrieval.bm25 import BM25Retriever
from core.retrieval.dense import DenseRetriever
from core.retrieval.hybrid import HybridRetriever
from core.vectorstores.base import VectorStore


def register_retrievers(registry: Registry) -> None:
    """Register built-in retriever providers."""

    registry.register(
        category="retriever",
        name="dense",
        provider=DenseRetriever,
    )
    registry.register(
        category="retriever",
        name="bm25",
        provider=BM25Retriever,
    )
    registry.register(
        category="retriever",
        name="hybrid",
        provider=HybridRetriever,
    )


def create_retriever(
    registry: Registry,
    provider: str,
    *,
    vector_store: VectorStore | None = None,
    sparse_retriever: BM25Retriever | None = None,
    config: dict[str, Any] | None = None,
) -> Retriever:
    """Create a retriever instance from the registered provider."""

    factory = registry.get("retriever", provider)
    normalized = provider.lower()
    kwargs = dict(config or {})

    if normalized == "dense":
        if vector_store is None:
            raise ConfigurationError("DenseRetriever requires a vector_store.")
        return factory(vector_store=vector_store, **kwargs)

    if normalized == "bm25":
        if sparse_retriever is not None and not kwargs:
            return sparse_retriever
        return factory(**kwargs)

    if normalized == "hybrid":
        if vector_store is None:
            raise ConfigurationError("HybridRetriever requires a vector_store.")
        dense = DenseRetriever(vector_store=vector_store)
        sparse = sparse_retriever if sparse_retriever is not None else BM25Retriever()
        return factory(
            dense_retriever=dense,
            sparse_retriever=sparse,
            **kwargs,
        )

    return factory(**kwargs)
