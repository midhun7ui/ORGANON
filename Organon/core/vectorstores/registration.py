"""
ORGANON - Vector Store Registration

Registers vector store providers with the ORGANON registry.
"""

from typing import Any

from core.registry import Registry
from core.vectorstores.base import VectorStore
from core.vectorstores.providers.chroma import ChromaVectorStore
from core.vectorstores.providers.faiss import FAISSVectorStore
from core.vectorstores.providers.pinecone import PineconeVectorStore
from core.vectorstores.providers.qdrant import QdrantVectorStore
from core.vectorstores.providers.weaviate import WeaviateVectorStore


def register_vector_stores(registry: Registry) -> None:
    """Register available vector store providers."""

    registry.register(
        category="vector_store",
        name="chroma",
        provider=ChromaVectorStore,
    )
    registry.register(
        category="vector_store",
        name="qdrant",
        provider=QdrantVectorStore,
    )
    registry.register(
        category="vector_store",
        name="pinecone",
        provider=PineconeVectorStore,
    )
    registry.register(
        category="vector_store",
        name="weaviate",
        provider=WeaviateVectorStore,
    )
    registry.register(
        category="vector_store",
        name="faiss",
        provider=FAISSVectorStore,
    )


def create_vector_store(
    registry: Registry,
    provider: str,
    config: dict[str, Any],
) -> VectorStore:
    """Create a vector store instance from the registered provider."""

    # Retrieve the provider factory from the registry.
    provider_factory = registry.get("vector_store", provider)

    # Create and return the provider instance.
    vector_store = provider_factory(**config)

    return vector_store
