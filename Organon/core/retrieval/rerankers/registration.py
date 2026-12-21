"""
ORGANON - Reranker Registration

Registers built-in rerankers with the ORGANON registry.
"""

from typing import Any

from core.registry import Registry
from core.retrieval.rerankers.base import Reranker
from core.retrieval.rerankers.providers.cross_encoder import CrossEncoderReranker
from core.retrieval.rerankers.providers.lexical import LexicalOverlapReranker


def register_rerankers(registry: Registry) -> None:
    """Register built-in reranker providers."""

    registry.register(
        category="reranker",
        name="lexical",
        provider=LexicalOverlapReranker,
    )
    registry.register(
        category="reranker",
        name="cross_encoder",
        provider=CrossEncoderReranker,
    )


def create_reranker(
    registry: Registry,
    provider: str,
    config: dict[str, Any] | None = None,
) -> Reranker:
    """Create a reranker instance from the registry."""

    factory = registry.get("reranker", provider)
    return factory(**(config or {}))
