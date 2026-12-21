from core.chunking.base import Chunker
from core.chunking.providers.fixed_size import FixedSizeChunker
from core.chunking.providers.recursive import RecursiveCharacterChunker
from core.chunking.providers.semantic import SemanticChunker
from core.chunking.providers.structure_aware import StructureAwareChunker
from core.registry import Registry


def register_chunkers(registry: Registry) -> None:
    """Register available chunking providers."""

    registry.register(
        category="chunker",
        name="fixed_size",
        provider=FixedSizeChunker,
    )
    registry.register(
        category="chunker",
        name="recursive",
        provider=RecursiveCharacterChunker,
    )
    registry.register(
        category="chunker",
        name="structure_aware",
        provider=StructureAwareChunker,
    )
    registry.register(
        category="chunker",
        name="semantic",
        provider=SemanticChunker,
    )


def create_chunker(
    registry: Registry,
    provider: str,
    config: dict | None = None,
) -> Chunker:
    """Create a chunker from the registry."""

    provider_factory = registry.get("chunker", provider)

    chunker = provider_factory(**(config or {}))

    return chunker
