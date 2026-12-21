"""
ORGANON - Retrieval Data Models

Defines structured citation and built-context models for RAG retrieval.
"""

from dataclasses import dataclass, field

from core.vectorstores.base import VectorSearchResult


@dataclass(frozen=True)
class Citation:
    """Source citation associated with a retrieved context chunk."""

    index: int
    document_id: str
    score: float
    version_id: str | None = None
    chunk_index: int | None = None
    source: str | None = None
    section_title: str | None = None


@dataclass(frozen=True)
class BuiltContext:
    """Structured context and relevance assessment produced by ContextBuilder."""

    context_text: str
    citations: list[Citation] = field(default_factory=list)
    used_results: list[VectorSearchResult] = field(default_factory=list)
    dropped_count: int = 0
    sufficient_context: bool = False
    top_score: float = 0.0
    insufficiency_reason: str | None = None
