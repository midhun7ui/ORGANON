"""
ORGANON - Generation Query Result Models

Defines the structured output returned by ORGANON's RAG query pipeline.
"""

from dataclasses import dataclass, field

from core.generation.base import TokenUsage
from core.retrieval.models import Citation
from core.vectorstores.base import VectorSearchResult


@dataclass(frozen=True)
class QueryResult:
    """Structured answer, citations, and diagnostics from OrganonEngine.query()."""

    answer: str
    citations: list[Citation] = field(default_factory=list)
    retrieved_chunks: list[VectorSearchResult] = field(default_factory=list)
    sufficient_context: bool = False
    model: str | None = None
    usage: TokenUsage | None = None
    warnings: list[str] = field(default_factory=list)
    insufficiency_reason: str | None = None
    retrieval_count: int = 0
    top_score: float = 0.0
    latency_ms: float | None = None
    estimated_cost_usd: float | None = None
