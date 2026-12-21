"""
ORGANON - Pipeline Orchestrator

Coordinates high-level end-to-end RAG workflows across application lifecycle,
ingestion, retrieval, generation, evaluation, and health monitoring.
"""

from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from core.application import Organon
from core.evaluation.models import EvaluationReport, UserFeedback
from core.exceptions import ConfigurationError
from core.generation.base import GenerationChunk
from core.generation.models import QueryResult
from core.ingestion.models import BatchIngestionResult, IngestionItem, IngestionResult
from core.vectorstores.base import VectorSearchResult


@dataclass(frozen=True)
class OrchestratedQueryResult:
    """Combined outcome from an orchestrated ingest-and-query workflow."""

    query_result: QueryResult
    ingestion_results: list[IngestionResult] = field(default_factory=list)
    evaluation_report: EvaluationReport | None = None


class PipelineOrchestrator:
    """High-level orchestrator managing ORGANON workflows without core changes."""

    def __init__(self, app: Organon) -> None:
        self.app = app

    @classmethod
    def from_yaml(
        cls,
        path: str | Path,
        *,
        security_manager: Any | None = None,
    ) -> "PipelineOrchestrator":
        """Create an orchestrator directly from a YAML configuration file."""

        app = Organon.from_yaml(path, security_manager=security_manager)
        return cls(app)

    async def __aenter__(self) -> "PipelineOrchestrator":
        await self.initialize()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        await self.close()

    async def initialize(self) -> None:
        await self.app.initialize()

    async def close(self) -> None:
        await self.app.close()

    def _require_engine(self):
        if self.app.engine is None:
            raise ConfigurationError(
                "Organon application must be initialized before running pipelines."
            )
        return self.app.engine

    async def health_check(self) -> dict[str, Any]:
        return await self.app.health_check()

    async def ingest(
        self,
        credentials: dict[str, Any],
        source: str | Path,
        document_id: str,
        *,
        loader: str | None = None,
        chunker: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> IngestionResult:
        engine = self._require_engine()
        return await engine.ingest_document(
            credentials=credentials,
            source=source,
            document_id=document_id,
            loader=loader,
            chunker=chunker,
            metadata=metadata,
        )

    async def ingest_batch(
        self,
        credentials: dict[str, Any],
        items: Sequence[IngestionItem],
        *,
        loader: str | None = None,
        chunker: str | None = None,
        max_concurrency: int | None = None,
    ) -> BatchIngestionResult:
        engine = self._require_engine()
        return await engine.ingest_documents_batch(
            credentials=credentials,
            items=items,
            loader=loader,
            chunker=chunker,
            max_concurrency=max_concurrency,
        )

    async def retrieve(
        self,
        credentials: dict[str, Any],
        query: str,
        *,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        rerank_depth: int | None = None,
        reranker_top_n: int | None = None,
    ) -> list[VectorSearchResult]:
        engine = self._require_engine()
        return await engine.retrieve_documents(
            credentials=credentials,
            query=query,
            top_k=top_k,
            filters=filters,
            rerank_depth=rerank_depth,
            reranker_top_n=reranker_top_n,
        )

    async def ask(
        self,
        credentials: dict[str, Any],
        query: str,
        *,
        top_k: int | None = None,
        filters: dict[str, Any] | None = None,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        evaluate: bool | None = None,
    ) -> OrchestratedQueryResult:
        """Execute a RAG query and optionally attach an EvaluationReport."""

        engine = self._require_engine()
        query_result = await engine.query(
            credentials=credentials,
            query=query,
            top_k=top_k,
            filters=filters,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )

        should_evaluate = (
            evaluate
            if evaluate is not None
            else self.app.config.pipeline.evaluate_responses
        )
        evaluation_report = (
            engine.evaluate_query_result(query, query_result)
            if should_evaluate
            else None
        )
        return OrchestratedQueryResult(
            query_result=query_result,
            ingestion_results=[],
            evaluation_report=evaluation_report,
        )

    async def stream_ask(
        self,
        credentials: dict[str, Any],
        query: str,
        *,
        top_k: int | None = None,
        filters: dict[str, Any] | None = None,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> AsyncIterator[GenerationChunk]:
        engine = self._require_engine()
        async for chunk in engine.stream_query(
            credentials=credentials,
            query=query,
            top_k=top_k,
            filters=filters,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        ):
            yield chunk

    async def ingest_and_ask(
        self,
        credentials: dict[str, Any],
        items: Sequence[IngestionItem],
        query: str,
        *,
        evaluate: bool | None = None,
        top_k: int | None = None,
    ) -> OrchestratedQueryResult:
        """Ingest a batch of sources and immediately query across them."""

        batch = await self.ingest_batch(credentials=credentials, items=items)
        asked = await self.ask(
            credentials=credentials,
            query=query,
            top_k=top_k,
            evaluate=evaluate,
        )
        return OrchestratedQueryResult(
            query_result=asked.query_result,
            ingestion_results=batch.results,
            evaluation_report=asked.evaluation_report,
        )

    async def record_feedback(
        self,
        credentials: dict[str, Any],
        query: str,
        answer: str,
        rating: int,
        *,
        comment: str | None = None,
    ) -> UserFeedback:
        engine = self._require_engine()
        return await engine.record_feedback(
            credentials=credentials,
            query=query,
            answer=answer,
            rating=rating,
            comment=comment,
        )
