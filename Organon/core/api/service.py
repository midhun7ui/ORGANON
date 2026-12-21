"""
ORGANON - REST API Service

Coordinates request validation, credential extraction, error mapping,
and SSE formatting over PipelineOrchestrator.
"""

import json
from collections.abc import AsyncIterator, Mapping
from typing import Any

from core.api.schemas import (
    CitationResponse,
    EvaluationMetricResponse,
    EvaluationReportResponse,
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    IngestBatchRequest,
    IngestBatchResponse,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    TokenUsageResponse,
)
from core.engine.orchestrator import PipelineOrchestrator
from core.exceptions import (
    AuthenticationError,
    AuthorizationError,
    ConfigurationError,
    DocumentNotFoundError,
    GenerationError,
    IngestionError,
    ProviderError,
    RetrievalError,
    SecurityError,
    ValidationError,
)
from core.ingestion.models import IngestionItem, IngestionResult


class APIError(Exception):
    """Normalized HTTP API error with status code and detail message."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


class OrganonAPIService:
    """Framework-independent HTTP service layer backed by PipelineOrchestrator."""

    def __init__(self, orchestrator: PipelineOrchestrator) -> None:
        self.orchestrator = orchestrator

    @staticmethod
    def extract_credentials(headers: Mapping[str, str]) -> dict[str, Any]:
        """Extract authentication credentials from HTTP request headers."""

        normalized = {k.lower(): v for k, v in headers.items()}
        credentials: dict[str, Any] = {}

        api_key = normalized.get("x-api-key")
        if isinstance(api_key, str) and api_key.strip():
            credentials["api_key"] = api_key.strip()

        authorization = normalized.get("authorization")
        if isinstance(authorization, str) and authorization.strip():
            credentials["authorization"] = authorization.strip()

        if not credentials:
            raise APIError(401, "Missing authentication credentials.")

        return credentials

    @staticmethod
    def map_exception(exc: Exception) -> APIError:
        """Translate ORGANON domain exceptions into HTTP status codes."""

        if isinstance(exc, APIError):
            return exc
        if isinstance(exc, AuthenticationError):
            return APIError(401, str(exc))
        if isinstance(exc, (AuthorizationError, SecurityError)):
            return APIError(403, str(exc))
        if isinstance(exc, DocumentNotFoundError):
            return APIError(404, str(exc))
        if isinstance(exc, (ValidationError, IngestionError)):
            return APIError(400, str(exc))
        if isinstance(exc, ConfigurationError):
            return APIError(503, str(exc))
        if isinstance(exc, (RetrievalError, GenerationError, ProviderError)):
            return APIError(502, str(exc))
        return APIError(500, "Internal server error.")

    @staticmethod
    def _to_ingest_response(res: IngestionResult) -> IngestResponse:
        return IngestResponse(
            document_id=res.document_id,
            tenant_id=res.tenant_id,
            version_id=res.version_id,
            version_number=res.version_number,
            status=res.status,
            chunk_count=res.chunk_count,
            content_hash=res.content_hash,
            redacted_count=res.redacted_count,
            security_flagged=res.security_flagged,
            error=res.error,
        )

    async def health(self) -> HealthResponse:
        data = await self.orchestrator.health_check()
        return HealthResponse(**data)

    async def ready(self) -> HealthResponse:
        data = await self.orchestrator.health_check()
        if data["status"] != "healthy":
            raise APIError(503, f"Application is not ready (status={data['status']}).")
        return HealthResponse(**data)

    async def ingest(
        self,
        headers: Mapping[str, str],
        payload: IngestRequest,
    ) -> IngestResponse:
        try:
            credentials = self.extract_credentials(headers)
            result = await self.orchestrator.ingest(
                credentials=credentials,
                source=payload.source,
                document_id=payload.document_id,
                loader=payload.loader,
                chunker=payload.chunker,
                metadata=payload.metadata,
            )
            return self._to_ingest_response(result)
        except Exception as exc:
            raise self.map_exception(exc) from exc

    async def ingest_batch(
        self,
        headers: Mapping[str, str],
        payload: IngestBatchRequest,
    ) -> IngestBatchResponse:
        try:
            credentials = self.extract_credentials(headers)
            items = [
                IngestionItem(
                    source=item.source,
                    document_id=item.document_id,
                    metadata=item.metadata,
                )
                for item in payload.items
            ]
            batch = await self.orchestrator.ingest_batch(
                credentials=credentials,
                items=items,
                loader=payload.loader,
                chunker=payload.chunker,
                max_concurrency=payload.max_concurrency,
            )
            return IngestBatchResponse(
                total=batch.total,
                succeeded=batch.succeeded,
                failed=batch.failed,
                results=[self._to_ingest_response(r) for r in batch.results],
            )
        except Exception as exc:
            raise self.map_exception(exc) from exc

    async def query(
        self,
        headers: Mapping[str, str],
        payload: QueryRequest,
    ) -> QueryResponse:
        try:
            credentials = self.extract_credentials(headers)
            orchestrated = await self.orchestrator.ask(
                credentials=credentials,
                query=payload.query,
                top_k=payload.top_k,
                filters=payload.filters,
                system_prompt=payload.system_prompt,
                temperature=payload.temperature,
                max_tokens=payload.max_tokens,
                evaluate=payload.evaluate,
            )
            qr = orchestrated.query_result
            eval_resp = None
            if orchestrated.evaluation_report is not None:
                rep = orchestrated.evaluation_report
                eval_resp = EvaluationReportResponse(
                    overall_score=rep.overall_score,
                    passed=rep.passed,
                    metrics=[
                        EvaluationMetricResponse(
                            name=m.name,
                            score=m.score,
                            passed=m.passed,
                            details=m.details,
                        )
                        for m in rep.metrics
                    ],
                )

            return QueryResponse(
                answer=qr.answer,
                citations=[
                    CitationResponse(
                        index=c.index,
                        document_id=c.document_id,
                        score=c.score,
                        version_id=c.version_id,
                        chunk_index=c.chunk_index,
                        source=c.source,
                        section_title=c.section_title,
                    )
                    for c in qr.citations
                ],
                sufficient_context=qr.sufficient_context,
                model=qr.model,
                usage=(
                    TokenUsageResponse(
                        prompt_tokens=qr.usage.prompt_tokens,
                        completion_tokens=qr.usage.completion_tokens,
                        total_tokens=qr.usage.total_tokens,
                    )
                    if qr.usage is not None
                    else None
                ),
                warnings=list(qr.warnings),
                insufficiency_reason=qr.insufficiency_reason,
                retrieval_count=qr.retrieval_count,
                top_score=qr.top_score,
                latency_ms=qr.latency_ms,
                estimated_cost_usd=qr.estimated_cost_usd,
                evaluation=eval_resp,
            )
        except Exception as exc:
            raise self.map_exception(exc) from exc

    async def stream_query_sse(
        self,
        headers: Mapping[str, str],
        payload: QueryRequest,
    ) -> AsyncIterator[bytes]:
        """Yield Server-Sent Events (SSE) lines for streaming RAG queries."""

        try:
            credentials = self.extract_credentials(headers)
            async for chunk in self.orchestrator.stream_ask(
                credentials=credentials,
                query=payload.query,
                top_k=payload.top_k,
                filters=payload.filters,
                system_prompt=payload.system_prompt,
                temperature=payload.temperature,
                max_tokens=payload.max_tokens,
            ):
                event_payload: dict[str, Any] = {
                    "delta": chunk.delta,
                    "finish_reason": chunk.finish_reason,
                }
                if chunk.usage is not None:
                    event_payload["usage"] = {
                        "prompt_tokens": chunk.usage.prompt_tokens,
                        "completion_tokens": chunk.usage.completion_tokens,
                        "total_tokens": chunk.usage.total_tokens,
                    }
                if chunk.citations:
                    event_payload["citations"] = [
                        {
                            "index": c.index,
                            "document_id": c.document_id,
                            "score": c.score,
                            "version_id": c.version_id,
                            "chunk_index": c.chunk_index,
                            "source": c.source,
                            "section_title": c.section_title,
                        }
                        for c in chunk.citations
                    ]
                yield f"data: {json.dumps(event_payload)}\n\n".encode("utf-8")

            yield b"data: [DONE]\n\n"
        except Exception as exc:
            api_err = self.map_exception(exc)
            err_payload = json.dumps(
                {"error": api_err.detail, "status_code": api_err.status_code}
            )
            yield f"event: error\ndata: {err_payload}\n\n".encode("utf-8")

    async def submit_feedback(
        self,
        headers: Mapping[str, str],
        payload: FeedbackRequest,
    ) -> FeedbackResponse:
        try:
            credentials = self.extract_credentials(headers)
            stored = await self.orchestrator.record_feedback(
                credentials=credentials,
                query=payload.query,
                answer=payload.answer,
                rating=payload.rating,
                comment=payload.comment,
            )
            return FeedbackResponse(
                feedback_id=stored.feedback_id,
                tenant_id=stored.tenant_id,
                user_id=stored.user_id,
                rating=stored.rating,
                comment=stored.comment,
                created_at=stored.created_at.isoformat(),
            )
        except Exception as exc:
            raise self.map_exception(exc) from exc
