"""
ORGANON - FastAPI Application Factory

Creates the FastAPI REST & SSE application wired to PipelineOrchestrator,
with an automatic ASGI fallback when FastAPI is not installed.
"""

import importlib
from contextlib import asynccontextmanager
from typing import Any

from core.api.asgi import OrganonASGIApp
from core.api.schemas import (
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    IngestBatchRequest,
    IngestBatchResponse,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
)
from core.api.service import APIError, OrganonAPIService
from core.engine.orchestrator import PipelineOrchestrator
from core.exceptions import ConfigurationError


def _import_fastapi() -> tuple[Any, Any, Any, Any]:
    try:
        fastapi_mod = importlib.import_module("fastapi")
        responses_mod = importlib.import_module("fastapi.responses")
        return (
            fastapi_mod.FastAPI,
            fastapi_mod.HTTPException,
            fastapi_mod.Request,
            responses_mod.StreamingResponse,
        )
    except ImportError as exc:
        raise ConfigurationError(
            "Optional dependency 'fastapi' is required for create_fastapi_app()."
        ) from exc


def create_fastapi_app(
    orchestrator: PipelineOrchestrator,
    *,
    manage_lifespan: bool = True,
) -> Any:
    """Build a FastAPI application exposing ORGANON's REST and SSE endpoints."""

    FastAPI, HTTPException, Request, StreamingResponse = _import_fastapi()
    service = OrganonAPIService(orchestrator)

    @asynccontextmanager
    async def lifespan(_app: Any):
        if manage_lifespan:
            await orchestrator.initialize()
        try:
            yield
        finally:
            if manage_lifespan:
                await orchestrator.close()

    app = FastAPI(
        title="ORGANON Modular RAG API",
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        return await service.health()

    @app.get("/ready", response_model=HealthResponse)
    async def ready() -> HealthResponse:
        try:
            return await service.ready()
        except APIError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    @app.post("/v1/ingest", response_model=IngestResponse)
    async def ingest(payload: IngestRequest, request: Request) -> IngestResponse:
        try:
            return await service.ingest(dict(request.headers), payload)
        except APIError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    @app.post("/v1/ingest/batch", response_model=IngestBatchResponse)
    async def ingest_batch(
        payload: IngestBatchRequest, request: Request
    ) -> IngestBatchResponse:
        try:
            return await service.ingest_batch(dict(request.headers), payload)
        except APIError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    @app.post("/v1/query", response_model=QueryResponse)
    async def query(payload: QueryRequest, request: Request) -> QueryResponse:
        try:
            return await service.query(dict(request.headers), payload)
        except APIError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    @app.post("/v1/query/stream")
    async def query_stream(payload: QueryRequest, request: Request) -> Any:
        return StreamingResponse(
            service.stream_query_sse(dict(request.headers), payload),
            media_type="text/event-stream",
        )

    @app.post("/v1/feedback", response_model=FeedbackResponse, status_code=201)
    async def feedback(
        payload: FeedbackRequest, request: Request
    ) -> FeedbackResponse:
        try:
            return await service.submit_feedback(dict(request.headers), payload)
        except APIError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    return app


def create_api_app(
    orchestrator: PipelineOrchestrator,
    *,
    manage_lifespan: bool = True,
) -> Any:
    """Return a FastAPI app when installed, otherwise the ASGI 3.0 OrganonASGIApp."""

    try:
        return create_fastapi_app(orchestrator, manage_lifespan=manage_lifespan)
    except ConfigurationError:
        return OrganonASGIApp(orchestrator, manage_lifespan=manage_lifespan)
