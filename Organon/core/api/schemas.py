"""
ORGANON - REST API Schemas

Pydantic request and response models for ORGANON HTTP endpoints.
"""

from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    initialized: bool
    closed: bool
    providers: dict[str, str] = Field(default_factory=dict)


class IngestRequest(BaseModel):
    source: str = Field(..., min_length=1)
    document_id: str = Field(..., min_length=1)
    loader: str | None = None
    chunker: str | None = None
    metadata: dict[str, Any] | None = None


class IngestBatchItemRequest(BaseModel):
    source: str = Field(..., min_length=1)
    document_id: str = Field(..., min_length=1)
    metadata: dict[str, Any] | None = None


class IngestBatchRequest(BaseModel):
    items: list[IngestBatchItemRequest] = Field(..., min_length=1)
    loader: str | None = None
    chunker: str | None = None
    max_concurrency: int | None = Field(default=None, ge=1)


class IngestResponse(BaseModel):
    document_id: str
    tenant_id: str
    version_id: str | None = None
    version_number: int | None = None
    status: str
    chunk_count: int
    content_hash: str | None = None
    redacted_count: int = 0
    security_flagged: bool = False
    error: str | None = None


class IngestBatchResponse(BaseModel):
    total: int
    succeeded: int
    failed: int
    results: list[IngestResponse]


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int | None = Field(default=None, ge=1)
    filters: dict[str, Any] | None = None
    system_prompt: str | None = None
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1)
    rerank_depth: int | None = Field(default=None, ge=1)
    reranker_top_n: int | None = Field(default=None, ge=1)
    evaluate: bool | None = None


class CitationResponse(BaseModel):
    index: int
    document_id: str
    score: float
    version_id: str | None = None
    chunk_index: int | None = None
    source: str | None = None
    section_title: str | None = None


class TokenUsageResponse(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class EvaluationMetricResponse(BaseModel):
    name: str
    score: float
    passed: bool
    details: str = ""


class EvaluationReportResponse(BaseModel):
    overall_score: float
    passed: bool
    metrics: list[EvaluationMetricResponse] = Field(default_factory=list)


class QueryResponse(BaseModel):
    answer: str
    citations: list[CitationResponse] = Field(default_factory=list)
    sufficient_context: bool
    model: str | None = None
    usage: TokenUsageResponse | None = None
    warnings: list[str] = Field(default_factory=list)
    insufficiency_reason: str | None = None
    retrieval_count: int = 0
    top_score: float = 0.0
    latency_ms: float | None = None
    estimated_cost_usd: float | None = None
    evaluation: EvaluationReportResponse | None = None


class FeedbackRequest(BaseModel):
    query: str = Field(..., min_length=1)
    answer: str = Field(..., min_length=1)
    rating: int
    comment: str | None = None


class FeedbackResponse(BaseModel):
    feedback_id: str
    tenant_id: str
    user_id: str
    rating: int
    comment: str | None = None
    created_at: str
